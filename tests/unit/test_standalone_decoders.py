"""Parity tests holding the standalone zero-Python decoders in `deploy/`
(`mayaku_decode.h`, `MayakuDecode.swift`, `mayaku_decode.ts`) to Python's
`mayaku.inference.decode.decode_sidecar` across 3-level and 4-level detection
and instance segmentation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from mayaku.config import InputConfig, MayakuConfig, ModelConfig
from mayaku.inference.decode import decode_sidecar
from mayaku.inference.export.metadata import embed_sidecar, write_sidecar_file
from mayaku.inference.preprocess import letterbox_batch
from mayaku.utils.checkpoint import build_sidecar

ROOT = Path(__file__).resolve().parents[2]
CPP_HEADER = ROOT / "deploy" / "cpp" / "mayaku_decode.h"
TS_DECODER = ROOT / "deploy" / "web" / "mayaku_decode.ts"
SWIFT_DECODER = ROOT / "deploy" / "swift" / "MayakuDecode.swift"


def _find_node() -> str | None:
    found = shutil.which("node")
    if found:
        return found
    nvm_root = Path.home() / ".nvm" / "versions" / "node"
    if nvm_root.is_dir():
        candidates = sorted(nvm_root.glob("v*/bin/node"))
        if candidates:
            return str(candidates[-1])
    return None


GPP = shutil.which("g++") or shutil.which("clang++")
NODE = _find_node()
SWIFT = shutil.which("swift")


def _make_case(
    tier: str,
    canvas_hw: tuple[int, int],
    orig_hw: tuple[int, int],
    *,
    seg: bool,
    mask_stride: int = 8,
    seed: int = 0,
) -> tuple[dict[str, Any], list[torch.Tensor], dict[str, Any]]:
    """Build a real Mayaku sidecar + deterministic raw output maps with several
    above-threshold overlapping and non-overlapping detections."""
    cfg = MayakuConfig(
        model=ModelConfig(tier=tier, num_classes=4, seg=seg, mask_stride=mask_stride, qat=False),
        input=InputConfig(size_budget=max(canvas_hw), canvas_hw=canvas_hw),
    )
    class_names = ["person", "car", "plate", "cone"]
    model = cfg.model.build(canvas_hw, len(class_names)).eval()
    sidecar = build_sidecar(cfg, class_names, model)

    g = torch.Generator().manual_seed(seed)
    strides = tuple(sidecar["decode"]["strides"])
    nc = len(class_names)
    reg_max = sidecar["decode"]["reg_max"]
    ch, cw = canvas_hw

    preds: list[torch.Tensor] = []
    for lv, s in enumerate(strides):
        h, w = ch // s, cw // s
        # Keep background negative so topk isn't flooded, then plant distinct & overlapping peaks
        cls = torch.randn((1, nc, h, w), generator=g) * 0.4 - 3.5
        box = torch.randn((1, 4 * reg_max, h, w), generator=g) * 1.5
        cy, cx = h // 2, w // 2
        cls[0, lv % nc, cy, cx] = 2.8 + 0.3 * lv
        if cx + 1 < w:
            # Same-class overlapping neighbor to exercise NMS suppression
            cls[0, lv % nc, cy, cx + 1] = 2.1 + 0.1 * lv
            box[0, :, cy, cx + 1] = box[0, :, cy, cx] + 0.05
            # Different-class same-location neighbor to exercise class-aware NMS & multi_label
            cls[0, (lv + 1) % nc, cy, cx] = 2.4 + 0.07 * lv
        if cy >= 2 and cx >= 2:
            cls[0, (lv + 2) % nc, 1, 1] = 1.9 + 0.05 * lv
        preds.extend([cls, box])

    if seg:
        hm, wm = ch // mask_stride, cw // mask_stride
        # Smooth spatial mask features + moderate kernels so logits stay away from exact 0.0 ties
        yy = torch.linspace(-1.0, 1.0, hm)[:, None].expand(hm, wm)
        xx = torch.linspace(-1.0, 1.0, wm)[None, :].expand(hm, wm)
        mask_feat = torch.randn((1, 16, hm, wm), generator=g) * 0.8
        mask_feat[0, 0] += 1.5 * xx
        mask_feat[0, 1] += 1.5 * yy
        preds.append(mask_feat)
        for s in strides:
            h, w = ch // s, cw // s
            ker = torch.randn((1, 233, h, w), generator=g) * 0.6
            preds.append(ker)

    dummy_img = np.zeros((*orig_hw, 3), dtype=np.uint8)
    _, metas = letterbox_batch([dummy_img], canvas_hw)
    return sidecar, preds, metas[0]


def _dump_fixture(tmp_path: Path, sidecar: dict[str, Any], preds: list[torch.Tensor]) -> tuple[Path, Path]:
    sc_path = tmp_path / "sidecar.json"
    sc_path.write_text(json.dumps(sidecar), encoding="utf-8")
    bin_path = tmp_path / "tensors.bin"
    # Binary format: uint32 n_tensors, [uint32 numel, float32[numel]] * n_tensors
    parts: list[bytes] = [np.array([len(preds)], dtype=np.uint32).tobytes()]
    for t in preds:
        arr = np.ascontiguousarray(t.numpy(), dtype=np.float32).reshape(-1)
        parts.append(np.array([arr.size], dtype=np.uint32).tobytes())
        parts.append(arr.tobytes())
    bin_path.write_bytes(b"".join(parts))
    return sc_path, bin_path


def _assert_matches_reference(
    got: list[dict[str, Any]],
    ref_det: Any,
    orig_hw: tuple[int, int],
    *,
    seg: bool,
) -> None:
    assert len(got) == len(ref_det)
    assert len(got) >= 2, "fixture must produce multiple surviving detections"
    for i, item in enumerate(got):
        assert item["class_id"] == int(ref_det.labels[i].item())
        assert abs(item["score"] - float(ref_det.scores[i].item())) < 1e-5
        np.testing.assert_allclose(item["box"], ref_det.boxes[i].numpy(), atol=1e-3, rtol=1e-5)
        if seg:
            assert ref_det.masks is not None
            ref_mask = ref_det.masks[i].numpy().astype(np.uint8)
            got_mask = np.asarray(item["full_mask"], dtype=np.uint8).reshape(orig_hw)
            # Allow zero disagreement (or at most an isolated float32 FMA rounding pixel at 0.0)
            diff = int((got_mask != ref_mask).sum())
            assert diff == 0, f"mask {i} differed on {diff} pixels"


@pytest.fixture(scope="module")
def cpp_runner(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if GPP is None:
        pytest.skip("no C++ compiler (g++/clang++) on this host")
    build_dir = tmp_path_factory.mktemp("cpp_decode")
    driver = build_dir / "driver.cpp"
    exe = build_dir / "driver"
    driver.write_text(
        f"""
#include "{CPP_HEADER.as_posix()}"
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

int main(int argc, char** argv) {{
    if (argc == 3 && std::string(argv[1]) == "--test-engine") {{
        std::string sc;
        auto raw = mayaku::read_tensorrt_engine(argv[2], &sc);
        std::string raw_s(raw.begin(), raw.end());
        auto cfg = mayaku::parse_sidecar_json(sc);
        std::cout << raw_s << "|" << cfg.canvas_h << "x" << cfg.canvas_w << "|" << cfg.class_names.size();
        return 0;
    }}
    std::ifstream sf(argv[1]);
    std::string json_str((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
    std::string mode = argv[2];
    int orig_h = std::stoi(argv[3]);
    int orig_w = std::stoi(argv[4]);

    std::ifstream bf(argv[5], std::ios::binary);
    uint32_t nt = 0;
    bf.read(reinterpret_cast<char*>(&nt), 4);
    std::vector<std::vector<float>> bufs(nt);
    std::vector<const float*> ptrs(nt);
    for (uint32_t i = 0; i < nt; ++i) {{
        uint32_t len = 0;
        bf.read(reinterpret_cast<char*>(&len), 4);
        bufs[i].resize(len);
        bf.read(reinterpret_cast<char*>(bufs[i].data()), static_cast<std::streamsize>(len) * 4);
        ptrs[i] = bufs[i].data();
    }}

    auto cfg = mayaku::parse_sidecar_json(json_str, mode);
    auto dets = mayaku::decode_outputs(ptrs, cfg, orig_h, orig_w);
    std::cout << std::setprecision(9) << "[";
    for (size_t i = 0; i < dets.size(); ++i) {{
        if (i) std::cout << ",";
        const auto& d = dets[i];
        std::cout << "{{\\"class_id\\":" << d.class_id
                  << ",\\"score\\":" << d.score
                  << ",\\"box\\":[" << d.x1 << "," << d.y1 << "," << d.x2 << "," << d.y2 << "]";
        if (cfg.has_mask) {{
            auto fm = d.full_mask(orig_h, orig_w);
            std::cout << ",\\"full_mask\\":[";
            for (size_t k = 0; k < fm.size(); ++k) {{
                if (k) std::cout << ",";
                std::cout << static_cast<int>(fm[k]);
            }}
            std::cout << "]";
        }}
        std::cout << "}}";
    }}
    std::cout << "]";
    return 0;
}}
""",
        encoding="utf-8",
    )
    subprocess.run([GPP, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    str(driver), "-o", str(exe)], check=True)
    return exe


CASES = [
    ("pico", (128, 160), (193, 277), False, 8, "predict", 1),
    ("n", (128, 128), (180, 250), False, 8, "eval", 2),
    ("n", (128, 128), (180, 250), True, 8, "predict", 3),
    ("n", (128, 128), (128, 128), True, 4, "predict", 4),
]


@pytest.mark.parametrize(("tier", "canvas_hw", "orig_hw", "seg", "ms", "mode", "seed"), CASES)
def test_cpp_decoder_matches_python_decode(
    cpp_runner: Path, tmp_path: Path, tier: str, canvas_hw: tuple[int, int],
    orig_hw: tuple[int, int], seg: bool, ms: int, mode: str, seed: int,
) -> None:
    sidecar, preds, meta = _make_case(tier, canvas_hw, orig_hw, seg=seg, mask_stride=ms,
                                      seed=seed)
    ref = decode_sidecar(preds, [meta], sidecar, mode=mode)[0]
    sc_path, bin_path = _dump_fixture(tmp_path, sidecar, preds)
    res = subprocess.run(
        [str(cpp_runner), str(sc_path), mode, str(orig_hw[0]), str(orig_hw[1]), str(bin_path)],
        check=True, capture_output=True, text=True,
    )
    _assert_matches_reference(json.loads(res.stdout), ref, orig_hw, seg=seg)


def test_cpp_reads_embedded_and_raw_tensorrt_engines(cpp_runner: Path, tmp_path: Path) -> None:
    sc = {"schema_version": 2, "canvas_hw": [768, 896], "class_names": ["a", "b", "c"]}
    prefixed = tmp_path / "prefixed.engine"
    prefixed.write_bytes(b"ftrt_RAW_PAYLOAD")
    embed_sidecar(prefixed, "tensorrt", sc)
    out1 = subprocess.run([str(cpp_runner), "--test-engine", str(prefixed)],
                          check=True, capture_output=True, text=True).stdout
    assert out1 == "ftrt_RAW_PAYLOAD|768x896|3"

    raw = tmp_path / "raw.engine"
    raw.write_bytes(b"ftrt_RAW_PAYLOAD")
    write_sidecar_file(raw, sc)
    out2 = subprocess.run([str(cpp_runner), "--test-engine", str(raw)],
                          check=True, capture_output=True, text=True).stdout
    assert out2 == "ftrt_RAW_PAYLOAD|768x896|3"


@pytest.mark.parametrize(("tier", "canvas_hw", "orig_hw", "seg", "ms", "mode", "seed"), CASES)
def test_typescript_decoder_matches_python_decode(
    tmp_path: Path, tier: str, canvas_hw: tuple[int, int],
    orig_hw: tuple[int, int], seg: bool, ms: int, mode: str, seed: int,
) -> None:
    if NODE is None:
        pytest.skip("node is not installed on this host")
    sidecar, preds, meta = _make_case(tier, canvas_hw, orig_hw, seg=seg, mask_stride=ms,
                                      seed=seed)
    ref = decode_sidecar(preds, [meta], sidecar, mode=mode)[0]
    sc_path, bin_path = _dump_fixture(tmp_path, sidecar, preds)
    runner_mjs = tmp_path / "run.mts"
    runner_mjs.write_text(
        f"""
import fs from "node:fs";
import {{ parseSidecarJson, decodeOutputs, fullMask }} from "{TS_DECODER.as_posix()}";

const [scPath, mode, origHs, origWs, binPath] = process.argv.slice(2);
const origH = Number(origHs), origW = Number(origWs);
const cfg = parseSidecarJson(fs.readFileSync(scPath, "utf8"), mode as "predict" | "eval");
const buf = fs.readFileSync(binPath);
const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
let off = 0;
const nt = dv.getUint32(off, true); off += 4;
const outs: Float32Array[] = [];
for (let i = 0; i < nt; i++) {{
  const len = dv.getUint32(off, true); off += 4;
  const arr = new Float32Array(len);
  for (let k = 0; k < len; k++) arr[k] = dv.getFloat32(off + k * 4, true);
  off += len * 4;
  outs.push(arr);
}}
const dets = decodeOutputs(outs, cfg, origH, origW);
const out = dets.map((d) => ({{
  class_id: d.classId,
  score: d.score,
  box: d.box,
  ...(cfg.hasMask ? {{ full_mask: Array.from(fullMask(d, origH, origW)) }} : {{}}),
}}));
process.stdout.write(JSON.stringify(out));
""",
        encoding="utf-8",
    )
    env = {**os.environ, "NODE_NO_WARNINGS": "1"}
    res = subprocess.run(
        [NODE, "--experimental-strip-types", str(runner_mjs),
         str(sc_path), mode, str(orig_hw[0]), str(orig_hw[1]), str(bin_path)],
        check=True, capture_output=True, text=True, env=env,
    )
    _assert_matches_reference(json.loads(res.stdout), ref, orig_hw, seg=seg)


@pytest.mark.parametrize(("tier", "canvas_hw", "orig_hw", "seg", "ms", "mode", "seed"), CASES)
def test_swift_decoder_matches_python_decode(
    tmp_path: Path, tier: str, canvas_hw: tuple[int, int],
    orig_hw: tuple[int, int], seg: bool, ms: int, mode: str, seed: int,
) -> None:
    if SWIFT is None:
        pytest.skip("swift toolchain is not installed on this host")
    sidecar, preds, meta = _make_case(tier, canvas_hw, orig_hw, seg=seg, mask_stride=ms,
                                      seed=seed)
    ref = decode_sidecar(preds, [meta], sidecar, mode=mode)[0]
    sc_path, bin_path = _dump_fixture(tmp_path, sidecar, preds)
    main_swift = tmp_path / "main.swift"
    main_swift.write_text(
        SWIFT_DECODER.read_text(encoding="utf-8")
        + """
let args = CommandLine.arguments
let jsonStr = try String(contentsOfFile: args[1], encoding: .utf8)
let mode = args[2]
let origH = Int(args[3])!
let origW = Int(args[4])!
let raw = try Data(contentsOf: URL(fileURLWithPath: args[5]))

var off = 0
func readU32() -> Int {
    let v = raw.subdata(in: off..<(off + 4)).withUnsafeBytes { $0.load(as: UInt32.self) }
    off += 4
    return Int(UInt32(littleEndian: v))
}
let nt = readU32()
var outs: [[Float]] = []
for _ in 0..<nt {
    let len = readU32()
    var arr = [Float](repeating: 0, count: len)
    _ = arr.withUnsafeMutableBytes { raw.copyBytes(to: $0, from: off..<(off + len * 4)) }
    off += len * 4
    outs.append(arr)
}
let cfg = try MayakuConfig.fromSidecarJSON(jsonStr, mode: mode)
let dets = MayakuDecoder.decodeOutputs(outs, config: cfg, origH: origH, origW: origW)
var rows: [[String: Any]] = []
for d in dets {
    var row: [String: Any] = [
        "class_id": d.classId,
        "score": d.score,
        "box": [d.x1, d.y1, d.x2, d.y2],
    ]
    if cfg.hasMask {
        row["full_mask"] = d.fullMask(origH: origH, origW: origW).map { Int($0) }
    }
    rows.append(row)
}
let outData = try JSONSerialization.data(withJSONObject: rows)
FileHandle.standardOutput.write(outData)
""",
        encoding="utf-8",
    )
    res = subprocess.run(
        [SWIFT, str(main_swift), str(sc_path), mode, str(orig_hw[0]), str(orig_hw[1]), str(bin_path)],
        check=True, capture_output=True, text=True,
    )
    _assert_matches_reference(json.loads(res.stdout), ref, orig_hw, seg=seg)
