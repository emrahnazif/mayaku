"""The C++, Swift and TypeScript decoders in deploy/ against the Python
package: the same letterbox, input, detections and masks from the same
network outputs. Each language runs when its toolchain is on the PATH
(g++, swiftc, node)."""

from __future__ import annotations

import functools
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from mayaku.config import MayakuConfig
from mayaku.inference.decode import decode_sidecar
from mayaku.inference.export.metadata import sidecar_blob
from mayaku.inference.preprocess import letterbox_batch, planar
from mayaku.utils.checkpoint import build_sidecar

ROOT = Path(__file__).resolve().parents[2]
HARNESS = Path(__file__).parent / "decoders"
NAMES = ["cat", "dog", "bird"]


def _build_cpp(out: Path) -> list[str]:
    exe = out / "harness"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-I{ROOT / 'deploy/cpp'}", str(HARNESS / "harness.cpp"), "-o", str(exe)],
                   check=True)
    return [str(exe)]


def _build_swift(out: Path) -> list[str]:
    exe = out / "harness"
    subprocess.run(["swiftc", "-O", "-warnings-as-errors", str(ROOT / "deploy/swift/Mayaku.swift"),
                    str(HARNESS / "main.swift"), "-o", str(exe)], check=True)
    return [str(exe)]


# Node runs TypeScript by dropping its types
LANGUAGES = {
    "cpp": ("g++", _build_cpp),
    "swift": ("swiftc", _build_swift),
    "ts": ("node", lambda _: ["node", "--no-warnings", "--experimental-strip-types",
                              str(HARNESS / "harness.ts")]),
}


@pytest.fixture(scope="module", params=list(LANGUAGES))
def run(request, tmp_path_factory):
    """A command that runs one language's harness on a case folder."""
    tool, build = LANGUAGES[request.param]
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} is not on the PATH")
    return build(tmp_path_factory.mktemp(request.param))


@functools.cache
def _case(mask_stride: int | None, settings: str, hw: tuple[int, int]):
    """A model's sidecar, predicting with its `settings` ("predict" or
    "eval"), a random `hw` BGR image, and network outputs random enough to
    give many candidates, overlapping boxes and masks."""
    model = {"num_classes": len(NAMES)}
    if mask_stride:
        model |= {"seg": True, "mask_stride": mask_stride}
    cfg = MayakuConfig.model_validate({"model": model, "input": {"canvas_hw": [256, 320]}})
    net = cfg.model.build(cfg.input.canvas_hw).eval()
    sidecar = build_sidecar(cfg, NAMES, net)
    if settings == "eval":
        sidecar["predict"] = {k: sidecar["decode"][k] for k in sidecar["predict"]}
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        shapes = [o.shape for o in net(torch.zeros(1, 3, 256, 320))]
    outputs = {}
    for name, shape in zip(sidecar["outputs"], shapes, strict=True):
        x = torch.randn(shape, generator=g)
        outputs[name] = {"cls": x * 1.5 - 3, "box": x * 2, "ker": x * 0.5}.get(name[:3], x)
    image = np.random.default_rng(0).integers(0, 256, (*hw, 3), dtype=np.uint8)
    return sidecar, image, outputs


# images smaller and larger than the canvas, of other shapes
@pytest.mark.parametrize(("mask_stride", "settings", "hw"),
                         [(None, "predict", (237, 311)), (8, "predict", (900, 613)),
                          (4, "eval", (180, 460))])
def test_a_decoder_gives_the_python_detections(run, tmp_path, mask_stride, settings, hw) -> None:
    sidecar, image, outputs = _case(mask_stride, settings, hw)
    (tmp_path / "sidecar.json").write_text(sidecar_blob(sidecar))
    (tmp_path / "image.txt").write_text(f"{hw[0]} {hw[1]}")
    (tmp_path / "image.bin").write_bytes(image.tobytes())
    for name, x in outputs.items():
        (tmp_path / f"{name}.bin").write_bytes(x.numpy().astype(np.float32).tobytes())
    subprocess.run([*run, str(tmp_path)], check=True)
    got = json.loads((tmp_path / "result.json").read_text())

    canvas, (meta,) = letterbox_batch([image], tuple(sidecar["canvas_hw"]))
    ratio, left, top, width, height = got["letterbox"]
    assert ratio == meta["ratio"] and (left, top) == meta["pad"]
    assert (height, width) == (round(hw[0] * ratio), round(hw[1] * ratio))
    x = np.fromfile(tmp_path / "input.bin", np.float32).reshape(planar(canvas).shape)
    assert np.array_equal(x, planar(canvas))

    outs = [outputs[n] for n in sidecar["outputs"]]
    (want,) = decode_sidecar(outs, [meta], sidecar, mode="predict")
    assert len(want) > 10 and len(got["detections"]) == len(want)
    rows = got["detections"]
    np.testing.assert_allclose([r[:4] for r in rows], want.boxes.numpy(), atol=1e-3)
    np.testing.assert_allclose([r[4] for r in rows], want.scores.numpy(), atol=1e-5)
    assert [r[5] for r in rows] == want.labels.tolist()
    if mask_stride is None:
        assert all(r[8] * r[9] == 0 for r in rows)
        return
    masks = np.zeros(want.masks.shape, bool)
    for m, (*_, mx, my, mw, mh, bits) in zip(masks, rows, strict=True):
        m[my:my + mh, mx:mx + mw] = (np.frombuffer(bits.encode(), np.uint8).reshape(mh, mw)
                                     == ord("1"))
    wrong = masks != want.masks.numpy()
    assert want.masks.sum() > 1000 and wrong.sum() <= 1e-5 * want.masks.sum()
