"""Visual and batch CLI prediction (`mayaku predict`) with lazy PixelFlow rendering."""

from __future__ import annotations

import importlib
import json
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch
from typer.testing import CliRunner

import mayaku.inference.render as render_mod
from mayaku.inference.decode import Detections

cli_mod = importlib.import_module("mayaku.cli.main")

RUNNER = CliRunner()


class _FakeRunner:
    @property
    def class_names(self) -> list[str]:
        return ["person", "car"]

    def __call__(self, image: Any, conf: float | None = None) -> Detections:
        if isinstance(image, (str, Path)):
            img = cv2.imread(str(image))
            assert img is not None
            h, w = img.shape[:2]
        else:
            h, w = image.shape[:2]
        mask = torch.zeros((1, h, w), dtype=torch.bool)
        mask[0, 2:min(10, h), 2:min(12, w)] = True
        return Detections(
            boxes=torch.tensor([[2.0, 2.0, 12.0, 10.0]], dtype=torch.float32),
            scores=torch.tensor([0.88], dtype=torch.float32),
            labels=torch.tensor([0], dtype=torch.int64),
            masks=mask,
        )


def _fake_pixelflow(calls: list[str]) -> Any:
    def _mark(tag: str, val: int):
        def _fn(frame: np.ndarray, shown: Any) -> np.ndarray:
            calls.append(tag)
            out = frame.copy()
            out[0, len(calls) % out.shape[1]] = val
            return out
        return _fn

    annotators = types.SimpleNamespace(
        mask=_mark("mask", 200),
        box=_mark("box", 210),
        label=_mark("label", 220),
    )
    return types.SimpleNamespace(
        __version__="0.11.0",
        from_mayaku=lambda dets, labels=None: calls.append("from_mayaku") or list(range(len(dets))),
        annotators=annotators,
    )


def _write_test_image(path: Path, hw: tuple[int, int] = (32, 48)) -> None:
    img = np.full((*hw, 3), 64, dtype=np.uint8)
    assert cv2.imwrite(str(path), img)


def _write_test_video(path: Path, n_frames: int = 3, hw: tuple[int, int] = (32, 48)) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    w = cv2.VideoWriter(str(path), fourcc, 10.0, (hw[1], hw[0]))
    assert w.isOpened()
    for i in range(n_frames):
        w.write(np.full((*hw, 3), 40 + i * 20, dtype=np.uint8))
    w.release()


def test_predict_json_never_requires_pixelflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli_mod, "from_pretrained", lambda *a, **k: _FakeRunner())
    monkeypatch.setattr(render_mod, "require", lambda name: pytest.fail(f"must not require {name}"))

    img = tmp_path / "a.png"
    _write_test_image(img)
    res = RUNNER.invoke(cli_mod.app, ["predict", "dummy.pt", str(img)])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["detections"][0]["class"] == "person"


def test_predict_renders_single_image_directory_and_video_via_pixelflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    pf = _fake_pixelflow(calls)
    monkeypatch.setattr(cli_mod, "from_pretrained", lambda *a, **k: _FakeRunner())
    monkeypatch.setattr(render_mod, "require", lambda name: pf if name == "pixelflow" else pytest.fail(name))

    # 1. Single image -> rendered image
    src_dir = tmp_path / "imgs"
    src_dir.mkdir()
    img1 = src_dir / "one.png"
    img2 = src_dir / "two.jpg"
    _write_test_image(img1)
    _write_test_image(img2)

    out_img = tmp_path / "rendered.png"
    res1 = RUNNER.invoke(cli_mod.app, ["predict", "dummy.pt", str(img1), "--output", str(out_img)])
    assert res1.exit_code == 0, res1.output
    assert out_img.is_file() and cv2.imread(str(out_img)) is not None
    assert calls == ["from_mayaku", "mask", "box", "label"]

    # 2. Directory -> rendered directory + JSON list
    out_dir = tmp_path / "out_imgs"
    res2 = RUNNER.invoke(cli_mod.app, ["predict", "dummy.pt", str(src_dir), "--output", str(out_dir)])
    assert res2.exit_code == 0, res2.output
    assert (out_dir / "one.png").is_file() and (out_dir / "two.jpg").is_file()

    out_dir_json = tmp_path / "dir.json"
    res2_json = RUNNER.invoke(cli_mod.app, ["predict", "dummy.pt", str(src_dir), "--output", str(out_dir_json)])
    assert res2_json.exit_code == 0, res2_json.output
    assert len(json.loads(out_dir_json.read_text())) == 2

    # 3. Video -> rendered video + per-frame JSON
    vid = tmp_path / "clip.mp4"
    _write_test_video(vid, n_frames=3)
    out_vid = tmp_path / "out.mp4"
    res3 = RUNNER.invoke(cli_mod.app, ["predict", "dummy.pt", str(vid), "--output", str(out_vid)])
    assert res3.exit_code == 0, res3.output
    assert "3 frames ->" in res3.stdout and out_vid.is_file()

    vid_json = tmp_path / "clip.json"
    res3_json = RUNNER.invoke(cli_mod.app, ["predict", "dummy.pt", str(vid), "--output", str(vid_json)])
    assert res3_json.exit_code == 0, res3_json.output
    vdata = json.loads(vid_json.read_text())
    assert len(vdata["frames"]) == 3
