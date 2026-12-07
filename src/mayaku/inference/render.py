"""Visual rendering for `mayaku predict` via PixelFlow (installed on first use)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
import numpy.typing as npt

from mayaku.data.folder import IMAGE_EXT
from mayaku.inference.decode import Classification
from mayaku.inference.preprocess import read_bgr
from mayaku.inference.runner import Runner
from mayaku.utils.requirements import require

VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"})
_MAX_LABELS = 40


def is_image_path(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXT


def is_video_path(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_SUFFIXES


def list_images(folder: Path) -> list[Path]:
    return [p for p in sorted(folder.iterdir()) if p.is_file() and is_image_path(p)]


@contextmanager
def open_video(path: Path) -> Iterator[cv2.VideoCapture]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video {path}")
        yield cap
    finally:
        cap.release()


def read_frames(cap: cv2.VideoCapture) -> Iterator[npt.NDArray[np.uint8]]:
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield cast(npt.NDArray[np.uint8], frame)


def _annotate(pf: Any, runner: Runner, frame: npt.NDArray[np.uint8],
              conf: float | None) -> npt.NDArray[np.uint8]:
    """Run `runner` on a BGR frame and draw its masks, boxes and class labels
    via PixelFlow; may draw on `frame` itself."""
    dets = runner(frame, conf)
    if isinstance(dets, Classification):
        raise ValueError("visual output is for detection and segmentation models, not classifiers")
    if len(dets) == 0:
        return frame
    shown = pf.from_mayaku(dets, labels=runner.class_names)
    if dets.masks is not None:
        frame = pf.annotators.mask(frame, shown)
    frame = pf.annotators.box(frame, shown)
    if len(dets) <= _MAX_LABELS:
        frame = pf.annotators.label(frame, shown)
    return frame


def render_image(runner: Runner, source: Path, dest: Path, conf: float | None = None) -> None:
    """Run `runner` on `source` and write an annotated image to `dest`."""
    pf: Any = require("pixelflow")
    rendered = _annotate(pf, runner, read_bgr(source), conf)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dest), rendered):
        raise RuntimeError(f"failed to write rendered image to {dest}")


def render_video(runner: Runner, source: Path, dest: Path, conf: float | None = None) -> int:
    """Run `runner` frame-by-frame on `source` and write an annotated video to
    `dest`; returns the number of frames."""
    pf: Any = require("pixelflow")
    with open_video(source) as cap:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or fps > 240.0:
            fps = 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        dest.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
        writer = cv2.VideoWriter(str(dest), fourcc, fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"cannot open video writer for {dest}")
        count = 0
        try:
            for frame in read_frames(cap):
                writer.write(_annotate(pf, runner, frame, conf))
                count += 1
        finally:
            writer.release()
        return count
