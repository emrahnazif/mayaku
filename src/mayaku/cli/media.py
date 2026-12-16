"""What `mayaku predict` reads and writes besides a single image: folders of
images, videos, and results drawn with PixelFlow (installed on first use)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
import numpy.typing as npt

from mayaku.data.folder import IMAGE_EXT
from mayaku.inference.decode import Classification, Detections
from mayaku.utils.requirements import require

VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")

Frame = npt.NDArray[np.uint8]


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXT


def is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXT


def images_in(folder: Path) -> list[Path]:
    """The folder's images, by name (not its subfolders')."""
    return sorted(p for p in folder.iterdir() if p.is_file() and is_image(p))


@contextmanager
def video(path: Path) -> Iterator[tuple[float, Iterator[Frame]]]:
    """A video's frame rate and its BGR frames, read one at a time."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot read video {path}")

    def frames() -> Iterator[Frame]:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield cast(Frame, frame)
    try:
        yield float(cap.get(cv2.CAP_PROP_FPS)), frames()
    finally:
        cap.release()


def write_video(path: Path, fps: float, frames: Iterable[Frame]) -> int:
    """Write BGR frames as an MP4 at `fps` (30 when the source has none);
    returns how many."""
    writer, n = None, 0
    try:
        for frame in frames:
            if writer is None:
                path.parent.mkdir(parents=True, exist_ok=True)
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter.fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(path), fourcc, fps if 0 < fps <= 240 else 30.0, (w, h))
                if not writer.isOpened():
                    raise RuntimeError(f"cannot write video {path}")
            writer.write(frame)
            n += 1
    finally:
        if writer is not None:
            writer.release()
    return n


def draw(frame: Frame, dets: Detections | Classification, class_names: list[str]) -> Frame:
    """`frame` with the detections' masks, boxes and labels drawn on it."""
    assert isinstance(dets, Detections), "a classifier's result is not drawn"
    pf: Any = require("pixelflow")
    shown = pf.from_mayaku(dets, labels=class_names)
    if dets.masks is not None:
        frame = pf.annotate.mask(frame, shown)
    return cast(Frame, pf.annotate.label(pf.annotate.box(frame, shown), shown))
