"""What every deployed detector shares: its sidecar, and images in ->
`Detections` out through the one preprocessing and the one decode."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch

from mayaku.data.geometry import fitted
from mayaku.inference.decode import (
    Classification,
    Detections,
    decode_sidecar,
    detections_from_candidates,
    predict_decode,
    sidecar_decode,
)
from mayaku.inference.graph import GraphSession
from mayaku.inference.preprocess import Canvases, ImageInput, letterbox_batch
from mayaku.utils.checkpoint import check_sidecar

if TYPE_CHECKING:
    from mayaku.inference.export import Session


class Runner:
    """Call with an image path, a PIL image or an (H, W, 3) BGR array (OpenCV's
    order, as `cv2.imread` and `cv2.VideoCapture` give it) and get
    `Detections` in that image's pixels; `batch` takes several.

    A call decodes for an application with the sidecar's "predict" block,
    stated once as a warning; `decode="eval"` gives its evaluation decode,
    the one COCO AP is measured with (AP computed from predictions is lower:
    they leave out the low scores AP counts). The network runs in a session
    (`mayaku.inference.export.Session`): (B, H, W, 3) uint8 BGR canvases
    (`letterbox_batch`) -> the raw maps in `sidecar["outputs"]` order."""

    def __init__(self, sidecar: Mapping[str, Any], source: str, session: Session):
        self.sidecar = dict(check_sidecar(sidecar, source))
        self._session = session
        if session.input_hw != self.canvas:
            raise ValueError(f"{source}: graph input {session.input_hw} disagrees with the "
                             f"sidecar canvas {self.canvas}")

    @property
    def canvas(self) -> tuple[int, int]:
        return tuple(self.sidecar["canvas_hw"])

    @property
    def class_names(self) -> list[str]:
        return list(self.sidecar["class_names"])

    def __call__(self, image: ImageInput, conf: float | None = None,
                 decode: str = "predict") -> Detections | Classification:
        return self._run([image], conf, None, decode)[0]

    def batch(self, images: Sequence[ImageInput], conf: float | None = None,
              encode_mask: Callable[..., list[Any]] | None = None, decode: str = "predict"
              ) -> list[Detections] | list[Classification]:
        """Several images in one pass. `decode` "predict" or "eval" (see the
        class); `conf` overrides the score threshold either way. `encode_mask`
        hands masks over encoded (see `mayaku.inference.decode.decode`), as
        the evaluator's RLE."""
        return self._run(images, conf, encode_mask, decode)

    def _run(self, images: Sequence[ImageInput], conf: float | None,
             encode_mask: Callable[..., list[Any]] | None, decode: str
             ) -> list[Detections] | list[Classification]:
        """`__call__` and `batch`, one frame below the caller, which the
        warning names (`stacklevel`)."""
        if decode not in ("predict", "eval"):
            raise ValueError(f'decode is "predict" or "eval", not {decode!r}')
        if decode == "predict" and self.sidecar.get("task") != "classify":
            d = predict_decode(self.sidecar)
            warnings.warn(f"predictions use conf {d.conf:g}, NMS IoU {d.iou:g}"
                          f"{', multi-label' if d.multi_label else ''}; decode=\"eval\" gives the "
                          "COCO-AP decode", stacklevel=3)
        x, metas = letterbox_batch(images, self.canvas, self._session.canvases(len(images)))
        with torch.no_grad():
            return self._decode(x, metas, conf, encode_mask, decode)

    def _decode(self, x: Canvases, metas: list[dict[str, Any]], conf: float | None,
                encode_mask: Callable[..., list[Any]] | None, mode: str
                ) -> list[Detections] | list[Classification]:
        """Letterboxed canvases -> their decoded results. A CUDA graph session
        selects a box-only detector's candidates itself, chunk by chunk
        (`GraphSession.candidates`); anything else decodes the whole batch's
        maps at once (`decode_sidecar`), as its masks decode together."""
        s = self.sidecar
        if (s.get("task") == "classify" or s["mask"] or s["keypoints"] or s.get("obb")
                or not isinstance(self._session, GraphSession)):
            return decode_sidecar(self._forward(x), metas, s, conf, encode_mask, mode)
        d, out = sidecar_decode(s, mode, conf), []
        for i, part in self._chunks(x):
            rows = self._session.candidates(part, len(self.class_names), s["decode"]["reg_max"],
                                            d.topk, d.multi_label, _content_rows(metas[i:i + len(part)]))
            out += detections_from_candidates(rows[:len(part)], metas[i:i + len(part)], d)
        return out

    def _chunks(self, x: Canvases) -> list[tuple[int, Canvases]]:
        """(offset, canvases) pieces of `x` of the session's batch size."""
        step = self._session.batch or len(x)
        return [(i, x[i:i + step]) for i in range(0, len(x), step)]

    def _forward(self, x: Canvases) -> list[torch.Tensor]:
        """BGR canvases -> the maps, run in chunks of the session's batch size."""
        parts = [p for _, p in self._chunks(x)]
        if len(parts) == 1:
            return self._session(parts[0])
        # a session hands back its own buffers, overwritten by the next run
        runs = [[m.clone() for m in self._session(p)] for p in parts]
        return [torch.cat(m) for m in zip(*runs, strict=True)]


def _content_rows(metas: Sequence[dict[str, Any]]) -> tuple[int, int]:
    """The canvas rows (top, bottom) that hold the letterboxed images of
    `metas`; every other row is padding."""
    spans = [(m["pad"][1], m["pad"][1] + fitted(m["shape"], m["ratio"])[0]) for m in metas]
    return min(t for t, _ in spans), max(b for _, b in spans)
