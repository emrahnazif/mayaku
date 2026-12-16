"""Run an exported artifact with its own runtime: `ArtifactPredictor`.

The artifact carries everything in its embedded sidecar, so no checkpoint or
config is needed; the graph runs in the runtime and the decode on the host,
exactly as a deployment would.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from mayaku.inference.decode import (
    Classification,
    Detections,
    detections_from_candidates,
    sidecar_decode,
)
from mayaku.inference.export import open_session
from mayaku.inference.export.metadata import read_sidecar, target_from_suffix
from mayaku.inference.preprocess import Canvases
from mayaku.inference.runner import Runner
from mayaku.utils.checkpoint import check_sidecar

__all__ = ["ArtifactPredictor"]


class ArtifactPredictor(Runner):
    """An exported artifact (ONNX, Core ML, OpenVINO or TensorRT) run by its
    runtime, called like a `Predictor`."""

    def __init__(self, path: str | Path, device: str = "auto"):
        path = Path(path)
        super().__init__(check_sidecar(read_sidecar(path, target_from_suffix(path)), str(path)),
                         str(path))
        self._session = open_session(path, self.sidecar, device)
        if self._session.input_hw != self.canvas:
            raise ValueError(f"{path}: graph input {self._session.input_hw} disagrees with the "
                             f"sidecar canvas {self.canvas}")

    def _canvases(self, n: int) -> Canvases | None:
        return self._session.canvases(n)

    def _decode(self, x: Canvases, metas: list[dict[str, Any]], conf: float | None,
                encode_mask: Callable[..., list[Any]] | None, mode: str
                ) -> list[Detections] | list[Classification]:
        """A runtime that selects box candidates itself (TensorRT) hands back
        those rows for a box-only detector; anything else decodes the maps."""
        s, candidates = self.sidecar, getattr(self._session, "candidates", None)
        if (candidates is None or s.get("task") == "classify"
                or s["mask"] or s["keypoints"] or s.get("obb")):
            return super()._decode(x, metas, conf, encode_mask, mode)
        d, out = sidecar_decode(s, mode, conf), []
        for i, part in self._chunks(x):
            rows = candidates(part, len(self.class_names), s["decode"]["reg_max"], d.topk,
                              d.multi_label)
            out += detections_from_candidates(rows[:len(part)], metas[i:i + len(part)], d)
        return out

    def _chunks(self, x: Canvases) -> list[tuple[int, Canvases]]:
        """(offset, canvases) pieces of `x` of the session's batch size."""
        step = self._session.batch or len(x)
        return [(i, x[i:i + step]) for i in range(0, len(x), step)]

    def _forward(self, x: Canvases) -> list[torch.Tensor]:
        """BGR canvases, run in chunks of the session's batch size."""
        parts = [p for _, p in self._chunks(x)]
        if len(parts) == 1:
            return self._session(parts[0])
        # a session may hand back its own buffers, overwritten by the next run
        runs = [[m.clone() for m in self._session(p)] for p in parts]
        return [torch.cat(m) for m in zip(*runs, strict=True)]
