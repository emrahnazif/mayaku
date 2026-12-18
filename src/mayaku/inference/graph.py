"""A network on a CUDA device run as recorded CUDA graphs: `GraphSession`,
which the TensorRT engine and a Torch model on CUDA both run as."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch

from mayaku.inference.decode import box_candidates
from mayaku.inference.preprocess import Canvases, planar_tensor

__all__ = ["GraphSession"]


class GraphSession:
    """A session (`mayaku.inference.export.Session`) for a network on a CUDA
    device. The BGR canvases cross as bytes through a reused pinned buffer;
    the planar RGB conversion, the network and what follows run as one
    recorded CUDA graph: one launch instead of one per layer, which at small
    sizes is what bounds the latency. A subclass supplies `_run`: the
    network on `_input` -> the maps, on the current stream."""

    def __init__(self, batch: int, input_hw: tuple[int, int], device: torch.device):
        self.batch, self.input_hw, self._device = batch, input_hw, device
        self._host = torch.empty((batch, *input_hw, 3), dtype=torch.uint8).pin_memory()
        self._pixels = torch.empty((batch, *input_hw, 3), dtype=torch.uint8, device=device)
        self._input = torch.empty((batch, 3, *input_hw), device=device)
        self._uploaded = torch.cuda.Event()      # recorded after each upload
        self._pending = False
        # canvas rows on the device that may differ from the padding: the
        # whole canvas until an upload says otherwise (`_upload`'s `span`)
        self._dirty = (0, input_hw[0])
        # the recorded graphs and what they write: None for the maps, a decode
        # key for its candidates
        self._graphs: dict[Any, tuple[torch.cuda.CUDAGraph, Any]] = {}
        self._rows: dict[tuple[int, int, int, bool], torch.Tensor] = {}   # pinned, per decode key

    def _run(self) -> list[torch.Tensor]:
        raise NotImplementedError

    def canvases(self, n: int) -> Canvases | None:
        """The pinned upload buffer, once the last upload has left it; the
        caller letterboxes into it and `__call__` sends it without a copy."""
        if n > self.batch:
            return None
        self._wait()
        return self._host.numpy()[:n]

    def __call__(self, x: Canvases) -> list[torch.Tensor]:
        """The maps of `x`, in buffers the next call overwrites."""
        self._upload(x)
        return cast(list[torch.Tensor], self._replay(None, self._maps))

    def candidates(self, x: Canvases, nc: int, reg_max: int, k: int,
                   multi_label: bool, span: tuple[int, int] | None = None) -> torch.Tensor:
        """The (batch, k, 6) `box_candidates` of `x`, in pinned host memory
        that the next call overwrites: the candidate selection and the copy
        back run in the graph too, so the host waits once and receives k rows
        per image instead of the maps. `span` is as `_upload` takes it."""
        self._upload(x, span)
        key = (nc, reg_max, k, multi_label)
        if key not in self._rows:     # the rows' shape, from one eager pass
            shape = box_candidates(self._maps(), nc, reg_max, k, multi_label).shape
            self._rows[key] = torch.empty(shape).pin_memory()
        rows = self._rows[key]

        def work() -> torch.Tensor:
            maps = self._maps()
            return rows.copy_(box_candidates(maps, nc, reg_max, k, multi_label), non_blocking=True)
        self._replay(key, work)
        torch.cuda.current_stream(self._device).synchronize()
        return rows

    def _maps(self) -> list[torch.Tensor]:
        planar_tensor(self._pixels, out=self._input)
        return self._run()

    def _upload(self, x: Canvases, span: tuple[int, int] | None = None) -> None:
        """Send `x` to the GPU. No sync after it: work on the maps is ordered
        after it on this stream. Given `span` (top, bottom), the canvas rows
        outside it are padding, and only the rows inside it or the last
        upload's span are sent."""
        if x.ctypes.data != self._host.data_ptr():
            self._wait()
            self._host.numpy()[:len(x)] = x
        span = span or (0, self.input_hw[0])
        top, bottom = min(span[0], self._dirty[0]), max(span[1], self._dirty[1])
        self._pixels[:, top:bottom].copy_(self._host[:, top:bottom], non_blocking=True)
        self._dirty = span
        self._uploaded.record(torch.cuda.current_stream(self._device))
        self._pending = True

    def _wait(self) -> None:
        """Until the last upload has left the pinned buffer."""
        if self._pending:
            self._uploaded.synchronize()
            self._pending = False

    def _replay(self, key: Any, work: Callable[[], Any]) -> Any:
        """Run `work` as the CUDA graph recorded for `key`, and return what it
        returned when recorded: the buffers each replay writes again. The
        first time it runs once eagerly (lazy setup, TensorRT's or cuDNN's,
        cannot be captured) and is recorded."""
        if key not in self._graphs:
            work()
            torch.cuda.current_stream(self._device).synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.device(self._device), torch.cuda.graph(graph):
                out = work()
            self._graphs[key] = graph, out
        graph, out = self._graphs[key]
        graph.replay()
        return out
