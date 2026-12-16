"""Run a trained detector from its checkpoint: `from_pretrained` and `Predictor`."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch

from mayaku.backends.device import Device
from mayaku.inference.export.metadata import SUFFIX_TO_TARGET
from mayaku.inference.graph import GraphSession
from mayaku.inference.preprocess import Canvases, network_input
from mayaku.inference.runner import Runner
from mayaku.utils.checkpoint import read_deploy_checkpoint

if TYPE_CHECKING:
    from mayaku.model import Model

__all__ = ["Predictor", "from_pretrained"]


class _Eager:
    """The deploy model on the CPU or Apple's GPU, as a session
    (`mayaku.inference.export.Session`)."""

    batch = None

    def __init__(self, model: Model, input_hw: tuple[int, int], device: torch.device):
        self._model, self.input_hw, self._device = model, input_hw, device

    def canvases(self, n: int) -> Canvases | None:
        return None

    def __call__(self, x: Canvases) -> list[torch.Tensor]:
        return cast(list[torch.Tensor], self._model(network_input(x, self._device)))


class _Graphed(GraphSession):
    """The deploy model on a CUDA device, an image at a time as CUDA graphs:
    launching its layers one by one takes longer than running them."""

    def __init__(self, model: Model, input_hw: tuple[int, int], device: torch.device):
        super().__init__(1, input_hw, device)
        self._model = model

    def _run(self) -> list[torch.Tensor]:
        return cast(list[torch.Tensor], self._model(self._input))


class Predictor(Runner):
    """A trained detector's deploy graph (`Detector.for_deploy`) in Torch,
    with its sidecar: architecture, canvas, classes and decode all come from
    the checkpoint. On a CUDA device it runs as CUDA graphs, recorded on
    first use: they read the model's weights where they are, so change them
    in place or build a new `Predictor`."""

    def __init__(self, model: Model, sidecar: Mapping[str, Any], device: str = "auto"):
        self.device = torch.device(Device.resolve(device))
        self.model = model.for_deploy().to(self.device)
        canvas = tuple(sidecar["canvas_hw"])
        session = (_Graphed if self.device.type == "cuda" else _Eager)(self.model, canvas,
                                                                       self.device)
        super().__init__(sidecar, "Predictor", session)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "auto") -> Predictor:
        """Rebuild the model its sidecar describes (quantization-aware when it
        was trained so) and load the weights strictly."""
        sidecar, cfg, state = read_deploy_checkpoint(Path(path))
        model = cfg.model.build(cfg.input.canvas, len(sidecar["class_names"]))
        model.load_state_dict(state, strict=True)
        return cls(model, sidecar, device)

    def export(self, target: str = "onnx", output: str | Path | None = None,
               precision: str | None = None) -> Path:
        """Write a deployable artifact with this model's sidecar embedded;
        `target` "auto" is the fastest for this machine, and `precision`
        defaults to the target's (int8 for OpenVINO and TensorRT when the
        model can run it). See `mayaku.inference.export.export`."""
        from mayaku.inference.export import export

        return export(self.model, self.sidecar, target, output or "model", precision)

def from_pretrained(source: str | Path, device: str = "auto") -> Runner:
    """Load a deployable detector: a checkpoint path or model name gives a
    `Predictor`; an exported artifact gives an `ArtifactPredictor` run by its
    own runtime. Both are called with an image and return `Detections`."""
    if Path(source).suffix.lower() in SUFFIX_TO_TARGET:
        from mayaku.inference.artifact import ArtifactPredictor

        return ArtifactPredictor(source, device)
    from mayaku.utils.download import resolve_weights

    return Predictor.from_checkpoint(resolve_weights(source), device)
