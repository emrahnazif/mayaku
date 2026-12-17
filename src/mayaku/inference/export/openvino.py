"""OpenVINO: IR built from the ONNX graph, for Intel CPUs, GPUs and NPUs.

fp32 keeps fp32 weights; fp16 stores them at half precision; int8 comes from
the int8 ONNX graph, whose Q/DQ pairs OpenVINO turns into its own int8
FakeQuantize with the trained ranges. The sidecar sits in the IR's
``rt_info``, written before saving (an IR cannot be re-saved in place).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from mayaku.inference.export.metadata import SIDECAR_KEY, sidecar_blob
from mayaku.inference.export.onnx import onnx_graph
from mayaku.inference.preprocess import Canvases
from mayaku.model import Detector

PRECISIONS = ("int8", "fp32", "fp16")
REGRID_INT8 = True    # one-sided int8 ranges get the whole grid (`mayaku.model.quant`)
QUANT_SKIPS = True    # residual skips quantized, as trained


def runnable() -> bool:
    return True


def write(model: Detector, path: Path, canvas: tuple[int, int], precision: str,
          sidecar: Mapping[str, Any]) -> None:
    import openvino as ov

    with onnx_graph(model, canvas, int8=precision == "int8", regrid=REGRID_INT8) as onnx:
        ir = ov.convert_model(str(onnx))
    ir.set_rt_info(sidecar_blob(dict(sidecar)), [SIDECAR_KEY])
    ov.save_model(ir, str(path), compress_to_fp16=precision == "fp16")


class Session:
    """The OpenVINO CPU plugin; fp32 and int8 artifacts run at fp32 inference
    precision (some CPUs would otherwise pick bf16).

    The letterboxed BGR bytes are the compiled model's input: the channel
    reversal, the float conversion and the division by 255 are OpenVINO
    pre-processing steps compiled in front of the first layer, instead of a
    float copy made by numpy (four bytes per value) on every call. The IR on
    disk is unchanged and still takes the float RGB planes any other
    OpenVINO program feeds it. The input buffer is the request's own memory,
    which the letterbox fills in place (`canvases`), and the maps are views of
    its output tensors, valid until the next call."""

    def __init__(self, path: Path, outputs: list[str], precision: str, device: str = "auto"):
        import numpy as np
        import openvino as ov
        from openvino.preprocess import ColorFormat, PrePostProcessor

        core = ov.Core()
        model = core.read_model(str(path))
        b, _, h, w = (int(d) for d in model.input(0).get_shape())
        ppp = PrePostProcessor(model)
        ppp.input().tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")) \
            .set_color_format(ColorFormat.BGR)
        ppp.input().model().set_layout(ov.Layout("NCHW"))
        ppp.input().preprocess().convert_element_type(ov.Type.f32) \
            .convert_color(ColorFormat.RGB).scale(255.0)
        config = {} if precision == "fp16" else {"INFERENCE_PRECISION_HINT": "f32"}
        compiled = core.compile_model(ppp.build(), "CPU", config)
        self.input_hw, self.batch = (h, w), b
        self._request = compiled.create_infer_request()
        self._canvas = np.zeros((b, h, w, 3), np.uint8)
        self._request.set_input_tensor(ov.Tensor(self._canvas, shared_memory=True))
        self._maps = [torch.from_numpy(self._request.get_tensor(compiled.output(n)).data)
                      for n in outputs]

    def canvases(self, n: int) -> Canvases | None:
        return self._canvas if n == self.batch else None

    def __call__(self, x: Canvases) -> list[torch.Tensor]:
        if x.ctypes.data != self._canvas.ctypes.data:
            self._canvas[:len(x)] = x
        self._request.infer()
        return self._maps
