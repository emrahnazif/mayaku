"""TensorRT: a serialized engine for NVIDIA GPUs, built from the ONNX graph.

int8 (the default; fp16 for a model that cannot run it), fp16 and fp32. An
engine is specific to the GPU model and the TensorRT version it was built
with, so build it on the machine that serves it. The engine format has no metadata slot, so the sidecar is
length-prefixed in front of the engine bytes (`metadata.strip_tensorrt_header`
removes it).

int8 is the explicit int8 graph (the trained ranges as Q/DQ pairs, with add
operands quantized and one scale per tensor, see `mayaku.model.quant`), so
TensorRT runs exactly what was trained; it needs symmetric activation ranges
(TensorRT has no zero point), the default since `model.qat_activations`.

TensorRT 10 builds reduced precision from builder flags. TensorRT 11 is
strongly typed: the flags are gone and the graph itself has to carry fp16, so
the ONNX is converted first with NVIDIA ModelOpt AutoCast (the
`nvidia-modelopt[onnx]` package), on a flat gray image, which converts every
node, as TensorRT 10's fp16 flag does.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mayaku.inference.export.metadata import embed_sidecar, strip_tensorrt_header
from mayaku.inference.export.onnx import onnx_graph
from mayaku.inference.graph import GraphSession
from mayaku.model import Detector
from mayaku.utils.requirements import require

PRECISIONS = ("int8", "fp16", "fp32")
REGRID_INT8 = False   # no zero point: int8 keeps the trained symmetric grid (`mayaku.model.quant`)
QUANT_SKIPS = True    # quantized skips let TensorRT fuse each add into its conv


_WORKSPACE = 1 << 30
_AUX_STREAMS = 4


def runnable() -> bool:
    """An NVIDIA GPU (a ROCm torch reports AMD GPUs as CUDA too)."""
    return bool(torch.version.cuda) and torch.cuda.is_available()


def write(model: Detector, path: Path, canvas: tuple[int, int], precision: str,
          sidecar: Mapping[str, Any], batch: int = 1) -> None:
    """The engine at a fixed batch (1 for `export`, which checks it against
    the model; a larger fixed batch for throughput)."""
    import tensorrt as trt

    if not runnable():
        raise RuntimeError("building a TensorRT engine needs a CUDA GPU")
    int8 = precision == "int8"
    strongly_typed = int(trt.__version__.split(".")[0]) >= 11
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if strongly_typed else 0
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    with onnx_graph(model, canvas, int8=int8, batch=batch, regrid=REGRID_INT8) as onnx:
        if strongly_typed and precision != "fp32":
            onnx = _fp16_graph(onnx, canvas, batch)
        if not parser.parse(onnx.read_bytes()):
            errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"TensorRT could not parse the ONNX graph:\n{errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, _WORKSPACE)
    # one frame's independent branches (the head's class and box towers, the
    # levels) run side by side on auxiliary streams: at batch 1 a nano layer
    # fills a fraction of the GPU, so overlapping them cuts its latency
    config.max_aux_streams = _AUX_STREAMS
    # the layer timings, kept per GPU and TensorRT version, make a rebuild fast
    cache = _timing_cache_path(trt.__version__)
    config.set_timing_cache(config.create_timing_cache(
        cache.read_bytes() if cache.is_file() else b""), ignore_mismatch=False)
    if not strongly_typed:
        if precision == "fp32":
            config.clear_flag(trt.BuilderFlag.TF32)   # fp32 means fp32
        else:
            config.set_flag(trt.BuilderFlag.FP16)
            if int8:
                config.set_flag(trt.BuilderFlag.INT8)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT failed to build the engine; see its log above")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")      # a concurrent build may write it too
    tmp.write_bytes(bytes(config.get_timing_cache().serialize()))
    tmp.replace(cache)
    path.write_bytes(bytes(engine))
    embed_sidecar(path, "tensorrt", dict(sidecar))


def _timing_cache_path(version: str) -> Path:
    """TensorRT's timing cache for this GPU and TensorRT version, under
    ``$MAYAKU_CACHE_DIR`` when set, else the user's cache directory."""
    root = os.environ.get("MAYAKU_CACHE_DIR")
    base = Path(root).expanduser() if root else \
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "mayaku"
    gpu = torch.cuda.get_device_name().replace(" ", "-")
    return base / "tensorrt" / f"{gpu}-trt{version}.timing"


def _fp16_graph(src: Path, canvas: tuple[int, int], batch: int = 1) -> Path:
    """The ONNX graph in fp16 with fp32 inputs and outputs, for a strongly
    typed build (TensorRT 11): ModelOpt AutoCast on a flat gray image, with
    `data_max` raised from AutoCast's 512 to fp16's max, so only a value fp16
    cannot hold on that image keeps a node in fp32 -- every node converts, as
    TensorRT 10's fp16 flag converts it (neither guards overflow on real
    images). Written next to `src`."""
    import onnx

    require("modelopt")              # TensorRT 11's fp16 graph needs NVIDIA ModelOpt
    from modelopt.onnx import autocast

    gray = np.full((batch, 3, *canvas), 114 / 255, np.float32)
    out = src.with_suffix(".fp16.onnx")
    onnx.save(autocast.convert_to_mixed_precision(str(src), low_precision_type="fp16", keep_io_types=True,
                                                  calibration_data={"images": gray},
                                                  data_max=float(np.finfo(np.float16).max)), str(out))
    return out


class Session(GraphSession):
    """The engine on a CUDA device, with torch tensors as its I/O buffers,
    run as CUDA graphs (`GraphSession`). The maps stay on the GPU, so the
    decode runs there too and only the final detections come back."""

    def __init__(self, path: Path, outputs: list[str], precision: str, device: str = "auto"):
        import tensorrt as trt

        runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        self._engine = runtime.deserialize_cuda_engine(strip_tensorrt_header(path))
        self._ctx = self._engine.create_execution_context()
        name = self._engine.get_tensor_name(0)
        b, _, h, w = self._engine.get_tensor_shape(name)
        # an engine runs on a CUDA device whatever `device` says
        super().__init__(int(b), (int(h), int(w)),
                         torch.device(device if device.startswith("cuda") else "cuda"))
        self._ctx.set_tensor_address(name, self._input.data_ptr())
        self._out = [torch.empty(tuple(self._engine.get_tensor_shape(n)), dtype=torch.float32,
                                 device=self._device) for n in outputs]
        for n, t in zip(outputs, self._out, strict=True):
            self._ctx.set_tensor_address(n, t.data_ptr())

    def _run(self) -> list[torch.Tensor]:
        self._ctx.execute_async_v3(torch.cuda.current_stream(self._device).cuda_stream)
        return self._out
