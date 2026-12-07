# Export to ONNX, Core ML, OpenVINO and TensorRT

<!--
summary: Export a trained model for deployment, choose a precision, use int8, and run it with or without Mayaku.
label: Export
keywords: mayaku, export, onnx, coreml, openvino, tensorrt
-->

`mayaku export` turns a trained checkpoint into a file for a deployment runtime: ONNX, Core ML, OpenVINO or TensorRT. Every task exports: detection, segmentation, keypoints, oriented boxes and classification.

```bash
mayaku export auto runs/exp/train/best.pt      # the fastest format for this machine
```

`auto` looks at the machine you run it on:

| Machine | Target | Precision |
|---|---|---|
| NVIDIA GPU | `tensorrt` | `int8` |
| Mac | `coreml` | `fp16` |
| Other x86-64 CPU (Intel, AMD) | `openvino` | `int8` |
| Anything else | `onnx` | `fp32` |

Run it on the machine that will serve the model, or name a target yourself:

```bash
mayaku export onnx     runs/exp/train/best.pt --output model.onnx
mayaku export coreml   runs/exp/train/best.pt --output model.mlpackage
mayaku export openvino runs/exp/train/best.pt --output model.xml        # writes model.bin next to it
mayaku export tensorrt runs/exp/train/best.pt --output model.engine     # on a CUDA machine
```

The exported file runs with the same tools as the checkpoint:

```bash
mayaku predict model.onnx photo.jpg
mayaku eval model.onnx --annotations data/test/_annotations.coco.json --images data/test
```

```python
from mayaku import from_pretrained

predictor = from_pretrained("model.onnx")
det = predictor("photo.jpg")
```

## Targets

| Target | File | Precisions (first is the default) | Runs on |
|---|---|---|---|
| `onnx` | `.onnx` | `fp32`, `int8` | onnxruntime: CPU, or CUDA with `onnxruntime-gpu` |
| `coreml` | `.mlpackage` | `fp16`, `fp32`, `int8` | Apple devices: Neural Engine, GPU, CPU |
| `openvino` | `.xml` + `.bin` | `int8`, `fp32`, `fp16` | Intel CPUs, integrated GPUs, NPUs |
| `tensorrt` | `.engine` | `int8`, `fp16`, `fp32` | NVIDIA GPUs |

Each target's runtime is installed the first time it is needed (see [Installation](/docs/installation.md)).

Choose a precision with `--precision`:

```bash
mayaku export tensorrt best.pt --precision fp16 --output model_fp16.engine
```

TensorRT and OpenVINO default to `int8`. A model that can't run int8 there (see [int8](#int8)) exports as `fp16` (TensorRT) or `fp32` (OpenVINO) instead, and the command says so.

Without `--output`, the file is written next to the checkpoint with the target's extension: `runs/exp/train/best.pt` becomes `runs/exp/train/best.onnx`.

## What export does

1. Loads the checkpoint on the CPU and builds its deployment graph at the model's canvas size.
2. Writes the file for the target and precision.
3. Embeds the model's description in the file's metadata: class names, canvas, preprocessing, post-processing values, task settings, precision. This is why an exported file needs no config.
4. **Checks the file.** It runs the exported file once in its runtime and compares its raw outputs with the PyTorch model's on the same input. This catches a broken conversion, such as wrong weights or swapped outputs. A broken file fails export with an error, and the file is not returned as a success. The check is not an accuracy measure: int8 exports score within 0.3 AP of the fp32 model, for example 44.2 AP fp32 and 43.9 AP int8.

The check is skipped, with the file still written, only when the target's runtime can't run on this machine: Core ML anywhere but macOS. TensorRT export always needs a CUDA GPU, both to build the engine and to check it.

## From Python

```python
from mayaku import from_pretrained

predictor = from_pretrained("runs/exp/train/best.pt", device="cpu")
path = predictor.export("auto")                               # the fastest for this machine
path = predictor.export("onnx", "model.onnx")                 # default precision
path = predictor.export("coreml", "model_int8.mlpackage", precision="int8")
```

`export(target="onnx", output=None, precision=None, *, raw_engine=False)` returns the path written. Without `output`, it writes `model.<extension>` in the current directory. An `output` without the target's extension gets it added: `export("openvino", "street")` writes `street.xml`. Pass `raw_engine=True` (or `--raw-engine` on the command line) with `tensorrt` to write a bare `.engine` file and a sibling `.json` metadata file instead of a header-prefixed `.engine`.

## The exported graph

The exported model contains only five operations: 1×1 and 3×3 convolutions, ReLU, addition, nearest-neighbor upsampling, and 3×3 max-pooling. There are no custom operators, attention or deformable convolutions, so any runtime that supports these ops can run it. Export asserts this on every ONNX file it writes.

- **Fixed input size.** The input is one image (batch 1) at the model's canvas, `(1, 3, H, W)`. Find the canvas in `predictor.canvas` or in `canvas_hw` in the embedded metadata. `predictor.batch([...])` on an exported model runs the images one at a time.
- **Input.** ONNX, OpenVINO and TensorRT take a float32 tensor named `images`, planar RGB, values scaled to 0–1, already letterboxed (see [Prediction](/docs/deployment/prediction.md#preprocessing)). Core ML takes an 8-bit image and does the 1/255 scaling inside the model. These describe the graph itself; Mayaku's own predictors take BGR images and convert them for you.
- **Outputs are raw feature maps,** not boxes: per-level class logits (`cls0`, `cls1`, `cls2`) and box distributions (`box0`, `box1`, `box2`), plus the mask, keypoint or angle maps for those tasks. The sigmoid, box decoding, score threshold, NMS, mask assembly and keypoint refinement run on the host. Mayaku's predictors do this for you.

### Running without Mayaku

`from_pretrained("model.onnx")` runs the graph in its runtime and the post-processing in Python, so the Mayaku package is still required. To run an exported model from C++, Swift, TypeScript or an embedded system without Python or PyTorch, Mayaku ships three standalone, zero-dependency reference decoders for detection and instance segmentation:

| Target language | File in repository (and `mayaku/deploy/` in the wheel) | Runtime targets |
|---|---|---|
| **C++17** | `deploy/cpp/mayaku_decode.h` | TensorRT, OpenVINO C++, ONNX Runtime C++, ESP-DL / MCU INT8 runtimes |
| **Swift** | `deploy/swift/MayakuDecode.swift` | Core ML (`.mlpackage`) on iOS and macOS |
| **TypeScript** | `deploy/web/mayaku_decode.ts` | Browser `onnxruntime-web` (WASM / WebGPU) and Node.js |

Print the installed folder from Python:

```bash
python -c "import mayaku, os; print(os.path.dirname(mayaku.__file__) + '/deploy')"
```

Each file implements letterbox preprocessing, sidecar JSON parsing, DFL box decoding, class-aware NMS and 233-parameter dynamic instance-mask decoding, parity-tested against `mayaku/inference/decode.py`. Everything a decoder needs—class names, `canvas_hw`, output names, `strides`, `reg_max`, thresholds and mask layout—lives in the embedded metadata:

| Format | Where the metadata lives |
|---|---|
| ONNX | `metadata_props`, key `mayaku` (JSON string) |
| Core ML | `user_defined_metadata["mayaku"]` |
| OpenVINO | `rt_info`, key `mayaku` |
| TensorRT | Default: a 4-byte little-endian length + JSON header in front of the engine bytes. With `--raw-engine`: a sibling `<stem>.json` file next to the bare `.engine` |

Read it from Python:

```python
import json, onnx

meta = json.loads(next(p.value for p in onnx.load("model.onnx").metadata_props if p.key == "mayaku"))
print(meta["class_names"], meta["canvas_hw"], meta["outputs"], meta["decode"])
```

From C++ with `deploy/cpp/mayaku_decode.h` (handles both default `.engine` files and `--raw-engine` pairs):

```cpp
#include "mayaku_decode.h"

std::string sidecar_json;
std::vector<uint8_t> engine_bytes = mayaku::read_tensorrt_engine("model.engine", &sidecar_json);
mayaku::Config cfg = mayaku::parse_sidecar_json(sidecar_json);

std::vector<float> input_nchw(3 * cfg.canvas_h * cfg.canvas_w);
mayaku::letterbox_planar_rgb(bgr_ptr, orig_h, orig_w, cfg.canvas_h, cfg.canvas_w, input_nchw.data());
// Run `input_nchw` through TensorRT / ONNX Runtime / OpenVINO to fill `output_ptrs`...
std::vector<mayaku::Detection> dets = mayaku::decode_outputs(output_ptrs, cfg, orig_h, orig_w);
```

For tools that load `.engine` files directly without stripping Mayaku's header (`trtexec`, NVIDIA DeepStream, Triton Inference Server), export with `--raw-engine`:

```bash
mayaku export tensorrt best.pt --raw-engine --output model.engine   # writes model.engine + model.json
```

`from_pretrained("model.engine")` and `mayaku eval model.engine` read `model.json` automatically when the `.engine` carries no inline header. To strip the header from a default `.engine` in Python, call `mayaku.inference.export.metadata.strip_tensorrt_header(path)`.

## int8

Models are trained quantization-aware by default (`model.qat: true`, see [Training](/docs/data-and-training/training.md#the-training-recipe)). Such a model has learned the value ranges of every layer, and int8 export writes exactly the network it was trained as. No calibration dataset is needed.

```bash
mayaku export onnx     best.pt --precision int8 --output model_int8.onnx
mayaku export openvino best.pt --precision int8 --output model_int8.xml
mayaku export tensorrt best.pt --precision int8 --output model_int8.engine
mayaku export coreml   best.pt --precision int8 --output model_int8.mlpackage
```

- A model trained with `model.qat: false` can't export int8. It fails with `int8 needs a quantization-aware model (train it with model.qat)`.
- During training, the log line `int8 vs float -0.3 AP` reports the expected accuracy cost on the whole validation split, and `best.pt` is chosen on the lower of the fp32 and int8 scores. To measure it exactly, run `mayaku eval` on the int8 file.
- **TensorRT int8** needs symmetric activation ranges, the default (`model.qat_activations: symmetric`). Models trained with `affine`, and QAT checkpoints from before this setting existed, fail with `TensorRT runs int8 with symmetric activation ranges only`.
- **Core ML int8** needs iOS 17 / macOS 14 or newer. On Apple chips before the A17 Pro and M4 it runs, but is not faster than fp16.

## Target notes

### ONNX

- The default `fp32` graph is the portable choice, and OpenVINO and TensorRT exports are built from it.
- An `int8` file stores its weights as int8, about a quarter of the fp32 file (street nano: 5.8 MB instead of 21.2 MB), and onnxruntime runs most of its convolutions as int8. It is faster in the browser (street nano at 800×800 on an i9-10900X, Chrome with onnxruntime-web: 121 ms instead of 150) and about as fast as fp32 on one CPU thread (131 ms against 127). On a many-core CPU the fp32 file is faster (nano, 20 threads: 26 ms against 63), and on an Intel CPU an OpenVINO int8 export is the fast option.
- `from_pretrained("model.onnx")` uses onnxruntime's CUDA provider when `onnxruntime-gpu` is installed and a GPU is available, otherwise the CPU. An `onnxruntime-gpu` installed without its CUDA libraries would fall back to the CPU; Mayaku installs them the first time this happens, and warns if CUDA still does not load.

### Core ML

- `fp16`, the default, runs on the Apple Neural Engine. `fp32` runs on the GPU or CPU.
- `fp16` and `fp32` packages need macOS 13 / iOS 16 or newer.
- A `.mlpackage` is a directory. Copy it whole.
- `from_pretrained("model.mlpackage")` lets Core ML place the model on any compute unit. `device="cpu"` pins it to the CPU.

### OpenVINO

- `model.xml` and `model.bin` belong together. Keep them in one directory and pass the `.xml`.
- `fp16` stores weights at half precision. `fp32` and `int8` run at fp32 inference precision in Mayaku's runner.
- `from_pretrained("model.xml")` runs on the OpenVINO CPU plugin.

### TensorRT

- Build the engine **on the machine that will serve it.** An engine is tied to the GPU model and the TensorRT version it was built with.
- The first build on a machine is the slowest, because TensorRT times the different ways to run each layer on your GPU. Mayaku keeps those timings in `~/.cache/mayaku`, so later exports of the same model size are faster, retrained models included (nano at 768×768, int8, RTX 3060: 14.1 s, then 1.7 s).
- Building needs a CUDA GPU. Export fails with `building a TensorRT engine needs a CUDA GPU` otherwise.
- TensorRT 10 and 11 are supported. TensorRT 11 builds `fp16` and `int8` engines from an fp16 ONNX graph produced by NVIDIA ModelOpt, which is installed with it when needed.
- `from_pretrained("model.engine")` runs on the GPU and keeps outputs there, so post-processing also runs on the GPU.
