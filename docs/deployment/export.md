# Export to ONNX, Core ML, OpenVINO and TensorRT

<!--
summary: Export a trained model for deployment, choose a precision, use int8, and run it with or without Mayaku.
label: Export
keywords: mayaku, export, onnx, coreml, openvino, tensorrt
-->

`mayaku export` turns a trained checkpoint into a file for a deployment runtime: ONNX, Core ML, OpenVINO or TensorRT. Every task exports: detection, segmentation, keypoints, oriented boxes and classification.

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

`auto` picks the fastest target for the machine the export runs on: `tensorrt` with an NVIDIA GPU, `coreml` on a Mac, `openvino` on another x86-64 CPU, and `onnx` otherwise. Export on the machine that will run the model:

```bash
mayaku export auto best.pt
```

A model that can't run the `int8` default (see [int8](#int8)) is exported at the target's next precision, `fp16` for TensorRT and `fp32` for OpenVINO, with a warning that says why. Choose a precision with `--precision`:

```bash
mayaku export tensorrt best.pt --precision fp16 --output model_fp16.engine
```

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
path = predictor.export("onnx", "model.onnx")                 # default precision
path = predictor.export("coreml", "model_int8.mlpackage", precision="int8")
```

`export(target="onnx", output=None, precision=None)` returns the path written. Without `output`, it writes `model.<extension>` in the current directory. An `output` without the target's extension gets it added: `export("openvino", "street")` writes `street.xml`.

## The exported graph

The exported model contains only five operations: 1×1 and 3×3 convolutions, ReLU, addition, nearest-neighbor upsampling, and 3×3 max-pooling. There are no custom operators, attention or deformable convolutions, so any runtime that supports these ops can run it. Export asserts this on every ONNX file it writes.

- **Fixed input size.** The input is one image (batch 1) at the model's canvas, `(1, 3, H, W)`. Find the canvas in `predictor.canvas` or in `canvas_hw` in the embedded metadata. `predictor.batch([...])` on an exported model runs the images one at a time.
- **Input.** ONNX, OpenVINO and TensorRT take a float32 tensor named `images`, planar RGB, values scaled to 0–1, already letterboxed (see [Prediction](/docs/deployment/prediction.md#preprocessing)). Core ML takes an 8-bit image and does the 1/255 scaling inside the model. These describe the graph itself; Mayaku's own predictors take BGR images and convert them for you.
- **Outputs are raw feature maps,** not boxes: per-level class logits (`cls0`, `cls1`, `cls2`) and box distributions (`box0`, `box1`, `box2`), plus the mask, keypoint or angle maps for those tasks. The sigmoid, box decoding, score threshold, NMS, mask assembly and keypoint refinement run on the host. Mayaku's predictors do this for you.

### Running without Mayaku

`from_pretrained("model.onnx")` runs the graph in its runtime and the post-processing in Python, so the Mayaku package is still required. To run an exported detection or segmentation model from an app, a browser or an embedded system, use the decoders Mayaku ships for C++, Swift and TypeScript. Each is a single file with no dependencies, and does the two steps around the network: it letterboxes an image into the network's input, and turns the network's outputs into boxes, scores, classes and masks in the image's pixels. Tests hold all three to the Python package: the same input to the bit, and the same detections and masks from the same outputs.

| Language | File | Runtime |
|---|---|---|
| C++ (17) | `deploy/cpp/mayaku.h` | ONNX Runtime, OpenVINO, TensorRT |
| Swift | `deploy/swift/Mayaku.swift` | Core ML (iOS, macOS) |
| TypeScript | `deploy/typescript/mayaku.ts` | onnxruntime-web, Node |

They are in the [repository](https://github.com/emrahnazif/mayaku/tree/main/deploy), and in every installed copy of Mayaku:

```bash
python -c "import mayaku, pathlib; print(pathlib.Path(mayaku.__file__).parent / 'deploy')"
```

A model describes itself in the metadata every export carries (below): the decoders read their canvas, class names, output names and thresholds from it. In C++ with ONNX Runtime:

```cpp
#include "mayaku.h"

Ort::Session session(env, "model.onnx", Ort::SessionOptions{});
Ort::AllocatorWithDefaultOptions allocator;
mayaku::Model model(session.GetModelMetadata().LookupCustomMetadataMapAllocated("mayaku", allocator).get());

mayaku::Letterbox lb;
std::vector<float> x = model.input(image.data, image.rows, image.cols, 3, /*bgr=*/true, &lb);
// run the session on x, shaped (1, 3, model.canvas_height, model.canvas_width), and map each
// name in model.outputs to its output's data
for (const mayaku::Detection& d : model.decode(outputs, lb))
    printf("%s %.2f\n", model.class_names[d.label].c_str(), d.score);
```

In a browser with onnxruntime-web:

```typescript
import { Model, onnxSidecar } from "./mayaku";

const bytes = new Uint8Array(await (await fetch("model.onnx")).arrayBuffer());
const model = new Model(onnxSidecar(bytes));
const session = await ort.InferenceSession.create(bytes);
const { data, letterbox } = model.input(imageData.data, imageData.height, imageData.width);
const x = new ort.Tensor("float32", data, [1, 3, model.canvasHeight, model.canvasWidth]);
const results = await session.run({ [session.inputNames[0]]: x });
const outputs = Object.fromEntries(model.outputs.map((n) => [n, results[n].data as Float32Array]));
for (const d of model.decode(outputs, letterbox)) console.log(model.classNames[d.label], d.score);
```

In Swift with Core ML:

```swift
let ml = try MLModel(contentsOf: compiledURL)
let model = try Mayaku.Model(coreML: ml)
let (canvas, letterbox) = model.canvas(rgba, height: h, width: w)  // BGRA bytes
let input = try MLDictionaryFeatureProvider(
    dictionary: ["images": MLFeatureValue(pixelBuffer: model.pixelBuffer(canvas))])
for d in try model.decode(ml.prediction(from: input), letterbox: letterbox) {
    print(model.classNames[d.label], d.score)
}
```

A detection's box is in the original image's pixels. For a segmentation model, its mask covers a rectangle of the image, `mask.width` × `mask.height` at (`mask.x`, `mask.y`), one byte per pixel, 1 for the object; every pixel outside the rectangle is background. Predictions use the thresholds the model was saved with (score 0.4 and NMS 0.5 by default); change them in the model's decode settings. The decoders take the outputs as float32, as Mayaku exports them.

Keypoint, oriented-box and classification models are not covered by the decoders. Their reference is `mayaku/inference/decode.py`, and everything it needs, including output names, strides, box-distribution bins (`reg_max`) and thresholds, is in the embedded metadata:

| Format | Where the metadata lives |
|---|---|
| ONNX | `metadata_props`, key `mayaku` (JSON string) |
| Core ML | `user_defined_metadata["mayaku"]` |
| OpenVINO | `rt_info`, key `mayaku` |
| TensorRT | A length-prefixed JSON header in front of the engine bytes: a 4-byte little-endian length, then the JSON, then the engine |

Read it from Python:

```python
import json, onnx

meta = json.loads(next(p.value for p in onnx.load("model.onnx").metadata_props if p.key == "mayaku"))
print(meta["class_names"], meta["canvas_hw"], meta["outputs"], meta["decode"])
```

A TensorRT `.engine` written by Mayaku is not a plain engine file. Strip the header before passing the bytes to `trt.Runtime.deserialize_cuda_engine`, with `mayaku.inference.export.metadata.strip_tensorrt_header(path)` or by skipping `4 + length` bytes. In C++, `mayaku::read_engine(path, &sidecar)` returns the engine bytes and the metadata.

## int8

Models are trained quantization-aware by default (`model.qat: true`, see [Training](/docs/data-and-training/training.md#the-training-recipe)). Such a model has learned the value ranges of every layer, and int8 export writes exactly the network it was trained as. No calibration dataset is needed.

```bash
mayaku export onnx     best.pt --precision int8 --output model_int8.onnx
mayaku export openvino best.pt --precision int8 --output model_int8.xml
mayaku export tensorrt best.pt --precision int8 --output model_int8.engine
mayaku export coreml   best.pt --precision int8 --output model_int8.mlpackage
```

- int8 is the default for OpenVINO and TensorRT.
- A model trained with `model.qat: false` can't export int8. Asking for it fails with `int8 needs a quantization-aware model (train it with model.qat)`; the OpenVINO and TensorRT defaults fall back to float instead.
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
- Building needs a CUDA GPU. Export fails with `building a TensorRT engine needs a CUDA GPU` otherwise.
- TensorRT 10 and 11 are supported. TensorRT 11 builds `fp16` and `int8` engines from an fp16 ONNX graph produced by NVIDIA ModelOpt, which is installed with it when needed.
- `from_pretrained("model.engine")` runs on the GPU and keeps outputs there, so post-processing also runs on the GPU.
