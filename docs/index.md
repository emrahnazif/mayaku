# Mayaku

<!--
summary: Fine-tune real-time detection and segmentation models on your own data, and deploy them to ONNX, Core ML, OpenVINO and TensorRT, int8 included.
label: Mayaku
keywords: mayaku, object detection, instance segmentation, fine-tuning, int8, computer vision, pytorch
template: docs
-->

**The most accurate nano detector to fine-tune on your own data.** Mayaku is a real-time detector family built for the job most people actually have: take a pretrained model, train it on a few hundred images of your own objects, and ship it to whatever hardware you have. For common jobs there are also [ready-to-use models](#models) you run without training.

Pure PyTorch, no custom CUDA kernels, Apache 2.0. One `pip install` trains on NVIDIA GPUs (CUDA), Apple Silicon (MPS) or the CPU, and every model exports to a graph of just five operations that runs on any runtime, including true int8 on NPUs.

![RF100-VL test AP against end-to-end latency on an RTX 3060: mayaku-tinya at 480 px and mayaku-n and mayaku-m at 640 and 800 px in int8, against YOLO26 n to l and RF-DETR N to L in fp16](/docs/assets/rf100_ap_vs_latency_rtx3060.png)

- **Fast and accurate after fine-tuning.** On the 100 datasets of [RF100-VL](https://rf100-vl.org/), Mayaku goes from **58.0 AP at 1.22 ms** (nano at 640) to **60.2 AP at 3.54 ms** (medium at 800), end to end on an RTX 3060. [Full table](#fine-tuning-benchmark-rf100-vl).
- **True int8.** The deploy graph quantizes almost end to end: everything except the final output projections runs in int8. Quantization-aware training is on by default.
- **Runs and deploys everywhere.** No compiled extensions, no deformable convolutions, no attention. Parity-tested exports to ONNX, Core ML, OpenVINO and TensorRT, whose runtimes install themselves when first needed.
- **Detection and instance segmentation** with one API and one training loop.

## Minimal example

```bash
pip install mayaku
```

```python
from mayaku import train, from_pretrained

result = train(
    weights="mayaku-n-det",                  # or "mayaku-n-seg" for masks
    train_annotations="data/train/_annotations.coco.json", train_images="data/train",
    val_annotations="data/valid/_annotations.coco.json", val_images="data/valid",
)

predictor = from_pretrained(result["final_weights"])
det = predictor("photo.jpg")                 # a path, a PIL image, or an OpenCV (BGR) frame
print(det.boxes, det.scores, det.labels)

predictor.export("onnx", "model.onnx")
```

The pretrained weights download on first use, the classifier resizes to your classes, and the schedule, canvas and class count are set from your annotations.

## Use a ready-to-use model

```python
from mayaku import from_pretrained

predictor = from_pretrained("mayaku-m-det-street")   # 22 road and street classes, no training
det = predictor("crossing.jpg")
print(det.boxes, det.scores, det.labels)
```

The [Models](#models) section lists every ready-to-use model.

## Five operations, nothing else

Every Mayaku model exports to a graph built from five operations: 1×1 and 3×3 convolutions (stride 1 or 2), ReLU, add, 3×3 max-pool and 2× nearest resize. No attention, no depthwise or grouped convolutions, no concatenation, no transposed convolutions. The export asserts it, so it can't drift. That one constraint is where the rest comes from:

- **Speed headroom.** Each layer is the fastest kind of layer on every chip, so the network is cheap per unit of compute.
- **Higher resolution at nano latency.** That headroom pays for an 800 px input, and resolution is what small objects need.
- **True int8, on any accelerator.** The graph quantizes almost end to end: everything except the final output projections runs in int8.
- **The whole graph on the NPU.** On Apple silicon every layer of the network runs on the Neural Engine (fp16); nothing falls back to the CPU or GPU halfway through.
- **One graph for every runtime.** The same file computes the same thing on TensorRT, Core ML, OpenVINO and ONNX Runtime; export checks it against PyTorch before returning.

## Fine-tuning benchmark: RF100-VL

RF100-VL is 100 real-world datasets (aerial, medical, industrial, documents, sports, wildlife...), each with its own classes, mostly a few hundred to a few thousand images.

| Model | Input | Params | RF100-VL AP | RTX 3060, end to end | RTX 3060, network |
|---|---:|---:|---:|---:|---:|
| **mayaku-tinya** | 480 | 1.0M | **52.0** | **0.84 ms** | 0.26 ms |
| **mayaku-n** | 640 | 5.2M | **58.0** | **1.22 ms** | 0.63 ms |
| **mayaku-n** | 800 | 5.2M | **58.5** | **1.75 ms** | 0.84 ms |
| **mayaku-m** | 640 | 32.4M | **59.8** | **2.26 ms** | 1.72 ms |
| **mayaku-m** | 800 | 32.4M | **60.2** | **3.54 ms** | 2.69 ms |
| YOLO26n | 640 | 2.4M | 52.0 | 1.79 ms | 1.06 ms |
| YOLO26s | 640 | 9.5M | 57.0 | 2.39 ms | 1.71 ms |
| YOLO26m | 640 | 20.4M | 58.7 | 3.96 ms | 3.31 ms |
| YOLO26l | 640 | 24.8M | 59.3 | 4.88 ms | 4.24 ms |
| RF-DETR N | 384 | 30.5M | 57.7 | 3.79 ms | 1.96 ms |
| RF-DETR S | 512 | 32.1M | 60.2 | 4.79 ms | 2.78 ms |
| RF-DETR M | 576 | 33.7M | 61.2 | 5.77 ms | 3.87 ms |
| RF-DETR L | 704 | 33.9M | **62.2** | 7.29 ms | 5.37 ms |

- **mayaku-tinya at 480** matches YOLO26n in less than half its time, with 1.0M parameters.
- **mayaku-n at 640** is faster than YOLO26n and more accurate than YOLO26s and RF-DETR N.
- **mayaku-m at 640** is more accurate than YOLO26l in less than half its time.
- **mayaku-m at 800** matches RF-DETR S and is 26% faster. RF-DETR M and L are more accurate, at 1.6 and 2.1 times its latency.

> **Accuracy.** COCO AP@[.50:.95], averaged over the test splits of all 100 datasets. Mayaku: our fine-tunes with the library's defaults at the input size shown, 100 epochs, scored from the PyTorch checkpoint. YOLO26 and RF-DETR: as [published by Roboflow](https://rfdetr.roboflow.com/latest/learn/benchmarks/).
>
> **Latency.** Measured by us with TensorRT at batch 1. Mayaku runs in int8; YOLO26 and RF-DETR run in fp16, at their default input sizes. *End to end* is a decoded COCO image in memory to final boxes, with each library's own pre- and post-processing; *network* is the engine alone. Median of three separate engine builds.

## Models

Mayaku hosts two kinds of models:

- **Base models** are pretrained on Objects365 as a starting point for training on your own data. They are not built to be used as they are.
- **Ready-to-use models** are finished models for one kind of scene: download and predict. You can still fine-tune them.

[Models](/docs/data-and-training/models.md#two-kinds-of-models) says which to start from.

Base models:

| Name | Task | Params | GMACs (640) | Status |
|---|---|---:|---:|---|
| `mayaku-tinya-det` | detection, for microcontrollers | 1.0M | 1.25 | released |
| `mayaku-n-det` | detection | 5.2M | 6.7 | released |
| `mayaku-n-seg` | detection + instance masks | 5.3M | 7.1 | released |
| `mayaku-m-det` | detection | 32.4M | 46.3 | released |
| `mayaku-m-seg` | detection + instance masks | 32.7M | 47.3 | released |

Ready-to-use models:

| Made for | Models | Details |
|---|---|---|
| People, vehicles and animals on microcontrollers, 3 classes | `mayaku-tinya-det-pva` | [README](https://github.com/emrahnazif/mayaku#tinya) |
| Road and street scenes, dashcam to aerial, 22 classes | `mayaku-n-det-street`, `mayaku-n-seg-street`, `mayaku-m-det-street`, `mayaku-m-seg-street` | [Street models](/docs/ready-to-use/street.md) |

Pass a name and Mayaku downloads the weights the first time.

## Pages

First steps:

- [Installation](/docs/installation.md): `pip install`, self-installing export runtimes, supported platforms.
- [Quickstart](/docs/quickstart.md): train, predict, evaluate and export a detector in five commands.

Data and training:

- [Datasets](/docs/data-and-training/datasets.md): the COCO JSON layout detection and segmentation need.
- [Models](/docs/data-and-training/models.md): base and ready-to-use models, which to start from, the sizes, and how weights are downloaded.
- [Training](/docs/data-and-training/training.md): `mayaku.train`, the run directory, auto-config, resuming, multiple GPUs.

Deployment:

- [Evaluation](/docs/deployment/evaluation.md): COCO metrics, and what each metric key means.
- [Export](/docs/deployment/export.md): ONNX, Core ML, OpenVINO, TensorRT, precisions and int8.
- [Prediction](/docs/deployment/prediction.md): `from_pretrained`, the `Detections` object, batches, the JSON output of `mayaku predict`.

More tasks:

- [Instance segmentation](/docs/more-tasks/segmentation.md)
- Experimental, in the library but not yet benchmarked: [image classification](/docs/more-tasks/classification.md), [keypoint detection](/docs/more-tasks/keypoints.md), [oriented boxes](/docs/more-tasks/oriented-boxes.md).

Ready-to-use models:

- [Street](/docs/ready-to-use/street.md): 22 road and street classes, dashcam to aerial, with accuracy, speed and limitations.

Reference:

- [Command line](/docs/reference/cli.md): every `mayaku` command and option.
- [Configuration](/docs/reference/configuration.md): every config field, its default, and how to set it.
- [Python API](/docs/reference/python-api.md): every public function and class.
- [Troubleshooting](/docs/reference/troubleshooting.md): error messages and what to do about them.

## Key facts

- Package: `mayaku` on PyPI. Python 3.10, 3.11 or 3.12. Linux and macOS.
- Two kinds of hosted models: base models (`mayaku-<size>-<task>`, Objects365, to fine-tune) and ready-to-use models (`mayaku-<size>-<task>-<scene>`, such as `mayaku-m-det-street`, to use without training).
- License: Apache 2.0 for the library and every published model weight.
- Public Python entry points: `mayaku.train`, `mayaku.evaluate`, `mayaku.from_pretrained`, `mayaku.health_check`.
- Command line: `mayaku train`, `mayaku eval`, `mayaku predict`, `mayaku export`, `mayaku download`.
- Every checkpoint and every exported file carries its own configuration and class names. You never need a separate config file to run a trained model.
- Source: <https://github.com/emrahnazif/mayaku>
