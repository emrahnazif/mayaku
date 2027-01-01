# Mayaku

[![CI](https://github.com/emrahnazif/mayaku/actions/workflows/ci.yml/badge.svg)](https://github.com/emrahnazif/mayaku/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/mayaku)](https://pypi.org/project/mayaku/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/emrahnazif/mayaku/blob/main/LICENSE)

## Mayaku-Street
![Mayaku street models detecting and segmenting objects in street footage](https://raw.githubusercontent.com/emrahnazif/mayaku/main/docs/assets/mayaku-street.webp)

**The most accurate nano detector to fine-tune on your own data.** Mayaku is a real-time
detector family built for the job most people actually have: take a pretrained model, train
it on a few hundred images of your own objects, and ship it to whatever hardware you have.
For common jobs there are also ready-to-use models you run without training (see
[Ready-to-use models](#ready-to-use-models)).

Pure PyTorch, no custom CUDA kernels, Apache 2.0. One `pip install` trains on CUDA, Apple
Silicon or CPU, and every model exports to a graph of just five operations that runs on
any runtime, including true int8 on NPUs.

![RF100-VL test AP against end-to-end latency on an RTX 3060: mayaku-tinya at 480 px and mayaku-n and mayaku-m at 640 and 800 px in int8, against YOLO26 n to l, RF-DETR Atto to L, D-FINE N to L and LW-DETR T to L in fp16](https://raw.githubusercontent.com/emrahnazif/mayaku/main/docs/assets/rf100_ap_vs_latency_rtx3060.png)

- **Fast and accurate after fine-tuning.** On the 100 datasets of
  [RF100-VL](https://rf100-vl.org/), Mayaku goes from **58.0 AP at 1.22 ms** (nano at 640)
  to **60.2 AP at 3.54 ms** (medium at 800), end to end on an RTX 3060.
  [Full table](#fine-tuning-benchmark-rf100-vl).
- **True int8.** The network runs in int8 except its final output projections, with no
  calibration step ([how](#true-int8)).
- **Runs and deploys everywhere.** No compiled extensions, no deformable convolutions, no
  attention. Parity-tested exports to ONNX, Core ML, OpenVINO and TensorRT, and
  single-file decoders to run them from C++, Swift and TypeScript.
- **Detection and instance segmentation** with one API and one training loop.

## Install

```bash
pip install mayaku
```

That is all. The runtime for an export target (onnxruntime, OpenVINO, Core ML, TensorRT) is
installed the first time you export to it or load one of its files, matched to your machine and
never replacing your torch.

## Quick start

Mayaku has two kinds of models. **Base models** (`mayaku-n-det`, `mayaku-m-seg`...) are
pretrained on Objects365 as a starting point for training on your data; they are not built to
be used as they are. **Ready-to-use models** (`mayaku-m-det-street`...) are finished models for
one kind of scene.

### Use a ready-to-use model

```python
from mayaku import from_pretrained

predictor = from_pretrained("mayaku-m-det-street")   # 22 road and street classes
det = predictor("crossing.jpg")
print(det.boxes, det.scores, det.labels)
```

### Fine-tune on your own data

Fine-tune on a COCO-format dataset. The pretrained weights download on first use, the
classifier resizes to your classes, and the schedule, canvas and class count are set from
your annotations.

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

The same from the command line:

```bash
mayaku train --weights mayaku-n-det \
  --annotations data/train/_annotations.coco.json --images data/train \
  --val-annotations data/valid/_annotations.coco.json --val-images data/valid
mayaku predict runs/mayaku-n-det/train/best.pt photo.jpg
mayaku export auto runs/mayaku-n-det/train/best.pt   # the fastest format for this machine
mayaku export onnx runs/mayaku-n-det/train/best.pt --output model.onnx
```

## Ready-to-use models

Finished models for one kind of scene: download by name and predict.

| Made for | Models | Details |
|---|---|---|
| People, vehicles and animals on microcontrollers, 3 classes | `mayaku-tinya-det-pva` | [Tinya](#tinya) |
| Road and street scenes, dashcam to aerial, 22 classes | `mayaku-n-det-street`, `mayaku-n-seg-street`, `mayaku-m-det-street`, `mayaku-m-seg-street` | [Street models](https://emrah.fr/mayaku/ready-to-use/street/) |

### Street

People, faces, helmets, cars, trucks, buses, emergency vehicles, bicycles, e-scooters,
license plates, traffic lights, signs and more, from dashcam, CCTV, drone and straight-down
aerial views. On the 10 classes they share with COCO, against COCO-trained models at their
default input size (box AP@[.50:.95], car and truck merged):

| Model | Params | Street validation set | COCO val2017 |
|---|---:|---:|---:|
| **mayaku-m-det-street** | 32.4M | **65.3** | 57.1 |
| RF-DETR large | 33.9M | 56.3 | **61.8** |
| YOLO26l | 24.8M | 53.2 | 60.4 |
| **mayaku-n-det-street** | 5.2M | 52.2 | 51.2 |

In int8 on an RTX 3060, a 1080p frame takes 2.11 ms with the nano and 3.94 ms with the medium,
from the frame in memory to final boxes.

Each model wins on its own ground: the street models on street scenes (17,712 images), the
COCO models on COCO's images and labels, which the street models never trained on. On drone and
aerial images the COCO models score 3 to 17 AP, the street medium 23 to 25. Over all 22 classes
the street medium scores 56.8 box AP and 45.5 mask AP, the nano 43.9 and 35.2.

### Tinya

`mayaku-tinya-det-pva` finds people, vehicles and animals with **1.0M parameters**, small enough for
a microcontroller. Vehicles are road vehicles (bicycle to truck); animals are mammals and birds.
Accuracy is box AP@[.50:.95] on COCO val2017 with its labels merged into the three classes; speed
is the int8 network on an ESP32-S3 (ESP-DL, both cores):

| Input (h×w) | AP | AP in int8 on ESP32 | ESP32-S3 |
|---|---:|---:|---:|
| 480×480 | **33.9** | | |
| 320×416 | 31.7 | | 293 ms |
| 256×320 | 28.0 | 27.6 | 178 ms |
| 192×256 | 23.6 | 22.9 | **105 ms** |

The time is the network alone, without camera or decoding. The int8 AP is from ESP-PPQ's emulation
of the chip, quantized with its TQT option.

On an RTX 3060 at 480×480 it takes **0.84 ms** end to end (TensorRT int8), 0.26 ms of it in the
network. Fine-tuned on the 100 datasets of RF100-VL, the base model below averages
[52.0 AP](#fine-tuning-benchmark-rf100-vl).

```python
predictor = from_pretrained("mayaku-tinya-det-pva")
```

For your own classes, fine-tune the base model `mayaku-tinya-det`, pretrained on Objects365. Set a
small input size, because the default of 800 is meant for the larger models:

```bash
mayaku train --weights mayaku-tinya-det --size-budget 480 ...
```

Mayaku exports it to ONNX; Espressif's ESP-PPQ converts that file for the ESP32.

## Fine-tuning benchmark: RF100-VL

RF100-VL is 100 real-world datasets (aerial, medical, industrial, documents, sports,
wildlife...), each with its own classes, mostly a few hundred to a few thousand images.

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
| RF-DETR Atto | 380 | 7.4M | 48.3 | 2.48 ms | 0.66 ms |
| RF-DETR Femto | 384 | 7.9M | 53.8 | 2.98 ms | 1.02 ms |
| RF-DETR Pico | 560 | 8.4M | 56.0 | 3.32 ms | 1.24 ms |
| RF-DETR N | 384 | 30.5M | 57.7 | 3.79 ms | 1.96 ms |
| RF-DETR S | 512 | 32.1M | 60.2 | 4.79 ms | 2.78 ms |
| RF-DETR M | 576 | 33.7M | 61.2 | 5.77 ms | 3.87 ms |
| RF-DETR L | 704 | 33.9M | **62.2** | 7.29 ms | 5.37 ms |
| D-FINE N | 640 | 3.8M | 58.2 | 4.94 ms | 1.39 ms |
| D-FINE S | 640 | 10.2M | 60.3 | 6.06 ms | 2.57 ms |
| D-FINE M | 640 | 19.2M | 60.6 | 7.43 ms | 3.92 ms |
| D-FINE L | 640 | 31.0M | 61.6 | 9.13 ms | 5.34 ms |
| LW-DETR T | 640 | 12.1M | 57.1 | 5.27 ms | 1.33 ms |
| LW-DETR S | 640 | 14.6M | 57.4 | 5.81 ms | 1.95 ms |
| LW-DETR M | 640 | 28.2M | 59.8 | 7.53 ms | 3.73 ms |
| LW-DETR L | 640 | 46.8M | 61.5 | 9.78 ms | 5.87 ms |

- **mayaku-tinya at 480** matches YOLO26n in less than half its time, with 1.0M parameters.
- **mayaku-n at 640** is faster than YOLO26n and more accurate than YOLO26s and RF-DETR N.
- **mayaku-m at 640** is more accurate than YOLO26l in less than half its time.
- **mayaku-m at 800** matches RF-DETR S and is 26% faster. RF-DETR M and L are more accurate,
  at 1.6 and 2.1 times its latency.
- **mayaku-n at 640** is also faster and more accurate than RF-DETR Atto, Femto and Pico. As networks
  alone, D-FINE S is level with mayaku-m at 800: 60.3 AP at 2.57 ms against 60.2 at 2.69.

> **Accuracy.** COCO AP@[.50:.95], averaged over the test splits of all 100 datasets. Mayaku:
> our fine-tunes with the library's defaults at the input size shown, 100 epochs, scored from the
> PyTorch checkpoint. The others: as
> [published by Roboflow](https://rfdetr.roboflow.com/latest/learn/benchmarks/).
>
> **Latency.** Measured by us with TensorRT at batch 1. Mayaku runs in int8;
> the others run in fp16, at their default input sizes. *End to end* is a decoded COCO
> image in memory to final boxes, with each library's own pre- and post-processing; *network* is
> the engine alone. Median of three separate engine builds.
>
> D-FINE and LW-DETR come with an example script instead of an optimized runtime, and about 3 ms of
> their end-to-end time is that script resizing the image on the CPU. Compare the network column
> for the models alone. RF-DETR Atto, Femto and Pico are under Roboflow's PML 1.0 license.

## Deployment

### Five operations, nothing else

Every Mayaku model exports to a graph built from five operations: 1×1 and 3×3
convolutions (stride 1 or 2), ReLU, add, 3×3 max-pool and 2× nearest resize. No attention,
no depthwise or grouped convolutions, no concatenation, no transposed convolutions. The
export asserts it, so it can't drift. These are the operations every runtime and every
accelerator implements well, from TensorRT to mobile NPUs to microcontroller int8 kernels.

That one constraint is where the rest comes from:

- **Speed headroom.** Each layer is the fastest kind of layer on every chip, so the network
  is cheap per unit of compute.
- **Higher resolution at nano latency.** That headroom pays for an 800 px input, and
  resolution is what small objects need.
- **True int8, on any accelerator.** The graph quantizes almost end to end (below).
- **The whole graph on the NPU.** On Apple silicon every layer of the network runs on the
  Neural Engine (fp16); nothing falls back to the CPU or GPU halfway through.
- **One graph for every runtime.** The same file computes the same thing on TensorRT,
  Core ML, OpenVINO and ONNX Runtime; export checks it against PyTorch before returning.

### True int8

Because every layer is a plain convolution with ReLU, the network quantizes almost whole. On
TensorRT, Mayaku compiles to int8 everywhere except the final output projections.
Models train quantization-aware by default, so int8 is their native format: there is no
calibration step and no calibration data to collect.

```bash
mayaku export tensorrt best.pt --output model.engine   # int8
```

### Images in

Pass a file path, a PIL image or a NumPy array in OpenCV's BGR order: camera and video
frames from `cv2.VideoCapture` go in as they are, with no conversion.

### Without Python

Mayaku ships one-file decoders for C++, Swift and TypeScript, with no dependencies: they
letterbox an image into the network's input and turn its outputs into boxes, classes and masks,
the same as the Python package. Run a detection or segmentation model in an iOS app with Core ML,
in a browser with onnxruntime-web, or in a C++ service with ONNX Runtime, OpenVINO or TensorRT.
They are in [`deploy/`](deploy/) and in the installed package; see
[Running without Mayaku](https://emrah.fr/mayaku/deployment/export/#running-without-mayaku).

## Models

Which one to start from: if a [ready-to-use model](#ready-to-use-models) covers your objects and
cameras, use it as it is. If one comes close (your own classes, an unusual camera), fine-tune it.
Otherwise fine-tune a base model.

**Base models: fine-tune these on your data.** Pretrained on Objects365; detection and
segmentation train from COCO JSON.

| Name | Task | Params | GMACs (640) | Status |
|---|---|---:|---:|---|
| `mayaku-tinya-det` | detection, for microcontrollers | 1.0M | 1.25 | released |
| `mayaku-n-det` | detection | 5.2M | 6.7 | released |
| `mayaku-n-seg` | detection + instance masks | 5.3M | 7.1 | released |
| `mayaku-m-det` | detection | 32.4M | 46.3 | released |
| `mayaku-m-seg` | detection + instance masks | 32.7M | 47.3 | released |

`mayaku download --list` shows what is hosted.

**Input size.** Every base model trains at 640 or 800. Start with 800, the default, when your
objects are small; take 640 when speed matters more. Nano goes from 1.75 to 1.22 ms and medium
from 3.54 to 2.26 ms, for about 0.4 AP on RF100-VL:

```bash
mayaku train --weights mayaku-n-det --size-budget 640 ...
```

## Documentation

The documentation is at [emrah.fr/mayaku](https://emrah.fr/mayaku/). The same pages come with the
package, matching the installed version, so a coding agent can read them offline. `llms.txt` in
that folder lists every page. This command prints the folder:

```bash
python -c "import mayaku, os; print(os.path.dirname(mayaku.__file__) + '/docs')"
```

## License

Apache 2.0, for the library and the published weights. See
[`LICENSE`](https://github.com/emrahnazif/mayaku/blob/main/LICENSE).
