# Mayaku

[![CI](https://github.com/emrahnazif/mayaku/actions/workflows/ci.yml/badge.svg)](https://github.com/emrahnazif/mayaku/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/mayaku)](https://pypi.org/project/mayaku/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/emrahnazif/mayaku/blob/main/LICENSE)

**INT8-native real-time object detection and instance segmentation, built to fine-tune on your data and run on any hardware.**

Mayaku trains quantization-aware by default, defaults to an **896 px** input budget, and exports every model to a strict graph of **five operations**—running in native INT8 from `$3` microcontrollers and Intel/ARM CPUs to Apple Silicon Neural Engine and NVIDIA GPUs. Pure PyTorch, zero custom CUDA kernels, **Apache 2.0** for both code and weights.

![Mayaku street model detecting and segmenting vehicles, people, faces and license plates in street footage](https://raw.githubusercontent.com/emrahnazif/mayaku/main/docs/assets/mayaku-street.webp)

- **Native INT8 from step one, zero calibration sets.** Every model trains quantization-aware (`model.qat: true`) and validates in both FP32 and INT8 each epoch (`best.pt` is chosen on `min(fp32, int8)`). Exported INT8 graphs quantize **100% of convolutions** within ~0.2–0.3 AP of FP32—no post-training calibration images required.
- **896 px default resolution at 640 px latency.** Because plain INT8 `1×1` and `3×3` convolutions saturate hardware compute units, Mayaku spends the speed headroom on resolution: **896 px** (~2× the pixels of 640 px detectors, 5.4× 384 px detectors), matched to your camera's aspect ratio so small and distant objects survive. At `896×896`, `mayaku4-base-n-det` runs end to end in **2.20 ms** on an RTX 3060 (TensorRT INT8), **11.3 ms** on an Apple M1 Max (Neural Engine), and **18.1 ms** on an Intel i9 CPU (OpenVINO INT8).
- **Seven tiers, one 5-operation deploy graph.** Scale from 16-channel SIMD microchip tiers (`pico` 0.53M, `tiny` 0.93M, `micro` 1.98M) for ESP32, STM32N6 and AI camera sensors up to 4-level detectors and segmenters (`n` 11.5M, `s` 28.8M, `m` 65.9M, `l` 117.2M). No attention, no deformable convolutions, no depthwise splits, no CPU fallbacks on NPUs.
- **Built for real jobs, not COCO-80.** Nobody deploys a production camera to detect zebras alongside toothbrushes. Mayaku ships **Objects365 base models** engineered specifically for fine-tuning on your classes, plus **ready-to-use targeted models** (such as `street` for 22 road, drone, face and license-plate classes, and `person` for microchips).

---

## Install

```bash
pip install mayaku
```

That is all. Pure PyTorch—trains on NVIDIA GPUs (CUDA), Apple Silicon (MPS) or CPU out of the box. Deployment runtimes (`onnxruntime`, `openvino`, `coremltools`, `tensorrt`) and visual rendering ([PixelFlow](https://emrah.fr/pixelflow/)) install automatically the first time you use them, matched to your machine without replacing your `torch` install.

---

## Quick start

### 1. Run a ready-to-use model (no training)

Pass a file path, a PIL image, or a raw OpenCV `uint8` BGR frame from `cv2.VideoCapture`:

```python
from mayaku import from_pretrained

predictor = from_pretrained("mayaku4-street-m-det")   # downloads on first use
det = predictor("crossing.jpg")
for box, score, label in zip(det.boxes, det.scores, det.labels):
    print(predictor.class_names[label], round(float(score), 2), box.tolist())
```

Or run on an image, a folder of images, or a video from the command line (renders masks, boxes and labels via [PixelFlow](https://emrah.fr/pixelflow/) when `--output` is an image, video or folder; outputs JSON otherwise):

```bash
mayaku predict mayaku4-street-m-seg crossing.jpg --output out.jpg
mayaku predict mayaku4-street-m-seg dashcam.mp4  --output annotated.mp4
```

### 2. Fine-tune a base model on your own data

Point `train` at a COCO-format dataset. Auto-config inspects your annotations and derives the class count, aspect-matched canvas (up to 896 px, capped at `2×` native image resolution so low-res datasets aren't over-upscaled), optimizer schedule, mirror-pair flip protection (for left/right classes), and best-F1 confidence threshold:

```python
from mayaku import train, from_pretrained

result = train(
    weights="mayaku4-base-n-det",                     # or "mayaku4-base-n-seg" for instance masks
    train_annotations="data/train/_annotations.coco.json",
    train_images="data/train",
    val_annotations="data/valid/_annotations.coco.json",
    val_images="data/valid",
)

predictor = from_pretrained(result["final_weights"])
det = predictor("photo.jpg")
```

### 3. Export to the fastest INT8 / NPU engine for your machine

```python
path = predictor.export("auto")   # TensorRT INT8 on NVIDIA, Core ML on Mac, OpenVINO INT8 on x86 CPU
```

Or from the command line:

```bash
mayaku train --weights mayaku4-base-n-det \
  --annotations data/train/_annotations.coco.json --images data/train \
  --val-annotations data/valid/_annotations.coco.json --val-images data/valid

mayaku predict runs/mayaku4-base-n-det/train/best.pt photo.jpg --output pred.jpg
mayaku export auto runs/mayaku4-base-n-det/train/best.pt
```

Every checkpoint and exported file (`.onnx`, `.mlpackage`, `.xml`, `.engine`) embeds its own class names, canvas, and post-processing thresholds—you never carry a separate `.yaml` config into production, and `from_pretrained("model.engine")` or `mayaku eval model.xml` runs the exported artifact directly in its target runtime.

---

## Models

Mayaku separates hosted weights into two distinct families with a uniform naming scheme (`mayaku4-<domain>-<tier>-<task>`):

1. **Base models (`mayaku4-base-*`)** are pretrained on Objects365 (with instance masks for `-seg`) across multi-scale canvases as foundation checkpoints to **fine-tune on your own dataset**. They are not meant to be deployed raw without fine-tuning.
2. **Targeted ready-to-use models (`mayaku4-street-*`, `mayaku4-person-*`)** are finished domain models—download by name and predict immediately, or fine-tune them further when your cameras are close to their domain.

> **Why no COCO-80 models?** COCO's 80 academic categories rarely match a real product. If your domain is covered by a targeted model, it outperforms generic COCO weights out of the box (especially on CCTV, aerial, face and license-plate views); otherwise, fine-tuning an Objects365 base model on a few hundred domain images wins every time.

### Standard base models (4-level pyramid, for fine-tuning)

Four detection strides (`8 / 16 / 32 / 64`, canvas sides aligned to `64 px`), default `896 px` input budget (`512–960 px` supported from the same checkpoint via `--size-budget`), available for both box detection (`-det`) and instance segmentation (`-seg`).

End-to-end latencies below are measured at **`896×896`**, batch 1, from a `uint8` BGR image in RAM to final boxes in original pixel coordinates:

| Base model (`-det` / `-seg`) | Params | Input budget | RTX 3060 TensorRT INT8 | RTX 3060 TensorRT FP16 | Intel i9-10900X OpenVINO INT8 | Apple M1 Max ANE FP16 |
|---|---:|---|---:|---:|---:|---:|
| `mayaku4-base-n-det` / `-seg` | 11.5M | 896 px *(512–960)* | **2.20 ms** (455 FPS) | 3.06 ms (327 FPS) | **18.1 ms** (55 FPS) | **11.3 ms** (88 FPS) |
| `mayaku4-base-s-det` / `-seg` | 28.8M | 896 px *(512–960)* | **3.17 ms** (315 FPS) | 4.81 ms (208 FPS) | **31.8 ms** (31 FPS) | **16.3 ms** (61 FPS) |
| `mayaku4-base-m-det` / `-seg` | 65.9M | 896 px *(512–960)* | **4.72 ms** (212 FPS) | 8.56 ms (117 FPS) | **62.0 ms** (16 FPS) | **32.8 ms** (30 FPS) |
| `mayaku4-base-l-det` / `-seg` | 117.2M | 896 px *(512–960)* | **6.18 ms** (162 FPS) | 11.73 ms (85 FPS) | **102.7 ms** (10 FPS) | 36.4 ms *(at 768 px)* |

*Dialing latency vs. resolution:* Passing `--size-budget 768` drops `n` end-to-end latency to **1.84 ms** (543 FPS) on RTX 3060 INT8, **9.29 ms** (108 FPS) on M1 Max ANE, and **14.0 ms** (71 FPS) on Intel i9 OpenVINO INT8. On Intel CPUs (AVX-512 VNNI), Mayaku's INT8 graph runs **2.1× to 3.7× faster** than FP32.

#### How 896 px INT8 compares on end-to-end latency & engine build time

Measured on the same NVIDIA RTX 3060 (TensorRT 10.13, batch 1, median wall-clock E2E over 200 COCO `val2017` BGR frames in RAM, each library at its shipped default resolution):

| Latency band (E2E) | Mayaku v4 (**896 px**, default QAT INT8) | YOLO26 (**640 px**, TRT FP16) | RF-DETR (**384–704 px**, TRT FP16) |
|---|---|---|---|
| **~2.2 ms** | **`n` @ 896 px — 2.20 ms** *(build: 13.0 s cold / 1.7 s cached)* | `yolo26n` @ 640 px — 2.28 ms *(build: 295 s)* | — |
| **~3.0 – 3.9 ms** | **`s` @ 896 px — 3.17 ms** | `yolo26s` @ 640 px — 2.92 ms *(build: 153 s)* | `rfdetr-nano` @ 384 px — 3.88 ms *(build: 57 s)* |
| **~4.5 – 5.4 ms** | **`m` @ 896 px — 4.72 ms** | `yolo26m` @ 640 px — 4.49 ms / `yolo26l` — 5.40 ms | `rfdetr-small` @ 512 px — 5.14 ms |
| **~6.2 – 10.3 ms** | **`l` @ 896 px — 6.18 ms** | `yolo26x` @ 640 px — 9.15 ms *(build: 210 s)* | `rfdetr-medium` @ 576 px — 6.98 ms / `large` @ 704 px — 10.27 ms |

### Microchip & edge-chip base models (3-level pyramid, detection-only, for fine-tuning)

Three detection strides (`8 / 16 / 32`, canvas aligned to `32 px`) with **16-channel SIMD width alignment** under the exact same 5-operation INT8 deploy contract, shaped for microcontrollers, AI camera sensors, low-power IP camera SoCs, and single-board computers:

| Base model | Params | Compute (GFLOPs) | Input range | Typical hardware targets |
|---|---:|---:|---|---|
| `mayaku4-base-pico-det` | 0.53M | 0.14–0.38 *(0.18 @ 256×192)* | 192–320 px | ESP32-S3, ESP32-P4, STM32N6, Sony IMX500 |
| `mayaku4-base-tiny-det` | 0.93M | 0.36–1.09 *(0.50 @ 416×224)* | 256–448 px | ESP32-P4, Rockchip RV1103/1106, Raspberry Pi Zero/4 |
| `mayaku4-base-micro-det` | 1.98M | 1.82–4.10 *(2.78 @ 640×352)* | 384–576 px | Rockchip RV1126, Raspberry Pi 5, Intel N100 |

*Measured on silicon:* On a 240 MHz **ESP32-S3-WROOM** (Xtensa PIE SIMD, 8 MB PSRAM, ESP-DL 3.3.15), `tiny` (`0.93M`) at `256×192` runs 100% INT8 in **206.2 ms (4.85 FPS)** using `57 KB` SRAM and `1,282 KB` PSRAM with **zero CPU fallback ops**.

### Ready-to-use targeted models

Finished models you run without training (or use as domain-specific starting points for fine-tuning):

| Domain | Models | Classes & scenes | Details |
|---|---|---|---|
| **Street & aerial traffic** | `mayaku4-street-{n,s,m,l}-{det,seg}` *(v3 `mayaku-{n,m}-{det,seg}-street` live today)* | **22 classes:** person, face, helmet, car, truck, bus, emergency vehicle, bicycle, e-scooter, motorcycle, license plate, traffic light, safety/stop signs, cone, stroller, wheelchair, animal — from dashcam, CCTV, rooftop, drone and straight-down aerial views | [Street models](https://emrah.fr/mayaku/ready-to-use/street/) |
| **Microchip person detection** | `mayaku4-person-pico-det` (`256 px`), `mayaku4-person-tiny-det` (`416 px`) | **1 class (`person`):** COCO `val2017` `person` **27.9 AP / 47.9 AP<sub>50</sub>** (`pico`, 0.53M) and **39.1 AP / 62.1 AP<sub>50</sub>** (`tiny`, 0.93M) | [Microcontrollers](https://emrah.fr/mayaku/data-and-training/microcontrollers/) |

Run `mayaku download --list` to inspect every currently hosted checkpoint.

#### Why targeted weights beat generic COCO models on real cameras

On the 17,712-image street validation set (10 shared classes evaluated at each library's default input size), Mayaku's street medium detector scores **65.3 box AP** vs. **56.3** for RF-DETR large and **53.2** for YOLO26l—and on **drone and overhead aerial frames**, where COCO models collapse to **3–17 AP**, the street model scores **23–25 AP** while also detecting **faces** and **license plates** for privacy blurring and **e-scooters** and **emergency vehicles** for modern traffic analytics.

---

## Architecture & Deployment: Five operations, nothing else

Every exported Mayaku model—from `0.53M pico` to `117.2M l`, detection or instance segmentation—is asserted at export time to contain **only five compute operations**:

| Operation | Allowed form |
|---|---|
| `Conv` | `1×1` and `3×3`, stride `1` or `2`, `group=1`, with bias |
| `Relu` | Standard ReLU |
| `Add` | Elementwise residual addition (same shape, fused into conv epilogues) |
| `Resize` | `2×` nearest-neighbor upsampling |
| `MaxPool` | `3×3`, stride `1` |

*(Plus `QuantizeLinear` / `DequantizeLinear` boundaries in explicit INT8 exports.)*

Training-time re-parameterized blocks (`RepConv3x3`, BatchNorm, multi-branch paths, knowledge-distillation projectors) fold algebraically into plain biased convolutions via `fuse()` before export, checked for numerical parity against PyTorch.

That single hardware constraint unlocks everything else:

- **100% INT8 convolution coverage across runtimes:** Because every weighted layer is a dense `1×1` or `3×3` convolution with `ReLU` and tied per-tensor observers, TensorRT, OpenVINO, ONNX Runtime and MCU compilers quantize the entire network cleanly without mixed-precision graph splits.
- **100% Apple Neural Engine residency at 896–960 px:** Core ML exports execute completely on the Neural Engine (both FP16 and INT8 on M4 / A17 Pro+) with zero mid-graph CPU/GPU fallbacks (`8.98 ms` E2E at `768 px` and `11.69 ms` E2E at `896 px` in Core ML INT8 on M1 Max).
- **Compact browser & edge binaries:** INT8 ONNX exports store true `int8` weights and `int32` biases—**4× smaller** on disk (e.g. `5.8 MB` instead of `21.5 MB`) and faster in `onnxruntime-web`.
- **Shipped zero-Python edge decoders (`deploy/`):** Because the graph has no custom plugins or in-graph NMS ops, Mayaku ships standalone, zero-dependency C++17, Swift and TypeScript decoders (below) for both detection and instance segmentation.

| Target | Command | Default precision | Primary hardware |
|---|---|---|---|
| **Auto** | `mayaku export auto best.pt` | Best for host | Picks TensorRT INT8, Core ML FP16, OpenVINO INT8, or ONNX FP32 |
| **TensorRT** | `mayaku export tensorrt best.pt` | `int8` *(also `fp16`, `fp32`)* | NVIDIA GPUs (Jetson to datacenter; persistent timing cache; `--raw-engine` for `trtexec` / DeepStream) |
| **OpenVINO** | `mayaku export openvino best.pt` | `int8` *(also `fp32`, `fp16`)* | Intel & AMD x86-64 CPUs, Intel iGPUs & NPUs |
| **Core ML** | `mayaku export coreml best.pt` | `fp16` *(also `int8`, `fp32`)* | Apple Silicon Macs, iPhone & iPad Neural Engine |
| **ONNX** | `mayaku export onnx best.pt` | `fp32` *(also `int8`)* | ONNX Runtime (CPU, CUDA, WebAssembly / WebGPU, MCU toolchains) |

### Deploy without Python (`deploy/`)

Production edge apps, iOS apps, and browser apps don't carry Python or PyTorch. Mayaku ships three single-file, zero-dependency reference decoders—parity-tested in CI against `mayaku.inference.decode` for both box detection (`-det`) and 233-parameter dynamic instance masks (`-seg`):

| Language | File | Runtimes & targets |
|---|---|---|
| **C++17** | [`deploy/cpp/mayaku_decode.h`](deploy/cpp/mayaku_decode.h) | TensorRT, OpenVINO C++, ONNX Runtime C++, ESP-DL / MCU INT8 runtimes |
| **Swift** | [`deploy/swift/MayakuDecode.swift`](deploy/swift/MayakuDecode.swift) | Core ML (`.mlpackage`) on iOS and macOS (`MayakuConfig.fromCoreMLModel`) |
| **TypeScript** | [`deploy/web/mayaku_decode.ts`](deploy/web/mayaku_decode.ts) | Browser `onnxruntime-web` (WASM / WebGPU) and Node.js |

Each file handles letterbox preprocessing, embedded sidecar JSON parsing, DFL box decoding, class-aware NMS, and cropped bilinear mask assembly:

```cpp
#include "mayaku_decode.h"

std::string sidecar_json;
auto engine_bytes = mayaku::read_tensorrt_engine("model.engine", &sidecar_json);
mayaku::Config cfg = mayaku::parse_sidecar_json(sidecar_json);

std::vector<float> input_nchw(3 * cfg.canvas_h * cfg.canvas_w);
mayaku::letterbox_planar_rgb(bgr_data, orig_h, orig_w, cfg.canvas_h, cfg.canvas_w, input_nchw.data());
// Run `input_nchw` on TensorRT / OpenVINO / ONNX Runtime -> `output_ptrs`
auto detections = mayaku::decode_outputs(output_ptrs, cfg, orig_h, orig_w);
```

For `trtexec`, NVIDIA DeepStream, or Triton Inference Server, pass `--raw-engine` to write a bare `.engine` binary with a `<stem>.json` sidecar next to it (`from_pretrained("model.engine")` and `mayaku::read_tensorrt_engine` read both formats automatically):

```bash
mayaku export tensorrt best.pt --raw-engine --output model.engine
```

---

## Fine-tuning benchmark (RF100-VL)

[RF100-VL](https://rf100-vl.org/) evaluates real-world transfer learning across **100 diverse datasets** (aerial, medical, industrial inspection, agriculture, documents, wildlife, sports—mostly a few hundred to a few thousand images each), fine-tuned for 100 epochs at each library's own default settings and scored by `pycocotools` (`AP@[.50:.95]`, `maxDets=100`).

On Mayaku v3 (`mayaku-n`, 5.2M, 800 px), the 5-operation high-resolution recipe already averaged **58.9 AP** across all 100 datasets—ahead of **YOLO26s** (`57.8 AP`, 9.5M), **RF-DETR nano** (`57.4 AP`, 30.5M), and **YOLO26n** (`54.8 AP`, 2.4M), with the largest lead on small objects (`33.3 AP_S` vs. `29.6` for RF-DETR nano and `28.3` for YOLO26n).

> **v4 RF100-VL benchmark in progress:** Full 100-dataset `mayaku4` (`n, s, m, l` at the `896 px` default budget, reporting both FP16 and deployed INT8 engine AP) is currently running and will replace the v3 chart and table here upon completion.

---

## Documentation & AI Coding Agents

Full documentation lives at **[emrah.fr/mayaku](https://emrah.fr/mayaku/)**.

Every `pip install mayaku` also bundles the exact version-matched markdown documentation (`llms.txt` included) and the standalone C++/Swift/TypeScript decoders inside the Python package itself, so coding agents (Claude Code, Cursor, Antigravity, Copilot) can read them offline with zero version drift:

```bash
python -c "import mayaku, os; p = os.path.dirname(mayaku.__file__); print(p + '/docs\n' + p + '/deploy')"
```

---

## License

[Apache 2.0](https://github.com/emrahnazif/mayaku/blob/main/LICENSE) for both the library and all published model weights—free for commercial and closed-source deployment without copyleft restrictions.
