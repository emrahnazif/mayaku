# Microcontrollers and edge chips

<!--
summary: Fine-tune pico, tiny and micro models for microcontrollers, AI cameras and low-power CPUs, with canvas ranges and int8 export notes.
label: Microcontrollers
keywords: mayaku, microcontroller, esp32, int8, edge, pico, tiny, micro
-->

The `pico`, `tiny` and `micro` tiers are smaller Mayaku detectors shaped for microcontrollers, AI camera sensors, budget IP camera SoCs and low-power single-board computers. They use the same five-operation deploy graph as the larger tiers, so one checkpoint exports to ONNX, OpenVINO, Core ML, TensorRT or microcontroller int8 runtimes without unsupported ops.

## Tiers and resolution ranges

Unlike `n`–`l` (four detection levels, canvas aligned to 64 px), `pico`, `tiny` and `micro` use three detection levels (strides 8, 16 and 32, canvas aligned to 32 px) and keep every channel width a multiple of 16 for 128-bit int8 SIMD execution (Xtensa PIE, ARM NEON).

| Base model | `model.tier` | Params (80 classes) | Input range | Example rectangular canvas | Target hardware |
|---|---|---:|---|---|---|
| `mayaku4-pico` | `pico` | 0.53 M | 192–320 px | 256×192 (4:3) | ESP32-S3, ESP32-P4, STM32N6, IMX500 |
| `mayaku4-tiny` | `tiny` | 0.93 M | 256–448 px | 416×224 (16:9) | ESP32-P4, RV1103/1106, Raspberry Pi Zero/4 |
| `mayaku4-micro` | `micro` | 1.98 M | 384–576 px | 640×352 (16:9) | RV1126, Raspberry Pi 5, Intel N100 |

Parameter counts are measured on the fused `for_deploy()` graph with 80 classes. All three base models are pretrained on Objects365 across their multi-scale input range and are meant to be fine-tuned on your own dataset, not run as-is on 365 classes.

## Ready-to-use person models

Two single-class person detectors fine-tuned from `mayaku4-pico` and `mayaku4-tiny` on COCO `person` (64,115 training images, evaluated on all 5,000 images of COCO `val2017`):

| Model | Params | Input size | COCO `person` AP | AP<sub>50</sub> | AP<sub>M</sub> | AP<sub>L</sub> |
|---|---:|---:|---:|---:|---:|---:|
| `mayaku4-pico-person` | 0.53 M | 256×256 | 27.9 | 47.9 | 32.6 | 56.5 |
| `mayaku4-tiny-person` | 0.93 M | 416×416 | 39.1 | 62.1 | 46.6 | 66.9 |

## Fine-tuning for a small chip

Pass `--size-budget` (or `input.canvas_hw` for an exact sensor aspect ratio) inside the tier's input range. Because these tiers have narrow channels, they work best on focused class sets (typically 1 to 15 classes such as people, faces, packages, vehicles or industrial defects) rather than 80-class general detection.

```bash
mayaku train --weights mayaku4-pico \
  --size-budget 256 \
  --annotations data/train/_annotations.coco.json --images data/train \
  --val-annotations data/valid/_annotations.coco.json --val-images data/valid
```

To lock a fixed rectangular camera aspect ratio such as 4:3 (`256×192`, `H×W` divisible by 32):

```bash
mayaku train --weights mayaku4-pico \
  --set input.canvas_hw=[192,256] \
  --annotations data/train/_annotations.coco.json --images data/train \
  --val-annotations data/valid/_annotations.coco.json --val-images data/valid
```

From Python:

```python
from mayaku import train

result = train(
    weights="mayaku4-tiny",
    overrides={"input": {"canvas_hw": [224, 416]}},
    train_annotations="data/train/_annotations.coco.json",
    train_images="data/train",
    val_annotations="data/valid/_annotations.coco.json",
    val_images="data/valid",
)
```

> **Note:** Auto-config selects AdamW with `lr = 0.01 / (4 + num_classes)` for `pico`, `tiny` and `micro`. Quantization-aware training (`model.qat: true`) stays on by default so the fine-tuned checkpoint is ready for int8 export.

## Measured microcontroller latency

Measured on a Freenove ESP32-S3-WROOM N16R8 (240 MHz Xtensa PIE SIMD, 8 MB Octal PSRAM @ 80 MHz, ESP-IDF 5.4.1, ESP-DL 3.3.15, 100% int8 `.espdl` exported via `esp-ppq`, zero CPU fallback ops):

| Tier | Input size | Int8 inference | FPS | SRAM / PSRAM |
|---|---|---:|---:|---|
| `tiny` (`0.93 M`) | 256×192 | 206.2 ms | 4.85 | 57 KB / 1,282 KB |

See [Export](/docs/deployment/export.md) for exporting trained checkpoints to ONNX, OpenVINO, Core ML and TensorRT.
