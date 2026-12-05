# Evaluate a model: COCO metrics and accuracy

<!--
summary: Score a checkpoint or exported file on a labeled split, what every metric key means, and how to see per-class results, the confusion matrix and every mistake.
label: Evaluation
keywords: mayaku, evaluation, coco metrics, mean average precision, pycocotools, per-class ap, confusion matrix, false positives, error analysis
-->

`mayaku.evaluate` (command line: `mayaku eval`) scores a trained model on a labeled split. Detectors get COCO metrics computed by pycocotools. Classifiers get top-1 and top-5 accuracy.

```python
from mayaku import evaluate

metrics = evaluate("runs/mayaku-n-det/train/best.pt",
                   annotations="data/test/_annotations.coco.json", images="data/test")
print(metrics["AP"], metrics["AP50"])
```

```bash
mayaku eval runs/mayaku-n-det/train/best.pt \
  --annotations data/test/_annotations.coco.json --images data/test --output results/
```

## What can be evaluated

The first argument is anything [`from_pretrained`](/docs/deployment/prediction.md) loads: a checkpoint, a hosted model name, or an **exported file** (`.onnx`, `.mlpackage`, `.xml`, `.engine`). An exported file is scored in its own runtime and precision, so you measure exactly what you deploy. Comparing a checkpoint against its int8 export, for example, shows the real accuracy cost of quantization:

```bash
mayaku eval best.pt     --annotations data/test/_annotations.coco.json --images data/test
mayaku eval model.onnx  --annotations data/test/_annotations.coco.json --images data/test
```

The model is scored with its recorded post-processing, which by default uses a score threshold of 0.001, not the prediction default of 0.4 (see [Prediction](/docs/deployment/prediction.md#the-score-threshold)). This is the standard way to compute COCO AP.

## Arguments

| Argument | CLI | Meaning |
|---|---|---|
| `weights` | positional `WEIGHTS` | The model to score. |
| `annotations` | `--annotations` | COCO JSON of the split. Required for detectors. Leave it out for classifiers. |
| `images` | `--images` | Image directory, or the class-folder root for a classifier. |
| `output_dir` | `--output` | If given, `metrics.json` is written there (and `details.json` with `details`). |
| `device` | `--device` | `auto`, `cuda`, `mps` or `cpu`. |
| `log` | none | Function that receives progress lines. Default `print`. |
| `details` | `--details` | Add per-class metrics, the confusion matrix and the list of mistakes. See [Per-class results and mistakes](#per-class-results-and-mistakes). |

The split must have the same number of categories as the model has classes. Otherwise evaluation stops with `the model has N classes and <file> has M`.

`evaluate` returns the metrics as a flat dict. The command line prints them as JSON.

## Detection metrics

Every detector, oriented-box model, segmentation model and keypoint model reports these box metrics. Values are fractions from 0 to 1.

| Key | Meaning |
|---|---|
| `AP` | Average precision over IoU thresholds 0.50 to 0.95 in steps of 0.05 (COCO AP@[.50:.95]). The main number. |
| `AP50` | AP at IoU 0.50 (the PASCAL VOC metric) |
| `AP75` | AP at IoU 0.75 (strict localization) |
| `AP-S` | AP on small objects: area under 32×32 pixels |
| `AP-M` | AP on medium objects: 32×32 to 96×96 pixels |
| `AP-L` | AP on large objects: over 96×96 pixels |
| `AR1`, `AR10`, `AR100` | Average recall with at most 1, 10 or 100 detections per image |
| `AR-S`, `AR-M`, `AR-L` | Average recall (100 detections) by object size |

**`-1.0` means "not applicable"**: the split has no ground-truth objects of that size. It does not mean the model scored below zero.

Object sizes come from the annotation's `area` field when it has one, otherwise from the box. They are measured in the original image's pixels, as pycocotools does.

For [oriented-box models](/docs/more-tasks/oriented-boxes.md), the same keys are computed with the IoU between **rotated** boxes.

### Segmentation metrics

[Segmentation models](/docs/more-tasks/segmentation.md) also report the same twelve metrics computed on masks, prefixed `segm_`: `segm_AP`, `segm_AP50`, `segm_AP75`, `segm_AP-S`, `segm_AP-M`, `segm_AP-L`, `segm_AR1`, `segm_AR10`, `segm_AR100`, `segm_AR-S`, `segm_AR-M`, `segm_AR-L`.

### Keypoint metrics

[Keypoint models](/docs/more-tasks/keypoints.md) also report COCO keypoint metrics, which use OKS (object keypoint similarity) in place of IoU, prefixed `kpt_`:

| Key | Meaning |
|---|---|
| `kpt_AP` | AP over OKS thresholds 0.50 to 0.95 |
| `kpt_AP50`, `kpt_AP75` | AP at OKS 0.50 and 0.75 |
| `kpt_AP-M`, `kpt_AP-L` | AP on medium and large objects. COCO keypoint evaluation has no small bucket. |
| `kpt_AR`, `kpt_AR50`, `kpt_AR75`, `kpt_AR-M`, `kpt_AR-L` | The matching recall values |

In a file with several categories, keypoint AP is computed only over the categories whose `keypoints` name list has `K` entries. If no category lists names, all categories are scored.

## Classification metrics

For a [classifier](/docs/more-tasks/classification.md), pass the class-folder root as `images` with no annotations:

```bash
mayaku eval runs/cls/train/best.pt --images data/test
```

| Key | Meaning |
|---|---|
| `top1` | Fraction of images whose most likely class is correct |
| `top5` | Fraction of images whose correct class is among the five most likely. With five classes or fewer, this is always 1.0. |

## Per-class results and mistakes

One AP number hides which classes fail and why. `details=True` adds three things to the result, computed in the same pass:

```python
from mayaku import evaluate

m = evaluate("runs/mayaku-n-det/train/best.pt", details=True, output_dir="results",
             annotations="data/test/_annotations.coco.json", images="data/test")

for name, c in m["classes"].items():
    print(f"{name:12} AP {c['AP']:.3f}  precision {c['precision']:.2f}  recall {c['recall']:.2f}")

worst = m["errors"][:20]          # the most confident mistakes first
```

```bash
mayaku eval best.pt --annotations data/test/_annotations.coco.json --images data/test \
  --details --output results/
```

| Key | What it holds |
|---|---|
| `classes` | One entry per class name: `AP`, `AP50`, `AP75` (plus `segm_*` / `kpt_*` AP for those heads), and `precision`, `recall`, `f1`, `gt`, `tp`, `fp`, `fn`. |
| `confusion` | `{"labels": [...], "matrix": [[...]]}`: rows are the true class, columns the predicted class, with `background` as the last label. |
| `errors` | One record per mistake (below). |
| `details_conf` | The score threshold the counts, the matrix and the errors are measured at. |

`metrics.json` keeps only the flat metrics. With `output_dir`, the details go to `details.json` next to it. The command line prints the metrics and `classes`, and writes the error list and the confusion matrix only to `details.json`.

### Measured as the model predicts

The AP values come from the usual COCO evaluation. The counts, the matrix and the errors describe what the model actually outputs: detections at its own [prediction threshold](/docs/deployment/prediction.md#the-score-threshold) (the one `operating=True` picks, when you pass it), after its prediction NMS, with one class per box. Each detection is matched to at most one object at IoU 0.5.

A class with no objects in the split has `None` for its AP and recall. A class the model never predicts has `None` for its precision.

### The confusion matrix

Every object counts once in its row, every detection once in its column. A found object adds 1 on the diagonal. A missed object adds 1 in the `background` column. A detection of nothing adds 1 in the `background` row. An object found under the wrong class adds 1 in the cell of its true row and predicted column. Those are the only off-diagonal cells outside `background`.

### The errors

Each record is:

```python
{"image_id": 42, "kind": "background", "class": None, "predicted_class": "dog",
 "score": 0.91, "box": [x, y, w, h], "gt_box": None, "ann_id": None, "iou": None}
```

`image_id` and `ann_id` are the ids in your COCO JSON. Boxes are COCO `[x, y, width, height]` in original image pixels: `box` is the detection and `gt_box` the object it is about. `kind` follows the error types of [TIDE](https://dbolya.github.io/tide/):

| `kind` | Meaning |
|---|---|
| `background` | A detection that fits none of the kinds below, usually one on nothing at all. Often a **missing label** in the data, not a model mistake: the most confident ones are worth checking first. |
| `wrong_class` | A detection on an object (IoU 0.5 or more) of another class. |
| `localization` | A detection of the right class whose box is off: IoU from 0.1 to 0.5 with its object. |
| `duplicate` | A second detection on an object already found. |
| `missed` | An object no detection found. `box`, `score` and `predicted_class` are `None`. |

The list starts with the detection errors, highest score first, then the missed objects, largest first. A missed object that a wrong-class or badly placed detection already covers is reported once, under that detection.

For a classifier, `details=True` gives per-class `precision`, `recall`, `f1`, `gt`, `tp`, `fp` and `fn`, the confusion matrix (no background), and one `wrong_class` record per misclassified image, with `file` in place of `image_id`.

Oriented-box models are not supported by `details` yet.

## Evaluation during training

When you pass a validation split to `train`, the model is evaluated after every epoch with the same metrics, plus per-class AP, AP50 and AP75 under `classes`. Results go to `train/log.jsonl`, the best epoch to `train/best.json`, and the final evaluation of `best.pt` to `eval/metrics.json`. See [Training](/docs/data-and-training/training.md#validation).
