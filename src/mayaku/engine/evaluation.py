"""COCO metrics for a model on a dataset.

Detections come from `mayaku.inference.decode`, the same host decode a
deployment runs, so evaluation measures exactly what ships. `coco_ap` is
measurement only and deliberately delegates to `pycocotools`, so a
disagreement is never ambiguous between the model and the ruler. AP-S / AP-M
/ AP-L come out of the same call and are always reported alongside AP.
"""

import contextlib
import functools
import io
import types
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from mayaku.data.batch import batch_to, collate
from mayaku.inference.decode import DEPLOY, decode, predict_decode
from mayaku.model import kpt as kptlib
from mayaku.model import obb as obblib

# The order pycocotools returns its twelve numbers in. A size bucket with no
# ground-truth objects comes back as -1, meaning not applicable, not zero.
STATS = ("AP", "AP50", "AP75", "AP-S", "AP-M", "AP-L",
         "AR1", "AR10", "AR100", "AR-S", "AR-M", "AR-L")
# keypoint eval has no small bucket and returns ten numbers
KPT_STATS = ("AP", "AP50", "AP75", "AP-M", "AP-L",
             "AR", "AR50", "AR75", "AR-M", "AR-L")


# a classifier's scores: top-1 and top-5 accuracy
CLS_STATS = ("top1", "top5")

# The prediction score threshold `operating_point` picks: the grid value
# with the best validation F1. On the 100 RF100-VL datasets it gave up 0.006
# test F1 against each test split's best threshold (a fixed 0.4: 0.008),
# and validation splits of 100-500 objects still beat 0.4.
OPERATING_GRID = tuple(round(0.1 + 0.05 * i, 2) for i in range(13))   # 0.1 .. 0.7
OPERATING_MIN_GT = 50


def to_coco(det, image_id, cat_ids):
    """One image's `Detections` -> COCO bbox result records: xywh, and the
    dense class index mapped back to the annotation file's category id."""
    box = det.boxes.clone()
    box[:, 2:] -= box[:, :2]
    # oriented: each record also carries its xywhr
    rb = det.rboxes.tolist() if det.rboxes is not None else [None] * len(det)
    return [{"image_id": image_id, "category_id": cat_ids[int(c)], "bbox": b, "score": s,
             **({} if r is None else {"rbox": r})}
            for b, s, c, r in zip(box.tolist(), det.scores.tolist(), det.labels.tolist(), rb,
                                  strict=True)]


def rle(mask):
    """An (h, w) bool mask -> COCO run-length encoding, JSON-ready."""
    from pycocotools import mask as maskutil
    r = maskutil.encode(np.asfortranarray(mask.numpy()))
    r["counts"] = r["counts"].decode("ascii")
    return r


def rle_crops(masks, rects, shapes):
    """Masks that are False outside a rectangle each -> COCO RLEs of their
    whole frames: masks (n, H, W) bool, mask k at the top-left of its rect
    k = [y0, y1, x0, x1] in a frame of shapes[k] = (h, w) pixels (a host
    sequence; `mayaku.model.mask.box_masks`'s chunks), not on MPS, whose
    int64 sort is wrong above 2**24 (`decode` hands CPU tensors there).

    COCO's runs are column-major. A run boundary falls at pixel p where p
    differs from p - 1 (and at pixel 0 when it is set); outside the
    rectangle every pixel is False, so the boundaries are the crop's own
    column transitions with a False row above and below it, shifted to the
    frame. They are found where the masks live and only the change points
    cross to the host. Where a column ends set at the frame's bottom row and
    the next starts set at the top, that pixel pair is one run: the end of
    one and the start of the other land on the same pixel and cancel."""
    from pycocotools import mask as maskutil

    n = len(masks)
    hw = np.array([h * w for h, w in shapes], np.int64).reshape(n)
    span = int(hw.max()) + 1 if n else 1
    dev = masks.device
    pad = F.pad(masks.to(torch.uint8), (0, 0, 1, 1))
    k, r, c = (pad[:, 1:] != pad[:, :-1]).nonzero(as_tuple=True)
    frame_h = torch.tensor([h for h, _ in shapes], device=dev, dtype=torch.long)
    pos = (rects[k, 2] + c) * frame_h[k] + rects[k, 0] + r
    key = (k * span + pos).sort().values
    twin = key[1:] == key[:-1]
    drop = torch.zeros_like(key, dtype=torch.bool)    # F.pad would fail on an empty `twin`
    drop[1:] |= twin
    drop[:-1] |= twin
    row, pos = np.divmod(key[~drop].cpu().numpy(), span)
    keep = pos < hw[row]                              # a boundary at the frame's end is no boundary
    row, pos = row[keep], pos[keep]
    # every mask's counts in one pass: its boundaries between a 0 and its
    # frame's size, differenced, then sliced out per mask
    cnt = np.bincount(row, minlength=n)
    seq = np.empty(len(pos) + 2 * n, np.int64)
    seq[np.arange(len(pos)) + 2 * row + 1] = pos
    head = np.concatenate(([0], np.cumsum(cnt + 2)[:-1]))
    seq[head], seq[head + cnt + 1] = 0, hw
    diffs = np.diff(seq).tolist()
    out = [None] * n
    by_shape = {}
    for i, hw_ in enumerate(map(tuple, shapes)):
        by_shape.setdefault(hw_, []).append(i)
    for (h, w), ids in by_shape.items():      # one compression call per frame size
        rles = maskutil.frPyObjects([{"size": [h, w], "counts": diffs[head[i]:head[i] + cnt[i] + 1]}
                                     for i in ids], h, w)
        for i, r in zip(ids, rles, strict=True):
            r["counts"] = r["counts"].decode("ascii")
            out[i] = r
    return out


def to_coco_segm(det, image_id, cat_ids):
    """One image's `Detections` with masks -> COCO segm result records (RLE)."""
    return [{"image_id": image_id, "category_id": cat_ids[int(det.labels[k])],
             "segmentation": m if isinstance(m := det.masks[k], dict) else rle(m),
             "score": float(det.scores[k])}
            for k in range(len(det))]


def to_coco_kpt(det, image_id, cat_ids):
    """One image's `Detections` with keypoints -> COCO keypoint result records."""
    return [{"image_id": image_id, "category_id": cat_ids[int(det.labels[k])],
             "keypoints": det.keypoints[k].reshape(-1).tolist(), "score": float(det.scores[k])}
            for k in range(len(det))]


def _gt_rbox(ann):
    """A ground-truth annotation's oriented box, fitted to its polygon (or
    its box where it has none) once, by the same `obb.from_points` the
    training targets use."""
    if "rbox" not in ann:
        from mayaku.data.polygons import Polys

        x, y, w, h = ann["bbox"]
        parts = Polys.from_coco([ann.get("segmentation")]).parts(0)
        ann["rbox"] = obblib.from_points([obblib.outline(parts, (x, y, x + w, y + h))])[0].tolist()
    return ann["rbox"]


@functools.cache
def coco_api():
    """The COCO API, resolved once: ``.COCO`` and ``.COCOeval`` from
    faster-coco-eval when installed -- the same numbers as pycocotools to the
    last digit, its per-image matching and accumulation in C++, several
    times faster on large splits -- else from pycocotools."""
    try:
        from faster_coco_eval import COCO
        from faster_coco_eval import COCOeval_faster as COCOeval
    except ImportError:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    return types.SimpleNamespace(COCO=COCO, COCOeval=COCOeval)


def rotated_eval(gt, dt):
    """COCOeval with the exact IoU of oriented boxes (`obb.rotated_iou`) in
    place of the axis-aligned one; matching, area ranges and the AP / AR
    summaries are COCO's own. Crowd regions are matched as ordinary
    objects."""

    class RotatedEval(coco_api().COCOeval):
        def instances(self, imgId, catId):
            p = self.params
            cats = [catId] if p.useCats else p.catIds
            if hasattr(self, "gt_dataset"):     # faster-coco-eval's C++ index
                return (self.gt_dataset.get_instances([imgId], cats, bool(p.useCats))[0][0],
                        self.dt_dataset.get_instances([imgId], cats, bool(p.useCats))[0][0])
            return ([a for c in cats for a in self._gts[imgId, c]],
                    [a for c in cats for a in self._dts[imgId, c]])

        def computeIoU(self, imgId, catId):
            p = self.params
            g, d = self.instances(imgId, catId)
            if not g or not d:
                return []
            order = np.argsort([-a["score"] for a in d], kind="mergesort")
            d = [d[i] for i in order[:p.maxDets[-1]]]
            return obblib.rotated_iou(torch.tensor([a["rbox"] for a in d]),
                                      torch.tensor([_gt_rbox(a) for a in g])).numpy()

    return RotatedEval(gt, dt, "bbox")


@functools.cache
def ground_truth(ann_path):
    """The parsed annotations, once per path. Large annotation files cost
    seconds to parse and index and the trainer evaluates every epoch; they
    are read-only, so one parse serves the whole run."""
    with contextlib.redirect_stdout(io.StringIO()):
        return coco_api().COCO(ann_path)


@functools.cache
def has_masks(ann_path):
    """Whether any annotation in the file carries a segmentation; box-only
    data (RF100-VL writes ``"segmentation": []``) has no mask AP to score."""
    return any(a.get("segmentation") for a in ground_truth(ann_path).dataset["annotations"])


def coco_ap(ann_path, results, iou_type="bbox", k=0, names=None):
    """COCO metrics for a list of result records; `iou_type` is bbox, segm or
    keypoints (with `k` keypoints per instance). Keypoints report ten
    numbers, not twelve. Box records
    that carry an "rbox" are oriented boxes, scored by their exact rotated
    IoU against the ground truth's polygons (`rotated_eval`). With `names`
    (class names in dense class order) the result also holds "classes":
    ``{name: {"AP", "AP50", "AP75"}}`` from the same evaluation, None for a
    class with no ground truth in the split."""
    stats = KPT_STATS if iou_type == "keypoints" else STATS
    if not results:
        out: dict = dict.fromkeys(stats, 0.0)
        if names is not None:
            out["classes"] = {n: dict.fromkeys(CLASS_AP, 0.0) for n in names}
        return out
    gt = ground_truth(ann_path)
    rotated = iou_type == "bbox" and "rbox" in results[0]
    with contextlib.redirect_stdout(io.StringIO()):
        e = (rotated_eval if rotated else lambda g, d: coco_api().COCOeval(g, d, iou_type))(gt, gt.loadRes(results))
        if iou_type == "keypoints":
            # COCOeval defaults its OKS sigmas to the 17 COCO person
            # keypoints; a model with a different K needs its own, the same
            # table the loss uses
            e.params.kpt_oks_sigmas = kptlib.sigmas(k).numpy()
            # only the categories that carry keypoints are scored: in a
            # multi-class file the others have no keypoint fields at all
            e.params.catIds = [c["id"] for c in gt.dataset["categories"]
                               if len(c.get("keypoints", ())) == k] or e.params.catIds
        e.evaluate()
        e.accumulate()
        e.summarize()
    # faster-coco-eval keeps extra numbers after COCO's own
    out = dict(zip(stats, [float(v) for v in e.stats[:len(stats)]], strict=True))
    if names is not None:
        out["classes"] = class_ap(e, dict(zip(sorted(gt.getCatIds()), names, strict=True)))
    return out


# what `class_ap` reports per class: AP over every IoU threshold, then at 0.5 and 0.75
CLASS_AP = ("AP", "AP50", "AP75")


def class_ap(e, names):
    """Per-class AP, AP50 and AP75 out of an accumulated COCOeval, keyed by
    the class names `names` gives for its category ids: its precision array
    is (IoU thresholds, recall points, classes, area ranges, max
    detections); the "all" area range at the largest max-detections setting
    is what the summary AP averages. A class the evaluation left out
    (keypoints score only the classes that carry them) is absent, one
    without ground truth in the split None."""
    prec = np.asarray(e.eval["precision"])
    thr = np.asarray(e.params.iouThrs)
    pick = dict(zip(CLASS_AP, (slice(None), np.isclose(thr, 0.5), np.isclose(thr, 0.75)),
                    strict=True))

    def mean(p):
        p = p[p > -1]
        return float(p.mean()) if p.size else None

    return {names[c]: {k: mean(prec[t, :, j, 0, -1]) for k, t in pick.items()}
            for j, c in enumerate(e.params.catIds)}


def _xyxy(boxes):
    """COCO [x, y, w, h] lists -> an (n, 4) xyxy float tensor."""
    from torchvision.ops import box_convert

    return box_convert(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), "xywh", "xyxy")


def _prediction_view(ann_path, predicted, lo):
    """Every image of `ann_path` as a prediction sees it: the box records of
    the model's prediction decode (`Runner._eval_and_predict`) scoring >=
    `lo`, highest score first, against the image's objects, crowd regions
    left out. Yields ``(image_id, objects, records, scores, classes, iou,
    object_classes)``: classes dense, `iou` (records, objects)."""
    from torchvision.ops import box_iou

    gt = ground_truth(ann_path)
    index = {c: i for i, c in enumerate(sorted(gt.getCatIds()))}
    dets: dict[int, list] = {}
    for r in predicted:
        if r["score"] >= lo:
            dets.setdefault(r["image_id"], []).append(r)
    for img_id in gt.imgs:
        g = [a for a in gt.imgToAnns[img_id] if not a.get("iscrowd", 0)]
        rows = sorted(dets.get(img_id, []), key=lambda r: -r["score"])
        yield (img_id, g, rows, np.array([r["score"] for r in rows], np.float32),
               np.array([index[r["category_id"]] for r in rows], np.int64),
               box_iou(_xyxy([r["bbox"] for r in rows]), _xyxy([a["bbox"] for a in g])).numpy(),
               np.array([index[a["category_id"]] for a in g], np.int64))


def _take(u, want, lo, label, taken, kind, obj):
    """One greedy matching pass: each detection still unlabelled in `kind`,
    in score order, takes the free object (`taken` < 0) it overlaps most
    among `want` at IoU >= `lo`, recording `label`, the object in `obj` and
    itself in `taken`."""
    for j in range(len(kind)):
        if kind[j] is not None:
            continue
        row = np.where((taken < 0) & want[j], u[j], -1.0)
        if row.size and row.max() >= lo:
            k = int(row.argmax())
            taken[k], kind[j], obj[j] = j, label, k


def _match(u, want, lo=0.5):
    """`_take` from a clean slate: ``(taken, kind, obj)`` after one pass."""
    taken, kind, obj = np.full(u.shape[1], -1), [None] * len(u), [-1] * len(u)
    _take(u, want, lo, "tp", taken, kind, obj)
    return taken, kind, obj


def operating_point(ann_path, predicted):
    """The prediction score threshold for `ann_path`, as ``{"predict_conf",
    "predict_precision", "predict_recall", "predict_f1"}``, or None when the
    split has fewer than `OPERATING_MIN_GT` objects.

    `predicted` are the box records of the model's prediction decode down to
    the grid's lowest threshold, so one pass gives precision and recall at
    every threshold: per image, each detection in score order matches the
    unmatched same-class object it overlaps most at IoU >= 0.5 or counts as
    false. Greedy in score order, a detection's match never depends on the
    lower-scoring ones a threshold drops. Crowd regions are left out. The
    pick is the `OPERATING_GRID` value with the best F1, the higher one on a
    tie."""
    gt = ground_truth(ann_path)
    n_gt = sum(not a.get("iscrowd", 0) for i in gt.imgs for a in gt.imgToAnns[i])
    if n_gt < OPERATING_MIN_GT:
        return None
    scores, hits = [], []
    for _, _, _, sc, cat, u, gcls in _prediction_view(ann_path, predicted, OPERATING_GRID[0]):
        _, kind, _ = _match(u, cat[:, None] == gcls[None])
        hits += [k == "tp" for k in kind]
        scores.append(sc)
    s = np.concatenate(scores) if scores else np.zeros(0, np.float32)
    order = np.argsort(-s, kind="stable")
    s, tp = s[order], np.cumsum(np.asarray(hits, bool)[order])
    curve = []
    for t in OPERATING_GRID:
        n = int(np.searchsorted(-s, -t, side="right"))     # detections scoring >= t
        p, r = (tp[n - 1] / n, tp[n - 1] / n_gt) if n else (1.0, 0.0)
        curve.append((t, float(p), float(r), 2 * p * r / (p + r) if p + r else 0.0))
    t, p, r, f = max(curve, key=lambda c: (c[3], c[0]))
    return {"predict_conf": t, "predict_precision": p, "predict_recall": r, "predict_f1": float(f)}


# `error_analysis`: below this IoU with every object a false detection is
# background; between it and 0.5 with an object of its class it is a
# localization error (TIDE's background threshold, Bolya et al. 2020)
BACKGROUND_IOU = 0.1


def error_analysis(ann_path, predicted, names, conf):
    """What a model gets right and wrong at its prediction threshold: the
    box records of its prediction decode on `ann_path` scoring >= `conf`
    (`_prediction_view`). `names` are the class names in dense class
    order.

    Matching is one-to-one at IoU 0.5, in three passes per image, each
    greedy in score order over what the previous left: a detection on an
    object of its class is a true positive; a detection on an object of
    another class is a "wrong_class" error and takes that object; a
    detection overlapping an object of its class at IoU >=
    `BACKGROUND_IOU` is a "localization" error and takes it. What is left:
    a detection on an object already taken is a "duplicate" (or
    "wrong_class", the object being another class), any other is
    "background"; an object nobody took is "missed".

    Returns ``{"classes": {name: {precision, recall, f1, gt, tp, fp, fn}},
    "confusion": {"labels", "matrix"}, "errors": [...]}``. The matrix rows
    are the true class and its columns the predicted one, with "background"
    last: every object counts once in its row and every detection once in
    its column, so only "wrong_class" pairs leave the diagonal and the
    background column. Errors carry the split's own ``image_id`` and
    ``ann_id`` and COCO ``[x, y, w, h]`` boxes; detection errors come first,
    highest score first, then missed objects, largest first."""
    nc = len(names)
    matrix = np.zeros((nc + 1, nc + 1), np.int64)
    errors: list[dict] = []
    for img_id, g, rows, sc, cat, u, gcls in _prediction_view(ann_path, predicted, conf):
        same = cat[:, None] == gcls[None]
        taken, kind, obj = _match(u, same)
        _take(u, ~same, 0.5, "wrong_class", taken, kind, obj)
        _take(u, same, BACKGROUND_IOU, "localization", taken, kind, obj)
        for j, r in enumerate(rows):
            if kind[j] is None:          # on an object already taken, or on nothing
                row = np.where(taken >= 0, u[j], -1.0)
                if row.size and row.max() >= 0.5:
                    obj[j] = int(row.argmax())
                    kind[j] = "duplicate" if same[j, obj[j]] else "wrong_class"
                else:
                    kind[j] = "background"
            k = obj[j]
            # an object and the detection that found it, right class or wrong, pair up
            paired = k >= 0 and taken[k] == j and kind[j] in ("tp", "wrong_class")
            matrix[gcls[k] if paired else nc, cat[j]] += 1
            if kind[j] != "tp":
                a = g[k] if k >= 0 else None
                errors.append(_error(img_id, kind[j], a, names, gcls[k],
                                     predicted_class=names[cat[j]],
                                     score=round(float(sc[j]), 4),
                                     box=[round(v, 2) for v in r["bbox"]],
                                     iou=None if a is None else round(float(u[j, k]), 4)))
        for k, a in enumerate(g):
            j = taken[k]
            if j < 0:
                errors.append(_error(img_id, "missed", a, names, gcls[k]))
            if j < 0 or kind[j] == "localization":
                matrix[gcls[k], nc] += 1
    errors.sort(key=lambda e: (0, -e["score"]) if e["kind"] != "missed"
                else (1, -e["gt_box"][2] * e["gt_box"][3]))
    return {"classes": _class_counts(matrix, names),
            "confusion": {"labels": [*names, "background"], "matrix": matrix.tolist()},
            "errors": errors}


def _error(image_id, kind, obj, names, obj_class, **detection):
    """One `error_analysis` record: the object it is about (None for a
    detection on nothing) and the detection's fields (none for a miss)."""
    return {"image_id": image_id, "kind": kind,
            "class": None if obj is None else names[obj_class],
            "predicted_class": None, "score": None, "box": None,
            "gt_box": None if obj is None else obj["bbox"],
            "ann_id": None if obj is None else obj["id"],
            "iou": None, **detection}


def _class_counts(matrix, names):
    """Per-class precision, recall, F1 and counts from a confusion matrix
    (rows the true class, columns the predicted one; a background row and
    column past the classes count as misses and false detections). None
    where a ratio has nothing to divide by."""
    m = np.asarray(matrix)
    tp, n_gt, n_pred = np.diag(m).tolist(), m.sum(1).tolist(), m.sum(0).tolist()
    return {n: {"precision": tp[i] / n_pred[i] if n_pred[i] else None,
                "recall": tp[i] / n_gt[i] if n_gt[i] else None,
                "f1": 2 * tp[i] / (n_gt[i] + n_pred[i]) if n_gt[i] + n_pred[i] else None,
                "gt": n_gt[i], "tp": tp[i], "fp": n_pred[i] - tp[i], "fn": n_gt[i] - tp[i]}
            for i, n in enumerate(names)}


def score(ann_path, detections, cat_ids, seg=False, kpt=0, kpt_ann_path=None, names=None):
    """COCO metrics for `(image_id, Detections)` pairs: box AP, plus mask AP
    under "segm_" and keypoint AP under "kpt_" when the model has those heads
    (mask AP only when the ground truth has masks).
    Keypoints are scored against `kpt_ann_path` when the file is separate.
    Oriented boxes (detections with `rboxes`) are scored by their rotated
    IoU. `names` (class names in dense order) adds "classes", per-class AP
    for each head scored (`class_ap`)."""
    seg = seg and has_masks(ann_path)
    results, segm, kpts = [], [], []
    for image_id, det in detections:
        results += to_coco(det, image_id, cat_ids)
        if seg:
            segm += to_coco_segm(det, image_id, cat_ids)
        if kpt:
            kpts += to_coco_kpt(det, image_id, cat_ids)
    heads = [("", ann_path, results, "bbox", 0)]
    if seg:
        heads.append(("segm_", ann_path, segm, "segm", 0))
    if kpt:
        heads.append(("kpt_", kpt_ann_path or ann_path, kpts, "keypoints", kpt))
    out: dict = {}
    classes: dict = {}
    for prefix, path, recs, iou_type, k in heads:
        m = coco_ap(path, recs, iou_type, k=k, names=names)
        _merge(classes, m.pop("classes", {}), prefix)
        out.update({prefix + key: v for key, v in m.items()})
    if classes:
        out["classes"] = classes
    return out


def _merge(classes, more, prefix):
    """Per-class numbers of another head (or the error counts) into `classes`."""
    for n, v in more.items():
        classes.setdefault(n, {}).update({prefix + k: x for k, x in v.items()})


def accuracy(probs, labels):
    """(n, nc) scores and (n,) labels -> {"top1", "top5"} accuracy."""
    top = probs.topk(min(5, probs.shape[1]), 1).indices
    hit = top == labels[:, None]
    return {"top1": float(hit[:, 0].float().mean()), "top5": float(hit.any(1).float().mean())}


def classifier_details(probs, labels, names, files):
    """A classifier's per-class precision, recall and F1, its confusion
    matrix (rows the true class, columns the top-1 prediction) and the
    misclassified images, most confident first."""
    pred = probs.argmax(1)
    labels = labels.long()
    matrix = torch.zeros(len(names), len(names), dtype=torch.int64)
    matrix.index_put_((labels, pred), torch.ones(len(pred), dtype=torch.int64), accumulate=True)
    wrong = (pred != labels).nonzero().flatten()
    conf = probs.gather(1, pred[:, None]).squeeze(1)
    errors = [{"file": str(files[i]), "kind": "wrong_class", "class": names[t],
               "predicted_class": names[p], "score": round(c, 4)}
              for i, t, p, c in zip(wrong.tolist(), labels[wrong].tolist(), pred[wrong].tolist(),
                                    conf[wrong].tolist(), strict=True)]
    errors.sort(key=lambda e: -e["score"])
    return {"classes": _class_counts(matrix.numpy(), names),
            "confusion": {"labels": list(names), "matrix": matrix.tolist()},
            "errors": errors}


@torch.no_grad()
def evaluate_classifier(model, dataset, device="cpu", batch=16, workers=0):
    """Top-1 / top-5 accuracy of a classifier on a class-folder split
    (`mayaku.data.folder.FolderDataset`)."""
    from torch.utils.data import DataLoader

    from mayaku.model.classify import logits

    assert model.nc == dataset.nc, (model.nc, dataset.nc)
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers,
                        collate_fn=collate, pin_memory=device.startswith("cuda"))
    was_training = model.training
    model.eval()
    probs, labels = [], []
    try:
        for imgs, targets, _, _ in loader:
            probs.append(logits(model(batch_to(imgs, device))).softmax(1).cpu())
            labels.append(targets[:, 1].long())
    finally:
        model.train(was_training)
    return accuracy(torch.cat(probs), torch.cat(labels))


@torch.no_grad()
def evaluate(model, dataset, device="cpu", batch=16, workers=0, d=DEPLOY):
    """Run a model over a dataset and return the COCO metrics.

    The class count and `reg_max` come from the model, because the model is
    what fixed the head's channel split. The dataset is asserted against it,
    so a head and an annotation file that disagree fail here instead of
    decoding plausible nonsense.
    """
    from torch.utils.data import DataLoader

    if model.task == "classify":
        return evaluate_classifier(model, dataset, device, batch, workers)
    assert model.nc == dataset.nc, (model.nc, dataset.nc)
    loader = DataLoader(dataset, batch_size=batch, shuffle=False,
                        num_workers=workers, collate_fn=collate,
                        pin_memory=device.startswith("cuda"))
    was_training = model.training
    model.eval()
    seg, kpt, obb = model.cfg.seg, model.cfg.kpt, model.cfg.obb

    def detections():
        for imgs, _, metas, _ in loader:
            preds = model(batch_to(imgs, device))
            # masks RLE-encoded chunk by chunk: never a whole image's at once
            dets = decode(preds, metas, model.nc, model.cfg.reg_max, seg, kpt, d,
                          encode_mask=rle_crops if seg else None, obb=obb,
                          strides=model.cfg.strides)
            yield from ((meta["id"], det) for meta, det in zip(metas, dets, strict=True))

    try:
        return score(dataset.ann_path, detections(), dataset.cat_ids, seg, kpt,
                     dataset.kpt_ann_path, names=dataset.class_names)
    finally:
        model.train(was_training)


def evaluate_runner(runner, images, annotations, batch=16, log=None,
                    operating=False, details=False) -> dict[str, Any]:
    """COCO metrics for a deployed detector -- a `mayaku.inference.Runner`,
    so a checkpoint and its exported artifacts score through their own
    preprocessing, graph and precision -- on the split `annotations` /
    `images`. `log` receives a progress line every 100 batches.

    `operating` and `details` read what a prediction returns, decoded from
    the same forward pass (`Runner._eval_and_predict`): `operating` adds the
    prediction threshold `operating_point` picks (axis-aligned boxes only);
    `details` adds per-class AP and `error_analysis` at that threshold, else
    at the model's own, as "details_conf", its counts joining "classes"."""
    import os

    ann = str(annotations)
    gt = ground_truth(ann)             # the index scoring reads, parsed once
    cat_ids = sorted(gt.getCatIds())   # dense class order, as `load_coco` has it
    if len(runner.class_names) != len(cat_ids):
        raise ValueError(f"the model has {len(runner.class_names)} classes and "
                         f"{annotations} has {len(cat_ids)}")
    obb = bool(runner.sidecar.get("obb"))
    if details and obb:
        raise ValueError("details cover axis-aligned boxes; oriented boxes are not supported yet")
    ids = list(gt.imgs)
    files = [os.path.join(images, gt.imgs[i]["file_name"]) for i in ids]
    kp = runner.sidecar["keypoints"]
    predict = predict_decode(runner.sidecar)
    operating = operating and not obb
    # what a prediction returns, down to the lowest threshold that is read
    floor = min(OPERATING_GRID[0], predict.conf) if operating else predict.conf
    predicted: list[dict] = []

    def detections():
        for i in range(0, len(files), batch):
            if log and i and i % (100 * batch) == 0:
                log("eval %d/%d" % (i, len(files)))
            chunk, chunk_ids = files[i:i + batch], ids[i:i + batch]
            if not (operating or details):
                yield from zip(chunk_ids, runner.batch(chunk, encode_mask=rle_crops,
                                                       decode="eval"), strict=True)
                continue
            for image_id, (ev, pr) in zip(chunk_ids, runner._eval_and_predict(chunk, floor, rle_crops),
                                          strict=True):
                predicted.extend(to_coco(pr, image_id, cat_ids))
                yield image_id, ev

    names = list(runner.class_names)
    out = score(ann, detections(), cat_ids, seg=runner.sidecar["mask"] is not None,
                kpt=kp["num"] if kp else 0, names=names if details else None)
    if operating:
        out.update(operating_point(ann, predicted) or {})
    if details:
        conf = out.get("predict_conf", predict.conf)
        found = error_analysis(ann, predicted, names, conf)
        classes = out.pop("classes")
        _merge(classes, found.pop("classes"), "")
        out.update(details_conf=conf, **found, classes=classes)
    return out


def evaluate_runner_classifier(runner, images, batch=16, log=None,
                               details=False) -> dict[str, Any]:
    """Top-1 / top-5 accuracy of a deployed classifier (a `Runner` whose
    sidecar says `task: classify`) on the class-folder split `images`,
    through its own preprocessing, graph and precision; `details` adds
    `classifier_details`."""
    from mayaku.data.folder import load_folder

    data = load_folder(str(images), runner.class_names)
    probs = []
    for i in range(0, len(data.files), batch):
        if log and i and i % (100 * batch) == 0:
            log("eval %d/%d" % (i, len(data.files)))
        probs += [c.scores for c in runner.batch(data.files[i:i + batch])]
    p, labels = torch.stack(probs), torch.from_numpy(data.labels)
    out: dict[str, Any] = accuracy(p, labels)
    if details:
        out.update(classifier_details(p, labels, list(runner.class_names), data.files))
    return out


def ranked_metric(stats):
    """What a model is trained for, the metric training picks `best.pt` on:
    a classifier's top-1, keypoint AP, mask AP (scored only when the ground
    truth has masks), else box AP."""
    return next(k for k in ("top1", "kpt_AP", "segm_AP", "AP") if k in stats)


def summary(stats, prefix=""):
    """One line, AP first, size split always present, then mask and
    keypoint AP when scored; a classifier's top-1 / top-5."""
    if "top1" in stats:
        return "%stop1 %.4f  top5 %.4f" % (prefix, stats["top1"], stats["top5"])
    return "%sAP %.4f  AP50 %.4f  AP75 %.4f  S %.4f  M %.4f  L %.4f" % (
        prefix, stats["AP"], stats["AP50"], stats["AP75"],
        stats["AP-S"], stats["AP-M"], stats["AP-L"]) + "".join(
        "  %s %.4f" % (k, stats[k]) for k in ("segm_AP", "kpt_AP") if k in stats)
