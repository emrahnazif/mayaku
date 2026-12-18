"""The host decode: raw output maps -> detections in original-image pixels.

Everything after the five-op graph lives here -- the sigmoid, the DFL
expectation, the score threshold, top-k, NMS (rotated, for oriented boxes),
the per-instance mask network and the keypoint snap -- so the Predictor, the exported-artifact runner and the
evaluator all run the same code, and evaluation measures exactly what a
deployment gets. Reading `postprocess` and `decode` with a `Decode` tells a
runtime author what to implement.
"""

from __future__ import annotations

import dataclasses
import itertools
import math

import numpy as np
import torch

from mayaku.backends.ops.nms import batched_nms, batched_nms_numpy
from mayaku.data.geometry import unletterbox
from mayaku.model import kpt as kptlib
from mayaku.model import mask as masklib
from mayaku.model import obb as obblib
from mayaku.model.blocks import STRIDES
from mayaku.model.box import anchor_grid, at_anchors, decode_boxes, flatten_head, flatten_levels
from mayaku.model.detector import split_outputs

__all__ = ["DEPLOY", "PREDICT", "Classification", "Decode", "Detections", "PredictDecode", "decode",
           "decode_sidecar", "host_side", "postprocess", "predict_decode"]


@dataclasses.dataclass(frozen=True)
class Decode:
    """What the host does after the graph. These numbers change AP without
    changing a weight, so they are recorded with every run and every artifact.

    `multi_label` True (the default) keeps every (anchor, class) pair above
    the threshold and takes the top-k over those pairs, as YOLO26's head
    does, so a second-choice class still earns recall: +0.7 COCO AP on a
    nano checkpoint (AR100 +4.3) for the same weights. False takes the best
    class per anchor, one comparison per anchor.
    """

    conf: float = 0.001
    iou: float = 0.7
    max_det: int = 300
    topk: int = 1000
    multi_label: bool = True

    @property
    def floor(self):
        """`conf` as a logit: a score is kept when its logit is above it."""
        return math.log(self.conf / (1 - self.conf))

    @classmethod
    def from_sidecar(cls, block):
        """From a sidecar's "decode" or "predict" block (the former also
        carries strides and reg_max)."""
        return cls(**{f.name: block[f.name] for f in dataclasses.fields(cls)})


DEPLOY = Decode()

# A prediction decodes with the checkpoint's "predict" block, evaluation
# with its "decode" block (`DEPLOY`, for COCO AP). NMS 0.5 removes 94% of
# the second boxes on one object on the street nano's val, at -0.5 AP if
# evaluation used it, so evaluation keeps 0.7.
@dataclasses.dataclass(frozen=True)
class PredictDecode(Decode):
    """`Decode` with the prediction defaults, so a config that sets only some
    of `train.predict` keeps these for the rest."""

    conf: float = 0.4
    iou: float = 0.5
    multi_label: bool = False


PREDICT = PredictDecode()


def predict_decode(sidecar) -> Decode:
    """The `Decode` a prediction uses: the sidecar's "predict" block, or
    `PREDICT` for a checkpoint written before it existed."""
    return PredictDecode.from_sidecar(sidecar["predict"]) if sidecar.get("predict") else PREDICT


def host_side(preds: list[torch.Tensor]) -> list[torch.Tensor]:
    """Where the decode runs: on the GPU for CUDA, else on the CPU. The
    decode is many small ops with host syncs between them (thresholds,
    top-k, NMS, per-chunk mask sizes), which CUDA runs well and MPS does
    not: on an M1 Max, decoding a 1080p frame of an 800-canvas seg model
    takes 107 ms on MPS and 8.5 ms on the CPU, with identical results."""
    return [p if p.is_cuda else p.cpu() for p in preds]


# Most mask elements one chunk of `masklib.box_masks` computes at once (a
# float each, 512 MB): masks are computed inside their boxes, but a chunk
# of large boxes on a large image (Objects365 has 42-megapixel ones) would
# otherwise ask for tens of GB at once.
MASK_BUDGET = 1 << 27


@dataclasses.dataclass
class Detections:
    """One image's detections in its original pixels, on the CPU.

    boxes (n, 4) xyxy float32, scores (n,), labels (n,) int64 class indices;
    masks (n, h, w) bool when the model segments (or, when `decode` got an
    `encode_mask`, a list of its encoding of each mask); keypoints (n, K, 3) as
    (x, y, visibility probability) when it has keypoints; rboxes (n, 5) as
    (cx, cy, w, h, theta) when it predicts oriented boxes, `boxes` then
    being their axis-aligned hulls.
    """

    boxes: torch.Tensor
    scores: torch.Tensor
    labels: torch.Tensor
    masks: torch.Tensor | None = None
    keypoints: torch.Tensor | None = None
    rboxes: torch.Tensor | None = None

    def __len__(self) -> int:
        return len(self.scores)


@dataclasses.dataclass
class Classification:
    """One image's class probabilities (nc,), from a classifier; `label` is
    the most likely class index, `top(k)` the k best as (index, probability)
    pairs."""

    scores: torch.Tensor

    @property
    def label(self) -> int:
        return int(self.scores.argmax())

    def top(self, k: int = 5) -> list[tuple[int, float]]:
        p, i = self.scores.topk(min(k, len(self.scores)))
        return list(zip(i.tolist(), p.tolist(), strict=True))


def postprocess(preds, nc, reg_max, d=DEPLOY, ang=None):
    """Head outputs -> (dets, idxs, points, stride): per image an (n, 6)
    [x1, y1, x2, y2, score, class] tensor in canvas pixels and the anchor
    index each surviving detection came from, plus the shared anchor points
    and strides. The indices are how the mask and keypoint heads find a
    detection's kernels / offsets without decoding the head a second time.
    `ang`, the angle maps of an oriented-box model, makes the boxes oriented: NMS runs
    on ProbIoU, and each row carries the box's xywhr after its class,
    [x1, y1, x2, y2, score, class, cx, cy, w, h, theta], the first four
    being the hull.

    Axis-aligned boxes are decoded for the surviving anchors only: the score
    threshold runs on the class logits first, so the DFL expectation and the
    box arithmetic touch tens of anchors instead of every one (8400 at
    640x640), through the same `decode_boxes` training uses.
    """
    cls, dist, shapes = flatten_head(preds[:2 * len(STRIDES)], nc, reg_max, contiguous=ang is not None)
    points, stride = anchor_grid(shapes, STRIDES, device=cls.device, dtype=cls.dtype)
    rboxes = None if ang is None else obblib.decode_head(ang, dist, points, stride, reg_max)
    floor = d.floor
    out, idxs = [], []
    for b, logits in enumerate(cls):
        # the survivors' indices once: each boolean-mask index syncs the host
        if d.multi_label:
            anchor, lab = (logits > floor).nonzero(as_tuple=True)
            score = logits[anchor, lab].sigmoid()
        else:
            best, lab = logits.max(1)
            anchor = (best > floor).nonzero().squeeze(1)
            score, lab = best[anchor].sigmoid(), lab[anchor]
        if len(score) > d.topk:
            keep = score.topk(d.topk).indices
            score, lab, anchor = score[keep], lab[keep], anchor[keep]
        if rboxes is not None:
            box = rboxes[b][anchor]
            keep = obblib.nms(box, score, lab, d.iou)[:d.max_det]
            out.append(torch.cat((obblib.to_xyxy(box[keep]), score[keep, None],
                                  lab[keep, None].float(), box[keep]), 1))
        else:
            box = decode_boxes(dist[b, anchor], points[anchor], stride[anchor], reg_max)
            keep = batched_nms(box, score, lab, d.iou)[:d.max_det]
            out.append(torch.cat((box[keep], score[keep, None], lab[keep, None].float()), 1))
        idxs.append(anchor[keep])
    return out, idxs, points, stride


def box_candidates(preds, nc, reg_max, k, multi_label):
    """A detection head's maps -> (B, k, 6) [x1, y1, x2, y2, logit, class] in
    canvas pixels: each image's k best (anchor, class) pairs, or with
    `multi_label` False its k best anchors with their best class, before any
    score threshold and in no particular order. Fixed shapes and no host sync,
    so a CUDA graph can record it (`GraphSession.candidates`); thresholding
    the rows afterwards keeps what `postprocess` keeps, the top k of those
    above it. The class scores are read in their (class, anchor) layout and
    the box bins only at the selected anchors (`at_anchors`). On the CPU with many classes
    the top-k over every pair costs more than `postprocess`'s
    threshold-first selection."""
    cls_maps = preds[0:2 * len(STRIDES):2]
    shapes = [tuple(m.shape[2:]) for m in cls_maps]
    points, stride = anchor_grid(shapes, STRIDES, device=cls_maps[0].device, dtype=cls_maps[0].dtype)
    flat = flatten_levels(cls_maps, nc).mT                              # (B, nc, N), no copy
    b, n = flat.shape[0], flat.shape[2]
    if multi_label:
        top, idx = flat.flatten(1).topk(min(k, nc * n), sorted=False)
        anchor, lab = idx % n, idx // n
    else:
        best, labs = flat.max(1)
        top, anchor = best.topk(min(k, n), sorted=False)
        lab = labs.gather(1, anchor)
    img = torch.arange(b, device=anchor.device)[:, None].expand_as(anchor).flatten()
    rows = at_anchors(preds[1:2 * len(STRIDES):2], img, anchor.flatten()).view(b, anchor.shape[1], -1)
    box = decode_boxes(rows, points[anchor], stride[anchor], reg_max)
    return torch.cat((box, top[..., None], lab[..., None].to(box.dtype)), 2)


# Up to this many rows above the threshold, the NMS runs in numpy
# (`batched_nms_numpy`, whose operations cost a microsecond where torch's
# cost ten); more go through torchvision's.
NUMPY_NMS_ROWS = 64


def detections_from_candidates(candidates, metas, d):
    """`box_candidates` rows -> one `Detections` per image: the score
    threshold, class-wise NMS and `max_det` of `d`, mapped back to each
    image's pixels. The rows are few, so this runs where they are, on the
    CPU after a `Session.candidates`."""
    out = []
    for c, meta in zip(candidates, metas, strict=True):
        c = c.cpu().numpy()
        c = c[c[:, 4] > d.floor]
        c = c[np.argsort(-c[:, 4], kind="stable")]
        if len(c) <= NUMPY_NMS_ROWS:
            keep = batched_nms_numpy(c[:, :4], c[:, 5], d.iou, d.max_det)
        else:
            t = torch.from_numpy(c)
            keep = batched_nms(t[:, :4], t[:, 4], t[:, 5].long(), d.iou)[:d.max_det].numpy()
        c = c[keep]
        out.append(Detections(torch.from_numpy(unletterbox(c[:, :4], meta["ratio"], meta["pad"], meta["shape"])),
                              torch.from_numpy(1 / (1 + np.exp(-c[:, 4]))),
                              torch.from_numpy(c[:, 5].astype(np.int64))))
    return out


@torch.no_grad()
def decode(preds, metas, nc, reg_max, seg=False, kpt=0, d=DEPLOY, encode_mask=None, obb=False):
    """The model's flat output list for a batch -> one `Detections` per image.

    `metas` are the letterbox metas ({"ratio", "pad", "shape"}) of the batch's
    images; everything returned is mapped back to those original frames.
    Masks are computed only inside the rectangle each can be set in
    (`mayaku.model.mask.box_masks`). `encode_mask`, given, turns each chunk
    of them -- `encode_mask(masks, rects, shapes)`, on the device the decode
    runs on (`host_side`) -- into a list of what `masks` holds (the
    evaluator's RLE, `rle_crops`), so full-frame masks never exist.
    """
    preds = host_side(preds)
    grp = split_outputs(preds, seg=seg, kpt=kpt, obb=obb)
    dets, idxs, points, stride = postprocess(preds, nc, reg_max, d, grp.get("ang"))
    ms = masklib.stride_of(grp["mask"], grp["head"][0]) if seg else None
    masks = _decode_masks(grp, dets, idxs, points, stride, ms, metas, encode_mask) \
        if seg else None
    out = []
    for b, meta in enumerate(metas):
        det = dets[b].float().cpu()
        r = Detections(unletterbox(det[:, :4], meta["ratio"], meta["pad"], meta["shape"]),
                       det[:, 4], det[:, 5].long())
        if obb:
            # the centre and sides map back like a box, unclipped; the angle
            # is untouched (the letterbox scales both axes alike)
            rb = det[:, 6:11].clone()
            rb[:, :2] = (rb[:, :2] - torch.tensor(meta["pad"], dtype=rb.dtype)) / meta["ratio"]
            rb[:, 2:4] /= meta["ratio"]
            r.rboxes = rb
        if seg:
            r.masks = masks[b]
        if kpt:
            if len(det):
                ai, box = idxs[b], dets[b][:, :4].float()     # box stays on the device
                heat, off = grp["heat"][b, :kpt].float(), grp["heat"][b, kpt:].float()
                raw = at_anchors(grp["kpt"], torch.full_like(ai, b), ai).float()
                pxy, pv = kptlib.decode(raw.view(len(ai), kpt, 3), points[ai], stride[ai])
                vis = pv.sigmoid()
                pxy = kptlib.snap(pxy, vis, heat, off, box)
                pxy, vis = torch.cat((pxy, vis[..., None]), -1).cpu().split((2, 1), -1)
                xy = unletterbox(pxy.reshape(len(det), -1), meta["ratio"], meta["pad"],
                                 meta["shape"]).reshape(len(det), kpt, 2)
                r.keypoints = torch.cat((xy, vis), -1)
            else:
                r.keypoints = torch.zeros(0, kpt, 3)
        out.append(r)
    return out


def _decode_masks(grp, dets, idxs, points, stride, ms, metas, encode_mask):
    """Every image's masks, the whole batch at once (`masklib.box_masks`):
    per image a list of `encode_mask`'s encodings, or a (n, h, w) bool
    tensor on the CPU."""
    dev = dets[0].device
    counts = [len(d) for d in dets]
    owner = [b for b, n in enumerate(counts) for _ in range(n)]   # each detection's image
    base = [0, *itertools.accumulate(counts)]
    img = torch.tensor(owner, device=dev, dtype=torch.long)
    ai = torch.cat(idxs)
    if encode_mask:
        flat = [None] * base[-1]
    else:
        out = [torch.zeros(n, *m["shape"], dtype=torch.bool) for n, m in zip(counts, metas, strict=True)]
    chunks = masklib.box_masks(grp["mask"].float(), img, at_anchors(grp["ker"], img, ai).float(), points[ai],
                               stride[ai], torch.cat([d[:, :4] for d in dets]).float(), ms, metas,
                               MASK_BUDGET)
    for idx, m, rects in chunks:
        if encode_mask:
            shapes = [metas[owner[i]]["shape"] for i in idx]
            for i, e in zip(idx, encode_mask(m, rects, shapes), strict=True):
                flat[i] = e
        else:
            for i, mi, (y0, y1, x0, x1) in zip(idx, m.cpu(), rects.tolist(), strict=True):
                out[owner[i]][i - base[owner[i]], y0:y1, x0:x1] = mi[:y1 - y0, :x1 - x0]
    return [flat[base[b]:base[b + 1]] for b in range(len(dets))] if encode_mask else out


def decode_sidecar(preds, metas, sidecar, conf=None, encode_mask=None,
                   mode="eval") -> list[Detections] | list[Classification]:
    """`decode` with every parameter read from a model's sidecar (see
    `mayaku.utils.checkpoint.build_sidecar`): its "decode" block for `mode`
    "eval", its "predict" block (`predict_decode`) for "predict"; `conf`
    replaces the score threshold, `encode_mask` is `decode`'s. A classifier's sidecar (`task: classify`) gives one
    `Classification` per image instead: the softmax of the class map's
    spatial mean."""
    if sidecar.get("task") == "classify":
        from mayaku.model.classify import logits

        return [Classification(p) for p in logits(preds).softmax(1).cpu()]
    kp = sidecar["keypoints"]
    return decode(preds, metas, len(sidecar["class_names"]), sidecar["decode"]["reg_max"],
                  seg=sidecar["mask"] is not None, kpt=kp["num"] if kp else 0,
                  d=sidecar_decode(sidecar, mode, conf),
                  encode_mask=encode_mask, obb=bool(sidecar.get("obb")))


def sidecar_decode(sidecar, mode, conf) -> Decode:
    """The `Decode` of a model's sidecar for `mode`: its "decode" block for
    "eval", its "predict" block (`predict_decode`) for "predict"; `conf`
    replaces the score threshold."""
    d = predict_decode(sidecar) if mode == "predict" else Decode.from_sidecar(sidecar["decode"])
    return d if conf is None else dataclasses.replace(d, conf=conf)
