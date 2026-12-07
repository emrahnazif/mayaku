"""Knowledge distillation from a frozen teacher detector to smaller tiers.

Everything here lives outside the deploy graph: neck features are tapped with
a forward hook and aligned through 1x1 `NeckProjectors` during training only,
so `Detector.for_deploy()` and saved `best.pt` / `last.pt` weights remain
unchanged five-op graphs.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import time
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from mayaku.data.batch import batch_to, collate, rescale_batch, seed_worker
from mayaku.data.canvas import multi_scale_canvases, render_canvas
from mayaku.engine.distributed import (
    all_reduce_dict,
    get_rank,
    get_world_size,
    synchronize,
)
from mayaku.engine.evaluation import STATS, evaluate, ranked_metric, summary
from mayaku.engine.loss import DetectionLoss
from mayaku.engine.trainer import (
    BASE,
    EMA,
    INT8_GAP_WARN,
    STATE,
    Recipe,
    build_optimizer,
    hms,
    rank_score,
    recalibrate,
    set_lr,
)
from mayaku.model import mask as masklib
from mayaku.model.box import anchor_grid, gather_anchors
from mayaku.model.detector import Detector, split_outputs
from mayaku.model.quant import fake_quant_disabled, is_qat
from mayaku.utils.checkpoint import SIDECAR_KEY, atomic_save, save_checkpoint


@dataclasses.dataclass(frozen=True)
class DistillWeights:
    """Relative loss weights and hyperparameters for `DistillLoss`.

    Each weight is relative to one supervised term (box, cls, dfl, seg):
    `DistillLoss` gives the KD terms the same per-image scaling as
    `DetectionLoss`, so a weight means the same at any batch size.
    `mask_logit` distills the teacher's per-instance mask logits through
    the student's dynamic kernels on at most `mask_cap` teacher anchors per
    GPU per step.
    """

    cls: float = 0.5
    dfl: float = 1.0
    neck: float = 1.0
    mask: float = 1.0
    mask_logit: float = 1.0
    temp: float = 2.0
    topk: int = 256
    score_thresh: float = 0.05
    mask_cap: int = 64
    anneal: bool = True

    def __post_init__(self) -> None:
        assert self.temp > 0, self.temp
        assert self.topk >= 1, self.topk
        assert self.mask_cap >= 1, self.mask_cap
        assert 0.0 <= self.score_thresh <= 1.0, self.score_thresh


class NeckProjectors(nn.Module):
    """Per-level 1x1 convolutions mapping student neck channels to teacher widths."""

    def __init__(self, student_widths: tuple[int, ...], teacher_widths: tuple[int, ...]) -> None:
        super().__init__()
        assert len(student_widths) == len(teacher_widths), (
            f"neck level mismatch: student {student_widths} vs teacher {teacher_widths}"
        )
        self.projs = nn.ModuleList(
            nn.Conv2d(sc, tc, 1) for sc, tc in zip(student_widths, teacher_widths, strict=True)
        )

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        assert len(feats) == len(self.projs), (len(feats), len(self.projs))
        return [proj(f) for proj, f in zip(self.projs, feats, strict=True)]


class FeatureTap:
    """Capture `model.neck` feature pyramids via a removable forward hook."""

    def __init__(self, model: nn.Module) -> None:
        self.features: list[torch.Tensor] = []
        neck = getattr(model, "neck", None)
        if not isinstance(neck, nn.Module):
            raise ValueError("FeatureTap requires `model.neck` to be an nn.Module")
        self._handle = neck.register_forward_hook(self._hook)

    def _hook(self, _mod: nn.Module, _inputs: object, output: list[torch.Tensor]) -> None:
        self.features = list(output)

    def pop(self) -> list[torch.Tensor]:
        """Return and clear the most recently captured neck pyramid."""
        feats, self.features = self.features, []
        return feats

    def close(self) -> None:
        self._handle.remove()
        self.features = []

    def __enter__(self) -> FeatureTap:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class StudentWrapper(nn.Module):
    """Train-time wrapper pairing a detector with its `NeckProjectors`.

    Exposes `readouts()` from the wrapped detector so `build_optimizer` applies
    identical parameter grouping and Muon exclusions without copying `student`
    before `EMA` / `SyncBatchNorm` setup.
    """

    def __init__(self, model: Detector, projectors: NeckProjectors) -> None:
        super().__init__()
        self.model = model
        self.projectors = projectors
        self.tap = FeatureTap(model)

    def readouts(self) -> list[nn.Module]:
        return list(self.model.readouts())

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        preds = self.model(x)
        return preds, self.projectors(self.tap.pop())


class AnchorTargets(NamedTuple):
    """The teacher's side of the anchor KD at its `topk` best anchors per image
    (P = B * topk rows), flattened."""

    img: torch.Tensor  # (P,) image of each anchor
    anc: torch.Tensor  # (P,) flat anchor index, fine to coarse
    keep: torch.Tensor  # (P,) 1.0 where the teacher score clears `score_thresh`
    score: torch.Tensor  # (P,) teacher score, 0 where not kept
    cls_prob: torch.Tensor  # (P, nc) teacher class probabilities
    dist_logp: torch.Tensor  # (P, 4, reg_max) teacher bin log-probabilities at `temp`


class MaskTargets(NamedTuple):
    """The teacher's instance mask probabilities at the anchors picked for the
    mask-logit KD, with the relative coordinates both networks use there."""

    img: torch.Tensor  # (P,)
    anc: torch.Tensor  # (P,)
    weight: torch.Tensor  # (P,) teacher score, 0 for an anchor not kept
    coords: torch.Tensor  # (P, 2, Q) relative coordinates of every mask cell
    prob: torch.Tensor  # (P, Q) teacher mask probabilities


@dataclasses.dataclass(frozen=True)
class TeacherTargets:
    """Everything the KD terms read from one teacher forward. Built once per
    batch (`DistillLoss.teacher_targets`) and shared by every student."""

    anchors: AnchorTargets
    neck: list[torch.Tensor] | None = None  # per level (B, C, HW) log-probs at `temp`
    mask: torch.Tensor | None = None  # (B, 16, h, w) fp32 mask feature
    masks: MaskTargets | None = None


@torch.no_grad()
def anchor_targets(
    head: Sequence[torch.Tensor],
    reg_max: int,
    topk: int = 256,
    score_thresh: float = 0.05,
    temp: float = 2.0,
) -> AnchorTargets:
    """The teacher's `topk` highest-scoring anchors per image and its soft
    targets there, read per level (`gather_anchors`) without concatenating
    the full (B, N, nc) pyramid. `head` is [cls0, box0, cls1, box1, ...]."""
    cls_maps, box_maps = head[0::2], head[1::2]
    best = torch.cat([m.amax(1).flatten(1) for m in cls_maps], 1)  # (B, N)
    k = min(topk, best.shape[1])
    vals, idx = torch.topk(best, k, dim=1)
    img = torch.arange(idx.shape[0], device=idx.device).repeat_interleave(k)
    anc = idx.reshape(-1)
    score = vals.float().sigmoid().reshape(-1)
    keep = (score >= score_thresh).float() if score_thresh > 0.0 else torch.ones_like(score)
    cls_prob = gather_anchors(cls_maps, img, anc).float().sigmoid()
    dist = gather_anchors(box_maps, img, anc).float().view(-1, 4, reg_max)
    return AnchorTargets(img, anc, keep, score * keep, cls_prob, F.log_softmax(dist / temp, -1))


def anchor_kd_loss(
    head: Sequence[torch.Tensor], t: AnchorTargets, reg_max: int, temp: float = 2.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Soft classification BCE + localization DFL KL at the teacher's anchors.

    Returns the per-anchor class BCE (summed over classes) averaged over the
    kept anchors, and the bin KL weighted by teacher score.
    """
    s_cls = gather_anchors(head[0::2], t.img, t.anc).float()
    s_dist = gather_anchors(head[1::2], t.img, t.anc).float().view(-1, 4, reg_max)
    bce = F.binary_cross_entropy_with_logits(s_cls, t.cls_prob, reduction="none").sum(1)
    kd_cls = (bce * t.keep).sum() / t.keep.sum().clamp(min=1.0)
    log_p_s = F.log_softmax(s_dist / temp, dim=-1)
    kl = F.kl_div(log_p_s, t.dist_logp, reduction="none", log_target=True).sum(-1).mean(-1)
    kd_dfl = (kl * t.score).sum() * (temp * temp) / t.score.sum().clamp(min=1.0)
    return kd_cls, kd_dfl


@torch.no_grad()
def neck_targets(feats: Sequence[torch.Tensor], temp: float = 2.0) -> list[torch.Tensor]:
    """Per-channel spatial log-softmax of the teacher's neck maps at `temp`."""
    return [F.log_softmax(f.float().flatten(2) / temp, dim=-1) for f in feats]


def cwd_loss(
    student_feats: Sequence[torch.Tensor],
    teacher_logp: Sequence[torch.Tensor],
    temp: float = 2.0,
) -> torch.Tensor:
    """Channel-wise spatial KL divergence across pyramid levels (Shu et al.
    2021), against `neck_targets` of the teacher."""
    assert len(student_feats) == len(teacher_logp) > 0, (len(student_feats), len(teacher_logp))
    total = student_feats[0].new_zeros((), dtype=torch.float32)
    for s_f, t_lp in zip(student_feats, teacher_logp, strict=True):
        s = s_f.float().flatten(2)
        assert s.shape == t_lp.shape, (s.shape, t_lp.shape)
        log_p_s = F.log_softmax(s / temp, dim=-1)
        kl = F.kl_div(log_p_s, t_lp, reduction="sum", log_target=True)
        total = total + kl * (temp * temp) / (s.shape[0] * s.shape[1])
    return total / len(student_feats)


def mask_kd_loss(s_mask: torch.Tensor, t_mask: torch.Tensor) -> torch.Tensor:
    """Cosine feature alignment on the dense mask trunk output."""
    assert s_mask.shape == t_mask.shape, (s_mask.shape, t_mask.shape)
    return (1.0 - F.cosine_similarity(s_mask.float(), t_mask.detach().float(), dim=1)).mean()


@torch.no_grad()
def mask_targets(
    t_mask: torch.Tensor,
    t_kers: Sequence[torch.Tensor],
    anchors: AnchorTargets,
    points: torch.Tensor,
    stride: torch.Tensor,
    mask_stride: int,
    cap: int = 64,
) -> MaskTargets:
    """Pick `cap` of the teacher's anchors (kept ones first, at random) and
    run its dynamic kernels (`mayaku.model.mask.dyn_conv`) there over the full
    mask map. A fixed-size pick: no host sync, and an anchor that is not kept
    weighs 0. t_mask (B, 16, h, w), t_kers per level, points (N, 2), stride (N, 1)."""
    p = min(cap, len(anchors.anc))
    pick = torch.topk(torch.rand_like(anchors.keep) + anchors.keep, p).indices
    img, anc = anchors.img[pick], anchors.anc[pick]
    _, c, h, w = t_mask.shape
    coords = masklib.rel_coords(points[anc], stride[anc], h, w, mask_stride, dtype=torch.float32)
    logits = masklib.dyn_conv(t_mask[img].reshape(p, c, -1), coords, gather_anchors(t_kers, img, anc))
    return MaskTargets(img, anc, anchors.score[pick], coords, logits.float().sigmoid())


def mask_logit_kd_loss(
    s_mask: torch.Tensor, s_kers: Sequence[torch.Tensor], t: MaskTargets
) -> torch.Tensor:
    """Soft BCE + soft Dice between the student's instance mask logits, from
    its own dynamic kernels at the teacher's picked anchors, and the
    teacher's (`mask_targets`), so the per-anchor kernels (`ker*`) are
    supervised directly. Weighted by teacher score."""
    p = len(t.img)
    s_ker = gather_anchors(s_kers, t.img, t.anc)
    logits = masklib.dyn_conv(s_mask[t.img].reshape(p, s_mask.shape[1], -1), t.coords, s_ker)
    bce = F.binary_cross_entropy_with_logits(logits.float(), t.prob, reduction="none").mean(1)
    per = bce + masklib.dice(logits, t.prob)
    return (per * t.weight).sum() / t.weight.sum().clamp(min=1e-6)


class DistillLoss(nn.Module):
    """Supervised `DetectionLoss` combined with teacher anchor, neck, and mask KD."""

    def __init__(self, det_loss: DetectionLoss, weights: DistillWeights | None = None) -> None:
        super().__init__()
        self.det = det_loss
        self.weights = weights or DistillWeights()

    def kd_scale(self, epoch: int, total_epochs: int) -> float:
        """Cosine anneal factor from 1.0 down toward 0.0 when `anneal` is enabled."""
        if not self.weights.anneal or total_epochs <= 1:
            return 1.0
        progress = min(max(epoch, 0), total_epochs) / total_epochs
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def _groups(self, preds: list[torch.Tensor]) -> dict[str, Any]:
        return split_outputs(preds, seg=True, kpt=self.det.k, obb=self.det.obb, strides=self.det.strides)

    @torch.no_grad()
    def teacher_targets(
        self, t_preds: list[torch.Tensor], t_neck: list[torch.Tensor] | None
    ) -> TeacherTargets:
        """The teacher's side of every KD term this loss weighs, from one
        forward; pass it to `forward` for each student of the batch."""
        w, nl = self.weights, len(self.det.strides)
        head = t_preds[: 2 * nl]
        anchors = anchor_targets(head, self.det.reg_max, w.topk, w.score_thresh, w.temp)
        neck = neck_targets(t_neck, w.temp) if (t_neck and w.neck > 0.0) else None
        mask = masks = None
        if self.det.seg is not None and len(t_preds) > 2 * nl:
            grp = self._groups(t_preds)
            if w.mask > 0.0:
                mask = grp["mask"].float()
            if w.mask_logit > 0.0:
                shapes = [m.shape[-2:] for m in head[0::2]]
                points, stride = anchor_grid(shapes, self.det.strides, device=head[0].device)
                masks = mask_targets(
                    grp["mask"], grp["ker"], anchors, points, stride,
                    masklib.stride_of(grp["mask"], grp["head"][0]), w.mask_cap,
                )
        return TeacherTargets(anchors, neck, mask, masks)

    def forward(
        self,
        s_preds: list[torch.Tensor],
        s_neck: list[torch.Tensor] | None,
        teacher: TeacherTargets,
        targets: torch.Tensor,
        *,
        epoch: int = 0,
        total_epochs: int = 1,
        masks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        det_loss, parts = self.det(s_preds, targets, epoch=epoch, masks=masks)
        w, nl = self.weights, len(self.det.strides)
        kd_cls, kd_dfl = anchor_kd_loss(s_preds[: 2 * nl], teacher.anchors, self.det.reg_max, w.temp)

        # `DetectionLoss` already keeps every head output in the autograd
        # graph; the projected neck features need it too, so DDP never waits
        # on a projector gradient when the neck term is off.
        zero = sum((f.sum() for f in s_neck), det_loss.new_zeros(())) * 0 if s_neck else det_loss * 0
        kd_neck = cwd_loss(s_neck, teacher.neck, w.temp) if (s_neck and teacher.neck) else zero

        has_seg = self.det.seg is not None and len(s_preds) > 2 * nl
        kd_mask = kd_mask_logit = zero
        if has_seg and (teacher.mask is not None or teacher.masks is not None):
            s_grp = self._groups(s_preds)
            if teacher.mask is not None:
                kd_mask = mask_kd_loss(s_grp["mask"], teacher.mask)
            if teacher.masks is not None:
                kd_mask_logit = mask_logit_kd_loss(s_grp["mask"], s_grp["ker"], teacher.masks)

        kd_term = (
            w.cls * kd_cls
            + w.dfl * kd_dfl
            + w.neck * kd_neck
            + w.mask * kd_mask
            + w.mask_logit * kd_mask_logit
        )
        # DetectionLoss returns a per-image sum: its terms are normalised and
        # then multiplied by this rank's batch `b`, and the caller multiplies
        # by `world` to undo DDP's gradient average. The KD terms are per-rank
        # means, so the same factor `b` gives them the same scale: a weight is
        # then relative to a supervised term at any batch size or GPU count.
        b = s_preds[0].shape[0]
        total = det_loss + zero + self.kd_scale(epoch, total_epochs) * kd_term * b

        parts.update(kd_cls=kd_cls.detach(), kd_dfl=kd_dfl.detach(), kd_neck=kd_neck.detach())
        if has_seg:
            parts.update(kd_mask=kd_mask.detach(), kd_mask_logit=kd_mask_logit.detach())
        return total, parts


@dataclasses.dataclass
class DistillStudent:
    """One student run queued inside `train_distill`."""

    name: str
    model: Detector
    out: str | None = None
    sidecar: dict[str, Any] | None = None
    resume: dict[str, Any] | None = None


@dataclasses.dataclass
class _StudentRuntime:
    spec: DistillStudent
    wrapper: StudentWrapper
    fwd: nn.Module
    opt: torch.optim.Optimizer
    scaler: torch.amp.GradScaler
    crit: DistillLoss
    ema: EMA | None
    qat: bool
    records: list[dict[str, Any]]
    best: dict[str, Any]
    totals: dict[str, Any] = dataclasses.field(default_factory=dict)


def _format_losses(totals: dict[str, Any], n: int) -> str:
    keys = ("box", "cls", "dfl", "seg", "kd_cls", "kd_dfl", "kd_neck", "kd_mask", "kd_mask_logit")
    return " ".join(f"{k} {float(totals[k]) / n:.3f}" for k in keys if k in totals)


def _init_student(
    spec: DistillStudent,
    teacher: Detector,
    r: Recipe,
    deploy_canvas: tuple[int, int],
    device: str,
    amp: bool,
    world: int,
    cuda_ids: list[int] | None,
    main: bool,
    weights: DistillWeights | None,
) -> _StudentRuntime:
    m = spec.model
    assert m.cfg.reg_max == teacher.cfg.reg_max, (
        f"student {spec.name} reg_max {m.cfg.reg_max} != teacher {teacher.cfg.reg_max}"
    )
    assert m.cfg.strides == teacher.cfg.strides, (
        f"student {spec.name} strides {m.cfg.strides} != teacher {teacher.cfg.strides}"
    )
    assert m.align == teacher.align, f"student {spec.name} align {m.align} != teacher {teacher.align}"
    if m.cfg.seg and teacher.cfg.seg:
        assert m.cfg.mask_stride == teacher.cfg.mask_stride, (
            f"student {spec.name} mask_stride {m.cfg.mask_stride} != teacher {teacher.cfg.mask_stride}"
        )

    proj = NeckProjectors(tuple(m.cfg.neck), tuple(teacher.cfg.neck))
    if spec.resume:
        m.load_state_dict(spec.resume["model"])
        if "projectors" in spec.resume:
            proj.load_state_dict(spec.resume["projectors"])

    m = m.to(device)
    proj = proj.to(device)
    qat = is_qat(m)
    ema = EMA(m, r.ema_decay, r.ema_tau) if main else None
    wrapper = StudentWrapper(m, proj)

    accumulate = max(1, round(r.lr_ref_batch / r.batch))
    opt = build_optimizer(wrapper, r, accumulate)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if spec.resume:
        if ema is not None:
            ema.model.load_state_dict(spec.resume["ema"])
            ema.updates = spec.resume["ema_updates"]
        opt.load_state_dict(spec.resume["optimizer"])
        scaler.load_state_dict(spec.resume["scaler"])

    fwd: nn.Module = wrapper
    if world > 1:
        if r.sync_bn and device.startswith("cuda"):
            nn.SyncBatchNorm.convert_sync_batchnorm(m)
        fwd = DistributedDataParallel(wrapper, device_ids=cuda_ids)

    det_crit = DetectionLoss(
        nc=m.nc,
        reg_max=m.cfg.reg_max,
        strides=m.cfg.strides,
        cls_loss=r.cls_loss,
        warmup=r.assigner_warmup,
        atss_soft=r.atss_soft,
        tal_beta=r.tal_beta,
        loc_weight_floor=r.loc_weight_floor,
        seg=m.cfg.seg,
        seg_gain=r.seg_gain,
        seg_cap=r.seg_cap,
        kpt=m.cfg.kpt,
        kpt_gain=r.kpt_gain,
        obb=m.cfg.obb,
        obb_angle_gain=r.obb_angle_gain,
    ).to(device)
    crit = DistillLoss(det_crit, weights)

    out = spec.out if main else None
    if out and not spec.resume:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "recipe.json"), "w") as f:
            json.dump({**dataclasses.asdict(r), "canvas": list(deploy_canvas)}, f, indent=2)
        with open(os.path.join(out, "tier.json"), "w") as f:
            json.dump({**dataclasses.asdict(m.cfg), "qat": qat}, f, indent=2)
        open(os.path.join(out, "log.jsonl"), "w").close()

    best = dict(spec.resume["best"]) if spec.resume else {}
    spec.resume = None  # loaded: don't hold CPU copies of every state for the whole run
    return _StudentRuntime(
        spec=spec,
        wrapper=wrapper,
        fwd=fwd,
        opt=opt,
        scaler=scaler,
        crit=crit,
        ema=ema,
        qat=qat,
        records=[],
        best=best,
    )


def _save_state(st: _StudentRuntime, epoch: int) -> None:
    """Write `state.pt`: everything needed to continue after `epoch`."""
    assert st.ema is not None and st.spec.out
    state = {
        "epoch": epoch,
        "model": st.spec.model.state_dict(),
        "projectors": st.wrapper.projectors.state_dict(),
        "ema": st.ema.model.state_dict(),
        "ema_updates": st.ema.updates,
        "optimizer": st.opt.state_dict(),
        "scaler": st.scaler.state_dict(),
        "best": st.best,
        SIDECAR_KEY: st.spec.sidecar,
    }
    atomic_save(state, os.path.join(st.spec.out, STATE))


def _checkpoint_student(
    st: _StudentRuntime,
    epoch: int,
    secs: float,
    n_iters: int,
    train_ds: Any,
    r: Recipe,
    device: str,
    workers: int,
) -> dict[str, Any]:
    """Close a student's epoch: its loss record, recalibrated EMA, `last.pt`
    and `state.pt`. Runs for every student before any evaluation, so an eval
    crash never loses an epoch and all students resume from the same one."""
    assert st.ema is not None
    rec: dict[str, Any] = {
        "epoch": epoch,
        "lr": st.opt.param_groups[0]["lr"],
        "secs": secs,
        **{k: float(v) / n_iters for k, v in st.totals.items()},
    }
    recalibrate(st.ema.model, train_ds, r.recalibrate_images, device=device, workers=min(workers, 4))
    if st.spec.out:
        save_checkpoint(st.ema.model, os.path.join(st.spec.out, "last.pt"), st.spec.sidecar)
        _save_state(st, epoch)
    return rec


def _eval_student(
    st: _StudentRuntime,
    rec: dict[str, Any],
    epoch: int,
    left: float,
    val_ds: Any,
    r: Recipe,
    device: str,
    workers: int,
    eval_every: int,
    log: Callable[..., None],
    stats: tuple[str, ...],
) -> None:
    """Score a checkpointed student, update `best.pt` and log the epoch."""
    assert st.ema is not None
    out = st.spec.out
    if val_ds is not None and ((epoch + 1) % eval_every == 0 or epoch == r.epochs - 1):
        kw = dict(device=device, batch=r.batch, workers=workers, d=r.decode)
        with fake_quant_disabled(st.ema.model) if st.qat else contextlib.nullcontext():
            rec.update(evaluate(st.ema.model, val_ds, **kw))
        key = ranked_metric(rec)
        if st.qat:
            rec[key + "_int8"] = evaluate(st.ema.model, val_ds, **kw)[key]
        if rank_score(rec, key) > rank_score(st.best, key):
            st.best = {
                "epoch": epoch,
                **{k: rec[k] for k in (*stats, key, key + "_int8") if k in rec},
            }
            if out:
                save_checkpoint(st.ema.model, os.path.join(out, "best.pt"), st.spec.sidecar)
                with open(os.path.join(out, "best.json"), "w") as f:
                    json.dump(st.best, f, indent=2)
                _save_state(st, epoch)
        tail = ""
        if st.qat:
            gap = rec[key] - rec[key + "_int8"]
            tail = f"  int8 vs float {-100 * gap:+.1f} {key}" + ("  WARNING" if gap > INT8_GAP_WARN else "")
        log(f"[{st.spec.name}] epoch {epoch:3d}  {_format_losses(rec, 1)}  {summary(rec)}{tail}")
    else:
        log(
            f"[{st.spec.name}] epoch {epoch:3d}  {_format_losses(rec, 1)}  "
            f"{hms(rec['secs'])}, {hms(left)} left"
        )
    st.records.append(rec)
    if out:
        with open(os.path.join(out, "log.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")


def train_distill(
    teacher: Detector,
    students: Sequence[DistillStudent],
    train_ds: Any,
    val_ds: Any,
    r: Recipe = BASE,
    *,
    weights: DistillWeights | None = None,
    device: str = "cpu",
    workers: int = 0,
    eval_every: int = 1,
    log_every: int = 100,
    log: Callable[..., None] = print,
) -> dict[str, tuple[dict[str, Any] | None, nn.Module, list[dict[str, Any]]]]:
    """Distill one frozen `teacher` into one or more `students` over a single data stream.

    Each batch runs `teacher` once under `torch.no_grad()`, then steps each
    student sequentially so peak VRAM stays bounded to the largest single student.
    Returns `{student.name: (best, ema_model, records)}` on rank 0 (`{}` elsewhere).
    """
    if not students:
        raise ValueError("train_distill requires at least one student")
    world, rank = get_world_size(), get_rank()
    main = rank == 0
    if r.batch % world:
        raise ValueError(f"batch {r.batch} does not split over {world} GPUs; use a multiple of {world}")
    if not main:
        val_ds, log = None, (lambda *_: None)

    canvas = train_ds.canvas
    assert teacher.nc == train_ds.nc, "teacher head and labels disagree"
    for s in students:
        assert s.model.nc == train_ds.nc, f"student {s.name} head and labels disagree"
    if val_ds is not None:
        assert val_ds.nc == train_ds.nc, "head and validation labels disagree"
        assert render_canvas(val_ds.canvas, r.multiscale_max, teacher.cfg.align) == canvas, (
            f"train canvas {canvas}, val canvas {val_ds.canvas}"
        )

    resumed_epochs = {s.resume["epoch"] for s in students if s.resume is not None}
    assert len(resumed_epochs) <= 1, f"students resumed from mismatched epochs: {resumed_epochs}"
    start = next(iter(resumed_epochs)) + 1 if resumed_epochs else 0

    torch.manual_seed(r.seed + start + 7919 * rank)
    if rank:
        train_ds.rng.seed(r.seed + start + 7919 * rank)

    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    t_qat = is_qat(teacher)

    deploy_canvas = (
        val_ds.canvas
        if val_ds is not None
        else tuple(students[0].sidecar["canvas_hw"])
        if students[0].sidecar and "canvas_hw" in students[0].sidecar
        else canvas
    )
    ladder = (
        multi_scale_canvases(deploy_canvas, r.multiscale, teacher.cfg.align, r.multiscale_max)
        if (r.multiscale or r.multiscale_max)
        else []
    )
    ms_sizes = ladder if len(ladder) > 1 else []
    if ms_sizes and any(s.out for s in students):
        log(f"multi-scale training over {ms_sizes}")

    amp = r.amp and device.startswith("cuda")
    cuda_ids = [torch.device(device).index or 0] if device.startswith("cuda") else None
    accumulate = max(1, round(r.lr_ref_batch / r.batch))

    with FeatureTap(teacher) as t_tap:
        states = [
            _init_student(s, teacher, r, deploy_canvas, device, amp, world, cuda_ids, main, weights)
            for s in students
        ]
        sampler: DistributedSampler[Any] | None = (
            DistributedSampler(train_ds, world, rank, shuffle=True, seed=r.seed, drop_last=True)
            if world > 1
            else None
        )

        def make_loader() -> DataLoader[Any]:
            os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
            return DataLoader(
                train_ds,
                batch_size=r.batch // world,
                shuffle=sampler is None,
                sampler=sampler,
                num_workers=workers,
                collate_fn=collate,
                drop_last=True,
                pin_memory=device.startswith("cuda"),
                worker_init_fn=seed_worker,
                persistent_workers=workers > 0,
            )

        loader: DataLoader[Any] | None = make_loader()
        assert loader is not None
        warmup_iters = round(r.warmup_epochs * len(loader))
        final_start = r.epochs - r.final_epochs
        pending = 0
        # One scale per step for every rank: drawn from a generator seeded
        # alike on all ranks (and reseeded per epoch, so resume replays it),
        # never from the rank-seeded global RNG, so no GPU waits at the
        # gradient all-reduce for another that drew a larger canvas.
        scale_gen = torch.Generator()

        try:
            for epoch in range(start, r.epochs):
                if epoch >= final_start and train_ds.aug not in (None, r.final_aug):
                    log(f"epoch {epoch}: mosaic off, final stage {r.final_aug}")
                    train_ds.aug = r.final_aug
                    loader = None
                    loader = make_loader()
                assert loader is not None
                if sampler is not None:
                    sampler.set_epoch(epoch)
                for st in states:
                    st.fwd.train()
                    st.totals = {}
                scale_gen.manual_seed(r.seed * 1_000_003 + epoch)
                t0 = time.perf_counter()

                for i, (imgs, targets, _, masks) in enumerate(loader):
                    it = epoch * len(loader) + i
                    imgs = batch_to(imgs, device)
                    if masks is not None:
                        masks = masks.to(device, non_blocking=True)
                    if ms_sizes:
                        pick = torch.randint(len(ms_sizes), (1,), generator=scale_gen)
                        s_hw = ms_sizes[int(pick.item())]
                        imgs, targets, masks = rescale_batch(
                            imgs,
                            targets,
                            masks,
                            s_hw,
                            teacher.cfg.seg,
                            teacher.cfg.kpt,
                            teacher.cfg.obb,
                        )
                    acc = (
                        accumulate
                        if it >= warmup_iters
                        else max(1, round(1 + (accumulate - 1) * it / warmup_iters))
                    )
                    pending += 1
                    step = pending >= acc

                    with (
                        torch.no_grad(),
                        torch.amp.autocast("cuda", enabled=amp),
                        fake_quant_disabled(teacher) if t_qat else contextlib.nullcontext(),
                    ):
                        # the teacher's side of every KD term, once for all students
                        t_targets = states[0].crit.teacher_targets(teacher(imgs), t_tap.pop())

                    for st in states:
                        set_lr(st.opt, r, epoch, it, warmup_iters)
                        no_sync = (
                            st.fwd.no_sync()
                            if isinstance(st.fwd, DistributedDataParallel) and not step
                            else contextlib.nullcontext()
                        )
                        with no_sync:
                            with torch.amp.autocast("cuda", enabled=amp):
                                s_preds, s_neck = st.fwd(imgs)
                                loss, parts = st.crit(
                                    s_preds,
                                    s_neck,
                                    t_targets,
                                    targets,
                                    epoch=epoch,
                                    total_epochs=r.epochs,
                                    masks=masks,
                                )
                            st.scaler.scale(loss * world if world > 1 else loss).backward()
                        if step:
                            st.scaler.unscale_(st.opt)
                            nn.utils.clip_grad_norm_(st.wrapper.parameters(), 10.0)
                            st.scaler.step(st.opt)
                            st.scaler.update()
                            st.opt.zero_grad(set_to_none=True)
                            if st.ema is not None:
                                st.ema.update()
                        for k, v in parts.items():
                            st.totals[k] = st.totals.get(k, 0) + v

                    if step:
                        pending = 0
                    if main and log_every and (i + 1) % log_every == 0:
                        done, spent = i + 1, time.perf_counter() - t0
                        eta = hms(spent / done * (len(loader) - done))
                        summary_str = " | ".join(
                            f"{st.spec.name}: {_format_losses(st.totals, done)}" for st in states
                        )
                        log(
                            f"  {done:5d}/{len(loader):<5d}  {summary_str}  "
                            f"lr {states[0].opt.param_groups[0]['lr']:.5f}  "
                            f"{done * r.batch / spent:.0f} img/s  epoch eta {eta}"
                        )

                epoch_secs = time.perf_counter() - t0
                if world > 1:
                    for st in states:
                        st.totals = all_reduce_dict(st.totals)
                if main:
                    left = (r.epochs - epoch - 1) * epoch_secs
                    recs = []
                    for st in states:
                        recs.append(
                            _checkpoint_student(
                                st, epoch, epoch_secs, len(loader), train_ds, r, device, workers
                            )
                        )
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
                    for st, rec in zip(states, recs, strict=True):
                        _eval_student(
                            st, rec, epoch, left, val_ds, r, device, workers, eval_every, log, STATS
                        )
                synchronize()
        finally:
            for st in states:
                st.wrapper.tap.close()

    if not main:
        return {}
    return {
        st.spec.name: (st.best if val_ds is not None else None, st.ema.model, st.records)
        for st in states
        if st.ema is not None
    }

