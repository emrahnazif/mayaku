"""Knowledge distillation: feature taps, CWD/DFL/mask losses, multi-student loop & resume."""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import pytest
import torch

from mayaku.config import MayakuConfig
from mayaku.data import CLEAN_AUG
from mayaku.engine.distill import (
    DistillLoss,
    DistillStudent,
    DistillWeights,
    FeatureTap,
    NeckProjectors,
    StudentWrapper,
    anchor_kd_loss,
    anchor_targets,
    cwd_loss,
    mask_kd_loss,
    mask_logit_kd_loss,
    mask_targets,
    neck_targets,
    train_distill,
)
from mayaku.engine.loss import DetectionLoss
from mayaku.engine.trainer import BASE
from mayaku.model import TINY, Detector
from mayaku.model.aux import KERNEL_PARAMS, MASK_CH
from mayaku.model.box import anchor_grid
from mayaku.model.contract import DEPLOY_OPS, FOLDABLE_OPS, assert_contract
from mayaku.utils.checkpoint import load_checkpoint

from ._coco_fixture import fixture


def _student_tier(*, neck_w: int = 12, seg: bool = False) -> object:
    return dataclasses.replace(
        TINY,
        width=(neck_w, neck_w * 2, neck_w * 4),
        neck=(neck_w, neck_w, neck_w),
        seg=seg,
        mask_stride=4 if seg else 8,
    )


def test_feature_tap_captures_neck_and_preserves_deploy_contract(tmp_path: Path) -> None:
    model = Detector(TINY, nc=4, canvas=128).eval()
    x = torch.randn(1, 3, 128, 128)
    with FeatureTap(model) as tap:
        _ = model(x)
        feats = tap.pop()
        assert len(feats) == len(TINY.strides)
        assert tap.pop() == []
    _ = model(x)
    assert tap.features == []

    dep = model.for_deploy().eval()
    onnx_path = tmp_path / "dep.onnx"
    torch.onnx.export(dep, (x,), str(onnx_path), opset_version=17, dynamo=False)
    inv = assert_contract(str(onnx_path))
    assert set(inv) <= DEPLOY_OPS | FOLDABLE_OPS


def test_cwd_and_mask_kd_losses() -> None:
    s = [torch.randn(2, 16, 16, 16, requires_grad=True), torch.randn(2, 16, 8, 8, requires_grad=True)]
    assert cwd_loss(s, neck_targets(s)).item() < 1e-6

    loss = cwd_loss(s, neck_targets([torch.randn_like(f) for f in s]), temp=2.0)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    assert s[0].grad is not None and s[1].grad is not None

    sm = torch.randn(2, 16, 32, 32, requires_grad=True)
    assert mask_kd_loss(sm, sm.detach().clone()).item() < 1e-6
    ml = mask_kd_loss(sm, torch.randn(2, 16, 32, 32))
    assert torch.isfinite(ml) and ml.item() > 0.0
    ml.backward()
    assert sm.grad is not None


def test_anchor_kd_loss_with_empty_threshold_mask_is_finite() -> None:
    b, nc, reg_max = 2, 4, 8
    shapes = ((4, 4), (2, 2))  # two levels, 20 anchors
    s_head = [
        torch.randn(b, c, *hw, requires_grad=True) for hw in shapes for c in (nc, 4 * reg_max)
    ]
    # All logits strongly negative -> threshold 0.05 masks everything off safely.
    t_head = [
        torch.full((b, nc, *hw), -10.0) if c == nc else torch.randn(b, c, *hw)
        for hw in shapes for c in (nc, 4 * reg_max)
    ]
    t = anchor_targets(t_head, reg_max, topk=8, score_thresh=0.05)
    assert t.keep.sum().item() == 0
    kc, kd = anchor_kd_loss(s_head, t, reg_max)
    assert kc.item() == 0.0 and kd.item() == 0.0
    (kc + kd).backward()
    assert all(g.grad is not None for g in s_head)

    # An active teacher anchor (level 1, image 0) gives positive finite BCE + KL.
    t_head[2][0, 1, 1, 0] = 4.0
    for g in s_head:
        g.grad = None
    t = anchor_targets(t_head, reg_max, topk=8, score_thresh=0.05)
    assert t.keep.sum().item() == 1 and t.anc[t.keep.bool()].item() == 16 + 2
    kc2, kd2 = anchor_kd_loss(s_head, t, reg_max)
    assert torch.isfinite(kc2) and kc2.item() > 0.0
    assert torch.isfinite(kd2) and kd2.item() >= 0.0
    (kc2 + kd2).backward()
    assert s_head[2].grad is not None and s_head[3].grad is not None


def test_distill_loss_box_and_seg_all_params_receive_grad() -> None:
    for seg in (False, True):
        t_cfg = dataclasses.replace(TINY, seg=seg, mask_stride=4 if seg else 8)
        s_cfg = _student_tier(neck_w=12, seg=seg)
        teacher = Detector(t_cfg, nc=4, canvas=128).eval()
        student = Detector(s_cfg, nc=4, canvas=128).train()  # type: ignore[arg-type]
        proj = NeckProjectors(tuple(s_cfg.neck), tuple(t_cfg.neck))  # type: ignore[attr-defined]
        wrapper = StudentWrapper(student, proj)
        det = DetectionLoss(
            nc=4, reg_max=s_cfg.reg_max, strides=s_cfg.strides, seg=seg  # type: ignore[attr-defined]
        )
        crit = DistillLoss(det, DistillWeights(score_thresh=0.0))

        x = torch.randn(2, 3, 128, 128)
        with FeatureTap(teacher) as tap, torch.no_grad():
            t_preds = teacher(x)
            t_neck = tap.pop()

        # Empty targets (tests zero-object batch safety for DDP).
        empty = torch.zeros(0, 7 if seg else 6)
        masks = torch.zeros(2, 128, 128, dtype=torch.uint8) if seg else None
        s_preds, s_neck = wrapper(x)
        loss, parts = crit(
            s_preds, s_neck, crit.teacher_targets(t_preds, t_neck), empty,
            epoch=0, total_epochs=4, masks=masks,
        )
        assert torch.isfinite(loss)
        assert {"kd_cls", "kd_dfl", "kd_neck"} <= set(parts)
        if seg:
            assert {"kd_mask", "kd_mask_logit"} <= set(parts)
        loss.backward()
        missing = [n for n, p in wrapper.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"parameters missing grad: {missing}"
        wrapper.tap.close()

    assert crit.kd_scale(0, 10) == 1.0
    assert crit.kd_scale(5, 10) < crit.kd_scale(0, 10)
    assert crit.kd_scale(10, 10) < 1e-6


def test_train_distill_multi_student_and_resume(tmp_path: Path) -> None:
    t_cfg = dataclasses.replace(TINY, seg=True, mask_stride=4)
    tr = fixture(tmp_path / "train", n=8, canvas=128, aug=CLEAN_AUG, seed=2, masks=True)
    va = fixture(tmp_path / "val", n=8, canvas=128, seed=2, masks=True)

    teacher = Detector(t_cfg, nc=tr.nc, canvas=tr.canvas).eval()
    students = []
    for name, neck_w in (("m_tiny", 12), ("n_tiny", 8)):
        s_cfg = _student_tier(neck_w=neck_w, seg=True)
        model = Detector(s_cfg, nc=tr.nc, canvas=tr.canvas)  # type: ignore[arg-type]
        out = str(tmp_path / "out" / name / "train")
        students.append(DistillStudent(name=name, model=model, out=out))

    r = dataclasses.replace(
        BASE,
        epochs=1,
        batch=4,
        lr_ref_batch=4,
        lr=0.01,
        warmup_epochs=0.25,
        final_frac=0.0,
        assigner_warmup=0,
        amp=False,
        recalibrate_images=4,
    )
    res = train_distill(
        teacher,
        students,
        tr,
        va,
        r,
        weights=DistillWeights(score_thresh=0.0),
        device="cpu",
        workers=0,
        log_every=0,
        log=lambda *_: None,
    )
    assert set(res) == {"m_tiny", "n_tiny"}
    for name in ("m_tiny", "n_tiny"):
        t_dir = tmp_path / "out" / name / "train"
        assert (t_dir / "best.pt").exists()
        assert (t_dir / "best.json").exists()
        assert (t_dir / "last.pt").exists()
        assert (t_dir / "state.pt").exists()
        assert (t_dir / "log.jsonl").exists()
        st = torch.load(t_dir / "state.pt", map_location="cpu", weights_only=True)
        assert st["epoch"] == 0 and "projectors" in st
        _, weights = load_checkpoint(t_dir / "last.pt")
        assert not any(k.startswith("projs.") for k in weights)

    # Resume for epoch 1 (total epochs=2).
    resumed_students = []
    for name, neck_w in (("m_tiny", 12), ("n_tiny", 8)):
        t_dir = tmp_path / "out" / name / "train"
        s_cfg = _student_tier(neck_w=neck_w, seg=True)
        model = Detector(s_cfg, nc=tr.nc, canvas=tr.canvas)  # type: ignore[arg-type]
        st = torch.load(t_dir / "state.pt", map_location="cpu", weights_only=True)
        resumed_students.append(DistillStudent(name=name, model=model, out=str(t_dir), resume=st))

    r2 = dataclasses.replace(r, epochs=2)
    res2 = train_distill(
        teacher,
        resumed_students,
        tr,
        va,
        r2,
        weights=DistillWeights(score_thresh=0.0),
        device="cpu",
        workers=0,
        log_every=0,
        log=lambda *_: None,
    )
    assert res2["m_tiny"][2][0]["epoch"] == 1
    assert res2["n_tiny"][2][0]["epoch"] == 1


def test_o365_distill_cli_helpers(tmp_path: Path) -> None:
    import sys

    tool_path = Path(__file__).resolve().parents[2] / "tools" / "o365_distill.py"
    spec = importlib.util.spec_from_file_location("o365_distill_tool", tool_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    assert mod.parse_weight_map(["m=a.pt", "n=b.pt"], ["m", "s", "n"]) == {"m": "a.pt", "n": "b.pt"}
    assert mod.parse_weight_map(["single.pt"], ["s"]) == {"s": "single.pt"}

    t_cfg = MayakuConfig.model_validate({
        "model": {"tier": "l", "seg": True, "mask_stride": 4, "num_classes": 10},
        "input": {"size_budget": 768, "canvas_hw": [768, 768]},
    })
    args = vars(mod.parser().parse_args(["--canvas", "768", "--students", "m", "n"]))
    m_cfg = mod.build_student_cfg(args, "m", t_cfg)
    assert m_cfg.model.tier == "m"
    assert m_cfg.model.seg is True and m_cfg.model.mask_stride == 4
    assert m_cfg.model.num_classes == 10

    args_box = vars(mod.parser().parse_args(["--box-only", "--students", "n"]))
    n_cfg = mod.build_student_cfg(args_box, "n", t_cfg)
    assert n_cfg.model.seg is False


def test_mask_logit_kd_loss_matches_teacher_and_handles_no_anchor() -> None:
    torch.manual_seed(0)
    b, h, w, mask_stride, nc, reg_max = 2, 16, 16, 4, 3, 8
    shapes, strides = ((8, 8), (4, 4)), (8, 16)
    points, stride = anchor_grid(shapes, strides)
    t_mask = torch.randn(b, MASK_CH, h, w)
    t_kers = [torch.randn(b, KERNEL_PARAMS, *hw) * 0.3 for hw in shapes]

    def head(active: bool) -> list[torch.Tensor]:
        out = []
        for hw in shapes:
            cls = torch.full((b, nc, *hw), -10.0)
            out += [cls, torch.zeros(b, 4 * reg_max, *hw)]
        if active:  # image 0 anchor 5 (level 0), image 1 anchor 64 + 6 (level 1)
            out[0][0, 1, 0, 5] = out[2][1, 2, 1, 2] = 3.0
        return out

    anchors = anchor_targets(head(True), reg_max, topk=8, score_thresh=0.05)
    t = mask_targets(t_mask, t_kers, anchors, points, stride, mask_stride, cap=4)
    assert len(t.img) == 4 and int((t.weight > 0).sum()) == 2

    # the student that reproduces the teacher scores lower than a random one
    s_mask = torch.randn(b, MASK_CH, h, w, requires_grad=True)
    s_kers = [(torch.randn(b, KERNEL_PARAMS, *hw) * 0.3).requires_grad_() for hw in shapes]
    rand = mask_logit_kd_loss(s_mask, s_kers, t)
    assert mask_logit_kd_loss(t_mask, t_kers, t).item() < rand.item()
    rand.backward()
    assert s_mask.grad is not None
    # only the kept anchors' kernels are supervised
    touched = [
        (i, lv, int(j))
        for lv, k in enumerate(s_kers)
        for i in range(b)
        for j in k.grad[i].abs().sum(0).flatten().nonzero()  # type: ignore[union-attr]
    ]
    assert sorted(touched) == [(0, 0, 5), (1, 1, 6)]

    # no teacher anchor clears the threshold: zero, still in the graph
    empty = anchor_targets(head(False), reg_max, topk=8, score_thresh=0.05)
    te = mask_targets(t_mask, t_kers, empty, points, stride, mask_stride, cap=4)
    z = mask_logit_kd_loss(s_mask, s_kers, te)
    assert z.item() == 0.0 and z.requires_grad


def test_kd_terms_scale_like_the_supervised_loss() -> None:
    """KD gets the same per-image factor as `DetectionLoss`, so a KD weight is
    relative to a supervised term whatever the batch size."""
    t_cfg = dataclasses.replace(TINY, seg=True, mask_stride=4)
    s_cfg = _student_tier(neck_w=12, seg=True)
    teacher = Detector(t_cfg, nc=4, canvas=128).eval()
    student = Detector(s_cfg, nc=4, canvas=128).train()  # type: ignore[arg-type]
    wrapper = StudentWrapper(student, NeckProjectors(tuple(s_cfg.neck), tuple(t_cfg.neck)))  # type: ignore[attr-defined]
    det = DetectionLoss(nc=4, reg_max=s_cfg.reg_max, strides=s_cfg.strides, seg=True)  # type: ignore[attr-defined]
    w = DistillWeights(score_thresh=0.0, anneal=False)
    crit = DistillLoss(det, w)
    for b in (2, 4):
        x = torch.randn(b, 3, 128, 128)
        with FeatureTap(teacher) as tap, torch.no_grad():
            t_preds, t_neck = teacher(x), tap.pop()
        s_preds, s_neck = wrapper(x)
        masks = torch.zeros(b, 128, 128, dtype=torch.uint8)
        empty = torch.zeros(0, 7)
        det_loss, _ = det(s_preds, empty, masks=masks)
        total, parts = crit(
            s_preds, s_neck, crit.teacher_targets(t_preds, t_neck), empty, masks=masks
        )
        kd = sum(
            getattr(w, k) * float(parts["kd_" + k])
            for k in ("cls", "dfl", "neck", "mask", "mask_logit")
        )
        assert float((total - det_loss).detach()) == pytest.approx(b * kd, rel=1e-3, abs=1e-5)
    wrapper.tap.close()


def test_every_student_is_checkpointed_before_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An eval crash leaves all students resumable from the same epoch."""
    import mayaku.engine.distill as distill_mod

    def boom(*_: object, **__: object) -> dict[str, float]:
        raise RuntimeError("eval OOM")

    monkeypatch.setattr(distill_mod, "evaluate", boom)
    t_cfg = dataclasses.replace(TINY, seg=True, mask_stride=4)
    tr = fixture(tmp_path / "train", n=8, canvas=128, aug=CLEAN_AUG, seed=2, masks=True)
    va = fixture(tmp_path / "val", n=8, canvas=128, seed=2, masks=True)
    teacher = Detector(t_cfg, nc=tr.nc, canvas=tr.canvas).eval()
    students = [
        DistillStudent(
            name=name,
            model=Detector(_student_tier(neck_w=nw, seg=True), nc=tr.nc, canvas=tr.canvas),  # type: ignore[arg-type]
            out=str(tmp_path / name),
        )
        for name, nw in (("a", 12), ("b", 8))
    ]
    r = dataclasses.replace(
        BASE, epochs=1, batch=4, lr_ref_batch=4, warmup_epochs=0.25, final_frac=0.0,
        assigner_warmup=0, amp=False, recalibrate_images=4,
    )
    with pytest.raises(RuntimeError, match="eval OOM"):
        train_distill(teacher, students, tr, va, r, device="cpu", log_every=0, log=lambda *_: None)
    for name in ("a", "b"):
        st = torch.load(tmp_path / name / "state.pt", map_location="cpu", weights_only=True)
        assert st["epoch"] == 0
        assert (tmp_path / name / "last.pt").exists()
