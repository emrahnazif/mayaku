"""o365_distill.py -- distill a frozen Objects365 teacher into smaller tiers.

Runs one teacher forward per batch and trains all requested student tiers
(`--students m s n` by default) sequentially on the same batch, saving
independent checkpoints and logs under `<out>/<tier>/train/`:

    python tools/o365_distill.py \
        --cache /home/dataserver/o365/cache/train \
        --val-json /home/dataserver/o365/annotations-2/sam_obj365_val_5k_seg.json \
        --val-images /home/dataserver/o365/val/images \
        --teacher runs/o365-v4-l-seg28/stage2/train/best.pt \
        --students m s n --out runs/o365-v4-distill15 --gpus 2 \
        --canvas 768 --epochs 15 --batch 16 --lr 0.01

    python tools/o365_distill.py --resume runs/o365-v4-distill15 --gpus 2
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import os
import sys
import time
from typing import Any

import torch

from mayaku.backends.device import Device
from mayaku.config import MayakuConfig, dump_yaml
from mayaku.data import CocoDetection
from mayaku.data.canvas import render_canvas
from mayaku.data.o365 import o365_train_labels, o365_val_labels
from mayaku.engine.distill import DistillStudent, DistillWeights, train_distill
from mayaku.engine.distributed import is_main_process, launch, local_device
from mayaku.engine.trainer import CLEAN_AUG, load_state
from mayaku.model import load_pretrained, load_weights
from mayaku.model.aux import MASK_KEYS
from mayaku.model.detector import AUX_KEY
from mayaku.utils.checkpoint import SIDECAR_KEY, build_sidecar, read_deploy_checkpoint

ARGS = "distill_args.json"


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cache", help="Objects365 train cache (with the polygon cache for masks)")
    p.add_argument("--val-json", help="merged val file (boxes + RLE masks)")
    p.add_argument("--val-images", help="val image root, holding v1/ and v2/")
    p.add_argument("--teacher", help="frozen mayaku teacher checkpoint (best.pt / last.pt)")
    p.add_argument("--students", nargs="+", default=["m", "s", "n"], help="student tiers to distill")
    p.add_argument(
        "--weights",
        nargs="+",
        default=None,
        help="optional warm-start checkpoints as `tier=path` pairs (or a single path for 1 student)",
    )
    p.add_argument("--out", help="root output directory (<out>/<tier>/train/)")
    p.add_argument("--resume", default=None, help="root output directory to continue")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--canvas", type=int, default=768)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=16, help="global batch per micro-step")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--lr-final-frac", type=float, default=0.01)
    p.add_argument("--warmup-epochs", type=float, default=0.5)
    p.add_argument("--final-frac", type=float, default=0.15, help="share of epochs without mosaic")
    p.add_argument("--assigner-warmup", type=int, default=2, help="ATSS epochs before TAL")
    p.add_argument("--multiscale", type=int, default=0, help="smallest size budget, 0 = fixed canvas")
    p.add_argument("--multiscale-max", type=int, default=0, help="upper size budget above canvas")
    p.add_argument("--sync-bn", type=int, default=0, choices=(0, 1))
    p.add_argument("--qat", type=int, default=0, choices=(0, 1))
    p.add_argument("--mask-stride", type=int, default=None, choices=(4, 8))
    p.add_argument("--seg-cap", type=int, default=250, help="mask-loss positives per batch")
    p.add_argument("--box-only", action="store_true", help="disable masks even if the teacher has them")
    p.add_argument("--optimizer", default="sgd", choices=("sgd", "musgd", "adamw"))
    p.add_argument("--muon-mix", type=float, default=0.5)
    p.add_argument("--clean", action="store_true", help="use the clean final-stage augmentation throughout")
    p.add_argument("--kd-cls", type=float, default=0.5)
    p.add_argument("--kd-dfl", type=float, default=1.0)
    p.add_argument("--kd-neck", type=float, default=1.0)
    p.add_argument("--kd-mask", type=float, default=1.0)
    p.add_argument("--kd-mask-logit", type=float, default=1.0,
                   help="instance mask-logit KD through the dynamic kernels (0 = off)")
    p.add_argument("--kd-mask-cap", type=int, default=64,
                   help="teacher anchors per GPU per step for --kd-mask-logit")
    p.add_argument("--kd-temp", type=float, default=2.0)
    p.add_argument("--kd-topk", type=int, default=256)
    p.add_argument("--kd-score-thresh", type=float, default=0.05)
    p.add_argument("--no-kd-anneal", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=8, help="dataloader workers per GPU")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--train-limit", type=int, default=None, help="first N train images (smoke)")
    return p


@dataclasses.dataclass
class DistillJob:
    teacher_cfg: MayakuConfig
    teacher_state: dict[str, Any]
    student_cfgs: dict[str, MayakuConfig]
    student_weights: dict[str, dict[str, Any]]
    student_states: dict[str, dict[str, Any]]
    a: dict[str, Any]
    class_names: list[str]
    out: str


def class_names(val_json: str) -> list[str]:
    with open(val_json) as f:
        cats = json.load(f)["categories"]
    return [c["name"] for c in sorted(cats, key=lambda c: c["id"])]


def parse_weight_map(items: list[str] | None, students: list[str]) -> dict[str, str]:
    if not items:
        return {}
    mapping: dict[str, str] = {}
    for item in items:
        if "=" in item:
            tier, path = item.split("=", 1)
            assert tier in students, f"--weights tier {tier!r} is not in --students {students}"
            mapping[tier] = path
        else:
            assert len(students) == 1, "--weights without `tier=` prefix requires a single student"
            mapping[students[0]] = item
    return mapping


def build_student_cfg(a: dict[str, Any], tier: str, teacher_cfg: MayakuConfig) -> MayakuConfig:
    seg = False if a["box_only"] else teacher_cfg.model.seg
    model: dict[str, Any] = {
        **teacher_cfg.model.architecture().model_dump(),
        "tier": tier,
        "seg": seg,
        "num_classes": teacher_cfg.model.num_classes,
        "qat": bool(a["qat"]),
    }
    if seg and a["mask_stride"]:
        model["mask_stride"] = a["mask_stride"]
    aug = dataclasses.asdict(CLEAN_AUG) if a["clean"] else {}
    return MayakuConfig.model_validate({
        "model": model,
        "input": {"size_budget": a["canvas"], "canvas_hw": [a["canvas"], a["canvas"]]},
        "dataloader": {"num_workers": a["workers"]},
        "train": {
            "epochs": a["epochs"],
            "batch": a["batch"],
            "lr": a["lr"],
            "lr_final_frac": a["lr_final_frac"],
            "warmup_epochs": a["warmup_epochs"],
            "final_frac": a["final_frac"],
            "assigner_warmup": a["assigner_warmup"],
            "multiscale": a["multiscale"],
            "multiscale_max": a["multiscale_max"],
            "sync_bn": bool(a["sync_bn"]),
            "seed": a["seed"],
            "seg_cap": a["seg_cap"],
            "optimizer": a["optimizer"],
            "muon_mix": a["muon_mix"],
            "aug": aug,
        },
    })


def rank_main(job: DistillJob) -> None:
    a, main = job.a, is_main_process()
    log = functools.partial(print, flush=True) if main else (lambda *_: None)
    first_cfg = next(iter(job.student_cfgs.values()))
    seg = first_cfg.model.seg

    labels = o365_train_labels(
        a["cache"], masks=seg, class_names=job.class_names, limit=a["train_limit"]
    )
    render = render_canvas(first_cfg.input.canvas, first_cfg.train.multiscale_max, first_cfg.model.align)
    if render != first_cfg.input.canvas:
        log("[distill] render canvas %dx%d (deploy %dx%d)" % (*render, *first_cfg.input.canvas))

    train_ds = CocoDetection(
        None, None, render, aug=first_cfg.train.aug, seed=first_cfg.train.seed, masks=seg, coco=labels
    )
    val_ds = None
    if main and a["val_images"]:
        val_ds = CocoDetection(
            None, None, first_cfg.input.canvas, coco=o365_val_labels(a["val_json"], a["val_images"])
        )
        assert list(val_ds.cat_ids) == list(train_ds.cat_ids), "val and train categories differ"

    teacher = job.teacher_cfg.model.build(first_cfg.input.canvas)
    load_weights(teacher, job.teacher_state)
    job.teacher_state = {}  # loaded: free this rank's copy for the rest of the run

    students: list[DistillStudent] = []
    for tier, cfg in job.student_cfgs.items():
        model = cfg.model.build(cfg.input.canvas)
        w_state = job.student_weights.pop(tier, None)
        if w_state is not None:
            info = load_pretrained(model, w_state)
            drop = (MASK_KEYS, AUX_KEY) if a["box_only"] else (MASK_KEYS,)
            other = [k for k in info["missing"] + info["unexpected"] if not k.startswith(drop)]
            assert not (other or info["reinitialised"]), info
            log(f"[distill] warm-started {tier}: {len(w_state)} tensors loaded")
        students.append(
            DistillStudent(
                name=tier,
                model=model,
                out=os.path.join(job.out, tier, "train"),
                sidecar=(
                    build_sidecar(
                        cfg,
                        job.class_names,
                        model,
                        provenance={"distilled_from": a["teacher"]},
                    )
                    if main
                    else None
                ),
                resume=job.student_states.pop(tier, None),
            )
        )

    w = DistillWeights(
        cls=a["kd_cls"],
        dfl=a["kd_dfl"],
        neck=a["kd_neck"],
        mask=a["kd_mask"],
        mask_logit=a["kd_mask_logit"],
        mask_cap=a["kd_mask_cap"],
        temp=a["kd_temp"],
        topk=a["kd_topk"],
        score_thresh=a["kd_score_thresh"],
        anneal=not a["no_kd_anneal"],
    )
    train_distill(
        teacher,
        students,
        train_ds,
        val_ds,
        first_cfg.train,
        weights=w,
        device=local_device("cuda"),
        workers=a["workers"],
        eval_every=a["eval_every"],
        log_every=a["log_every"],
        log=log,
    )


def main(argv: list[str] | None = None) -> None:
    a = vars(parser().parse_args(argv))
    if a["resume"]:
        gpus, out = a["gpus"], a["resume"]
        with open(os.path.join(out, ARGS)) as f:
            a = json.load(f)
        a["gpus"] = gpus
        _, teacher_cfg, teacher_state = read_deploy_checkpoint(a["teacher"])
        student_cfgs: dict[str, MayakuConfig] = {}
        student_states: dict[str, dict[str, Any]] = {}
        for tier in a["students"]:
            st = load_state(os.path.join(out, tier, "train"))
            student_states[tier] = st
            student_cfgs[tier] = MayakuConfig.model_validate(st[SIDECAR_KEY]["config"])
        student_weights: dict[str, dict[str, Any]] = {}
        epoch_done = next(iter(student_states.values()))["epoch"]
        print(f"[distill] resuming {out} ({a['students']}) after epoch {epoch_done}", flush=True)
    else:
        for k in ("cache", "val_json", "teacher", "out"):
            assert a[k], "--" + k.replace("_", "-") + " is required"
        out = a["out"]
        assert len(set(a["students"])) == len(a["students"]), f"duplicate student tiers: {a['students']}"
        _, teacher_cfg, teacher_state = read_deploy_checkpoint(a["teacher"])
        weight_paths = parse_weight_map(a["weights"], a["students"])
        student_cfgs = {}
        student_weights = {}
        student_states = {}
        for tier in a["students"]:
            t_dir = os.path.join(out, tier, "train")
            assert not os.path.exists(os.path.join(t_dir, "state.pt")), (
                f"{t_dir} already holds a run; --resume {out}"
            )
            cfg = build_student_cfg(a, tier, teacher_cfg)
            student_cfgs[tier] = cfg
            os.makedirs(t_dir, exist_ok=True)
            dump_yaml(cfg, os.path.join(t_dir, "config.yaml"))
            if tier in weight_paths:
                _, _, w_state = read_deploy_checkpoint(weight_paths[tier])
                student_weights[tier] = w_state
        with open(os.path.join(out, ARGS), "w") as f:
            json.dump(a, f, indent=2)

    first_cfg = next(iter(student_cfgs.values()))
    r = first_cfg.train
    assert r.batch % a["gpus"] == 0, f"batch {r.batch} over {a['gpus']} GPUs"
    assert r.lr_ref_batch % r.batch == 0, f"batch {r.batch} does not divide {r.lr_ref_batch}"
    assert torch.cuda.device_count() >= a["gpus"], torch.cuda.device_count()

    job = DistillJob(
        teacher_cfg=teacher_cfg,
        teacher_state=teacher_state,
        student_cfgs=student_cfgs,
        student_weights=student_weights,
        student_states=student_states,
        a=a,
        class_names=class_names(a["val_json"]),
        out=out,
    )
    print(
        f"[distill] {out}: teacher={teacher_cfg.model.tier} -> students={a['students']}, "
        f"seg={first_cfg.model.seg}, {r.epochs} epochs, batch={r.batch} "
        f"({r.batch // a['gpus']}/GPU), lr={r.lr}, argv={' '.join(sys.argv[1:])}",
        flush=True,
    )
    t0 = time.time()
    if a["gpus"] > 1:
        launch(rank_main, a["gpus"], device=Device("cuda"), args=(job,))
    else:
        torch.cuda.set_device(0)
        rank_main(job)
    print(f"[distill] done in {(time.time() - t0) / 3600:.1f}h", flush=True)


if __name__ == "__main__":
    main()
