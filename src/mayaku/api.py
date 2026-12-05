"""The Python entry points: `mayaku.train` and `mayaku.evaluate`.

`train` does what a training script would: resolve the config, read the
data, let auto-config fill what the user left unset, build the model,
warm-start it, train, and score the result the way it will be deployed.

    >>> import mayaku
    >>> result = mayaku.train(                              # doctest: +SKIP
    ...     weights="mayaku-n",
    ...     train_annotations="data/train/_annotations.coco.json",
    ...     train_images="data/train",
    ...     val_annotations="data/valid/_annotations.coco.json",
    ...     val_images="data/valid",
    ... )
    >>> result["final_weights"]                            # doctest: +SKIP
    PosixPath('runs/mayaku-n/train/best.pt')

A run directory holds, under ``train/``, the resolved ``config.yaml``, the
engine's ``recipe.json`` / ``tier.json`` / ``log.jsonl``, the self-describing
``best.pt`` and ``last.pt``, the resumable ``state.pt`` and ``metadata.json``;
the final evaluation goes to ``eval/metrics.json``.
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch

from mayaku.backends.device import DeviceKind
from mayaku.config import MayakuConfig, dump_yaml, merge_overrides, read_yaml
from mayaku.data import CocoDetection
from mayaku.data.canvas import render_canvas
from mayaku.data.coco import CocoLabels, load_coco
from mayaku.data.folder import FolderDataset, FolderLabels, load_folder
from mayaku.engine.distributed import (
    broadcast_from_main,
    get_world_size,
    init_from_env_if_needed,
    is_main_process,
    launch,
    local_device,
    resolve_ddp_device,
)
from mayaku.engine.evaluation import (
    OPERATING_MIN_GT,
    evaluate_runner,
    evaluate_runner_classifier,
    summary,
)
from mayaku.engine.trainer import load_state
from mayaku.engine.trainer import train as run
from mayaku.inference import from_pretrained
from mayaku.inference.decode import PREDICT
from mayaku.model import load_pretrained
from mayaku.model.blocks import rescale_to_init
from mayaku.model.classify import load_backbone
from mayaku.tuning import apply_auto_config, collect_set_paths
from mayaku.utils.checkpoint import (
    SIDECAR_KEY,
    build_sidecar,
    git_hash,
    read_deploy_checkpoint,
    select_final_weights,
    set_predict_conf,
    sidecar_config,
)
from mayaku.utils.download import resolve_weights

__all__ = ["evaluate", "train", "tune_predict"]

# a classifier's default canvas side (the ImageNet convention)
CLASSIFY_SIZE = 224


def train(
    config: str | Path | MayakuConfig | None = None,
    *,
    weights: str | Path | None = None,
    train_annotations: str | Path | None = None,
    train_images: str | Path | None = None,
    val_annotations: str | Path | None = None,
    val_images: str | Path | None = None,
    output_dir: str | Path | None = None,
    size_budget: int | None = None,
    num_epochs: int | None = None,
    overrides: Mapping[str, Any] | None = None,
    device: str = "auto",
    num_gpus: int = 1,
    resume: str | Path | None = None,
    log: Callable[[str], None] = print,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train a detector on a COCO split, or a classifier (``model.task``
    "classify") on class folders, ``train_images/<class>/<image>`` with no
    annotation files; returns a result dict.

    The model comes from ``config``, ``weights``, or both:

    * ``config``: a YAML path or a `MayakuConfig`. Without ``weights`` the
      model trains from scratch.
    * ``weights``: a checkpoint path or a hosted model name. It warm-starts
      training (the classifier re-initialises when the class count differs)
      and, without ``config``, also defines the architecture: its tier,
      heads and QAT setting, with everything else derived afresh.

    Auto-config (`mayaku.tuning.apply_auto_config`) fills the fields the user
    did not set -- the class count, the canvas, and when warm-starting the
    fine-tune schedule -- from the training annotations. What counts as set:
    the keys written in a YAML config, the fields set on a `MayakuConfig`,
    everything in ``overrides`` (a nested mapping, e.g.
    ``{"train": {"lr": 0.005}}``), ``size_budget`` (``input.size_budget``)
    and ``num_epochs`` (``train.epochs``).

    With ``val_annotations`` and ``val_images`` the run evaluates every
    epoch, keeps the best EMA model as ``best.pt``, and scores that
    checkpoint through the deploy path (`evaluate`) at the end. Without
    them it trains blind and ``last.pt`` is the result.

    ``num_gpus`` > 1 trains on that many GPUs of this machine, one process
    each (``device="cpu"`` runs the ranks on the CPU, for testing). Under
    ``torchrun`` (multi-node) every process calls this, ``num_gpus`` stays 1,
    and every process returns rank 0's result. The
    recipe's ``batch`` is the global batch, so the GPU count never changes
    what is trained: each GPU takes ``batch / GPUs`` images a step.

    ``resume`` continues an interrupted run from its ``state.pt`` (or the
    run's ``train/`` directory). The config comes from the state, so
    ``config``, ``weights``, ``size_budget``, ``num_epochs`` and
    ``overrides`` must be left unset; pass the same dataset paths.

    ``progress`` receives the run as data, one dict per call, as it happens:

    * ``{"event": "step", epoch, epochs, step, steps, images_per_second,
      epoch_eta_seconds, eta_seconds, lr, loss, counters, memory_bytes}`` about ten times an
      epoch (at most every 100 iterations): the epoch's running loss terms
      and assigner counters, the time left in the run (evaluation not
      counted), and the device allocator's bytes (None on the CPU). These
      are the values the log line reads at the same iterations, on its one
      host wait.
    * ``{"event": "epoch", epochs, ...}`` at each epoch end: that epoch's
      ``log.jsonl`` record (with the validation metrics and per-class AP
      under ``classes`` when there is a val split) and ``weights``, the
      EMA ``last.pt`` just written, which `mayaku.from_pretrained` loads
      while training goes on.

    With ``num_gpus`` > 1 it runs in rank 0's process, so it must be
    picklable (a module-level function, not a lambda or closure).

    Result keys: ``final_weights``, ``output_dir``, ``metrics`` (the final
    evaluation, None without a val split), ``best`` (the trainer's best
    epoch metrics), ``train_seconds``, ``eval_seconds`` and ``metadata``.
    """
    if train_images is None:
        raise ValueError("train_images is required: a COCO split's image directory (with "
                         "train_annotations), or a classifier's class folders")
    train_images = Path(train_images)
    paths = [None if p is None else Path(p) for p in (train_annotations, val_annotations, val_images)]
    train_annotations, val_annotations, val_images = paths
    # Under torchrun every process runs this call and joins the group here;
    # spawned ranks (num_gpus) start below, once the config and data are resolved.
    dev = resolve_ddp_device(device, num_gpus)
    init_from_env_if_needed(dev)
    if get_world_size() > 1 and num_gpus != 1:
        raise ValueError("under torchrun the process count is torchrun's; leave num_gpus=1")
    world = max(num_gpus, get_world_size())
    if not is_main_process():
        log = _quiet

    state = None
    if resume is not None:
        if overrides or (config, weights, size_budget, num_epochs) != (None,) * 4:
            raise ValueError("resume restores the run's own config; leave config, weights, "
                             "size_budget, num_epochs and overrides unset")
        state = load_state(resume)
        resumed = state[SIDECAR_KEY]
        cfg, stem = sidecar_config(resumed), "resume"
        train_dir = Path(resume) if Path(resume).is_dir() else Path(resume).parent
        run_dir = train_dir.parent if output_dir is None else Path(output_dir)
        pretrained = None
    else:
        cfg, stem, pinned, pretrained = _resolve_model(config, weights)
        extra: dict[str, Any] = {}
        if size_budget is not None:
            extra["input"] = {"size_budget": size_budget}
        if num_epochs is not None:
            extra["train"] = {"epochs": num_epochs}
        for ov in (overrides, extra):
            if ov:
                cfg = merge_overrides(cfg, ov)
                pinned |= collect_set_paths(ov)
        run_dir = Path(output_dir) if output_dir is not None else Path("runs") / stem

    val: tuple[Path | None, Path] | None = None
    if cfg.model.task == "classify":
        # class folders: no annotation files, a validation split is its images alone
        if train_annotations is not None or val_annotations is not None:
            raise ValueError("a classifier trains from class folders (images/<class>/...); "
                             "pass no annotation files")
        for d in (train_images, val_images):
            if d is not None and not d.is_dir():
                raise FileNotFoundError(f"class-folder directory not found: {d}")
        val = (None, val_images) if val_images is not None else None
        coco = load_folder(str(train_images))
        if state is None:
            cfg, changes = _classifier_config(cfg, coco, pinned)
    else:
        if train_annotations is None:
            raise ValueError("train_annotations (a COCO JSON) is required with train_images")
        _check_split(train_annotations, train_images)
        if val_annotations is not None and val_images is not None:
            val = val_annotations, val_images
            _check_split(*val)
        elif (val_annotations, val_images) != (None, None):
            raise ValueError("val_annotations and val_images go together")
        kp = cfg.model.keypoints
        # oriented boxes are fitted to each object's polygon, so they load like masks
        coco = load_coco(str(train_images), str(train_annotations),
                         masks=cfg.model.seg or cfg.model.obb, kpt=kp.num if kp else 0)
        if state is None:
            cfg, changes = apply_auto_config(cfg, coco, pinned, finetune=pretrained is not None)
    for path, old, new in changes if state is None else ():
        log(f"[mayaku.train] auto-config {path}: {old} -> {new}")
    if state is not None and resumed["class_names"] != coco.class_names:
        raise ValueError(f"{train_annotations or train_images} is not the dataset this run "
                         "was training on")

    if cfg.train.batch % world:          # the trainer checks too; this fails before spawning
        raise ValueError(f"train.batch {cfg.train.batch} does not split over {world} GPUs; "
                         f"use a multiple of {world}")
    canvas = cfg.input.canvas
    train_dir = run_dir / "train"
    job = _Job(cfg, coco, train_images, train_annotations, val, pretrained, state,
               train_dir, dev.kind, progress)
    device = local_device(dev.kind)
    if is_main_process():
        train_dir.mkdir(parents=True, exist_ok=True)
        dump_yaml(cfg, train_dir / "config.yaml")
    per_gpu = f", {world} GPUs x {cfg.train.batch // world}" if world > 1 else ""
    log(f"[mayaku.train] tier {cfg.model.tier}, {len(coco.cat_ids)} classes, canvas "
        f"{canvas[0]}x{canvas[1]}, {cfg.train.epochs} epochs, batch {cfg.train.batch}"
        f"{per_gpu} on {dev.kind} -> {train_dir}")

    t0 = time.time()
    if num_gpus > 1:
        launch(_run_job, num_gpus, device=dev, args=(job,))
    else:
        _run_job(job, log)
    train_seconds = time.time() - t0
    if not is_main_process():
        return broadcast_from_main({})            # rank 0's result, once it has one
    best_path = train_dir / "best.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else None
    final_weights = select_final_weights(train_dir)
    log(f"[mayaku.train] done in {train_seconds / 3600:.2f}h; final weights {final_weights}")

    metrics, eval_seconds = None, None
    if val:
        t0 = time.time()
        # the prediction threshold comes from the same pass while the
        # config leaves `train.predict.conf` at its default
        tune = cfg.model.task != "classify" and cfg.train.predict.conf == PREDICT.conf
        metrics = evaluate(final_weights, annotations=val[0], images=val[1],
                           output_dir=run_dir / "eval", device=device, operating=tune)
        eval_seconds = time.time() - t0
        log(f"[mayaku.train] {summary(metrics)}")
        if tune:
            _record_predict_conf(final_weights, metrics, log)

    cuda = device.startswith("cuda")
    metadata = {
        "config_stem": stem,
        "tier": cfg.model.tier,
        "num_classes": cfg.model.num_classes,
        "canvas_hw": list(canvas),
        "qat": cfg.model.qat,
        "epochs": cfg.train.epochs,
        "batch": cfg.train.batch,
        "world_size": world,
        "lr": cfg.train.lr,
        "final_weights": str(final_weights),
        "best": best,
        "metrics": metrics,
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "git_hash": git_hash(),
        "torch_version": torch.__version__,
        "device": device,
        "device_name": torch.cuda.get_device_name(device) if cuda else None,
    }
    (train_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return broadcast_from_main({
        "final_weights": final_weights,
        "output_dir": run_dir,
        "metrics": metrics,
        "best": best,
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "metadata": metadata,
    })


def evaluate(
    weights: str | Path,
    *,
    annotations: str | Path | None = None,
    images: str | Path,
    output_dir: str | Path | None = None,
    device: str = "auto",
    log: Callable[[str], None] = print,
    operating: bool = False,
    details: bool = False,
) -> dict[str, Any]:
    """COCO metrics of a trained model on a split, measured the way it
    deploys: ``weights`` is anything `mayaku.from_pretrained` loads -- a
    checkpoint, a hosted model name, or an exported artifact, which then runs
    in its own runtime. Returns the flat metrics dict (``AP``, ``AP50``, ...,
    with ``segm_*`` and ``kpt_*`` for models with those heads), also written
    to ``<output_dir>/metrics.json`` when ``output_dir`` is set. A
    classifier is scored on class folders (``images`` alone, no
    ``annotations``): ``top1`` and ``top5``. ``operating`` adds the
    prediction score threshold this split supports (``predict_conf`` with
    its ``predict_precision``, ``predict_recall`` and ``predict_f1``; see
    `mayaku.engine.evaluation.operating_point`).

    ``details`` adds what the model gets right and wrong, class by class and
    object by object, from the same pass (written to
    ``<output_dir>/details.json``, while ``metrics.json`` stays flat):

    * ``classes``: ``{name: {AP, AP50, AP75, precision, recall, f1, gt, tp,
      fp, fn}}``, with ``segm_*`` / ``kpt_*`` AP for those heads.
    * ``confusion``: ``{"labels", "matrix"}``, rows the true class and
      columns the predicted one, "background" last.
    * ``errors``: one record per mistake, ``{image_id, kind, class,
      predicted_class, score, box, gt_box, ann_id, iou}`` with the split's
      own ids and COCO ``[x, y, w, h]`` boxes. ``kind`` is "background",
      "missed", "wrong_class", "localization" or "duplicate". The most
      confident detection errors come first, then the largest missed
      objects.
    * ``details_conf``: the score threshold all of these are measured at,
      the model's own prediction threshold (the one ``operating`` picks when
      it is set), with one-to-one matching at IoU 0.5.

    A classifier's details are its per-class precision / recall / F1, its
    confusion matrix and its misclassified images (``file`` in place of
    ``image_id``). Oriented-box models are not covered yet. See
    `mayaku.engine.evaluation.error_analysis` for the matching rules."""
    runner = from_pretrained(weights, device=device)
    metrics: dict[str, Any]
    if runner.sidecar.get("task") == "classify":
        if annotations is not None:
            raise ValueError("a classifier is scored on class folders; pass images only")
        metrics = evaluate_runner_classifier(runner, Path(images), log=log, details=details)
    else:
        if annotations is None:
            raise ValueError("annotations (a COCO JSON) are required to score a detector")
        annotations, images = Path(annotations), Path(images)
        _check_split(annotations, images)
        metrics = evaluate_runner(runner, images, annotations, log=log, operating=operating,
                                  details=details)
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        extra = {k: metrics[k] for k in _DETAIL_KEYS if k in metrics}
        flat = {k: v for k, v in metrics.items() if k not in extra}
        (out / "metrics.json").write_text(json.dumps(flat, indent=2))
        if extra:
            (out / "details.json").write_text(json.dumps(extra))
    return metrics


# the keys `evaluate(details=True)` adds, kept out of metrics.json
_DETAIL_KEYS = ("classes", "confusion", "errors", "details_conf")


def tune_predict(
    weights: str | Path,
    *,
    annotations: str | Path,
    images: str | Path,
    output: str | Path | None = None,
    device: str = "auto",
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Choose a checkpoint's prediction score threshold on a validation split
    and record it in the checkpoint (in place, or written to ``output``):
    the step training runs at its end, for a checkpoint trained without it
    or a different split. Returns the metrics, with ``predict_conf`` when the
    split was large enough to choose from."""
    path = resolve_weights(weights)
    if path.suffix not in (".pt", ".pth"):
        raise ValueError(f"{path}: a checkpoint (.pt / .pth) records the threshold; export after tuning")
    metrics = evaluate(path, annotations=annotations, images=images, device=device, log=log,
                       operating=True)
    _record_predict_conf(path, metrics, log, output)
    return metrics


def _record_predict_conf(path: Path, metrics: Mapping[str, Any], log: Callable[[str], None],
                         out: str | Path | None = None) -> None:
    """Write the metrics' ``predict_conf`` into the checkpoint, or say why not."""
    if "predict_conf" not in metrics:
        log(f"[mayaku.train] prediction threshold kept at {PREDICT.conf:g}: fewer than "
            f"{OPERATING_MIN_GT} validation objects to choose from")
        return
    note = {k: metrics[k] for k in ("predict_precision", "predict_recall", "predict_f1")}
    dest = set_predict_conf(path, metrics["predict_conf"], out,
                            {**note, "rule": "best F1 on the validation split"})
    log(f"[mayaku.train] prediction threshold {metrics['predict_conf']:g} (precision "
        f"{note['predict_precision']:.3f}, recall {note['predict_recall']:.3f}, F1 "
        f"{note['predict_f1']:.3f} on the validation split) -> {dest}")


def _resolve_model(
    config: str | Path | MayakuConfig | None, weights: str | Path | None,
) -> tuple[MayakuConfig, str, set[str], dict[str, Any] | None]:
    """``(cfg, run name, user-set paths, pretrained state or None)`` from the
    model source(s); see `train`."""
    pretrained, ckpt_cfg, stem = None, None, "mayaku_run"
    if weights is not None:
        path = resolve_weights(weights)
        _, ckpt_cfg, pretrained = read_deploy_checkpoint(path)
        stem = path.stem
    if isinstance(config, MayakuConfig):
        # the fields set on it are the user's; a recipe given whole is all set
        return config, stem, collect_set_paths(config.model_dump(exclude_unset=True)), pretrained
    if config is not None:
        raw, cfg = read_yaml(config)
        return cfg, Path(config).stem, collect_set_paths(raw), pretrained
    if ckpt_cfg is None:
        return MayakuConfig(), stem, set(), None
    # The checkpoint defines the network; the data and this run define the rest.
    return MayakuConfig(model=ckpt_cfg.model.architecture()), stem, set(), pretrained


@dataclasses.dataclass
class _Job:
    """What each training rank needs: the resolved config and the parsed
    training labels (sent to spawned ranks, not re-parsed), the splits, the
    warm-start or resume state, and where to write."""

    cfg: MayakuConfig
    coco: CocoLabels | FolderLabels
    train_images: Path
    train_annotations: Path | None
    val: tuple[Path | None, Path] | None
    pretrained: dict[str, Any] | None
    state: dict[str, Any] | None
    train_dir: Path
    device_kind: DeviceKind
    progress: Callable[[dict[str, Any]], None] | None = None


def _run_job(job: _Job, log: Callable[[str], None] = print) -> None:
    """Build the datasets and the model and train: the part every rank runs.
    Only rank 0 evaluates and writes, so only it reads the validation split
    and describes the checkpoints."""
    cfg, main = job.cfg, is_main_process()
    if not main:
        log = _quiet
    canvas = cfg.input.canvas
    train_ds: FolderDataset | CocoDetection
    val_ds: FolderDataset | CocoDetection | None
    if cfg.model.task == "classify":
        train_ds = FolderDataset(str(job.train_images), canvas, aug=cfg.train.aug,
                                 seed=cfg.train.seed, labels=job.coco)
        val_ds = FolderDataset(str(job.val[1]), canvas,
                               labels=load_folder(str(job.val[1]), job.coco.class_names)) \
            if job.val and main else None
    else:
        kp = cfg.model.keypoints
        labels: dict[str, Any] = dict(masks=cfg.model.seg, kpt=kp.num if kp else 0,
                                      obb=cfg.model.obb)
        render = render_canvas(canvas, cfg.train.multiscale_max, cfg.model.align)
        if render != canvas:
            log(f"[mayaku.train] render canvas {render[0]}x{render[1]} "
                f"(multiscale_max {cfg.train.multiscale_max})")
        train_ds = CocoDetection(str(job.train_images), str(job.train_annotations), render,
                                 aug=cfg.train.aug, seed=cfg.train.seed, coco=job.coco, **labels)
        val_ds = CocoDetection(str(job.val[1]), str(job.val[0]), canvas, **labels) \
            if job.val and main else None
    # the layers the checkpoint does not fill (a fine-tune's classifier) start
    # from the seed too, so a run is repeated by repeating its seed
    torch.manual_seed(cfg.train.seed)
    model = cfg.model.build(canvas)
    if job.pretrained is not None and cfg.model.task == "classify":
        # the backbone, and the head when it fits
        info = load_backbone(model, job.pretrained)
        log("[mayaku.train] backbone warm-started" + ("" if info["head"] else ", head fresh"))
    elif job.pretrained is not None:
        info = load_pretrained(model, job.pretrained)
        if info["reinitialised"]:
            log(f"[mayaku.train] classifier re-initialised for {model.nc} classes")
    if job.pretrained is not None and cfg.train.rescale_pretrained:
        n = rescale_to_init(model, cfg.train.rescale_pretrained)
        log(f"[mayaku.train] {n} pretrained convs lifted to {cfg.train.rescale_pretrained:g}x "
            "their initial weight norm")
    run(model, train_ds, val_ds, cfg.train, device=local_device(job.device_kind),
        out=str(job.train_dir), workers=cfg.dataloader.num_workers, log=log,
        sidecar=build_sidecar(cfg, job.coco.class_names, model) if main else None,
        resume=job.state, progress=job.progress)


def _classifier_config(cfg: MayakuConfig, data: FolderLabels,
                       user_set_paths: set[str]) -> tuple[MayakuConfig, list[tuple[str, Any, Any]]]:
    """A classifier's config from its class folders: the class count, the
    canvas (square, 224 unless the size budget was set), and the detection
    heads a warm-start checkpoint may have described turned off. Returns
    the config and its ``(path, old, new)`` changes."""
    nc = len(data.class_names)
    if cfg.model.num_classes not in (None, nc):
        raise ValueError(f"model.num_classes is {cfg.model.num_classes} and {data.root} "
                         f"has {nc} class folders")
    side = cfg.input.size_budget if "input.size_budget" in user_set_paths else CLASSIFY_SIZE
    ov: dict[str, dict[str, Any]] = {"model": {"num_classes": nc, "seg": False, "keypoints": None, "obb": False},
          "input": {"size_budget": side, "canvas_hw": cfg.input.canvas_hw or (side, side)}}
    new = merge_overrides(cfg, ov)
    before, after = cfg.model_dump(mode="json"), new.model_dump(mode="json")
    changes = [(f"{g}.{k}", before[g][k], after[g][k]) for g in ov for k in ov[g]
               if before[g][k] != after[g][k]]
    return new, changes


def _quiet(*_: Any) -> None:
    """The log of a rank other than 0."""


def _check_split(annotations: Path, images: Path) -> None:
    if not annotations.is_file():
        raise FileNotFoundError(f"annotation file not found: {annotations}")
    if not images.is_dir():
        raise NotADirectoryError(f"image directory not found: {images}")

