"""Auto-config: derive the fields a user left unset from the training data.

Two kinds of override, both skipped for any field the user set explicitly:

* **Structural facts**, at any dataset size: the class count, the canvas (the
  data's aspect under the size budget, `mayaku.data.canvas.canvas_for_data`),
  for a keypoint model, the keypoint names and left/right flip pairs the
  annotations define, and the mask branch turned off when the annotations
  carry no masks (a segmentation checkpoint fine-tuned on box-only data).
* **The fine-tune recipe**, applied only when training starts from pretrained
  weights and the dataset has at least `MIN_IMAGES_FOR_AUTO_CONFIG` images:
  run length, the clean final stage, the assigner, the optimizer and its
  learning rate (by tier, and by class count for AdamW) and, on small
  datasets, mosaic strength. Everything else stays the recipe's own
  (`mayaku.engine.trainer.Recipe`). A from-scratch run keeps its recipe.

With ``auto_config.enabled`` False nothing is tuned, but a model cannot be
built without a class count and a canvas: left unset, they are filled plainly
-- the data's class count, a square canvas at the size budget. A class count
that disagrees with the data raises either way.

Auto-config adapts the run to the data; beyond dropping a mask branch the
data cannot train, it never changes the model or its loss. The only fields
it may set are listed in `AUTO_PATHS`, and a test holds every override to
that list.

The fine-tune numbers below follow babasu's measured recipe. The mosaic
strength on small datasets is carried over from mayaku 2.x and still open.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Collection, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Final

from mayaku.config import MayakuConfig, merge_overrides
from mayaku.data.canvas import canvas_for_data, snap_max_content

if TYPE_CHECKING:
    from mayaku.data.coco import CocoLabels

__all__ = ["AUTO_PATHS", "MIN_IMAGES_FOR_AUTO_CONFIG", "apply_auto_config", "collect_set_paths"]

#: The optimizer and its learning rate, set together or not at all: a user who
#: sets either keeps the recipe's other rather than a mix.
OPTIMIZER_PATHS: Final = frozenset({"train.optimizer", "train.lr"})

#: Every dotted config path auto-config may set. Anything else -- the tier,
#: the heads, QAT, the loss -- belongs to the user or the checkpoint.
AUTO_PATHS: Final = OPTIMIZER_PATHS | frozenset({
    "model.num_classes",
    "model.seg",
    "model.keypoints.names",
    "model.keypoints.flip_pairs",
    "input.size_budget",
    "input.canvas_hw",
    "train.epochs",
    "train.final_frac",
    "train.assigner_warmup",
    "train.aug.mosaic",
})

#: Below this image count there is too little signal to pick a fine-tune
#: schedule; only the structural facts are applied.
MIN_IMAGES_FOR_AUTO_CONFIG: Final = 10

# Lower bound when auto-config caps `input.size_budget` at 2x median native
# image resolution so tiny low-res datasets (e.g. 224-300 px) are not blown up
# 3-4x while 640 px+ datasets keep the full 896 default.
MIN_AUTO_SIZE_BUDGET: Final = 512
MAX_NATIVE_UPSCALE: Final = 2.0
_SMALL_CHIP_TIERS: Final = frozenset({"pico", "tiny", "micro"})

# Fine-tune run length, at any dataset size (babasu, YOLO and RF-DETR all
# fine-tune for 100 epochs).
FINETUNE_EPOCHS: Final = 100

# The share of the run, at the end, trained on clean (mosaic-free) images.
# Starting from pretrained weights the predictions already mean something, so
# the task-aligned assigner runs from the first epoch. Both measured better
# than the from-scratch values (0.16, 5 ATSS epochs) for warm starts.
FINETUNE_FINAL_FRAC: Final = 0.2

# Tiers that fine-tune with AdamW at max(ADAMW_MIN_LR, ADAMW_LR / (4 + classes))
# on small/medium class counts (`nc <= ADAMW_MAX_CLASSES`), the fit Ultralytics'
# automatic optimizer choice uses; many-class datasets (e.g. COCO-80) and larger
# tiers keep the recipe's SGD 0.01 so newly initialized heads are not starved.
# Measured paired on small datasets: nano gains about half an AP from AdamW
# (44 datasets), medium loses about as much (24); s and l are unmeasured.
ADAMW_TIERS: Final = frozenset({"pico", "tiny", "micro", "n"})
ADAMW_LR: Final = 0.01
ADAMW_MIN_LR: Final = 0.0005
ADAMW_MAX_CLASSES: Final = 30

# (upper exclusive image count, mosaic probability) for small datasets, carried
# over from mayaku 2.x; larger ones keep the recipe's own augmentation.
_MOSAIC_BY_SIZE: Final = (
    (500, 0.1),
    (2_000, 0.2),
    (5_000, 0.3),
)


def _auto_size_budget(coco: CocoLabels, cfg: MayakuConfig) -> int:
    """Cap `cfg.input.size_budget` at `MAX_NATIVE_UPSCALE` times the dataset's
    median native `sqrt(H * W)` (snapped down to `cfg.model.align`, floored at
    `MIN_AUTO_SIZE_BUDGET`) for standard tiers so tiny low-res images are not
    upscaled 3-4x."""
    budget = cfg.input.size_budget
    if len(coco.shapes) == 0 or cfg.model.tier in _SMALL_CHIP_TIERS:
        return budget
    native = statistics.median(math.sqrt(h * w) for h, w in coco.shapes)
    align = cfg.model.align
    cap = max(MIN_AUTO_SIZE_BUDGET, (int(MAX_NATIVE_UPSCALE * native) // align) * align)
    return min(budget, cap)


def _structural(coco: CocoLabels, cfg: MayakuConfig, budget_pinned: bool = False) -> dict[str, Any]:
    """The dataset's structural facts as config overrides."""
    budget = cfg.input.size_budget if budget_pinned else _auto_size_budget(coco, cfg)
    inp: dict[str, Any] = {
        "canvas_hw": canvas_for_data(coco.shapes, budget, cfg.model.align),
    }
    if budget != cfg.input.size_budget:
        inp["size_budget"] = budget
    out: dict[str, Any] = {
        "model": {"num_classes": len(coco.cat_ids)},
        "input": inp,
    }
    if cfg.model.seg and not coco.has_masks:
        # a segmentation checkpoint fine-tuned on box-only data: no mask to learn
        out["model"]["seg"] = False
    if cfg.model.keypoints is not None and coco.kpt_names:
        out["model"]["keypoints"] = {"names": tuple(coco.kpt_names),
                                     "flip_pairs": coco.kpt_flip_pairs}
    return out


def _required(coco: CocoLabels, cfg: MayakuConfig) -> dict[str, Any]:
    """The class count and canvas still unset after tuning, filled plainly;
    raises when a set class count disagrees with the data."""
    nc = len(coco.cat_ids)
    out: dict[str, Any] = {}
    if cfg.model.num_classes is None:
        out["model"] = {"num_classes": nc}
    elif cfg.model.num_classes != nc:
        raise ValueError(f"model.num_classes is {cfg.model.num_classes} and the training "
                         f"annotations have {nc} categories")
    if cfg.input.canvas_hw is None:
        out["input"] = {"canvas_hw": snap_max_content(cfg.input.size_budget ** 2, 1.0,
                                                      cfg.model.align)}
    return out


def _finetune(num_images: int, nc: int, tier: str, optimizer: bool = True) -> dict[str, Any]:
    """The fine-tune recipe for a dataset of this size and class count on
    this tier, the optimizer included unless `optimizer` is False; empty
    below `MIN_IMAGES_FOR_AUTO_CONFIG`."""
    if num_images < MIN_IMAGES_FOR_AUTO_CONFIG:
        return {}
    train: dict[str, Any] = {"epochs": FINETUNE_EPOCHS, "final_frac": FINETUNE_FINAL_FRAC,
                             "assigner_warmup": 0}
    if optimizer and tier in ADAMW_TIERS and nc <= ADAMW_MAX_CLASSES:
        train |= {"optimizer": "adamw",
                  "lr": max(ADAMW_MIN_LR, round(ADAMW_LR / (4 + nc), 6))}
    mosaic = next((m for upper, m in _MOSAIC_BY_SIZE if num_images < upper), None)
    if mosaic is not None:
        train["aug"] = {"mosaic": mosaic}
    return {"train": train}


def apply_auto_config(cfg: MayakuConfig, coco: CocoLabels, user_set_paths: Collection[str] = (),
                      finetune: bool = True) -> tuple[MayakuConfig, list[tuple[str, Any, Any]]]:
    """`cfg` with the auto-derived fields filled in from the training
    annotations `coco` (`mayaku.data.coco.CocoLabels`), and the list of
    ``(path, old, new)`` changes made. Paths in `user_set_paths` are never
    touched; `finetune` False (training from scratch) applies the structural
    facts only. With ``auto_config.enabled`` False only the class count and
    canvas are filled, when unset (see the module docstring).
    """
    overrides: dict[str, Any] = {}
    if cfg.auto_config.enabled:
        pinned = set(user_set_paths)
        tuned = (_finetune(len(coco.shapes), len(coco.cat_ids), cfg.model.tier,
                           optimizer=not OPTIMIZER_PATHS & pinned)
                 if finetune else {})
        budget_pinned = bool({"input.size_budget", "input.canvas_hw"} & pinned)
        overrides = _structural(coco, cfg, budget_pinned=budget_pinned) | tuned
        overrides = _filter_unset(overrides, user_set_paths)
    new = merge_overrides(cfg, overrides)
    required = _required(coco, new)
    new = merge_overrides(new, required)
    before = dict(_walk_leaves(cfg.model_dump(mode="json")))
    after = dict(_walk_leaves(new.model_dump(mode="json")))
    paths = {p for ov in (overrides, required) for p, _ in _walk_leaves(ov)}
    changes = [(p, before.get(p), after[p]) for p in sorted(paths) if before.get(p) != after[p]]
    return new, changes


def collect_set_paths(raw: Any) -> set[str]:
    """Dotted paths of every leaf in a parsed user config, e.g.
    ``{"train": {"lr": 0.01}}`` -> ``{"train.lr"}``: the fields auto-config
    must leave alone."""
    return {p for p, _ in _walk_leaves(raw)}


def _walk_leaves(payload: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    """``(dotted_path, value)`` for every leaf of a nested mapping."""
    if isinstance(payload, Mapping):
        for k, v in payload.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, Mapping):
                yield from _walk_leaves(v, path)
            else:
                yield path, v


def _filter_unset(overrides: Mapping[str, Any], user_set_paths: Collection[str],
                  prefix: str = "") -> dict[str, Any]:
    """`overrides` without the paths the user set; empty branches pruned."""
    result: dict[str, Any] = {}
    for k, v in overrides.items():
        path = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            sub = _filter_unset(v, user_set_paths, path)
            if sub:
                result[k] = sub
        elif path not in user_set_paths:
            result[k] = v
    return result
