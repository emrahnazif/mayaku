"""The ``mayaku`` command line: argument plumbing over the Python API.

    mayaku train [CONFIG] [--weights W] --annotations A --images I
                 [--val-annotations VA --val-images VI] [--output DIR]
                 [--epochs N] [--size-budget S] [--set key=value ...]
                 [--device D] [--resume STATE]
    mayaku eval WEIGHTS --annotations A --images I [--output DIR] [--device D]
    mayaku predict WEIGHTS SOURCE [--conf C] [--output PATH] [--device D]
    mayaku export TARGET WEIGHTS [--output FILE]
    mayaku download [NAME] [--list] [--all]

``--set`` takes any config field by its dotted path, e.g.
``--set train.lr=0.005 --set model.tier=s``; the value is read as YAML.
WEIGHTS is a checkpoint, a hosted model name, or (eval, predict) an exported
artifact.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import pydantic
import typer

from mayaku.api import evaluate, train, tune_predict
from mayaku.cli import media
from mayaku.config import parse_assignments
from mayaku.engine.evaluation import rle
from mayaku.inference import Detections, Predictor, from_pretrained
from mayaku.inference.decode import Classification
from mayaku.inference.export import TARGETS
from mayaku.inference.preprocess import read_bgr
from mayaku.model import obb
from mayaku.utils.download import (
    DEFAULT_MANIFEST_URL,
    download_model,
    list_models,
    resolve_weights,
)
from mayaku.utils.requirements import require

app = typer.Typer(
    name="mayaku",
    help="Train, evaluate, run and export mayaku detectors.",
    no_args_is_help=True,
    add_completion=False,
)

_WEIGHTS_HELP = "A checkpoint, a hosted model name, or an exported artifact."


@app.command("train")
def _train(
    config: Path | None = typer.Argument(
        None, exists=True, dir_okay=False,
        help="YAML config. Optional with --weights, which then defines the architecture."),
    weights: str | None = typer.Option(
        None, "--weights", help="Checkpoint or hosted model name to warm-start from."),
    annotations: Path | None = typer.Option(
        None, "--annotations", exists=True, dir_okay=False,
        help="Train COCO annotation JSON (a classifier takes none: its --images are class folders)."),
    images: Path = typer.Option(..., "--images", exists=True, file_okay=False,
                                help="Train image directory, or a classifier's class folders."),
    val_annotations: Path | None = typer.Option(
        None, "--val-annotations", exists=True, dir_okay=False,
        help="Validation COCO JSON; enables per-epoch evaluation."),
    val_images: Path | None = typer.Option(
        None, "--val-images", exists=True, file_okay=False, help="Validation images."),
    output: Path | None = typer.Option(
        None, "--output", file_okay=False, help="Run directory; default ./runs/<name>."),
    epochs: int | None = typer.Option(None, "--epochs", min=1, help="Sets train.epochs."),
    size_budget: int | None = typer.Option(
        None, "--size-budget", help="Sets input.size_budget: the canvas's square-equivalent side."),
    assignments: list[str] = typer.Option(
        [], "--set", help="Set a config field: --set train.lr=0.005 (repeatable)."),
    device: str = typer.Option("auto", "--device", help="cuda, mps or cpu; default auto."),
    num_gpus: int = typer.Option(1, "--num-gpus", min=1, help="GPUs to train on."),
    resume: Path | None = typer.Option(
        None, "--resume", exists=True,
        help="Continue a run from its state.pt (or its train/ directory)."),
) -> None:
    """Train a detector, or a classifier with --set model.task=classify; the
    command-line form of `mayaku.train`."""
    try:
        overrides = parse_assignments(assignments)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--set") from exc
    try:
        result = train(
            config, weights=weights,
            train_annotations=annotations, train_images=images,
            val_annotations=val_annotations, val_images=val_images,
            output_dir=output, size_budget=size_budget, num_epochs=epochs,
            overrides=overrides, device=device, num_gpus=num_gpus, resume=resume,
        )
    except pydantic.ValidationError as exc:     # a config value the schema rejects
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"final weights: {result['final_weights']}")


@app.command("eval")
def _eval(
    weights: str = typer.Argument(..., help=_WEIGHTS_HELP),
    annotations: Path | None = typer.Option(
        None, "--annotations", exists=True, dir_okay=False,
        help="COCO annotation JSON (none for a classifier, scored on class folders)."),
    images: Path = typer.Option(..., "--images", exists=True, file_okay=False, help="Image directory."),
    output: Path | None = typer.Option(
        None, "--output", file_okay=False, help="Directory to write metrics.json to."),
    device: str = typer.Option("auto", "--device", help="cuda, mps or cpu; default auto."),
) -> None:
    """COCO metrics on a split; the command-line form of `mayaku.evaluate`."""
    metrics = evaluate(weights, annotations=annotations, images=images,
                       output_dir=output, device=device)
    typer.echo(json.dumps(metrics, indent=2))


@app.command("predict")
def _predict(
    weights: str = typer.Argument(..., help=_WEIGHTS_HELP),
    source: Path = typer.Argument(..., exists=True,
                                  help="An image, a folder of images or a video."),
    conf: float | None = typer.Option(
        None, "--conf", help="Score threshold; default the model's prediction setting (0.4 unless "
             "it records its own)."),
    output: Path | None = typer.Option(
        None, "--output", help="A .json file for the results; any other path gets them drawn: "
        "an image or a folder for images, a video for a video."),
    device: str = typer.Option("auto", "--device", help="cuda, mps or cpu; default auto."),
) -> None:
    """Detect objects in an image, a folder of images or a video (or classify
    images): print the results as JSON, write them, or draw them."""
    folder, clip = source.is_dir(), media.is_video(source)
    files = media.images_in(source) if folder else [source]
    drawn = output if output is not None and output.suffix.lower() != ".json" else None
    # every argument check, and PixelFlow's install, before the model loads
    if not files:
        raise typer.BadParameter(f"no images in {source}")
    if drawn is not None:
        if clip and not media.is_video(drawn):
            raise typer.BadParameter("a video is drawn into a video file (e.g. out.mp4)")
        if folder and drawn.suffix:
            raise typer.BadParameter("a folder of images is drawn into a folder")
        if not (clip or folder) and drawn.suffix and not media.is_image(drawn):
            raise typer.BadParameter("an image is drawn into an image file or a folder")
        pf = require("pixelflow")
    runner = from_pretrained(weights, device=device)
    names = runner.class_names
    if drawn is not None and runner.sidecar.get("task") == "classify":
        raise typer.BadParameter("drawing is for detectors; a classifier writes JSON")

    if drawn is not None:
        if clip:
            with media.video(source) as (fps, frames):
                n = media.write_video(drawn, fps, (
                    media.draw(pf, f, runner(f, conf), names) for f in frames))
            typer.echo(f"{n} frames -> {drawn}")
            return
        (drawn.parent if drawn.suffix else drawn).mkdir(parents=True, exist_ok=True)
        for f in files:
            image = read_bgr(f)
            dest = drawn if drawn.suffix else drawn / f.name    # a file, or into a folder
            cv2.imwrite(str(dest), media.draw(pf, image, runner(image, conf), names))
        typer.echo(str(drawn))
        return
    payload: Any
    if clip:
        with media.video(source) as (fps, frames):
            payload = {"video": str(source), "fps": round(fps, 3), "frames": [
                {"frame": i, **_payload(runner(f, conf), names)} for i, f in enumerate(frames)]}
    else:
        items = [{"image": str(f), **_payload(runner(f, conf), names)} for f in files]
        payload = items if folder else items[0]
    text = json.dumps(payload, indent=2)
    if output is None:
        typer.echo(text)
    else:
        output.write_text(text)


def _payload(result: Detections | Classification, names: list[str]) -> dict[str, Any]:
    """One image's results as JSON: its top-5 classes, or its detections."""
    if isinstance(result, Classification):
        return {"classes": [{"class_id": c, "class": names[c], "score": round(p, 4)}
                            for c, p in result.top(5)]}
    return {"detections": _to_json(result, names)}


@app.command("export")
def _export(
    target: str = typer.Argument(
        ..., help="auto (the fastest for this machine), onnx, coreml, openvino or tensorrt."),
    weights: str = typer.Argument(..., help="A checkpoint or a hosted model name."),
    output: Path | None = typer.Option(None, "--output", help="Artifact path."),
    precision: str | None = typer.Option(
        None, "--precision",
        help="fp32, fp16 or int8 (int8: quantization-aware models); default per target."),
) -> None:
    """Export a trained model to a deployment target, sidecar embedded; the
    artifact's outputs are checked against the model before it is kept."""
    if target not in ("auto", *TARGETS):    # before the weights, which may download
        raise typer.BadParameter(
            f"unknown export target {target!r}; available: auto, {', '.join(TARGETS)}")
    path = resolve_weights(weights)
    predictor = Predictor.from_checkpoint(path, device="cpu")
    try:        # export() adds the target's extension
        out = predictor.export(target, output or path.with_suffix(""), precision)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(str(out))


@app.command("tune-predict")
def _tune_predict(
    weights: str = typer.Argument(..., help="A checkpoint or a hosted model name."),
    annotations: Path = typer.Option(..., "--annotations", exists=True, dir_okay=False,
                                     help="COCO annotation JSON of a validation split."),
    images: Path = typer.Option(..., "--images", exists=True, file_okay=False, help="Image directory."),
    output: Path | None = typer.Option(
        None, "--output", help="Write the tuned checkpoint here instead of in place."),
    device: str = typer.Option("auto", "--device", help="cuda, mps or cpu; default auto."),
) -> None:
    """Choose the prediction score threshold on a validation split and record
    it in the checkpoint, as training does at its end."""
    metrics = tune_predict(weights, annotations=annotations, images=images, output=output,
                           device=device)
    typer.echo(json.dumps({k: v for k, v in metrics.items() if k.startswith("predict_")} or
                          {"predict_conf": None}, indent=2))


@app.command("download")
def _download(
    name: str | None = typer.Argument(None, help="Model name from the hosted manifest."),
    cache_dir: Path | None = typer.Option(
        None, "--cache-dir", help="Download directory; default the current directory."),
    manifest_url: str = typer.Option(
        DEFAULT_MANIFEST_URL, "--manifest-url", help="Manifest URL, for a mirror."),
    list_models_: bool = typer.Option(False, "--list", help="List the hosted models."),
    download_all: bool = typer.Option(False, "--all", help="Fetch every hosted model."),
    no_verify: bool = typer.Option(False, "--no-verify", help="Skip the SHA256 check."),
) -> None:
    """Fetch hosted model checkpoints: one by name, or --all; --list shows them."""
    if list_models_ or download_all:
        index = list_models(manifest_url=manifest_url)
        if list_models_:
            for task in sorted(index):
                typer.echo(f"{task}:\n" + "".join(f"  {n}\n" for n in index[task]))
            return
        names = [n for task in index.values() for n in task]
    elif name is not None:
        names = [name]
    else:
        raise typer.BadParameter("pass a model name, --list or --all")
    for n in names:
        path = download_model(n, cache_dir=cache_dir, manifest_url=manifest_url,
                              verify_sha256=not no_verify)
        typer.echo(f"{n}: {path}")


def _to_json(dets: Detections, class_names: list[str]) -> list[dict[str, Any]]:
    """`Detections` as one JSON object per detection: an xyxy box in the
    image's pixels, keypoints as (x, y, visibility), a mask as COCO RLE, an
    oriented box as (cx, cy, w, h, theta in radians) plus its four corners."""
    out = []
    for k in range(len(dets)):
        c = int(dets.labels[k])
        d: dict[str, Any] = {"class_id": c, "class": class_names[c],
                             "score": round(float(dets.scores[k]), 4),
                             "box_xyxy": [round(v, 2) for v in dets.boxes[k].tolist()]}
        if dets.keypoints is not None:
            d["keypoints"] = [[round(v, 2) for v in p] for p in dets.keypoints[k].tolist()]
        if dets.masks is not None:
            d["segmentation"] = rle(dets.masks[k])
        if dets.rboxes is not None:
            d["rbox_xywhr"] = [round(v, 4) for v in dets.rboxes[k].tolist()]
            d["corners"] = [[round(v, 2) for v in p] for p in obb.corners(dets.rboxes[k]).tolist()]
        out.append(d)
    return out


def main() -> None:
    app()
