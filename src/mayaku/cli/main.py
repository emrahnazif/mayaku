"""The ``mayaku`` command line: argument plumbing over the Python API.

    mayaku train [CONFIG] [--weights W] --annotations A --images I
                 [--val-annotations VA --val-images VI] [--output DIR]
                 [--epochs N] [--size-budget S] [--set key=value ...]
                 [--device D] [--resume STATE]
    mayaku eval WEIGHTS --annotations A --images I [--output DIR] [--device D]
    mayaku predict WEIGHTS SOURCE [--conf C] [--output PATH] [--device D]
    mayaku export TARGET WEIGHTS [--output FILE] [--precision P] [--raw-engine]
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
from mayaku.config import parse_assignments
from mayaku.engine.evaluation import rle
from mayaku.inference import Detections, Predictor, from_pretrained
from mayaku.inference.decode import Classification
from mayaku.inference.export import TARGETS, resolve_target
from mayaku.inference.render import (
    is_image_path,
    is_video_path,
    list_images,
    open_video,
    read_frames,
    render_image,
    render_video,
)
from mayaku.inference.runner import Runner
from mayaku.model import obb
from mayaku.utils.download import (
    DEFAULT_MANIFEST_URL,
    download_model,
    list_models,
    resolve_weights,
)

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
    image: Path = typer.Argument(..., exists=True, help="An image file, a folder of images, or a video file."),
    conf: float | None = typer.Option(
        None, "--conf", help="Score threshold; default the model's prediction setting (0.4 unless "
             "it records its own)."),
    output: Path | None = typer.Option(
        None, "--output",
        help="Output path: .json for predictions, or an image / video / folder to render with PixelFlow."),
    device: str = typer.Option("auto", "--device", help="cuda, mps or cpu; default auto."),
) -> None:
    """Detect objects in an image, folder or video (or classify images) and
    print JSON, write JSON, or render visual output via PixelFlow."""
    # every argument check comes before the model loads
    visual = None if output is None or output.suffix.lower() == ".json" else output
    is_dir = image.is_dir()
    is_video = not is_dir and is_video_path(image)
    files = list_images(image) if is_dir else [image]
    if not files:
        raise typer.BadParameter(f"no images found in {image}")
    if visual is not None:
        if is_dir and (is_image_path(visual) or is_video_path(visual)):
            raise typer.BadParameter("for an input directory, --output must be a .json file or an output directory")
        if is_video and not is_video_path(visual):
            raise typer.BadParameter("for a video input, --output must be a .json file or a video file (e.g. out.mp4)")
        into_dir = is_dir or visual.is_dir() or visual.suffix == ""
        if not (is_video or into_dir or is_image_path(visual)):
            raise typer.BadParameter("for a single image, --output must be a .json file, an image path, or a directory")

    runner = from_pretrained(weights, device=device)
    try:
        if visual is None:
            payload: Any
            if is_video:
                payload = _predict_video(runner, image, conf)
            else:
                items = [{"image": str(p), **_to_payload(runner(p, conf), runner.class_names)}
                         for p in files]
                payload = items if is_dir else items[0]
            _emit_json(payload, output)
        elif is_video:
            typer.echo(f"{render_video(runner, image, visual, conf)} frames -> {visual}")
        else:
            for p in files:
                dest = visual / p.name if into_dir else visual
                render_image(runner, p, dest, conf)
            typer.echo(f"{len(files)} images -> {visual}" if is_dir else str(dest))
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _emit_json(payload: Any, output: Path | None) -> None:
    text = json.dumps(payload, indent=2)
    if output is None:
        typer.echo(text)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")


def _to_payload(result: Detections | Classification, names: list[str]) -> dict[str, Any]:
    if isinstance(result, Classification):
        return {"classes": [
            {"class_id": c, "class": names[c], "score": round(p, 4)} for c, p in result.top(5)]}
    return {"detections": _to_json(result, names)}


def _predict_video(runner: Runner, path: Path, conf: float | None) -> dict[str, Any]:
    names = runner.class_names
    with open_video(path) as cap:
        fps = round(float(cap.get(cv2.CAP_PROP_FPS) or 0.0), 3)
        frames = [{"frame": i, **_to_payload(runner(frame, conf), names)}
                  for i, frame in enumerate(read_frames(cap))]
    return {"video": str(path), "fps": fps, "frames": frames}


@app.command("export")
def _export(
    target: str = typer.Argument(..., help="auto (the fastest for this machine), onnx, coreml, openvino or tensorrt."),
    weights: str = typer.Argument(..., help="A checkpoint or a hosted model name."),
    output: Path | None = typer.Option(None, "--output", help="Artifact path."),
    precision: str | None = typer.Option(
        None, "--precision",
        help="fp32, fp16 or int8 (int8: quantization-aware models); default per target."),
    raw_engine: bool = typer.Option(
        False, "--raw-engine",
        help="Write a bare TensorRT .engine with a .json sidecar next to it (for trtexec / DeepStream)."),
) -> None:
    """Export a trained model to a deployment target, sidecar embedded; the
    artifact's outputs are checked against the model before it is kept."""
    try:        # before the weights, which may download
        target = resolve_target(target)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if raw_engine and target != "tensorrt":
        raise typer.BadParameter(f"--raw-engine applies to tensorrt exports only, not {target}")
    path = resolve_weights(weights)
    predictor = Predictor.from_checkpoint(path, device="cpu")
    try:
        out = predictor.export(target, output or path.with_suffix(TARGETS[target].suffix),
                               precision, raw_engine=raw_engine)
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
