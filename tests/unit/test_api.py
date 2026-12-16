"""The Python API and the command line: a real (tiny) run through
`mayaku.train`, resuming it, warm-starting from it, and every CLI command
against its checkpoint."""

from __future__ import annotations

import json

import pytest
import torch
from typer.testing import CliRunner

import mayaku
from mayaku.cli import app
from mayaku.config import parse_assignments
from mayaku.engine.trainer import load_state
from mayaku.utils.checkpoint import read_deploy_checkpoint

from ._coco_fixture import synthetic_coco

# A run small enough for CPU CI: 96-pixel canvas, two epochs, no workers.
FAST = {"train": {"batch": 4, "lr_ref_batch": 4, "recalibrate_images": 4},
        "dataloader": {"num_workers": 0}, "model": {"qat": False}}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("api")
    tr, va = root / "train", root / "val"
    return {"train_annotations": synthetic_coco(str(tr), n=12, seed=1), "train_images": tr,
            "val_annotations": synthetic_coco(str(va), n=6, seed=2), "val_images": va}


@pytest.fixture(scope="module")
def run(data, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    return mayaku.train(**data, output_dir=out, size_budget=96, num_epochs=2,
                        overrides=FAST, device="cpu", log=lambda *_: None)


def test_parse_assignments() -> None:
    got = parse_assignments(["train.lr=0.005", "model.tier=s", "input.canvas_hw=[64, 96]",
                             "train.aug.mosaic=0", "model.qat=null"])
    assert got == {"train": {"lr": 0.005, "aug": {"mosaic": 0}},
                   "model": {"tier": "s", "qat": None}, "input": {"canvas_hw": [64, 96]}}
    with pytest.raises(ValueError):
        parse_assignments(["train.lr"])


@pytest.mark.slow
def test_train_writes_a_complete_run(run) -> None:
    train_dir = run["output_dir"] / "train"
    for f in ("config.yaml", "best.pt", "last.pt", "state.pt", "log.jsonl", "metadata.json"):
        assert (train_dir / f).exists(), f
    assert run["final_weights"] == train_dir / "best.pt"
    assert set(run["metrics"]) >= {"AP", "AP50", "AP-S"} and run["best"]["epoch"] in (0, 1)
    meta = json.loads((train_dir / "metadata.json").read_text())
    assert meta["canvas_hw"][0] <= 96 and meta["num_classes"] == 4 and meta["epochs"] == 2
    sidecar, cfg, _ = read_deploy_checkpoint(run["final_weights"])
    assert sidecar["class_names"] == ["c0", "c1", "c2", "c3"] and not cfg.model.qat
    # user values survive auto-config
    assert cfg.input.size_budget == 96 and cfg.train.epochs == 2 and cfg.train.batch == 4


@pytest.mark.slow
def test_resume_continues_the_run(run, data, tmp_path) -> None:
    import shutil

    train_dir = tmp_path / "train"
    shutil.copytree(run["output_dir"] / "train", train_dir)
    state = torch.load(train_dir / "state.pt", weights_only=True)
    state["epoch"] = 0                                 # as if stopped after epoch 0
    torch.save(state, train_dir / "state.pt")
    # the best score so far comes from best.json
    assert load_state(train_dir)["best"] == json.loads((train_dir / "best.json").read_text())
    mayaku.train(**data, resume=train_dir, device="cpu", log=lambda *_: None)
    epochs = [json.loads(line)["epoch"] for line in (train_dir / "log.jsonl").open()]
    assert epochs == [0, 1, 1]                         # the log is appended to, not replaced
    with pytest.raises(ValueError, match="resume"):
        mayaku.train(**data, resume=train_dir, num_epochs=3)


@pytest.mark.slow
def test_warm_start_takes_the_architecture_from_the_checkpoint(run, data, tmp_path) -> None:
    lines: list[str] = []
    out = mayaku.train(**{**data, "val_annotations": None, "val_images": None},
                       weights=run["final_weights"], output_dir=tmp_path, size_budget=96,
                       num_epochs=1, overrides={k: v for k, v in FAST.items() if k != "model"},
                       device="cpu", log=lines.append)
    assert out["metrics"] is None and out["final_weights"].name == "last.pt"
    assert not any("classifier re-initialised" in x for x in lines)   # the same classes
    _, cfg, _ = read_deploy_checkpoint(out["final_weights"])
    # a float base (qat=False) still fine-tunes quantization-aware;
    # the fine-tune recipe was applied
    assert cfg.model.qat is True
    assert cfg.train.assigner_warmup == 0


@pytest.mark.slow
def test_warm_start_from_other_classes_starts_a_fresh_classifier(run, data, tmp_path) -> None:
    ckpt = torch.load(run["final_weights"], weights_only=False)
    ckpt["mayaku"]["class_names"] = ["x0", "x1", "x2", "x3"]   # same count, other classes
    other = tmp_path / "other.pt"
    torch.save(ckpt, other)
    lines: list[str] = []
    mayaku.train(**{**data, "val_annotations": None, "val_images": None}, weights=other,
                 output_dir=tmp_path, size_budget=96, num_epochs=1, overrides=FAST,
                 device="cpu", log=lines.append)
    assert any("classifier re-initialised" in x for x in lines)


def _clip(images, path, n=4):
    """A short MP4 of the split's images."""
    import cv2

    files = sorted(images.glob("*.jpg"))[:n]
    h, w = cv2.imread(str(files[0])).shape[:2]
    video = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 5, (w, h))
    for f in files:
        video.write(cv2.resize(cv2.imread(str(f)), (w, h)))
    video.release()
    return path


@pytest.mark.slow
def test_cli_predicts_folders_and_videos_as_json(run, data, tmp_path) -> None:
    cli, weights, images = CliRunner(), str(run["final_weights"]), data["val_images"]
    res = cli.invoke(app, ["predict", weights, str(images), "--conf", "0.01", "--device", "cpu"])
    assert res.exit_code == 0, res.output
    assert [r["image"] for r in json.loads(res.stdout)] == sorted(str(f) for f in images.glob("*.jpg"))
    out = tmp_path / "clip.json"
    res = cli.invoke(app, ["predict", weights, str(_clip(images, tmp_path / "clip.mp4")),
                           "--output", str(out), "--device", "cpu"])
    assert res.exit_code == 0, res.output
    got = json.loads(out.read_text())
    assert got["fps"] == 5 and [f["frame"] for f in got["frames"]] == [0, 1, 2, 3]
    res = cli.invoke(app, ["predict", weights, str(tmp_path / "clip.mp4"), "--output",
                           str(tmp_path / "x.jpg")])
    assert res.exit_code != 0 and "video file" in res.output


@pytest.mark.slow
def test_cli_draws_images_folders_and_videos(run, data, tmp_path, monkeypatch) -> None:
    pytest.importorskip("pixelflow", minversion="0.13")
    import cv2

    monkeypatch.setenv("MAYAKU_AUTOINSTALL", "0")
    cli, weights, images = CliRunner(), str(run["final_weights"]), data["val_images"]
    one = sorted(images.glob("*.jpg"))[0]
    args = ["--conf", "0.01", "--device", "cpu"]
    assert cli.invoke(app, ["predict", weights, str(one), "--output", str(tmp_path / "one.png"),
                            *args]).exit_code == 0
    assert cv2.imread(str(tmp_path / "one.png")).shape == cv2.imread(str(one)).shape
    assert cli.invoke(app, ["predict", weights, str(images), "--output", str(tmp_path / "all"),
                            *args]).exit_code == 0
    assert sorted(f.name for f in (tmp_path / "all").iterdir()) == sorted(
        f.name for f in images.glob("*.jpg"))
    res = cli.invoke(app, ["predict", weights, str(_clip(images, tmp_path / "clip.mp4")),
                           "--output", str(tmp_path / "drawn.mp4"), *args])
    assert res.exit_code == 0 and res.output.startswith("4 frames"), res.output
    assert cv2.VideoCapture(str(tmp_path / "drawn.mp4")).get(cv2.CAP_PROP_FRAME_COUNT) == 4


@pytest.mark.slow
def test_cli(run, data, tmp_path, monkeypatch) -> None:
    cli, weights = CliRunner(), str(run["final_weights"])
    image = str(data["val_images"] / "000.jpg")
    res = cli.invoke(app, ["predict", weights, image, "--conf", "0.01", "--device", "cpu"])
    assert res.exit_code == 0, res.output
    dets = json.loads(res.stdout)["detections"]
    assert dets and set(dets[0]) == {"class_id", "class", "score", "box_xyxy"}

    res = cli.invoke(app, ["eval", weights, "--annotations", data["val_annotations"],
                           "--images", str(data["val_images"]), "--device", "cpu"])
    assert res.exit_code == 0 and json.loads(res.output) == pytest.approx(run["metrics"])

    onnx = tmp_path / "m.onnx"
    res = cli.invoke(app, ["export", "onnx", weights, "--output", str(onnx)])
    assert res.exit_code == 0 and onnx.exists(), res.output
    assert cli.invoke(app, ["export", "tflite", weights]).exit_code != 0
    monkeypatch.setattr("mayaku.inference.export._auto_target", lambda: "onnx")
    res = cli.invoke(app, ["export", "auto", weights])       # next to the weights
    assert res.exit_code == 0 and res.output.strip().endswith(".onnx"), res.output

    res = cli.invoke(app, ["train", "--annotations", data["train_annotations"],
                           "--images", str(data["train_images"]), "--set", "train.nope=1"])
    assert res.exit_code != 0


def test_tune_predict_records_the_threshold(run, data, tmp_path, monkeypatch) -> None:
    """`tune_predict` writes the chosen threshold into a copy of the
    checkpoint (the original keeps its own); a split too small to choose
    from writes nothing; an exported artifact is refused."""
    from mayaku.engine import evaluation as evlib
    from mayaku.inference.decode import PREDICT, predict_decode

    weights, out = run["final_weights"], tmp_path / "tuned.pt"
    kw = dict(annotations=data["val_annotations"], images=data["val_images"], device="cpu",
              log=lambda *_: None)
    m = mayaku.tune_predict(weights, output=out, **kw)        # 6 images: too few objects
    assert "predict_conf" not in m and not out.exists()
    monkeypatch.setattr(evlib, "OPERATING_MIN_GT", 1)
    m = mayaku.tune_predict(weights, output=out, **kw)
    assert m["predict_conf"] in evlib.OPERATING_GRID
    tuned = mayaku.from_pretrained(out, device="cpu")
    assert predict_decode(tuned.sidecar).conf == m["predict_conf"]
    assert predict_decode(tuned.sidecar).iou == PREDICT.iou
    assert tuned.sidecar["predict_tuned"]["predict_f1"] == pytest.approx(m["predict_f1"])
    assert predict_decode(mayaku.from_pretrained(weights, device="cpu").sidecar) == PREDICT
    (tmp_path / "m.onnx").write_bytes(b"")
    with pytest.raises(ValueError, match="checkpoint"):
        mayaku.tune_predict(tmp_path / "m.onnx", **kw)


def test_training_records_the_threshold_its_validation_picks(data, tmp_path, monkeypatch) -> None:
    """The end-of-run evaluation picks the prediction threshold and writes it
    into the final weights; a config that sets `train.predict.conf` keeps it."""
    from mayaku.engine import evaluation as evlib
    from mayaku.inference.decode import predict_decode

    monkeypatch.setattr(evlib, "OPERATING_MIN_GT", 1)
    lines: list[str] = []
    res = mayaku.train(**data, output_dir=tmp_path / "a", size_budget=96, num_epochs=1,
                       overrides=FAST, device="cpu", log=lines.append)
    conf = res["metrics"]["predict_conf"]
    assert predict_decode(mayaku.from_pretrained(res["final_weights"], device="cpu").sidecar).conf == conf
    assert any(f"prediction threshold {conf:g}" in line for line in lines)
    own = {**FAST, "train": {**FAST["train"], "predict": {"conf": 0.55}}}
    res = mayaku.train(**data, output_dir=tmp_path / "b", size_budget=96, num_epochs=1,
                       overrides=own, device="cpu", log=lambda *_: None)
    assert "predict_conf" not in res["metrics"]
    assert predict_decode(mayaku.from_pretrained(res["final_weights"], device="cpu").sidecar).conf == 0.55
