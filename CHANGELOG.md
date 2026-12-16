# Changelog

## Unreleased

- Fixed: fine-tuning from weights trained on other classes no longer keeps their classifier just
  because the number of classes matches. The classifier carries over only when the class names
  are the same; otherwise it starts fresh, as it already did for a different class count.
- Standalone zero-dependency post-processing decoders for detection and instance segmentation in
  C++17 (`deploy/cpp/mayaku_decode.h`), Swift (`deploy/swift/MayakuDecode.swift`) and TypeScript
  (`deploy/web/mayaku_decode.ts`), bundled inside the wheel under `mayaku/deploy/` and
  parity-tested against `mayaku.inference.decode`.
- `mayaku export tensorrt --raw-engine` (`predictor.export("tensorrt", ..., raw_engine=True)`)
  writes an unprefixed TensorRT `.engine` binary for `trtexec`, DeepStream and Triton alongside a
  `<stem>.json` sidecar; `from_pretrained` and `mayaku eval` read `<stem>.json` automatically when
  an `.engine` has no inline header.
- `mayaku predict` now accepts an image, a directory of images or a video file, and renders masks,
  boxes and labels via PixelFlow (installed on first visual use) when `--output` points to an
  image, video or directory while leaving JSON output unchanged.
- `mayaku export auto` (and `predictor.export("auto")`) picks the fastest format for the machine:
  TensorRT int8 with an NVIDIA GPU, Core ML fp16 on a Mac, OpenVINO int8 on another x86-64 CPU,
  ONNX fp32 elsewhere.
- **Changed default:** TensorRT and OpenVINO exports are now int8 (they were fp16 and fp32). A model
  not trained for int8 still exports as before, with a message. Pass `--precision fp16` or
  `--precision fp32` for the old result.
- Auto-config turns the horizontal flip off when classes encode the side of the image, such as
  numbered left and right teeth. A flip that keeps the class would teach the wrong label on every
  flipped image. It fires when the training labels have at least two mirror pairs of classes:
  each pair is one class pinned to the left half and one to the right, at mirrored positions. A
  class that merely sits on one side, as with a fixed camera, keeps the flip, and a user-set
  `train.aug.hflip` always wins. On RF100-VL it fires only on `ufba-425`, which has 14 pairs of
  teeth. There, `l` gained +11.9 val / +7.2 test AP (a test-server run that also used a smaller
  gradient batch; that change alone averaged +0.1 val / −0.3 test over 13 datasets).
- Default `input.size_budget` raised from `768` to `896` (`14×64`), with auto-config capping
  upscaling at `2×` the dataset's median native resolution (floor `512`) for standard tiers,
  an automatic `< 16 GB` GPU micro-batch guardrail (`8 → 4` for `m`/`l` at `>= 832`, keeping
  `lr_ref_batch=64` accumulation), and `ADAMW_TIERS` gated to `nc <= 30` with a `0.0005` LR floor
  (falling back to `SGD 0.01` on many-class datasets like COCO-80).
- Trainer now saves `last.pt` and resumable `state.pt` immediately after BN recalibration and
  before end-of-epoch evaluation so an evaluation crash or OOM never loses a completed epoch.
- Added three microcontroller and edge-chip model tiers (`pico` 0.53M, `tiny` 0.93M, `micro` 1.98M
  deploy parameters at 80 classes): 3-level detectors (strides 8/16/32, `align=32`) with 16-channel
  SIMD alignment (`stem_mid=16`, `s4_depth=0`, `paths=2`) under the same five-operation deploy
  contract, enabled AdamW auto-config for them, and documented their canvas ranges and measured
  ESP32-S3 / COCO `person` results.
- Multi-student knowledge distillation (`mayaku.engine.distill` and `tools/o365_distill.py`):
  distills a frozen teacher (e.g. `l` to `m`, `s`, `n` in one data pass) using top-anchor soft
  classification and DFL KL logits, per-level 1×1-projected channel-wise spatial neck KD (CWD),
  cosine alignment on the mask trunk when segmentation is enabled, instance mask-logit KD
  through each student's own dynamic mask kernels, cosine KD annealing, and per-student
  deploy/resume checkpoints. KD weights are relative to a supervised loss term at any batch size
  or GPU count; the teacher's targets are computed once per batch and shared by every student;
  all students pick the same multi-scale size each step, so no GPU waits on another; and every
  student is checkpointed before any is evaluated, so an evaluation crash never breaks resume.
- Int8 fusion and host-decode fixes for segmentation and keypoint models across all runtimes:
  - `AuxBranch` now sums `P5` into `P4` at stride 16 before upsampling into `P3` (`up2x` distributes
    exactly over addition), removing one `Resize` node, computing the `P4 + P5` add on a quarter of
    the elements, and ensuring every `Add` in an int8 graph has a `Conv` operand so int8 runtimes
    fuse residual adds into convolution epilogues instead of running standalone float adds and
    quantize steps (existing QAT checkpoints migrate `aux.rq_sum` ranges automatically on load).
  - `postprocess`, `decode` and `box_masks` now gather per-anchor box, mask-kernel and keypoint
    predictions only at surviving anchors (`gather_anchors`), reuse cached single-image axis tables
    via `searchsorted` and 1D `index_select` without full-pyramid transposes, batch CUDA mask-crop
    device-to-host copies into a single transfer, and keep the fused `forward_boxes` CUDA-graph fast
    path active when masks or keypoints are enabled (`TensorRTSession` and `Predictor`). On
    8 CPU threads (1920×1080 O365 validation frame, exact boolean mask parity), host decode drops
    from `12.15 -> 8.55 ms` on `mayaku-v4-l` (`768×768`, 365 classes, `mask_stride=4`) and from
    `8.25 -> 6.05 ms` on `mayaku-v4-n` (`onnxruntime` CPU E2E `177.9 -> 148.3 ms`).

- `mayaku.health_check` now passes `cfg.model.align` (`64` on `v4` detectors) when deriving the
  default canvas from dataset aspect ratios.

- Core ML int8 exports now leave residual skip operands in float (`QUANT_SKIPS = False`, matching
  `main` commit `81f2549`), keeping every convolution W8A8 quantized while preventing the Apple
  Neural Engine compiler from falling back to the CPU at canvases of 800 px and above. On an Apple
  M1 Max (`mayaku-v4-n`, 1920×1080 frame), Core ML int8 drops from CPU fallback to full Neural
  Engine execution: `768` `8.21 -> 7.23 ms` net (`8.98 ms` e2e), `832` `146.5 -> 8.42 ms`
  (`10.34 ms` e2e), `896` `166.4 -> 9.70 ms` (`11.69 ms` e2e), `960` `173.0 -> 11.13 ms`
  (`13.15 ms` e2e), with load time dropping from ~110 s to 4.4 s.
- Faster TensorRT engine builds (`mayaku export tensorrt`): defaults to TensorRT builder
  optimization level 2 (`MAYAKU_TRT_OPT_LEVEL` to override), persists a per-GPU/TensorRT timing
  cache under `~/.cache/mayaku/` (or `MAYAKU_CACHE_DIR`; `MAYAKU_TRT_TIMING_CACHE=0` to disable),
  and prints build status and elapsed time to stderr. On an RTX 3060 (`mayaku-v4-n`, 768×768),
  cold builds drop from 71.8 s to 29.2 s (fp16) and 50.7 s to 14.1 s (int8) with <=0.07 ms E2E
  delta, and repeat/fine-tune builds with a warm timing cache finish in 3.7 s (fp16) and 1.7 s
  (int8).
- Faster default PyTorch CUDA inference (`Predictor`): single-image `decode="predict"` calls on
  Tensor-Core CUDA GPUs (Volta/Turing and newer; `MAYAKU_TORCH_FP16=0` to disable) lazily run an
  FP16 `channels_last` CUDA-graph fast path (with fused top-K/DFL box decode for box detectors),
  leaving `Predictor.model`, `decode="eval"`, `evaluate()` and `export()` in exact FP32. On an RTX
  3060 (`mayaku-v4-n`, 768×768, 100 COCO `val2017` images), single-image `Predictor` E2E latency
  drops from 9.86 ms to 4.50 ms (2.2× faster, 425 ms first-call capture).

- v4 detector architecture for medium and large objects (requires fresh O365 base pretraining; not
  weight-compatible with v3 checkpoints):
  - All detection tiers (`n`, `s`, `m`, `l`) add a fourth stride-64 level (`strides=[8, 16, 32, 64]`,
    canvas sides aligned to 64, default `input.size_budget` updated from `800` to `768`, giving
    `768×768` for square/mixed datasets and `576×1024` for 16:9), two extra
    backbone bottlenecks and a residual `3×3→3×3` class block at stride 32, and widened stride-32 /
    stride-64 head towers.
  - Neck bottom-up downsamples (`FPGStage.down`) now use `3×3` stride-2 convolutions instead of `1×1`
    stride-2 so every row and column participates in coarse-level features.
  - Instance mask branch widens `MASK_CH` from `8` to `16` (dynamic kernel length `233`) and adds a
    `3×3` convolution after the multi-scale feature sum before mask readout.
  - Multi-scale training supports `train.multiscale_max` above the deploy canvas (`render_canvas` +
    `multi_scale_canvases`) so batches render at the upper size and scale across budgets both below
    and above deployment size while evaluation remains at the deploy canvas.
  - Faster TensorRT single-image detection inference (`ArtifactPredictor` / `TensorRTSession`):
    caches letterbox border padding when image placement matches, folds top-K selection and DFL box
    decoding into the TensorRT CUDA graph with async pinned-memory copy of the candidates, caches DFL
    bin centres (`_dfl_bins`), and runs sorted host NMS + unletterboxing (`decode_candidates`). On
    an RTX 3060 over 2,000 COCO `val2017` images (`conf=0.25`, `decode="eval"`), `mayaku4` at
    `768×768` measures (`net` / `e2e` median): `n` `1.74 / 2.58 ms` (`fp16`), `1.25 / 2.10 ms`
    (`int8`); `s` `3.08 / 3.89 ms` (`fp16`), `1.91 / 2.73 ms` (`int8`); `m` `5.73 / 6.51 ms`
    (`fp16`), `3.22 / 4.03 ms` (`int8`); `l` `8.61 / 9.29 ms` (`fp16`), `4.49 / 5.31 ms` (`int8`);
    and on `mayaku3-n` at `800×800`, end-to-end latency drops from `2.83 / 2.30 ms` to
    `2.40 / 1.88 ms` (`fp16 / int8`).

- int8 ONNX files are a quarter of the size and run as int8 in onnxruntime. Weights were stored
  as fp32 behind a quantize step, so the file was as large as fp32 and onnxruntime ran every conv
  in float between extra quantize and dequantize steps, slower than the fp32 file. Weights are now
  stored as int8, biases as int32 and activations as uint8 on the same grid, the form onnxruntime
  fuses into int8 convolutions; the network is the same. Street nano seg (1,500 street validation
  images, onnxruntime CPU): 21.5 MB to 5.8 MB, box AP 44.21 to 44.29 (fp32 44.14); one 800x800
  image on an i9-10900X takes 131 ms on one thread instead of 201 (fp32 127), and 121 ms in
  Chrome with onnxruntime-web instead of 161 (fp32 150). Street medium seg: 131 MB to 34 MB, box
  AP 56.26 to 56.14 (fp32 56.28). The convs that feed a residual add or an output have no trained
  int8 output range and stay float, so on a many-core CPU fp32 is still faster (nano, 20 threads:
  63 ms, fp32 26). OpenVINO and TensorRT exports are unchanged.

- The docs tell the two kinds of hosted models apart: base models to fine-tune, and
  ready-to-use models to run as they are. The street models have their own page: classes,
  accuracy, speed, a comparison with COCO models and known limitations.

## v3.1.1: Street models

- int8 ONNX and OpenVINO exports lose less accuracy. Most activations are ReLU outputs, which are
  never negative, and the symmetric int8 grid gave them only its 128 non-negative levels. These
  exports now give such a tensor the whole int8 grid over the same trained range: half the step,
  and every level the model trained with is still on the grid, so existing checkpoints improve
  without retraining. On the street models (1,467 validation images, ONNX Runtime), the int8 box
  AP gap to fp32 goes from 0.37 to -0.13 for nano and from 0.44 to 0.18 for m; OpenVINO gives the
  same. TensorRT has no zero point and keeps the trained symmetric grid; Core ML keeps it until
  it is measured on the Neural Engine.
- `mayaku.model.export_onnx` takes `regrid=True` for that int8 grid; its default output is
  unchanged.
- Hosted street models: `mayaku-n-det-street`, `mayaku-n-seg-street`, `mayaku-m-det-street` and
  `mayaku-m-seg-street` detect 22 road and street classes, e-scooters, license plates, faces and
  emergency vehicles included, from street level to drone and aerial views. On the street
  validation set (17,712 images) nano scores 43.9 box AP and 35.2 mask AP, medium 56.8 and 45.5.
  They download by name in every 3.x version; the docs now list them.
- Export runtimes install in environments made by `uv venv`, which have no pip: the install falls
  back to `uv pip`. Before, every ONNX and OpenVINO export failed there with `No module named pip`.
- ONNX models run on the GPU. onnxruntime-gpu needs CUDA libraries that torch's CUDA 13 wheels
  no longer install (cuRAND), and it does not find the pip-installed ones by itself, so every
  ONNX session silently ran on the CPU. Mayaku now installs `onnxruntime-gpu[cuda,cudnn]` and
  loads those libraries before a CUDA session; an existing install without them is completed the
  first time it falls back, with a warning if CUDA still does not load. Street nano seg, one
  1080p frame end to end on an RTX 3090: 18 ms instead of 87 ms; street medium 22 ms instead
  of 232 ms.
- An export path without the target's extension gets it added: `export("openvino", "street")`
  writes `street.xml`. Before, OpenVINO failed with an internal error and ONNX wrote a file with no
  extension that could not be loaded back. A path with another target's extension is refused.

## v3.1.0: Predictions ready for applications

- Predictions now use their own post-processing: a score threshold, NMS at IoU 0.5 and one class
  per location. Before, a prediction returned the evaluation's output: every detection down to a
  score of 0.001, often several boxes of different classes on one object. `decode="eval"` still
  gives the evaluation's output.
- Training chooses the prediction score threshold on the validation split (the best F1) and saves
  it in the checkpoint. Without a validation split of at least 50 objects, it stays at 0.4.
  `mayaku tune-predict` and `mayaku.tune_predict` choose it for an existing checkpoint.
- `mayaku.evaluate(..., operating=True)` also returns the best-F1 threshold of the split.
- `best.pt` is chosen on what the model is for: mask AP for segmentation, keypoint AP for keypoints,
  box AP for detection, top-1 for classification. With quantization-aware training, every
  evaluation scores the whole validation split in both fp32 and int8, and `best.pt` is the epoch
  with the best lower of the two.
- COCO metrics use faster-coco-eval, now a dependency: the same numbers, several times faster on
  large splits. Segmentation evaluation computes masks only inside their boxes: the same masks,
  about 3x faster during training and 13x faster for exported models.
- Prediction post-processing runs on the CPU unless the model runs on CUDA. On an M1 Max, a 1080p
  frame of a segmentation model decodes in 8.5 ms instead of 107 ms on MPS.
- The documentation pages now come with the package, in the `docs` folder next to the code, with
  `llms.txt` listing every page. Coding agents can read the docs of the installed version offline.
