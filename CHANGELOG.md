# Changelog

## v3.2.0: Tinya, faster inference, decoders without Python

- New model size `tinya` (`model.tier: tinya`), 1.0M parameters, for microcontrollers. Two models:
  `mayaku-tinya-det`, pretrained on Objects365, to fine-tune on your own classes, and
  `mayaku-tinya-det-pva`, ready to use for person, vehicle and animal: 33.9 AP on COCO val2017
  (those three classes) at 480. On an ESP32-S3 at 192×256 its network takes 105 ms per frame.

- Faster box-model inference on a CUDA GPU (TensorRT or a CUDA `Predictor`), with the same
  detections. RTX 3060, TensorRT int8, COCO val2017 images, end to end per image: nano at 800
  1.96 to 1.75 ms, medium at 800 3.74 to 3.54 ms, nano at 640 1.48 to 1.22 ms.

- Faster TensorRT and OpenVINO inference, with the same detections. TensorRT engines run one
  image's independent branches side by side (4 auxiliary streams): street nano int8, end to end
  per image, RTX 3090 1.78 to 1.61 ms, street medium 2.44 to 2.26 ms. An OpenVINO artifact
  takes the letterboxed image as bytes and converts it inside the compiled model instead of in
  numpy; int8 outputs are bit-identical and the `.xml` on disk is unchanged. Street nano int8
  on 1,000 street validation images, graded on an RTX 3060 and an i5-12400F: 1.84 to 1.70 ms
  (TensorRT) and 15.5 to 13.8 ms (OpenVINO), AP unchanged (51.24 and 51.94). Rebuild TensorRT
  engines to get the streams.

- Decoders for C++, Swift and TypeScript run exported detection and segmentation models without
  Python: one file each, no dependencies, in `deploy/` and in the installed package
  (`mayaku/deploy/`). They letterbox the image into the network's input and turn its outputs into
  boxes, scores, classes and masks, the same as the Python package. See
  [Running without Mayaku](docs/deployment/export.md#running-without-mayaku).

- Auto-config no longer upscales small images more than twice: a size budget you left at its
  default is lowered to twice the training images' median side, never below 512. On the 13
  RF100-VL datasets this changes (canvas 800 to 512-768), the nano model scored the same validation
  AP (+0.10 on average) and trained in 31% less time on an RTX 3060.

- `mayaku predict` takes a folder of images or a video as well as an image, and with an `--output`
  that isn't `.json` draws the results (masks, boxes, labels) into an image, a folder or a video
  with PixelFlow, installed the first time it is needed.

- `mayaku export auto` (and `export("auto")`) picks the fastest format for the machine it runs on:
  TensorRT with an NVIDIA GPU, Core ML on a Mac, OpenVINO on another x86-64 CPU, ONNX otherwise.

- OpenVINO and TensorRT exports are int8 by default. A model that can't run int8 (trained without
  `model.qat`, or with affine ranges for TensorRT) is exported as before, at fp32 for OpenVINO and
  fp16 for TensorRT, with a warning that says why. Street nano seg, 2000 validation images:
  OpenVINO int8 43.63 box / 35.47 mask AP against fp32 43.60 / 35.46; TensorRT int8 (RTX 3090)
  43.28 / 35.38 against fp16 43.58 / 35.42. A float model asked for TensorRT int8 is now told it
  needs quantization-aware training, not that it was trained affine.

- A `Predictor` on a CUDA GPU runs as CUDA graphs, recorded on first use, as TensorRT artifacts
  already did; a box model also picks its candidates inside the graph. On an RTX 3090 at
  800×800: deepfruits nano fine-tune 8.9 → 3.9 ms per image, street nano seg 14.0 → 9.1 ms. An
  image gives the same detections as before. `batch` now runs on CUDA an image at a time, so it
  gives exactly what single calls give; a batched forward used to pick other TF32 kernels and
  differ in the last digits (street nano seg, 2000 validation images: segm AP 35.44 → 35.46,
  evaluation time unchanged).

- Mask and keypoint decoding on the CPU is faster: the decode reads the mask kernels and keypoint
  offsets at the kept detections only instead of flattening every anchor, and the frames of a
  batch that share a size share one set of mask resize tables. Street nano seg on a 1920×1080
  frame (8 threads, about 5 detections): 6.1 → 5.1 ms. Identical masks; the CUDA decode is
  unchanged.

- TensorRT box detectors pick their candidate boxes on the GPU inside the same CUDA graph as the
  engine, and only those rows come back to the host for the score threshold and NMS, instead of
  the decode launching its steps one by one over the whole maps. Same detections; one image on an
  RTX 3090 (nano fine-tune at 800×800, TensorRT 10.9) takes 2.13 → 1.94 ms (fp16) and
  2.03 → 1.80 ms (int8). Mask, keypoint and oriented-box models decode as before.

- TensorRT exports keep the layer timings they measure (per GPU and TensorRT version, under
  `~/.cache/mayaku/tensorrt`, or `$MAYAKU_CACHE_DIR/tensorrt`), so building again is fast: nano at 800×800 on an RTX 3090
  (TensorRT 10.9), a rebuild takes 5 s instead of 62 s (fp16) or 45 s (int8).

- Auto-config turns the horizontal flip off when the classes encode the side of the image, such
  as numbered left and right teeth: a flip that keeps the class would teach the wrong one. It
  fires on one of the 100 RF100-VL datasets (ufba-425), where the flip off gave +11.9 valid AP
  for the mayaku 4 large model. A flip you set yourself is kept.

- A training run saves each epoch (`last.pt`, and `state.pt` to resume from) before it evaluates
  it. An evaluation that failed, out of GPU memory for example, used to lose the whole epoch.
  Resuming takes the best score so far from `best.json`.

- Fine-tuning from weights trained on other classes starts a fresh classifier. The pretrained
  classifier was kept whenever the class count happened to match, so a fine-tune began with
  another dataset's class meanings. It now carries over only for the same class names.

- int8 Core ML models from 800×800 up run on the Neural Engine again. Their skip connections were
  quantized for TensorRT's sake, and with them the Neural Engine compiler failed, so Core ML
  quietly ran the whole model on the CPU and took 40 s or more to load it. The skips now stay
  float in Core ML exports; ONNX, OpenVINO and TensorRT exports are unchanged. Street models at
  800×800, one 1920×1080 frame end to end on an M1 Max (macOS 26.6.2): nano 160 ms to 13.0 ms,
  medium seg 377 ms to 38.8 ms, about as fast as fp16 there, as on every chip before the A17 Pro
  and M4.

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
