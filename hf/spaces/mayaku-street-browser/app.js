import {
  decodeOutputs,
  letterboxRgbaToPlanarRgb,
  parseSidecarJson,
} from "./mayaku_decode.js";

const PALETTE = [
  "#3B82F6", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#EC4899",
  "#06B6D4", "#84CC16", "#F97316", "#14B8A6", "#6366F1", "#EAB308",
];
const PRIVATE_CLASSES = new Set(["face", "license plate"]);
const PRIVATE_CONF = 0.2;
const MAX_SIDE = 1600;

const modelSelect = document.getElementById("modelSelect");
const fileInput = document.getElementById("fileInput");
const camBtn = document.getElementById("camBtn");
const confSlider = document.getElementById("confSlider");
const confVal = document.getElementById("confVal");
const blurCheck = document.getElementById("blurCheck");
const statusBox = document.getElementById("statusBox");
const canvas = document.getElementById("viewCanvas");
const dropStage = document.getElementById("dropStage");
const ctx = canvas.getContext("2d", { willReadFrequently: true });

const sessions = new Map();
let lastInference = null;
let videoStream = null;
let videoEl = null;
let rafId = null;

function setStatus(msg) {
  statusBox.textContent = msg;
}

function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

// Caches the promise, so a second call during a load shares the download.
function loadModel(name) {
  if (!sessions.has(name)) {
    const loading = createModel(name);
    loading.catch(() => sessions.delete(name));
    sessions.set(name, loading);
  }
  return sessions.get(name);
}

async function createModel(name) {
  setStatus(`Loading ${name} INT8 ONNX...`);
  const ort = window.ort;
  ort.env.wasm.numThreads = Math.min(navigator.hardwareConcurrency || 4, 4);

  const metaResp = await fetch(`./models/${name}.json`);
  if (!metaResp.ok) {
    throw new Error(`Model ./models/${name}.json not found (generate with tools/hf_upload.py --build-browser)`);
  }
  const rawMeta = await metaResp.json();
  const cfg = parseSidecarJson(rawMeta, "predict");

  const providers = ["wasm"];
  const session = await ort.InferenceSession.create(`./models/${name}.onnx`, {
    executionProviders: providers,
    graphOptimizationLevel: "all",
  });
  return { session, cfg };
}

async function runFrame(sourceEl, srcW, srcH) {
  const name = modelSelect.value;
  const { session, cfg } = await loadModel(name);

  const scale = Math.min(1, MAX_SIDE / Math.max(srcW, srcH));
  const w = Math.max(1, Math.round(srcW * scale));
  const h = Math.max(1, Math.round(srcH * scale));

  const off = document.createElement("canvas");
  off.width = w;
  off.height = h;
  const octx = off.getContext("2d", { willReadFrequently: true });
  octx.drawImage(sourceEl, 0, 0, w, h);
  const rgba = octx.getImageData(0, 0, w, h).data;

  const t0 = performance.now();
  const { tensor } = letterboxRgbaToPlanarRgb(rgba, h, w, cfg.canvasH, cfg.canvasW, cfg.padValue);
  const inputTensor = new window.ort.Tensor("float32", tensor, [1, 3, cfg.canvasH, cfg.canvasW]);
  const feeds = { [session.inputNames[0]]: inputTensor };
  const rawOut = await session.run(feeds);
  const outArrays = session.outputNames.map((n) => rawOut[n].data);
  const ms = performance.now() - t0;

  lastInference = { frameCanvas: off, w, h, outArrays, cfg, ms };
  renderCurrent();
}

function blurRect(targetCtx, srcCanvas, x1, y1, x2, y2) {
  const bw = Math.max(1, Math.round(x2 - x1));
  const bh = Math.max(1, Math.round(y2 - y1));
  const px = Math.max(4, Math.round(Math.min(bw, bh) / 7));
  const tinyW = Math.max(1, Math.round(bw / px));
  const tinyH = Math.max(1, Math.round(bh / px));
  const tmp = document.createElement("canvas");
  tmp.width = tinyW;
  tmp.height = tinyH;
  const tctx = tmp.getContext("2d");
  tctx.drawImage(srcCanvas, x1, y1, bw, bh, 0, 0, tinyW, tinyH);
  targetCtx.save();
  targetCtx.imageSmoothingEnabled = true;
  targetCtx.drawImage(tmp, 0, 0, tinyW, tinyH, x1, y1, bw, bh);
  targetCtx.restore();
}

function renderCurrent() {
  if (!lastInference) return;
  const { frameCanvas, w, h, outArrays, cfg, ms } = lastInference;
  const conf = Number(confSlider.value);
  const doBlur = blurCheck.checked;
  const floor = doBlur ? Math.min(conf, PRIVATE_CONF) : conf;

  const tDec0 = performance.now();
  const allDets = decodeOutputs(outArrays, cfg, h, w, floor);
  const decMs = performance.now() - tDec0;

  canvas.width = w;
  canvas.height = h;
  ctx.drawImage(frameCanvas, 0, 0);

  let blurredCount = 0;
  if (doBlur) {
    for (const d of allDets) {
      if (PRIVATE_CLASSES.has(d.className) && d.score >= PRIVATE_CONF) {
        blurRect(ctx, frameCanvas, d.box[0], d.box[1], d.box[2], d.box[3]);
        blurredCount++;
      }
    }
  }

  const shown = allDets.filter((d) => d.score >= conf);

  // Draw semi-transparent instance masks if present
  if (cfg.hasMask && shown.some((d) => d.maskCrop && d.maskCrop.length > 0)) {
    const imgData = ctx.getImageData(0, 0, w, h);
    const px = imgData.data;
    for (const d of shown) {
      if (!d.maskRect || !d.maskCrop || d.maskCrop.length === 0) continue;
      const [y0, y1, x0, x1] = d.maskRect;
      const cw = x1 - x0;
      const [cr, cg, cb] = hexToRgb(PALETTE[d.classId % PALETTE.length]);
      for (let y = y0; y < y1; y++) {
        const mRow = (y - y0) * cw;
        const pRow = y * w;
        for (let x = x0; x < x1; x++) {
          if (d.maskCrop[mRow + (x - x0)]) {
            const p = (pRow + x) * 4;
            px[p] = (px[p] * 140 + cr * 115) >> 8;
            px[p + 1] = (px[p + 1] * 140 + cg * 115) >> 8;
            px[p + 2] = (px[p + 2] * 140 + cb * 115) >> 8;
          }
        }
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }

  // Draw boxes and labels (PixelFlow palette style)
  ctx.lineWidth = Math.max(2, Math.round(Math.max(w, h) / 480));
  const fontSize = Math.max(12, Math.round(Math.max(w, h) / 68));
  ctx.font = `600 ${fontSize}px ui-sans-serif, system-ui, sans-serif`;

  for (let i = 0; i < shown.length; i++) {
    const d = shown[i];
    const color = PALETTE[d.classId % PALETTE.length];
    const [x1, y1, x2, y2] = d.box;
    ctx.strokeStyle = color;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    if (shown.length <= 40) {
      const text = `${d.className} ${d.score.toFixed(2)}`;
      const tw = ctx.measureText(text).width + 10;
      const th = fontSize + 6;
      const ly = Math.max(0, y1 - th);
      ctx.fillStyle = color;
      ctx.fillRect(x1, ly, tw, th);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(text, x1 + 5, ly + fontSize);
    }
  }

  const counts = new Map();
  for (const d of shown) counts.set(d.className, (counts.get(d.className) || 0) + 1);
  const summary = [...counts.entries()].map(([k, v]) => `${v} ${k}`).join(", ");
  const blurNote = doBlur && blurredCount ? ` · ${blurredCount} blurred` : "";
  setStatus(
    `${shown.length} objects in ${ms.toFixed(0)} ms ONNX INT8 + ${decMs.toFixed(1)} ms decode${blurNote}` +
      (summary ? ` — ${summary}` : ""),
  );
}

function handleFile(file) {
  if (!file) return;
  stopWebcam();
  const img = new Image();
  img.onload = () => {
    URL.revokeObjectURL(img.src);
    runFrame(img, img.naturalWidth, img.naturalHeight).catch((err) => setStatus(String(err)));
  };
  img.src = URL.createObjectURL(file);
}

function stopWebcam() {
  if (rafId) cancelAnimationFrame(rafId);
  rafId = null;
  if (videoStream) {
    for (const t of videoStream.getTracks()) t.stop();
    videoStream = null;
  }
  camBtn.textContent = "Start Live Webcam";
}

async function toggleWebcam() {
  if (videoStream) {
    stopWebcam();
    return;
  }
  try {
    videoStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    if (!videoEl) {
      videoEl = document.createElement("video");
      videoEl.playsInline = true;
      videoEl.muted = true;
    }
    videoEl.srcObject = videoStream;
    await videoEl.play();
    camBtn.textContent = "Stop Live Webcam";

    const loop = async () => {
      if (!videoStream) return;
      if (videoEl.readyState >= 2) {
        await runFrame(videoEl, videoEl.videoWidth, videoEl.videoHeight);
      }
      if (videoStream) rafId = requestAnimationFrame(loop);
    };
    loop();
  } catch (err) {
    setStatus(`Webcam unavailable: ${err.message || err}`);
  }
}

fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
camBtn.addEventListener("click", () => toggleWebcam());
confSlider.addEventListener("input", () => {
  confVal.textContent = Number(confSlider.value).toFixed(2);
  if (!videoStream) renderCurrent();
});
blurCheck.addEventListener("change", () => {
  if (!videoStream) renderCurrent();
});
modelSelect.addEventListener("change", () => {
  if (lastInference && !videoStream) {
    const fc = lastInference.frameCanvas;
    runFrame(fc, fc.width, fc.height).catch((err) => setStatus(String(err)));
  }
});

dropStage.addEventListener("dragover", (e) => e.preventDefault());
dropStage.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
});
