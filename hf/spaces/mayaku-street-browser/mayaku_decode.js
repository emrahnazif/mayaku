// Auto-generated from deploy/web/mayaku_decode.ts
// mayaku_decode.ts — Zero-dependency TypeScript pre- and post-processing for
// exported Mayaku detection and instance-segmentation models (`onnxruntime-web`
// WASM / WebGPU and Node.js).
//
// Apache-2.0 License — matches `mayaku.inference.preprocess` and `mayaku.inference.decode`.

                                 
                 
                   
                     
                                        
 

                               
                  
                  
                     
                       
                    
                 
               
              
                 
               
                      
                   
                   
                       
 

                                
                
                
               
               
                  
                 
                
 

                                  
                                                                               
                
                  
                    
                                                                                     
                                                                                 
 

function roundEven(v        )         {
  const f = Math.floor(v);
  const d = v - f;
  if (d < 0.5) return f;
  if (d > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}

function clamp(v        , lo        , hi        )         {
  return v < lo ? lo : v > hi ? hi : v;
}

export function kernelParamsCount(spec                )         {
  let total = 0;
  for (const [cin, cout] of spec.kernelLayout) {
    total += cin * cout + cout;
  }
  return total;
}

export function parseSidecarJson(
  source                                  ,
  mode                     = "predict",
)               {
  const raw = (typeof source === "string" ? JSON.parse(source) : source)                       ;
  const chw = Array.isArray(raw.canvas_hw) ? raw.canvas_hw : [896, 896];
  const classNames           = Array.isArray(raw.class_names) ? raw.class_names.map(String) : [];
  const dec = (raw.decode ?? {})                       ;
  const pred = (raw.predict ?? null)                              ;
  const prep = (raw.preprocess ?? {})                       ;

  const strides           = Array.isArray(dec.strides)
    ? dec.strides.map(Number)
    : Array.isArray(raw.strides)
      ? raw.strides.map(Number)
      : [8, 16, 32, 64];
  const regMax = Number(dec.reg_max ?? raw.reg_max ?? 16);

  let conf = Number(raw.conf ?? 0.4);
  let iou = Number(raw.iou ?? 0.5);
  let maxDet = Number(raw.max_det ?? 300);
  let topk = Number(raw.topk ?? 1000);
  let multiLabel = false;

  if (mode === "eval" && raw.decode) {
    conf = Number(dec.conf ?? 0.001);
    iou = Number(dec.iou ?? 0.7);
    maxDet = Number(dec.max_det ?? 300);
    topk = Number(dec.topk ?? 1000);
    multiLabel = Boolean(dec.multi_label ?? true);
  } else if (pred) {
    conf = Number(pred.conf ?? 0.4);
    iou = Number(pred.iou ?? 0.5);
    maxDet = Number(pred.max_det ?? 300);
    topk = Number(pred.topk ?? 1000);
    multiLabel = Boolean(pred.multi_label ?? false);
  }

  const hasMask = raw.mask != null && typeof raw.mask === "object";
  const m = (raw.mask ?? {})                       ;
  const mask                 = {
    stride: Number(m.stride ?? 8),
    channels: Number(m.channels ?? 16),
    coordScale: Number(m.coord_scale ?? 8),
    kernelLayout: Array.isArray(m.kernel_layout)
      ? m.kernel_layout.map((p     ) => [Number(p[0]), Number(p[1])]                    )
      : [
          [18, 8],
          [8, 8],
          [8, 1],
        ],
  };

  return {
    canvasH: Number(chw[0]),
    canvasW: Number(chw[1]),
    numClasses: classNames.length > 0 ? classNames.length : Number(raw.num_classes ?? 80),
    classNames,
    strides,
    regMax,
    conf,
    iou,
    maxDet,
    topk,
    multiLabel,
    padValue: Number(prep.pad_value ?? raw.pad_value ?? 114),
    hasMask,
    mask,
  };
}

export function computeLetterbox(
  origH        ,
  origW        ,
  canvasH        ,
  canvasW        ,
)                {
  const ratio = Math.min(canvasH / origH, canvasW / origW);
  const fitH = roundEven(origH * ratio);
  const fitW = roundEven(origW * ratio);
  const padLeft = Math.floor((canvasW - fitW) / 2);
  const padTop = Math.floor((canvasH - fitH) / 2);
  return { origH, origW, fitH, fitW, padLeft, padTop, ratio };
}

// Convert HTML5 Canvas RGBA uint8 pixels (`ImageData.data`) into letterboxed planar
// float32 RGB `(1, 3, canvasH, canvasW)` scaled to `[0, 1]`.
export function letterboxRgbaToPlanarRgb(
  rgba                                ,
  origH        ,
  origW        ,
  canvasH        ,
  canvasW        ,
  padValue         = 114,
  out               ,
)                                                {
  const meta = computeLetterbox(origH, origW, canvasH, canvasW);
  const plane = canvasH * canvasW;
  const tensor = out && out.length >= 3 * plane ? out : new Float32Array(3 * plane);
  tensor.fill(padValue / 255.0, 0, 3 * plane);

  const sy = origH / meta.fitH;
  const sx = origW / meta.fitW;
  const x0s = new Int32Array(meta.fitW);
  const x1s = new Int32Array(meta.fitW);
  const wxs = new Float64Array(meta.fitW);
  for (let dx = 0; dx < meta.fitW; dx++) {
    const fx = meta.fitW === origW ? dx : (dx + 0.5) * sx - 0.5;
    x0s[dx] = clamp(Math.floor(fx), 0, origW - 1);
    x1s[dx] = clamp(x0s[dx] + 1, 0, origW - 1);
    wxs[dx] = fx < 0 || fx >= origW - 1 ? 0 : fx - Math.floor(fx);
  }
  for (let dy = 0; dy < meta.fitH; dy++) {
    const fy = meta.fitH === origH ? dy : (dy + 0.5) * sy - 0.5;
    const y0 = clamp(Math.floor(fy), 0, origH - 1);
    const y1 = clamp(y0 + 1, 0, origH - 1);
    const wy = fy < 0 || fy >= origH - 1 ? 0 : fy - Math.floor(fy);
    const dstRow = (meta.padTop + dy) * canvasW + meta.padLeft;

    for (let dx = 0; dx < meta.fitW; dx++) {
      const x0 = x0s[dx];
      const x1 = x1s[dx];
      const wx = wxs[dx];
      const w00 = (1 - wy) * (1 - wx);
      const w01 = (1 - wy) * wx;
      const w10 = wy * (1 - wx);
      const w11 = wy * wx;

      const i00 = (y0 * origW + x0) * 4;
      const i01 = (y0 * origW + x1) * 4;
      const i10 = (y1 * origW + x0) * 4;
      const i11 = (y1 * origW + x1) * 4;

      const idx = dstRow + dx;
      tensor[idx] =
        Math.round(w00 * rgba[i00] + w01 * rgba[i01] + w10 * rgba[i10] + w11 * rgba[i11]) / 255.0;
      tensor[plane + idx] =
        Math.round(
          w00 * rgba[i00 + 1] + w01 * rgba[i01 + 1] + w10 * rgba[i10 + 1] + w11 * rgba[i11 + 1],
        ) / 255.0;
      tensor[2 * plane + idx] =
        Math.round(
          w00 * rgba[i00 + 2] + w01 * rgba[i01 + 2] + w10 * rgba[i10 + 2] + w11 * rgba[i11 + 2],
        ) / 255.0;
    }
  }
  return { tensor, meta };
}

                  
                 
                 
                   
 

function buildAxis(cells        , ms        , offset        , fit        , out        )         {
  const canv = cells * ms;
  const lo1 = new Int32Array(canv);
  const hi1 = new Int32Array(canv);
  const w1_0 = new Float32Array(canv);
  const w1_1 = new Float32Array(canv);

  for (let p = 0; p < canv; p++) {
    let i0        ;
    let i1        ;
    let lam        ;
    if (cells === canv) {
      i0 = p;
      i1 = p;
      lam = 0;
    } else {
      const real = (cells / canv) * (p + 0.5) - 0.5;
      if (real < 0) {
        i0 = 0;
        lam = 0;
      } else {
        i0 = Math.floor(real);
        lam = real - i0;
      }
      i1 = Math.min(i0 + 1, cells - 1);
    }
    lo1[p] = i0;
    hi1[p] = i1;
    if (i0 === i1) {
      w1_0[p] = 1;
      w1_1[p] = 0;
    } else {
      w1_0[p] = 1 - lam;
      w1_1[p] = lam;
    }
  }

  const lo = new Int32Array(out);
  const hi = new Int32Array(out);
  const w3 = new Float32Array(out * 3);
  for (let r = 0; r < out; r++) {
    let p0        ;
    let p1        ;
    let lam        ;
    if (fit === out) {
      p0 = r;
      p1 = r;
      lam = 0;
    } else {
      const real = (fit / out) * (r + 0.5) - 0.5;
      if (real < 0) {
        p0 = 0;
        lam = 0;
      } else {
        p0 = Math.floor(real);
        lam = real - p0;
      }
      p1 = Math.min(p0 + 1, fit - 1);
    }
    const cp0 = offset + p0;
    const cp1 = offset + p1;
    const l = Math.min(lo1[cp0], lo1[cp1]);
    const h = Math.max(hi1[cp0], hi1[cp1]);
    lo[r] = l;
    hi[r] = h;
    const a0 = 1 - lam;
    const a1 = lam;
    w3[r * 3 + (lo1[cp0] - l)] += a0 * w1_0[cp0];
    if (hi1[cp0] !== lo1[cp0]) w3[r * 3 + (hi1[cp0] - l)] += a0 * w1_1[cp0];
    w3[r * 3 + (lo1[cp1] - l)] += a1 * w1_0[cp1];
    if (hi1[cp1] !== lo1[cp1]) w3[r * 3 + (hi1[cp1] - l)] += a1 * w1_1[cp1];
  }
  return { lo, hi, w3 };
}

                     
                
                
                
            
            
                
              
              
              
              
 

// Decode raw NCHW Float32Array outputs in `output_names` order:
//   [cls0, box0, cls1, box1, ..., (optional: mask, ker0, ker1, ...)]
export function decodeOutputs(
  outputs                ,
  cfg              ,
  origH        ,
  origW        ,
  confOverride         ,
)                    {
  const nLevels = cfg.strides.length;
  if (outputs.length < 2 * nLevels) {
    throw new Error(`expected at least ${2 * nLevels} output tensors, got ${outputs.length}`);
  }
  const conf = confOverride !== undefined ? confOverride : cfg.conf;
  if (conf >= 1 || cfg.maxDet <= 0) return [];
  const floorLogit = conf <= 0 ? -1e30 : Math.log(conf / (1 - conf));

  const cands              = [];
  let orderCounter = 0;
  const nc = cfg.numClasses;
  const regMax = cfg.regMax;

  for (let lv = 0; lv < nLevels; lv++) {
    const s = cfg.strides[lv];
    const h = Math.floor(cfg.canvasH / s);
    const w = Math.floor(cfg.canvasW / s);
    const hw = h * w;
    const cls = outputs[2 * lv];

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const cell = y * w + x;
        if (cfg.multiLabel) {
          for (let c = 0; c < nc; c++) {
            const lg = Math.fround(cls[c * hw + cell]);
            if (lg > Math.fround(floorLogit)) {
              const sc = Math.fround(1 / (1 + Math.exp(-lg)));
              cands.push({
                score: sc,
                label: c,
                level: lv,
                y,
                x,
                order: orderCounter,
                cx1: 0,
                cy1: 0,
                cx2: 0,
                cy2: 0,
              });
            }
            orderCounter++;
          }
        } else {
          let best = cls[cell];
          let bestC = 0;
          for (let c = 1; c < nc; c++) {
            const lg = cls[c * hw + cell];
            if (lg > best) {
              best = lg;
              bestC = c;
            }
          }
          if (Math.fround(best) > Math.fround(floorLogit)) {
            const sc = Math.fround(1 / (1 + Math.exp(-best)));
            cands.push({
              score: sc,
              label: bestC,
              level: lv,
              y,
              x,
              order: orderCounter,
              cx1: 0,
              cy1: 0,
              cx2: 0,
              cy2: 0,
            });
          }
          orderCounter++;
        }
      }
    }
  }

  if (cands.length === 0) return [];

  cands.sort((a, b) => (a.score !== b.score ? b.score - a.score : a.order - b.order));
  if (cfg.topk > 0 && cands.length > cfg.topk) {
    cands.length = cfg.topk;
  }

  // DFL box decode on surviving anchors only
  const bins = new Float32Array(regMax);
  for (const cd of cands) {
    const s = cfg.strides[cd.level];
    const h = Math.floor(cfg.canvasH / s);
    const w = Math.floor(cfg.canvasW / s);
    const hw = h * w;
    const cell = cd.y * w + cd.x;
    const boxMap = outputs[2 * cd.level + 1];

    const dist = [0, 0, 0, 0];
    for (let side = 0; side < 4; side++) {
      const base = side * regMax;
      let mx = -1e30;
      for (let b = 0; b < regMax; b++) {
        const v = boxMap[(base + b) * hw + cell];
        bins[b] = v;
        if (v > mx) mx = v;
      }
      let sumE = 0;
      let sumBe = 0;
      for (let b = 0; b < regMax; b++) {
        const e = Math.exp(bins[b] - mx);
        sumE += e;
        sumBe += b * e;
      }
      dist[side] = (sumBe / sumE) * s;
    }
    const px = (cd.x + 0.5) * s;
    const py = (cd.y + 0.5) * s;
    cd.cx1 = px - dist[0];
    cd.cy1 = py - dist[1];
    cd.cx2 = px + dist[2];
    cd.cy2 = py + dist[3];
  }

  // Greedy class-aware NMS
  const suppressed = new Uint8Array(cands.length);
  const kept              = [];
  for (let i = 0; i < cands.length; i++) {
    if (suppressed[i]) continue;
    const a = cands[i];
    kept.push(a);
    if (kept.length === cfg.maxDet) break;
    const areaA = Math.max(0, a.cx2 - a.cx1) * Math.max(0, a.cy2 - a.cy1);
    for (let j = i + 1; j < cands.length; j++) {
      if (suppressed[j] || cands[j].label !== a.label) continue;
      const b = cands[j];
      const ix1 = Math.max(a.cx1, b.cx1);
      const iy1 = Math.max(a.cy1, b.cy1);
      const ix2 = Math.min(a.cx2, b.cx2);
      const iy2 = Math.min(a.cy2, b.cy2);
      const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
      const areaB = Math.max(0, b.cx2 - b.cx1) * Math.max(0, b.cy2 - b.cy1);
      const uni = areaA + areaB - inter;
      if (uni > 0 && inter > cfg.iou * uni) suppressed[j] = 1;
    }
  }

  const lb = computeLetterbox(origH, origW, cfg.canvasH, cfg.canvasW);
  const doSeg = cfg.hasMask && outputs.length >= 2 * nLevels + 1 + nLevels;
  let axY                = null;
  let axX                = null;
  let hs = 0;
  let ws = 0;
  if (doSeg) {
    hs = Math.floor(cfg.canvasH / cfg.mask.stride);
    ws = Math.floor(cfg.canvasW / cfg.mask.stride);
    axY = buildAxis(hs, cfg.mask.stride, lb.padTop, lb.fitH, origH);
    axX = buildAxis(ws, cfg.mask.stride, lb.padLeft, lb.fitW, origW);
  }

  const kparams = doSeg ? kernelParamsCount(cfg.mask) : 0;
  const kerVec = new Float32Array(kparams);
  const results                    = [];

  for (const cd of kept) {
    const x1 = clamp((cd.cx1 - lb.padLeft) / lb.ratio, 0, origW);
    const y1 = clamp((cd.cy1 - lb.padTop) / lb.ratio, 0, origH);
    const x2 = clamp((cd.cx2 - lb.padLeft) / lb.ratio, 0, origW);
    const y2 = clamp((cd.cy2 - lb.padTop) / lb.ratio, 0, origH);
    const det                  = {
      box: [x1, y1, x2, y2],
      score: cd.score,
      classId: cd.label,
      className: cfg.classNames[cd.label] ?? String(cd.label),
    };

    if (doSeg && axY && axX) {
      const ms = cfg.mask.stride;
      const cX0 = clamp(Math.floor(cd.cx1 / ms), 0, ws - 1);
      const cY0 = clamp(Math.floor(cd.cy1 / ms), 0, hs - 1);
      const cX1 = Math.min(Math.max(Math.ceil(cd.cx2 / ms), cX0 + 1), ws);
      const cY1 = Math.min(Math.max(Math.ceil(cd.cy2 / ms), cY0 + 1), hs);

      let rY0 = origH;
      let rY1 = 0;
      for (let r = 0; r < origH; r++) {
        if (axY.lo[r] >= cY0 && axY.hi[r] < cY1) {
          if (r < rY0) rY0 = r;
          rY1 = r + 1;
        }
      }
      let rX0 = origW;
      let rX1 = 0;
      for (let r = 0; r < origW; r++) {
        if (axX.lo[r] >= cX0 && axX.hi[r] < cX1) {
          if (r < rX0) rX0 = r;
          rX1 = r + 1;
        }
      }

      if (rY1 > rY0 && rX1 > rX0) {
        det.maskRect = [rY0, rY1, rX0, rX1];
        const s = cfg.strides[cd.level];
        const lh = Math.floor(cfg.canvasH / s);
        const lw = Math.floor(cfg.canvasW / s);
        const lhw = lh * lw;
        const lcell = cd.y * lw + cd.x;
        const kerMap = outputs[2 * nLevels + 1 + cd.level];
        for (let p = 0; p < kparams; p++) {
          kerVec[p] = kerMap[p * lhw + lcell];
        }

        const maskFeat = outputs[2 * nLevels];
        const mhw = hs * ws;
        const mch = cfg.mask.channels;
        const px = (cd.x + 0.5) * s;
        const py = (cd.y + 0.5) * s;
        const invScale = 1.0 / (cfg.mask.coordScale * s);

        const chCells = cY1 - cY0;
        const cwCells = cX1 - cX0;
        const lg = new Float32Array(chCells * cwCells);
        const actA = new Float32Array(mch + 2);
        const layerOut = cfg.mask.kernelLayout.map(([, cout]) => new Float32Array(cout));

        for (let cy = cY0; cy < cY1; cy++) {
          const ry = ((cy + 0.5) * ms - py) * invScale;
          for (let cx = cX0; cx < cX1; cx++) {
            const rx = ((cx + 0.5) * ms - px) * invScale;
            actA[0] = rx;
            actA[1] = ry;
            const mcell = cy * ws + cx;
            for (let c = 0; c < mch; c++) {
              actA[c + 2] = maskFeat[c * mhw + mcell];
            }
            let cur               = actA;
            let ko = 0;
            const nl = cfg.mask.kernelLayout.length;
            for (let li = 0; li < nl; li++) {
              const [cin, cout] = cfg.mask.kernelLayout[li];
              const bOff = ko + cin * cout;
              const nxt = layerOut[li];
              for (let o = 0; o < cout; o++) {
                let sum = kerVec[bOff + o];
                const rOff = ko + o * cin;
                for (let i = 0; i < cin; i++) {
                  sum += kerVec[rOff + i] * cur[i];
                }
                if (li + 1 < nl && sum < 0) sum = 0;
                nxt[o] = sum;
              }
              ko += cin * cout + cout;
              cur = nxt;
            }
            lg[(cy - cY0) * cwCells + (cx - cX0)] = cur[0];
          }
        }

        const rH = rY1 - rY0;
        const rW = rX1 - rX0;
        const tmp = new Float32Array(chCells * rW);
        for (let ic = 0; ic < chCells; ic++) {
          const lgRow = ic * cwCells;
          const tRow = ic * rW;
          for (let rx = rX0; rx < rX1; rx++) {
            const l = axX.lo[rx];
            const h = axX.hi[rx];
            let acc = 0;
            for (let k = 0; k <= h - l; k++) {
              acc += axX.w3[rx * 3 + k] * lg[lgRow + (l + k - cX0)];
            }
            tmp[tRow + (rx - rX0)] = acc;
          }
        }

        const crop = new Uint8Array(rH * rW);
        for (let ry = rY0; ry < rY1; ry++) {
          const l = axY.lo[ry];
          const h = axY.hi[ry];
          const mRow = (ry - rY0) * rW;
          for (let dx = 0; dx < rW; dx++) {
            let acc = 0;
            for (let k = 0; k <= h - l; k++) {
              acc += axY.w3[ry * 3 + k] * tmp[(l + k - cY0) * rW + dx];
            }
            crop[mRow + dx] = acc > 0 ? 1 : 0;
          }
        }
        det.maskCrop = crop;
      } else {
        det.maskRect = [0, 0, 0, 0];
        det.maskCrop = new Uint8Array(0);
      }
    }
    results.push(det);
  }
  return results;
}

export function fullMask(det                 , origH        , origW        )             {
  const out = new Uint8Array(origH * origW);
  if (!det.maskRect || !det.maskCrop || det.maskCrop.length === 0) return out;
  const [y0, y1, x0, x1] = det.maskRect;
  const cw = x1 - x0;
  if (cw <= 0 || y1 <= y0) return out;
  for (let y = y0; y < y1; y++) {
    out.set(det.maskCrop.subarray((y - y0) * cw, (y - y0 + 1) * cw), y * origW + x0);
  }
  return out;
}
