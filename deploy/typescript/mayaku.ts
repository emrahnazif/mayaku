// mayaku.ts: run an exported mayaku detection or segmentation model from
// TypeScript, in a browser with onnxruntime-web or in Node.
//
// One file, no dependencies. It does the two halves around the network that
// the runtime leaves to you:
//
//   * `Model.input` letterboxes an image onto the model's canvas and returns
//     the planar RGB floats the network takes;
//   * `Model.decode` turns the network's outputs into detections (boxes,
//     scores, classes and, for a segmentation model, masks) in the original
//     image's pixels.
//
// Both follow mayaku's Python package (`mayaku.inference.preprocess` and
// `mayaku.inference.decode`); tests hold them to it. A model describes itself
// in the JSON "sidecar" every mayaku export carries; `onnxSidecar` reads it
// from the .onnx file's bytes.
//
// Usage, with onnxruntime-web:
//
//   const bytes = new Uint8Array(await (await fetch("model.onnx")).arrayBuffer());
//   const model = new Model(onnxSidecar(bytes));
//   const session = await ort.InferenceSession.create(bytes);
//   const { data, letterbox } = model.input(imageData.data, imageData.height, imageData.width);
//   const x = new ort.Tensor("float32", data, [1, 3, model.canvasHeight, model.canvasWidth]);
//   const results = await session.run({ [session.inputNames[0]]: x });
//   const outputs = Object.fromEntries(model.outputs.map((n) => [n, results[n].data as Float32Array]));
//   for (const d of model.decode(outputs, letterbox)) console.log(model.classNames[d.label], d.score);
//
// Apache-2.0, as mayaku.

/** Where an image sits on the canvas: scaled by `ratio` to `width` x `height`
 * and placed at (`left`, `top`); the rest is grey. */
export interface Letterbox {
  ratio: number;
  left: number;
  top: number;
  width: number;
  height: number;
  imageHeight: number;
  imageWidth: number;
}

/** A detection's mask: `data` (row-major, 1 = the object) covers the
 * `width` x `height` rectangle at (`x`, `y`) of the original image; every
 * pixel outside it is background. */
export interface Mask {
  x: number;
  y: number;
  width: number;
  height: number;
  data: Uint8Array;
}

/** One detection in the original image's pixels. */
export interface Detection {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  label: number; // an index into Model.classNames
  mask?: Mask; // when the model segments
}

/** The thresholds a decode applies. */
export interface DecodeSettings {
  conf: number; // the score a detection needs
  iou: number; // NMS removes a box overlapping a better one of its class more
  maxDet: number; // detections kept at most
  topk: number; // candidates NMS sees at most
  multiLabel: boolean; // every class above `conf` per location, or its best only
}

/** The sidecar JSON in an .onnx file's bytes (its "mayaku" metadata entry). */
export function onnxSidecar(model: Uint8Array): string {
  // ModelProto field 14 holds the metadata entries, each a key (field 1)
  // and a value (field 2)
  const text = new TextDecoder();
  for (const [field, entry] of protobufFields(model)) {
    if (field !== 14) continue;
    const kv = new Map(protobufFields(entry));
    if (text.decode(kv.get(1)) === "mayaku") return text.decode(kv.get(2));
  }
  throw new Error("this ONNX file carries no mayaku sidecar");
}

/** A protobuf message's length-delimited fields as (number, bytes). */
function* protobufFields(b: Uint8Array): Generator<[number, Uint8Array]> {
  let p = 0;
  const varint = () => {
    let v = 0;
    for (let shift = 1; ; shift *= 128) {
      const byte = b[p++];
      v += (byte & 0x7f) * shift;
      if (byte < 0x80) return v;
    }
  };
  while (p < b.length) {
    const key = varint();
    const wire = key % 8;
    if (wire === 2) {
      const n = varint();
      yield [Math.floor(key / 8), b.subarray(p, p + n)];
      p += n;
    } else if (wire === 0) varint();
    else p += wire === 1 ? 8 : 4;
  }
}

/** Two source pixels an output pixel reads, and their weights. */
interface Tap {
  i0: number;
  i1: number;
  w0: number;
  w1: number;
}

/** What one image pixel of a mask reads: four cells, some with zero weight. */
interface Reads {
  cell: number[];
  weight: number[];
}

interface Candidate {
  logit: number;
  label: number;
  level: number;
  cell: number;
  px: number; // its cell's centre, canvas pixels
  py: number;
  box: number[]; // canvas pixels
}

const f32 = Math.fround;

/** Round half to even, as Python's `round` and C's `nearbyint`. */
function roundEven(v: number): number {
  const r = Math.round(v);
  return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

export class Model {
  canvasHeight: number;
  canvasWidth: number;
  classNames: string[];
  outputs: string[]; // the network's outputs, in order
  decodeSettings: DecodeSettings; // the model's prediction settings; change them at will
  private strides: number[];
  private regMax: number;
  private maskStride = 0;
  private maskChannels = 0;
  private coordScale = 8;
  private layers: Array<[number, number]> = []; // (inputs, outputs) of each 1x1 layer

  /** `sidecar`: the JSON a mayaku export carries. */
  constructor(sidecar: string) {
    const s = JSON.parse(sidecar);
    if ((s.task ?? "detect") !== "detect" || s.keypoints || s.obb)
      throw new Error("this decoder runs detection and segmentation models");
    [this.canvasHeight, this.canvasWidth] = s.canvas_hw;
    this.classNames = s.class_names;
    this.outputs = s.outputs;
    this.strides = s.decode.strides;
    this.regMax = s.decode.reg_max;
    // a model saved before it had prediction settings predicts with the defaults
    const p = s.predict;
    this.decodeSettings = p
      ? { conf: p.conf, iou: p.iou, maxDet: p.max_det, topk: p.topk, multiLabel: p.multi_label }
      : { conf: 0.4, iou: 0.5, maxDet: 300, topk: 1000, multiLabel: false };
    if (s.mask) {
      this.maskStride = s.mask.stride;
      this.maskChannels = s.mask.channels;
      this.coordScale = s.mask.coord_scale;
      this.layers = s.mask.kernel_layout;
    }
  }

  get segments(): boolean {
    return this.maskStride > 0;
  }

  /** The network input for an 8-bit image: (1, 3, canvasHeight, canvasWidth)
   * RGB floats in [0, 1], and where the image went, which `decode` needs.
   * `pixels` is `height` x `width` interleaved, `channels` per pixel (4 for
   * a canvas's ImageData, alpha last) in RGB order, or BGR when `bgr`. */
  input(pixels: ArrayLike<number>, height: number, width: number, channels = 4, bgr = false):
      { data: Float32Array; letterbox: Letterbox } {
    const ratio = Math.min(this.canvasHeight / height, this.canvasWidth / width);
    const h = roundEven(height * ratio), w = roundEven(width * ratio);
    const lb: Letterbox = {
      ratio, height: h, width: w, imageHeight: height, imageWidth: width,
      top: Math.floor((this.canvasHeight - h) / 2), left: Math.floor((this.canvasWidth - w) / 2),
    };
    const plane = this.canvasHeight * this.canvasWidth;
    const data = new Float32Array(3 * plane).fill(f32(114 / 255));
    const cols = Array.from({ length: w }, (_, o) => resample(o, width, w, true));
    for (let o = 0; o < h; o++) {
      const r = resample(o, height, h, false);
      for (let c = 0; c < 3; c++) {
        const at = bgr ? 2 - c : c;
        const row = (y: number, q: Tap) => {
          const p = y * width * channels + at;
          return (pixels[p + q.i0 * channels] * q.w0 + pixels[p + q.i1 * channels] * q.w1) >> 4;
        };
        const out = c * plane + (lb.top + o) * this.canvasWidth + lb.left;
        for (let i = 0; i < w; i++) {
          const v = (((row(r.i0, cols[i]) * r.w0) >> 16) + ((row(r.i1, cols[i]) * r.w1) >> 16) + 2) >> 2;
          data[out + i] = Math.min(Math.max(v, 0), 255) / 255;
        }
      }
    }
    return { data, letterbox: lb };
  }

  /** The detections in an image's network outputs, best first, in the
   * original image's pixels. `outputs` maps each name in `this.outputs` to
   * its float32 NCHW data (batch 1); `letterbox` is what `input` gave. */
  decode(outputs: Record<string, Float32Array>, lb: Letterbox): Detection[] {
    const map = (name: string) => {
      const m = outputs[name];
      if (!m) throw new Error(`no output "${name}"`);
      return m;
    };
    const r = f32(lb.ratio);
    const x = (v: number) => Math.min(Math.max(f32(f32(v - lb.left) / r), 0), lb.imageWidth);
    const y = (v: number) => Math.min(Math.max(f32(f32(v - lb.top) / r), 0), lb.imageHeight);
    const kept = this.nms(this.candidates(map));
    const dets: Detection[] = kept.map((c) => ({
      x1: x(c.box[0]), y1: y(c.box[1]), x2: x(c.box[2]), y2: y(c.box[3]),
      score: f32(1 / (1 + Math.exp(-c.logit))), label: c.label,
    }));
    if (this.segments && kept.length) this.masks(map, lb, kept, dets);
    return dets;
  }

  private candidates(map: (name: string) => Float32Array): Candidate[] {
    const d = this.decodeSettings, nc = this.classNames.length;
    const floor = f32(Math.log(d.conf / (1 - d.conf))); // `conf` as a logit
    let out: Candidate[] = [];
    this.strides.forEach((s, level) => {
      const hw = (this.canvasHeight / s) * (this.canvasWidth / s);
      const cls = map(`cls${level}`);
      for (let cell = 0; cell < hw; cell++) {
        if (d.multiLabel) {
          for (let c = 0; c < nc; c++)
            if (cls[c * hw + cell] > floor) out.push({ logit: cls[c * hw + cell], label: c, level, cell, px: 0, py: 0, box: [] });
        } else {
          let best = 0;
          for (let c = 1; c < nc; c++) if (cls[c * hw + cell] > cls[best * hw + cell]) best = c;
          if (cls[best * hw + cell] > floor) out.push({ logit: cls[best * hw + cell], label: best, level, cell, px: 0, py: 0, box: [] });
        }
      }
    });
    out.sort((a, b) => b.logit - a.logit); // stable
    out = out.slice(0, d.topk);
    const bins = this.strides.map((_, level) => map(`box${level}`));
    for (const c of out) this.box(bins[c.level], c);
    return out;
  }

  /** The candidate's box: the expected distance of each side from its
   * cell's centre, over `regMax` bins (softmax-weighted), in strides. */
  private box(bins: Float32Array, c: Candidate) {
    const s = this.strides[c.level], w = this.canvasWidth / s, hw = (this.canvasHeight / s) * w;
    const n = this.regMax;
    const side = [0, 1, 2, 3].map((k) => {
      const at = (r: number) => bins[(k * n + r) * hw + c.cell];
      let top = at(0);
      for (let r = 1; r < n; r++) top = Math.max(top, at(r));
      const e = Array.from({ length: n }, (_, r) => f32(Math.exp(at(r) - top)));
      const sum = e.reduce((a, v) => f32(a + v), 0);
      return f32(e.reduce((a, v, r) => f32(a + f32(f32(v / sum) * r)), 0) * s);
    });
    c.px = f32((c.cell % w) + 0.5) * s;
    c.py = f32(Math.floor(c.cell / w) + 0.5) * s;
    c.box = [f32(c.px - side[0]), f32(c.py - side[1]), f32(c.px + side[2]), f32(c.py + side[3])];
  }

  /** Class-wise non-maximum suppression over candidates sorted best first. */
  private nms(cands: Candidate[]): Candidate[] {
    const kept: Candidate[] = [], gone = new Array<boolean>(cands.length).fill(false);
    for (let i = 0; i < cands.length && kept.length < this.decodeSettings.maxDet; i++) {
      if (gone[i]) continue;
      const a = cands[i].box, areaA = f32(f32(a[2] - a[0]) * f32(a[3] - a[1]));
      for (let j = i + 1; j < cands.length; j++) {
        if (gone[j] || cands[j].label !== cands[i].label) continue;
        const b = cands[j].box;
        const iw = Math.max(0, f32(Math.min(a[2], b[2]) - Math.max(a[0], b[0])));
        const ih = Math.max(0, f32(Math.min(a[3], b[3]) - Math.max(a[1], b[1])));
        const inter = f32(iw * ih), areaB = f32(f32(b[2] - b[0]) * f32(b[3] - b[1]));
        if (f32(inter / f32(f32(areaA + areaB) - inter)) > this.decodeSettings.iou) gone[j] = true;
      }
      kept.push(cands[i]);
    }
    return kept;
  }

  /** Each detection's mask: its kernels (a small per-detection network) run
   * over the mask cells its box covers, resized to the image, above 0. */
  private masks(map: (name: string) => Float32Array, lb: Letterbox, kept: Candidate[], dets: Detection[]) {
    const ms = this.maskStride, hs = this.canvasHeight / ms, ws = this.canvasWidth / ms;
    const feat = map("mask");
    const rows = axis(lb.imageHeight, lb.height, lb.top, hs, ms);
    const cols = axis(lb.imageWidth, lb.width, lb.left, ws, ms);
    kept.forEach((c, n) => {
      // the box's cells, at least one
      const x0 = Math.min(Math.max(Math.floor(f32(c.box[0] / ms)), 0), ws - 1);
      const y0 = Math.min(Math.max(Math.floor(f32(c.box[1] / ms)), 0), hs - 1);
      const x1 = Math.min(Math.max(Math.ceil(f32(c.box[2] / ms)), x0 + 1), ws);
      const y1 = Math.min(Math.max(Math.ceil(f32(c.box[3] / ms)), y0 + 1), hs);
      const logits = this.cells(map(`ker${c.level}`), feat, c, x0, y0, x1, y1);
      const [r0, r1] = inside(rows, y0, y1), [c0, c1] = inside(cols, x0, x1);
      const m: Mask = { x: c0, y: r0, width: c1 - c0, height: r1 - r0, data: new Uint8Array((c1 - c0) * (r1 - r0)) };
      for (let yy = r0; yy < r1; yy++) {
        const row = rows[yy];
        for (let xx = c0; xx < c1; xx++) {
          const col = cols[xx];
          let v = 0;
          for (let i = 0; i < 4; i++)
            for (let j = 0; j < 4; j++)
              v += row.weight[i] * col.weight[j] * logits[(row.cell[i] - y0) * (x1 - x0) + col.cell[j] - x0];
          m.data[(yy - r0) * m.width + xx - c0] = v > 0 ? 1 : 0;
        }
      }
      dets[n].mask = m;
    });
  }

  /** The mask logits of the cells [x0, x1) x [y0, y1), row-major: each
   * cell's centre relative to the detection's anchor and its mask features
   * (`feat`) through the detection's layers (from `ker`), ReLU between them. */
  private cells(ker: Float32Array, feat: Float32Array, c: Candidate,
                x0: number, y0: number, x1: number, y1: number): Float32Array {
    const s = this.strides[c.level], hw = (this.canvasHeight / s) * (this.canvasWidth / s);
    const ms = this.maskStride, hs = this.canvasHeight / ms, ws = this.canvasWidth / ms;
    const total = this.layers.reduce((n, [cin, cout]) => n + cin * cout + cout, 0);
    const k = Float32Array.from({ length: total }, (_, p) => ker[p * hw + c.cell]);
    const scale = f32(this.coordScale * s);
    const width = Math.max(...this.layers.flat());
    let x = new Array<number>(width), y = new Array<number>(width); // a layer's input and output
    const out = new Float32Array((y1 - y0) * (x1 - x0));
    let n = 0;
    for (let i = y0; i < y1; i++)
      for (let j = x0; j < x1; j++) {
        x[0] = f32(f32(f32(j + 0.5) * ms - c.px) / scale);
        x[1] = f32(f32(f32(i + 0.5) * ms - c.py) / scale);
        for (let f = 0; f < this.maskChannels; f++) x[2 + f] = feat[(f * hs + i) * ws + j];
        let o = 0;
        this.layers.forEach(([cin, cout], l) => {
          for (let co = 0; co < cout; co++) {
            let v = k[o + cin * cout + co];
            for (let ci = 0; ci < cin; ci++) v += k[o + co * cin + ci] * x[ci];
            y[co] = l + 1 < this.layers.length ? Math.max(v, 0) : v;
          }
          o += cin * cout + cout;
          [x, y] = [y, x];
        });
        out[n++] = x[0];
      }
    return out;
  }
}

/** Bilinear sampling of `inN` pixels for output pixel `o` of `outN`, as
 * OpenCV's cv2.resize computes it (mayaku letterboxes with it), so the input
 * is the Python package's to the bit: weights in 1/2048ths. Past the edge,
 * columns (`clamp`) read the edge pixel alone; rows read it with both weights. */
function resample(o: number, inN: number, outN: number, clamp: boolean): Tap {
  let f = f32((o + 0.5) * (1 / (outN / inN)) - 0.5);
  let i = Math.floor(f);
  f = f32(f - i);
  if (clamp && i < 0) [i, f] = [0, 0];
  if (clamp && i >= inN - 1) [i, f] = [inN - 1, 0];
  const edge = (v: number) => Math.min(Math.max(v, 0), inN - 1);
  return { i0: edge(i), i1: edge(i + 1), w0: roundEven(f32(1 - f) * 2048), w1: roundEven(f * 2048) };
}

/** Bilinear sampling along one axis, as PyTorch's `interpolate(...,
 * align_corners=False)` reads it: output `o` of `outN` reads `i0` and `i1`
 * (equal at the edge) of `inN`. */
function tap(o: number, inN: number, outN: number): Tap {
  const src = Math.max(f32(f32(f32(inN / outN) * f32(o + 0.5)) - 0.5), 0);
  const i0 = Math.floor(src), w1 = f32(src - i0);
  return { i0, i1: i0 + (i0 < inN - 1 ? 1 : 0), w0: f32(1 - w1), w1 };
}

/** One axis of a mask's way to the image: mask cells -> canvas pixels
 * (x `stride`), then the letterboxed part [offset, offset + fit) of the
 * canvas -> `size` image pixels, both bilinear. */
function axis(size: number, fit: number, offset: number, cells: number, stride: number): Reads[] {
  return Array.from({ length: size }, (_, o) => {
    const t = tap(o, fit, size), a = tap(offset + t.i0, cells, cells * stride), b = tap(offset + t.i1, cells, cells * stride);
    return {
      cell: [a.i0, a.i1, b.i0, b.i1],
      weight: [f32(t.w0 * a.w0), f32(t.w0 * a.w1), f32(t.w1 * b.w0), f32(t.w1 * b.w1)],
    };
  });
}

/** The rows (or columns) [first, last) whose every read is a cell in [lo, hi). */
function inside(reads: Reads[], lo: number, hi: number): [number, number] {
  const ok = (r: Reads) => r.cell.every((c) => c >= lo && c < hi);
  let first = reads.findIndex(ok);
  if (first < 0) first = reads.length;
  let last = first;
  while (last < reads.length && ok(reads[last])) last++;
  return [first, last];
}
