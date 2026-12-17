// Mayaku.swift: run an exported mayaku detection or segmentation model from
// Swift, with Core ML on iOS and macOS.
//
// One file, no dependencies. It does the two halves around the network that
// Core ML leaves to you:
//
//   * `Mayaku.Model.canvas` letterboxes an image onto the model's canvas;
//   * `Mayaku.Model.decode` turns the network's outputs into detections
//     (boxes, scores, classes and, for a segmentation model, masks) in the
//     original image's pixels.
//
// Both follow mayaku's Python package (`mayaku.inference.preprocess` and
// `mayaku.inference.decode`); tests hold them to it. A model describes itself
// in the JSON "sidecar" every mayaku export carries, which a .mlpackage keeps
// in its metadata.
//
// Usage:
//
//   let ml = try MLModel(contentsOf: compiledURL)
//   let model = try Mayaku.Model(coreML: ml)
//   let (canvas, letterbox) = model.canvas(rgba, height: h, width: w)  // BGRA bytes
//   let input = try MLDictionaryFeatureProvider(
//       dictionary: ["images": MLFeatureValue(pixelBuffer: model.pixelBuffer(canvas))])
//   for d in try model.decode(ml.prediction(from: input), letterbox: letterbox) {
//       print(model.classNames[d.label], d.score)
//   }
//
// Apache-2.0, as mayaku.

import Foundation

#if canImport(CoreML)
import Accelerate
import CoreML
#endif

public enum Mayaku {
    /// Where an image sits on the canvas: scaled by `ratio` to `width` x
    /// `height` and placed at (`left`, `top`); the rest is grey.
    public struct Letterbox {
        public var ratio: Double
        public var left: Int, top: Int, width: Int, height: Int
        public var imageHeight: Int, imageWidth: Int
    }

    /// A detection's mask: `data` (row-major, 1 = the object) covers the
    /// `width` x `height` rectangle at (`x`, `y`) of the original image;
    /// every pixel outside it is background.
    public struct Mask {
        public var x: Int, y: Int, width: Int, height: Int
        public var data: [UInt8]
    }

    /// One detection in the original image's pixels.
    public struct Detection {
        public var x1: Float, y1: Float, x2: Float, y2: Float
        public var score: Float
        public var label: Int  // an index into Model.classNames
        public var mask: Mask?  // when the model segments
    }

    /// The thresholds a decode applies.
    public struct DecodeSettings: Decodable {
        public var conf = 0.4  // the score a detection needs
        public var iou = 0.5  // NMS removes a box overlapping a better one of its class more
        public var maxDet = 300  // detections kept at most
        public var topk = 1000  // candidates NMS sees at most
        public var multiLabel = false  // every class above `conf` per location, or its best only
    }

    public enum Failure: Error {
        case unsupported(String)
        case missingOutput(String)
        case pixelBuffer(Int32)  // CVPixelBufferCreate's status
    }

    public final class Model {
        public let canvasHeight: Int, canvasWidth: Int
        public let classNames: [String]
        public let outputs: [String]  // the network's outputs, in order
        public var decodeSettings: DecodeSettings  // the model's prediction settings; change them at will
        private let strides: [Int]
        private let regMax: Int
        private let mask: Sidecar.MaskSpec?

        /// `sidecar`: the JSON a mayaku export carries.
        public init(sidecar: String) throws {
            let json = JSONDecoder()
            json.keyDecodingStrategy = .convertFromSnakeCase
            let s = try json.decode(Sidecar.self, from: Data(sidecar.utf8))
            if (s.task ?? "detect") != "detect" || s.keypoints != nil || s.obb == true {
                throw Failure.unsupported("this decoder runs detection and segmentation models")
            }
            canvasHeight = s.canvasHw[0]
            canvasWidth = s.canvasHw[1]
            classNames = s.classNames
            outputs = s.outputs
            strides = s.decode.strides
            regMax = s.decode.regMax
            mask = s.mask
            // a model saved before it had prediction settings predicts with the defaults
            decodeSettings = s.predict ?? DecodeSettings()
        }

        public var segments: Bool { mask != nil }

        /// An 8-bit image letterboxed onto the canvas: canvasHeight x
        /// canvasWidth BGRA bytes, the network's input as Core ML takes it,
        /// and where the image went, which `decode` needs. `pixels` is
        /// `height` x `width` interleaved, `channels` per pixel (4 with alpha
        /// last) in RGB order, or BGR when `bgr`.
        public func canvas(_ pixels: [UInt8], height: Int, width: Int, channels: Int = 4,
                           bgr: Bool = false) -> (pixels: [UInt8], letterbox: Letterbox) {
            let ratio = min(Double(canvasHeight) / Double(height), Double(canvasWidth) / Double(width))
            let h = Int((Double(height) * ratio).rounded(.toNearestOrEven))
            let w = Int((Double(width) * ratio).rounded(.toNearestOrEven))
            let lb = Letterbox(ratio: ratio, left: (canvasWidth - w) / 2, top: (canvasHeight - h) / 2,
                               width: w, height: h, imageHeight: height, imageWidth: width)
            var out = [UInt8](repeating: 114, count: canvasHeight * canvasWidth * 4)
            for i in stride(from: 3, to: out.count, by: 4) { out[i] = 255 }
            let cols = (0..<w).map { resample($0, width, w, clamp: true) }
            for o in 0..<h {
                let r = resample(o, height, h, clamp: false)
                for c in 0..<3 {  // B, G, R
                    let at = bgr ? c : 2 - c
                    func row(_ y: Int, _ q: Tap<Int>) -> Int {
                        let p = y * width * channels + at
                        return (Int(pixels[p + q.i0 * channels]) * q.w0 + Int(pixels[p + q.i1 * channels]) * q.w1) >> 4
                    }
                    let start = ((lb.top + o) * canvasWidth + lb.left) * 4 + c
                    for i in 0..<w {
                        let v = (((row(r.i0, cols[i]) * r.w0) >> 16) + ((row(r.i1, cols[i]) * r.w1) >> 16) + 2) >> 2
                        out[start + i * 4] = UInt8(min(max(v, 0), 255))
                    }
                }
            }
            return (out, lb)
        }

        /// The detections in an image's network outputs, best first, in the
        /// original image's pixels. `outputs` maps each name in
        /// `self.outputs` to its float32 NCHW data (batch 1); `letterbox` is
        /// what `canvas` gave.
        public func decode(_ outputs: [String: [Float]], letterbox lb: Letterbox) throws -> [Detection] {
            func map(_ name: String) throws -> [Float] {
                guard let m = outputs[name] else { throw Failure.missingOutput(name) }
                return m
            }
            let kept = nms(try candidates(map))
            let r = Float(lb.ratio)
            func x(_ v: Float) -> Float { min(max((v - Float(lb.left)) / r, 0), Float(lb.imageWidth)) }
            func y(_ v: Float) -> Float { min(max((v - Float(lb.top)) / r, 0), Float(lb.imageHeight)) }
            var dets = kept.map {
                Detection(x1: x($0.box[0]), y1: y($0.box[1]), x2: x($0.box[2]), y2: y($0.box[3]),
                          score: 1 / (1 + exp(-$0.logit)), label: $0.label, mask: nil)
            }
            if let spec = mask, !kept.isEmpty {
                try masks(map, spec, lb, kept, &dets)
            }
            return dets
        }

        private struct Candidate {
            var logit: Float
            var label: Int, level: Int, cell: Int
            var px: Float = 0, py: Float = 0  // its cell's centre, canvas pixels
            var box: [Float] = []  // canvas pixels
        }

        private func candidates(_ map: (String) throws -> [Float]) throws -> [Candidate] {
            let d = decodeSettings, nc = classNames.count
            let floor = Float(log(d.conf / (1 - d.conf)))  // `conf` as a logit
            var out: [Candidate] = []
            for (level, s) in strides.enumerated() {
                let hw = (canvasHeight / s) * (canvasWidth / s)
                let cls = try map("cls\(level)")
                for cell in 0..<hw {
                    if d.multiLabel {
                        for c in 0..<nc where cls[c * hw + cell] > floor {
                            out.append(Candidate(logit: cls[c * hw + cell], label: c, level: level, cell: cell))
                        }
                    } else {
                        var best = 0
                        for c in 1..<max(nc, 1) where cls[c * hw + cell] > cls[best * hw + cell] { best = c }
                        if cls[best * hw + cell] > floor {
                            out.append(Candidate(logit: cls[best * hw + cell], label: best, level: level, cell: cell))
                        }
                    }
                }
            }
            // sorted best first, ties in place (`sorted` is not stable)
            out = out.enumerated()
                .sorted { $0.element.logit != $1.element.logit ? $0.element.logit > $1.element.logit : $0.offset < $1.offset }
                .prefix(d.topk).map(\.element)
            let bins = try strides.indices.map { try map("box\($0)") }
            for i in out.indices { box(bins[out[i].level], &out[i]) }
            return out
        }

        /// The candidate's box: the expected distance of each side from its
        /// cell's centre, over `regMax` bins (softmax-weighted), in strides.
        private func box(_ bins: [Float], _ c: inout Candidate) {
            let s = strides[c.level], w = canvasWidth / s, hw = (canvasHeight / s) * w
            let n = regMax, cell = c.cell
            let side: [Float] = (0..<4).map { k in
                let at = { (r: Int) in bins[(k * n + r) * hw + cell] }
                let top = (0..<n).map(at).max()!
                let e = (0..<n).map { exp(at($0) - top) }
                let sum = e.reduce(0, +)
                return e.enumerated().reduce(Float(0)) { $0 + $1.element / sum * Float($1.offset) } * Float(s)
            }
            c.px = (Float(c.cell % w) + 0.5) * Float(s)
            c.py = (Float(c.cell / w) + 0.5) * Float(s)
            c.box = [c.px - side[0], c.py - side[1], c.px + side[2], c.py + side[3]]
        }

        /// Class-wise non-maximum suppression over candidates sorted best first.
        private func nms(_ cands: [Candidate]) -> [Candidate] {
            var kept: [Candidate] = [], gone = [Bool](repeating: false, count: cands.count)
            for i in cands.indices where !gone[i] && kept.count < decodeSettings.maxDet {
                let a = cands[i].box, areaA = (a[2] - a[0]) * (a[3] - a[1])
                for j in (i + 1)..<cands.count where !gone[j] && cands[j].label == cands[i].label {
                    let b = cands[j].box
                    let iw = max(0, min(a[2], b[2]) - max(a[0], b[0])), ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                    let inter = iw * ih
                    if Double(inter / (areaA + (b[2] - b[0]) * (b[3] - b[1]) - inter)) > decodeSettings.iou {
                        gone[j] = true
                    }
                }
                kept.append(cands[i])
            }
            return kept
        }

        /// Each detection's mask: its kernels (a small per-detection network)
        /// run over the mask cells its box covers, resized to the image, above 0.
        private func masks(_ map: (String) throws -> [Float], _ spec: Sidecar.MaskSpec, _ lb: Letterbox,
                           _ kept: [Candidate], _ dets: inout [Detection]) throws {
            let ms = spec.stride, hs = canvasHeight / ms, ws = canvasWidth / ms
            let feat = try map("mask")
            let rows = axis(lb.imageHeight, lb.height, lb.top, hs, ms)
            let cols = axis(lb.imageWidth, lb.width, lb.left, ws, ms)
            for (n, c) in kept.enumerated() {
                // the box's cells, at least one
                let x0 = min(max(Int((c.box[0] / Float(ms)).rounded(.down)), 0), ws - 1)
                let y0 = min(max(Int((c.box[1] / Float(ms)).rounded(.down)), 0), hs - 1)
                let x1 = min(max(Int((c.box[2] / Float(ms)).rounded(.up)), x0 + 1), ws)
                let y1 = min(max(Int((c.box[3] / Float(ms)).rounded(.up)), y0 + 1), hs)
                let logits = cells(try map("ker\(c.level)"), spec, feat, c, x0, y0, x1, y1)
                let (r0, r1) = inside(rows, y0, y1), (c0, c1) = inside(cols, x0, x1)
                var m = Mask(x: c0, y: r0, width: c1 - c0, height: r1 - r0,
                             data: [UInt8](repeating: 0, count: (c1 - c0) * (r1 - r0)))
                for yy in r0..<r1 {
                    let row = rows[yy]
                    for xx in c0..<c1 {
                        let col = cols[xx]
                        var v: Float = 0
                        for i in 0..<4 {
                            for j in 0..<4 {
                                v += row.weight[i] * col.weight[j] * logits[(row.cell[i] - y0) * (x1 - x0) + col.cell[j] - x0]
                            }
                        }
                        m.data[(yy - r0) * m.width + xx - c0] = v > 0 ? 1 : 0
                    }
                }
                dets[n].mask = m
            }
        }

        /// The mask logits of the cells [x0, x1) x [y0, y1), row-major: each
        /// cell's centre relative to the detection's anchor and its mask
        /// features (`feat`) through the detection's layers (from `ker`),
        /// ReLU between them.
        private func cells(_ ker: [Float], _ spec: Sidecar.MaskSpec, _ feat: [Float],
                           _ c: Candidate, _ x0: Int, _ y0: Int, _ x1: Int, _ y1: Int) -> [Float] {
            let s = strides[c.level], hw = (canvasHeight / s) * (canvasWidth / s)
            let ms = spec.stride, hs = canvasHeight / ms, ws = canvasWidth / ms
            let layers = spec.kernelLayout  // (inputs, outputs) of each 1x1 layer
            let k = (0..<layers.reduce(0) { $0 + $1[0] * $1[1] + $1[1] }).map { ker[$0 * hw + c.cell] }
            let scale = spec.coordScale * Float(s)
            let width = layers.joined().max()!
            var x = [Float](repeating: 0, count: width), y = x  // a layer's input and output
            var out: [Float] = []
            out.reserveCapacity((y1 - y0) * (x1 - x0))
            for i in y0..<y1 {
                for j in x0..<x1 {
                    x[0] = ((Float(j) + 0.5) * Float(ms) - c.px) / scale
                    x[1] = ((Float(i) + 0.5) * Float(ms) - c.py) / scale
                    for f in 0..<spec.channels { x[2 + f] = feat[(f * hs + i) * ws + j] }
                    var o = 0
                    for (l, layer) in layers.enumerated() {
                        let cin = layer[0], cout = layer[1]
                        for co in 0..<cout {
                            var v = k[o + cin * cout + co]
                            for ci in 0..<cin { v += k[o + co * cin + ci] * x[ci] }
                            y[co] = l + 1 < layers.count ? max(v, 0) : v
                        }
                        o += cin * cout + cout
                        swap(&x, &y)
                    }
                    out.append(x[0])
                }
            }
            return out
        }
    }

    /// The parts of a sidecar the decoder reads.
    struct Sidecar: Decodable {
        struct Decode: Decodable {
            var strides: [Int]
            var regMax: Int
        }
        struct MaskSpec: Decodable {
            var stride: Int, channels: Int
            var coordScale: Float
            var kernelLayout: [[Int]]
        }
        struct Keypoints: Decodable {}

        var task: String?
        var canvasHw: [Int]
        var classNames: [String]
        var outputs: [String]
        var decode: Decode
        var predict: DecodeSettings?
        var mask: MaskSpec?
        var keypoints: Keypoints?
        var obb: Bool?
    }

    /// Two source pixels an output pixel reads, and their weights.
    struct Tap<Weight> {
        var i0: Int, i1: Int
        var w0: Weight, w1: Weight
    }

    /// Bilinear sampling of `inN` pixels for output pixel `o` of `outN`, as
    /// OpenCV's cv2.resize computes it (mayaku letterboxes with it), so the
    /// canvas is the Python package's to the bit: weights in 1/2048ths. Past
    /// the edge, columns (`clamp`) read the edge pixel alone; rows read it
    /// with both weights.
    static func resample(_ o: Int, _ inN: Int, _ outN: Int, clamp: Bool) -> Tap<Int> {
        var f = Float((Double(o) + 0.5) * (1 / (Double(outN) / Double(inN))) - 0.5)
        var i = Int(f.rounded(.down))
        f -= Float(i)
        if clamp && i < 0 { (i, f) = (0, 0) }
        if clamp && i >= inN - 1 { (i, f) = (inN - 1, 0) }
        func edge(_ v: Int) -> Int { min(max(v, 0), inN - 1) }
        func weight(_ v: Float) -> Int { Int((v * 2048).rounded(.toNearestOrEven)) }
        return Tap(i0: edge(i), i1: edge(i + 1), w0: weight(1 - f), w1: weight(f))
    }

    /// Bilinear sampling along one axis, as PyTorch's `interpolate(...,
    /// align_corners=False)` reads it: output `o` of `outN` reads `i0` and
    /// `i1` (equal at the edge) of `inN`.
    static func tap(_ o: Int, _ inN: Int, _ outN: Int) -> Tap<Float> {
        let src = max(Float(inN) / Float(outN) * (Float(o) + 0.5) - 0.5, 0)
        let i0 = Int(src)
        let w1 = src - Float(i0)
        return Tap(i0: i0, i1: i0 + (i0 < inN - 1 ? 1 : 0), w0: 1 - w1, w1: w1)
    }

    /// What one image pixel of a mask reads: four cells, some with zero weight.
    struct Reads {
        var cell: [Int]
        var weight: [Float]
    }

    /// One axis of a mask's way to the image: mask cells -> canvas pixels
    /// (x `stride`), then the letterboxed part [offset, offset + fit) of the
    /// canvas -> `size` image pixels, both bilinear.
    static func axis(_ size: Int, _ fit: Int, _ offset: Int, _ cells: Int, _ stride: Int) -> [Reads] {
        (0..<size).map { o in
            let t = tap(o, fit, size)
            let a = tap(offset + t.i0, cells, cells * stride), b = tap(offset + t.i1, cells, cells * stride)
            return Reads(cell: [a.i0, a.i1, b.i0, b.i1],
                         weight: [t.w0 * a.w0, t.w0 * a.w1, t.w1 * b.w0, t.w1 * b.w1])
        }
    }

    /// The rows (or columns) [first, last) whose every read is a cell in [lo, hi).
    static func inside(_ reads: [Reads], _ lo: Int, _ hi: Int) -> (Int, Int) {
        let ok = { (r: Reads) in r.cell.allSatisfy { $0 >= lo && $0 < hi } }
        let first = reads.firstIndex(where: ok) ?? reads.count
        var last = first
        while last < reads.count && ok(reads[last]) { last += 1 }
        return (first, last)
    }
}

#if canImport(CoreML)
extension Mayaku.Model {
    /// The model of a mayaku .mlpackage, from the sidecar in its metadata.
    public convenience init(coreML model: MLModel) throws {
        let meta = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String]
        guard let sidecar = meta?["mayaku"] else {
            throw Mayaku.Failure.unsupported("this Core ML model carries no mayaku sidecar")
        }
        try self.init(sidecar: sidecar)
    }

    /// A `canvas` as the image a mayaku Core ML model takes.
    public func pixelBuffer(_ canvas: [UInt8]) throws -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(nil, canvasWidth, canvasHeight, kCVPixelFormatType_32BGRA, nil, &buffer)
        guard status == kCVReturnSuccess, let px = buffer else { throw Mayaku.Failure.pixelBuffer(status) }
        CVPixelBufferLockBaseAddress(px, [])
        defer { CVPixelBufferUnlockBaseAddress(px, []) }
        let base = CVPixelBufferGetBaseAddress(px)!, rowBytes = CVPixelBufferGetBytesPerRow(px)
        canvas.withUnsafeBytes { src in
            for y in 0..<canvasHeight {
                (base + y * rowBytes).copyMemory(from: src.baseAddress! + y * canvasWidth * 4, byteCount: canvasWidth * 4)
            }
        }
        return px
    }

    /// The detections in a Core ML prediction (see `decode`).
    public func decode(_ prediction: MLFeatureProvider, letterbox: Mayaku.Letterbox) throws -> [Mayaku.Detection] {
        var outputs: [String: [Float]] = [:]
        for name in self.outputs {
            guard let array = prediction.featureValue(for: name)?.multiArrayValue else {
                throw Mayaku.Failure.missingOutput(name)
            }
            outputs[name] = Mayaku.floats(array)
        }
        return try decode(outputs, letterbox: letterbox)
    }
}

extension Mayaku {
    /// A Core ML output's values as contiguous float32, row by row: Core ML
    /// pads rows (strides past the shape), and a float16 or int8 export
    /// gives float16. A plane at a time: `MLShapedArray(converting:)` goes
    /// element by element, 63-425 ms for a nano model's outputs on an M1
    /// Max, against 0.2-2 ms.
    static func floats(_ array: MLMultiArray) -> [Float] {
        let shape = array.shape.map(\.intValue), strides = array.strides.map(\.intValue)
        let rank = shape.count, type = array.dataType
        guard rank >= 2, strides[rank - 1] == 1, type == .float16 || type == .float32 else {
            return MLShapedArray<Float>(converting: array).scalars
        }
        let h = shape[rank - 2], w = shape[rank - 1], size = type == .float16 ? 2 : 4
        let planes = shape.dropLast(2).reduce(1, *)
        return [Float](unsafeUninitializedCapacity: planes * h * w) { buffer, count in
            let dst = UnsafeMutableRawBufferPointer(buffer)
            array.withUnsafeBytes { src in
                for p in 0..<planes {
                    var at = 0, rest = p  // the plane's first element
                    for d in stride(from: rank - 3, through: 0, by: -1) {
                        at += rest % shape[d] * strides[d]
                        rest /= shape[d]
                    }
                    var from = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: src.baseAddress! + at * size),
                                             height: vImagePixelCount(h), width: vImagePixelCount(w),
                                             rowBytes: strides[rank - 2] * size)
                    var to = vImage_Buffer(data: dst.baseAddress! + p * h * w * 4, height: vImagePixelCount(h),
                                           width: vImagePixelCount(w), rowBytes: w * 4)
                    if type == .float16 {
                        vImageConvert_Planar16FtoPlanarF(&from, &to, vImage_Flags(kvImageNoFlags))
                    } else {
                        vImageCopyBuffer(&from, &to, 4, vImage_Flags(kvImageNoFlags))
                    }
                }
            }
            count = planes * h * w
        }
    }
}
#endif
