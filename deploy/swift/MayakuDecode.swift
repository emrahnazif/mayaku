// MayakuDecode.swift — Single-file, zero-dependency Swift pre- and post-processing
// for exported Mayaku detection and instance-segmentation Core ML (`.mlpackage`)
// and ONNX models on iOS and macOS.
//
// Apache-2.0 License — matches `mayaku.inference.preprocess` and `mayaku.inference.decode`.

import Foundation

#if canImport(CoreML)
import CoreML
#endif

public struct MayakuMaskSpec: Sendable {
    public var stride: Int
    public var channels: Int
    public var coordScale: Int
    public var kernelLayout: [(Int, Int)]

    public init(stride: Int = 8, channels: Int = 16, coordScale: Int = 8,
                kernelLayout: [(Int, Int)] = [(18, 8), (8, 8), (8, 1)]) {
        self.stride = stride
        self.channels = channels
        self.coordScale = coordScale
        self.kernelLayout = kernelLayout
    }

    public var kernelParams: Int {
        kernelLayout.reduce(0) { $0 + $1.0 * $1.1 + $1.1 }
    }
}

public struct MayakuConfig: Sendable {
    public var canvasH: Int
    public var canvasW: Int
    public var numClasses: Int
    public var classNames: [String]
    public var strides: [Int]
    public var regMax: Int
    public var conf: Float
    public var iou: Float
    public var maxDet: Int
    public var topk: Int
    public var multiLabel: Bool
    public var padValue: UInt8
    public var hasMask: Bool
    public var mask: MayakuMaskSpec

    public init(
        canvasH: Int = 896,
        canvasW: Int = 896,
        numClasses: Int = 80,
        classNames: [String] = [],
        strides: [Int] = [8, 16, 32, 64],
        regMax: Int = 16,
        conf: Float = 0.4,
        iou: Float = 0.5,
        maxDet: Int = 300,
        topk: Int = 1000,
        multiLabel: Bool = false,
        padValue: UInt8 = 114,
        hasMask: Bool = false,
        mask: MayakuMaskSpec = MayakuMaskSpec()
    ) {
        self.canvasH = canvasH
        self.canvasW = canvasW
        self.numClasses = numClasses
        self.classNames = classNames
        self.strides = strides
        self.regMax = regMax
        self.conf = conf
        self.iou = iou
        self.maxDet = maxDet
        self.topk = topk
        self.multiLabel = multiLabel
        self.padValue = padValue
        self.hasMask = hasMask
        self.mask = mask
    }

    public static func fromSidecarJSON(_ json: String, mode: String = "predict") throws -> MayakuConfig {
        guard let data = json.data(using: .utf8),
              let raw = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NSError(domain: "MayakuDecode", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Invalid Mayaku sidecar JSON"])
        }
        var cfg = MayakuConfig()
        if let chw = raw["canvas_hw"] as? [Int], chw.count == 2 {
            cfg.canvasH = chw[0]
            cfg.canvasW = chw[1]
        }
        if let names = raw["class_names"] as? [String], !names.isEmpty {
            cfg.classNames = names
            cfg.numClasses = names.count
        }
        if let st = raw["strides"] as? [Int] { cfg.strides = st }
        if let rm = raw["reg_max"] as? Int { cfg.regMax = rm }
        if let cf = raw["conf"] as? NSNumber { cfg.conf = cf.floatValue }
        if let io = raw["iou"] as? NSNumber { cfg.iou = io.floatValue }
        if let md = raw["max_det"] as? Int { cfg.maxDet = md }
        if let pv = raw["pad_value"] as? Int { cfg.padValue = UInt8(clamping: pv) }

        if let dec = raw["decode"] as? [String: Any] {
            if let st = dec["strides"] as? [Int] { cfg.strides = st }
            if let rm = dec["reg_max"] as? Int { cfg.regMax = rm }
            if mode == "eval" {
                if let cf = dec["conf"] as? NSNumber { cfg.conf = cf.floatValue }
                if let io = dec["iou"] as? NSNumber { cfg.iou = io.floatValue }
                if let md = dec["max_det"] as? Int { cfg.maxDet = md }
                if let tk = dec["topk"] as? Int { cfg.topk = tk }
                if let ml = dec["multi_label"] as? Bool { cfg.multiLabel = ml }
            }
        }
        if mode != "eval", let pred = raw["predict"] as? [String: Any] {
            if let cf = pred["conf"] as? NSNumber { cfg.conf = cf.floatValue }
            if let io = pred["iou"] as? NSNumber { cfg.iou = io.floatValue }
            if let md = pred["max_det"] as? Int { cfg.maxDet = md }
            if let tk = pred["topk"] as? Int { cfg.topk = tk }
            if let ml = pred["multi_label"] as? Bool { cfg.multiLabel = ml }
        }
        if let prep = raw["preprocess"] as? [String: Any], let pv = prep["pad_value"] as? Int {
            cfg.padValue = UInt8(clamping: pv)
        }
        if let m = raw["mask"] as? [String: Any] {
            cfg.hasMask = true
            if let ms = m["stride"] as? Int { cfg.mask.stride = ms }
            if let ch = m["channels"] as? Int { cfg.mask.channels = ch }
            if let cs = m["coord_scale"] as? Int { cfg.mask.coordScale = cs }
            if let kl = m["kernel_layout"] as? [[Int]] {
                cfg.mask.kernelLayout = kl.compactMap { $0.count == 2 ? ($0[0], $0[1]) : nil }
            }
        }
        return cfg
    }

    #if canImport(CoreML)
    public static func fromCoreMLModel(_ model: MLModel, mode: String = "predict") throws -> MayakuConfig {
        let meta = model.modelDescription.metadata[MLModelMetadataKey.creatorDefinedKey] as? [String: String]
        guard let blob = meta?["mayaku"] else {
            throw NSError(domain: "MayakuDecode", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "MLModel carries no 'mayaku' metadata"])
        }
        return try fromSidecarJSON(blob, mode: mode)
    }
    #endif
}

public struct MayakuLetterboxMeta: Sendable {
    public let origH: Int
    public let origW: Int
    public let fitH: Int
    public let fitW: Int
    public let padLeft: Int
    public let padTop: Int
    public let ratio: Float
}

public struct MayakuDetection: Sendable {
    public let x1: Float
    public let y1: Float
    public let x2: Float
    public let y2: Float
    public let score: Float
    public let classId: Int
    public let className: String
    public let maskRect: (y0: Int, y1: Int, x0: Int, x1: Int)?
    public let maskCrop: [UInt8]?

    public func fullMask(origH: Int, origW: Int) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: origH * origW)
        guard let r = maskRect, let crop = maskCrop, !crop.isEmpty else { return out }
        let cw = r.x1 - r.x0
        guard cw > 0 && r.y1 > r.y0 else { return out }
        for y in r.y0..<r.y1 {
            let srcStart = (y - r.y0) * cw
            let dstStart = y * origW + r.x0
            out.replaceSubrange(dstStart..<(dstStart + cw), with: crop[srcStart..<(srcStart + cw)])
        }
        return out
    }
}

public enum MayakuDecoder {
    private static func roundEven(_ v: Double) -> Int {
        let f = floor(v)
        let d = v - f
        if d < 0.5 { return Int(f) }
        if d > 0.5 { return Int(f + 1.0) }
        let i = Int(f)
        return (i % 2 == 0) ? i : (i + 1)
    }

    private struct Axis1D {
        var lo: [Int]
        var hi: [Int]
        var w3: [Float]
    }

    private static func buildAxis(cells: Int, ms: Int, offset: Int, fit: Int, out: Int) -> Axis1D {
        let canv = cells * ms
        var lo1 = [Int](repeating: 0, count: canv)
        var hi1 = [Int](repeating: 0, count: canv)
        var w1_0 = [Float](repeating: 0, count: canv)
        var w1_1 = [Float](repeating: 0, count: canv)

        for p in 0..<canv {
            let i0: Int
            let i1: Int
            let lam: Float
            if cells == canv {
                i0 = p; i1 = p; lam = 0
            } else {
                let real = (Double(cells) / Double(canv)) * (Double(p) + 0.5) - 0.5
                if real < 0 {
                    i0 = 0; lam = 0
                } else {
                    i0 = Int(floor(real))
                    lam = Float(real - Double(i0))
                }
                i1 = min(i0 + 1, cells - 1)
            }
            lo1[p] = i0
            hi1[p] = i1
            if i0 == i1 {
                w1_0[p] = 1; w1_1[p] = 0
            } else {
                w1_0[p] = 1 - lam; w1_1[p] = lam
            }
        }

        var lo = [Int](repeating: 0, count: out)
        var hi = [Int](repeating: 0, count: out)
        var w3 = [Float](repeating: 0, count: out * 3)
        for r in 0..<out {
            let p0: Int
            let p1: Int
            let lam: Float
            if fit == out {
                p0 = r; p1 = r; lam = 0
            } else {
                let real = (Double(fit) / Double(out)) * (Double(r) + 0.5) - 0.5
                if real < 0 {
                    p0 = 0; lam = 0
                } else {
                    p0 = Int(floor(real))
                    lam = Float(real - Double(p0))
                }
                p1 = min(p0 + 1, fit - 1)
            }
            let cp0 = offset + p0
            let cp1 = offset + p1
            let l = min(lo1[cp0], lo1[cp1])
            let h = max(hi1[cp0], hi1[cp1])
            lo[r] = l
            hi[r] = h
            let a0 = 1 - lam
            let a1 = lam
            w3[r * 3 + (lo1[cp0] - l)] += a0 * w1_0[cp0]
            if hi1[cp0] != lo1[cp0] { w3[r * 3 + (hi1[cp0] - l)] += a0 * w1_1[cp0] }
            w3[r * 3 + (lo1[cp1] - l)] += a1 * w1_0[cp1]
            if hi1[cp1] != lo1[cp1] { w3[r * 3 + (hi1[cp1] - l)] += a1 * w1_1[cp1] }
        }
        return Axis1D(lo: lo, hi: hi, w3: w3)
    }

    public static func computeLetterbox(origH: Int, origW: Int, canvasH: Int, canvasW: Int) -> MayakuLetterboxMeta {
        let r = min(Double(canvasH) / Double(origH), Double(canvasW) / Double(origW))
        let fitH = roundEven(Double(origH) * r)
        let fitW = roundEven(Double(origW) * r)
        let padLeft = (canvasW - fitW) / 2
        let padTop = (canvasH - fitH) / 2
        return MayakuLetterboxMeta(origH: origH, origW: origW, fitH: fitH, fitW: fitW,
                                   padLeft: padLeft, padTop: padTop, ratio: Float(r))
    }

    private struct Cand {
        var score: Float
        var label: Int
        var level: Int
        var y: Int
        var x: Int
        var order: Int
        var cx1: Float = 0
        var cy1: Float = 0
        var cx2: Float = 0
        var cy2: Float = 0
    }

    public static func decodeOutputs(
        _ outputs: [[Float]],
        config cfg: MayakuConfig,
        origH: Int,
        origW: Int,
        confOverride: Float? = nil
    ) -> [MayakuDetection] {
        let nLevels = cfg.strides.count
        precondition(outputs.count >= 2 * nLevels, "Not enough output tensors for configured strides")
        let conf = confOverride ?? cfg.conf
        if conf >= 1.0 || cfg.maxDet <= 0 { return [] }
        let floorLogit: Float = conf <= 0.0 ? -1e30 : log(conf / (1.0 - conf))

        var cands: [Cand] = []
        var orderCounter = 0
        let nc = cfg.numClasses
        let regMax = cfg.regMax

        for lv in 0..<nLevels {
            let s = cfg.strides[lv]
            let h = cfg.canvasH / s
            let w = cfg.canvasW / s
            let hw = h * w
            let cls = outputs[2 * lv]

            for y in 0..<h {
                for x in 0..<w {
                    let cell = y * w + x
                    if cfg.multiLabel {
                        for c in 0..<nc {
                            let lg = cls[c * hw + cell]
                            if lg > floorLogit {
                                let sc = 1.0 / (1.0 + exp(-lg))
                                cands.append(Cand(score: sc, label: c, level: lv, y: y, x: x, order: orderCounter))
                            }
                            orderCounter += 1
                        }
                    } else {
                        var best = cls[cell]
                        var bestC = 0
                        if nc > 1 {
                            for c in 1..<nc {
                                let lg = cls[c * hw + cell]
                                if lg > best {
                                    best = lg
                                    bestC = c
                                }
                            }
                        }
                        if best > floorLogit {
                            let sc = 1.0 / (1.0 + exp(-best))
                            cands.append(Cand(score: sc, label: bestC, level: lv, y: y, x: x, order: orderCounter))
                        }
                        orderCounter += 1
                    }
                }
            }
        }

        if cands.isEmpty { return [] }

        cands.sort { a, b in
            if a.score != b.score { return a.score > b.score }
            return a.order < b.order
        }
        if cfg.topk > 0 && cands.count > cfg.topk {
            cands.removeSubrange(cfg.topk..<cands.count)
        }

        var bins = [Float](repeating: 0, count: regMax)
        for i in 0..<cands.count {
            let lv = cands[i].level
            let s = cfg.strides[lv]
            let h = cfg.canvasH / s
            let w = cfg.canvasW / s
            let hw = h * w
            let cell = cands[i].y * w + cands[i].x
            let boxMap = outputs[2 * lv + 1]

            var dist = (Float(0), Float(0), Float(0), Float(0))
            for side in 0..<4 {
                let base = side * regMax
                var mx: Float = -1e30
                for b in 0..<regMax {
                    let v = boxMap[(base + b) * hw + cell]
                    bins[b] = v
                    if v > mx { mx = v }
                }
                var sumE: Float = 0
                var sumBe: Float = 0
                for b in 0..<regMax {
                    let e = exp(bins[b] - mx)
                    sumE += e
                    sumBe += Float(b) * e
                }
                let d = (sumBe / sumE) * Float(s)
                switch side {
                case 0: dist.0 = d
                case 1: dist.1 = d
                case 2: dist.2 = d
                default: dist.3 = d
                }
            }
            let px = (Float(cands[i].x) + 0.5) * Float(s)
            let py = (Float(cands[i].y) + 0.5) * Float(s)
            cands[i].cx1 = px - dist.0
            cands[i].cy1 = py - dist.1
            cands[i].cx2 = px + dist.2
            cands[i].cy2 = py + dist.3
        }

        var suppressed = [Bool](repeating: false, count: cands.count)
        var kept: [Cand] = []
        for i in 0..<cands.count {
            if suppressed[i] { continue }
            let a = cands[i]
            kept.append(a)
            if kept.count == cfg.maxDet { break }
            let areaA = max(0, a.cx2 - a.cx1) * max(0, a.cy2 - a.cy1)
            if i + 1 < cands.count {
                for j in (i + 1)..<cands.count {
                    if suppressed[j] || cands[j].label != a.label { continue }
                    let b = cands[j]
                    let ix1 = max(a.cx1, b.cx1)
                    let iy1 = max(a.cy1, b.cy1)
                    let ix2 = min(a.cx2, b.cx2)
                    let iy2 = min(a.cy2, b.cy2)
                    let inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    let areaB = max(0, b.cx2 - b.cx1) * max(0, b.cy2 - b.cy1)
                    let uni = areaA + areaB - inter
                    if uni > 0 && inter > cfg.iou * uni { suppressed[j] = true }
                }
            }
        }

        let lb = computeLetterbox(origH: origH, origW: origW, canvasH: cfg.canvasH, canvasW: cfg.canvasW)
        let doSeg = cfg.hasMask && outputs.count >= 2 * nLevels + 1 + nLevels
        let hs = doSeg ? (cfg.canvasH / cfg.mask.stride) : 0
        let ws = doSeg ? (cfg.canvasW / cfg.mask.stride) : 0
        let axY = doSeg ? buildAxis(cells: hs, ms: cfg.mask.stride, offset: lb.padTop, fit: lb.fitH, out: origH) : nil
        let axX = doSeg ? buildAxis(cells: ws, ms: cfg.mask.stride, offset: lb.padLeft, fit: lb.fitW, out: origW) : nil
        let kparams = doSeg ? cfg.mask.kernelParams : 0
        var kerVec = [Float](repeating: 0, count: kparams)

        var out: [MayakuDetection] = []
        out.reserveCapacity(kept.count)

        for cd in kept {
            let x1 = min(max((cd.cx1 - Float(lb.padLeft)) / lb.ratio, 0), Float(origW))
            let y1 = min(max((cd.cy1 - Float(lb.padTop)) / lb.ratio, 0), Float(origH))
            let x2 = min(max((cd.cx2 - Float(lb.padLeft)) / lb.ratio, 0), Float(origW))
            let y2 = min(max((cd.cy2 - Float(lb.padTop)) / lb.ratio, 0), Float(origH))
            let cname = cd.label < cfg.classNames.count ? cfg.classNames[cd.label] : String(cd.label)

            var mRect: (Int, Int, Int, Int)? = nil
            var mCrop: [UInt8]? = nil

            if doSeg, let ay = axY, let ax = axX {
                let ms = cfg.mask.stride
                let cX0 = min(max(Int(floor(cd.cx1 / Float(ms))), 0), ws - 1)
                let cY0 = min(max(Int(floor(cd.cy1 / Float(ms))), 0), hs - 1)
                let cX1 = min(max(Int(ceil(cd.cx2 / Float(ms))), cX0 + 1), ws)
                let cY1 = min(max(Int(ceil(cd.cy2 / Float(ms))), cY0 + 1), hs)

                var rY0 = origH, rY1 = 0
                for r in 0..<origH where ay.lo[r] >= cY0 && ay.hi[r] < cY1 {
                    if r < rY0 { rY0 = r }
                    rY1 = r + 1
                }
                var rX0 = origW, rX1 = 0
                for r in 0..<origW where ax.lo[r] >= cX0 && ax.hi[r] < cX1 {
                    if r < rX0 { rX0 = r }
                    rX1 = r + 1
                }

                if rY1 > rY0 && rX1 > rX0 {
                    mRect = (rY0, rY1, rX0, rX1)
                    let s = cfg.strides[cd.level]
                    let lh = cfg.canvasH / s
                    let lw = cfg.canvasW / s
                    let lhw = lh * lw
                    let lcell = cd.y * lw + cd.x
                    let kerMap = outputs[2 * nLevels + 1 + cd.level]
                    for p in 0..<kparams { kerVec[p] = kerMap[p * lhw + lcell] }

                    let maskFeat = outputs[2 * nLevels]
                    let mhw = hs * ws
                    let mch = cfg.mask.channels
                    let px = (Float(cd.x) + 0.5) * Float(s)
                    let py = (Float(cd.y) + 0.5) * Float(s)
                    let invScale = Float(1.0) / Float(cfg.mask.coordScale * s)

                    let chCells = cY1 - cY0
                    let cwCells = cX1 - cX0
                    var lg = [Float](repeating: 0, count: chCells * cwCells)

                    for cy in cY0..<cY1 {
                        let ry = ((Float(cy) + 0.5) * Float(ms) - py) * invScale
                        for cx in cX0..<cX1 {
                            let rx = ((Float(cx) + 0.5) * Float(ms) - px) * invScale
                            var cur = [Float](repeating: 0, count: mch + 2)
                            cur[0] = rx
                            cur[1] = ry
                            let mcell = cy * ws + cx
                            for c in 0..<mch { cur[c + 2] = maskFeat[c * mhw + mcell] }

                            var ko = 0
                            let nl = cfg.mask.kernelLayout.count
                            for li in 0..<nl {
                                let (cin, cout) = cfg.mask.kernelLayout[li]
                                let bOff = ko + cin * cout
                                var nxt = [Float](repeating: 0, count: cout)
                                for o in 0..<cout {
                                    var sum = kerVec[bOff + o]
                                    let rOff = ko + o * cin
                                    for ii in 0..<cin { sum += kerVec[rOff + ii] * cur[ii] }
                                    if li + 1 < nl && sum < 0 { sum = 0 }
                                    nxt[o] = sum
                                }
                                ko += cin * cout + cout
                                cur = nxt
                            }
                            lg[(cy - cY0) * cwCells + (cx - cX0)] = cur[0]
                        }
                    }

                    let rH = rY1 - rY0
                    let rW = rX1 - rX0
                    var tmp = [Float](repeating: 0, count: chCells * rW)
                    for ic in 0..<chCells {
                        let lgRow = ic * cwCells
                        let tRow = ic * rW
                        for rx in rX0..<rX1 {
                            let l = ax.lo[rx]
                            let h = ax.hi[rx]
                            var acc: Float = 0
                            for k in 0...(h - l) {
                                acc += ax.w3[rx * 3 + k] * lg[lgRow + (l + k - cX0)]
                            }
                            tmp[tRow + (rx - rX0)] = acc
                        }
                    }

                    var crop = [UInt8](repeating: 0, count: rH * rW)
                    for ry in rY0..<rY1 {
                        let l = ay.lo[ry]
                        let h = ay.hi[ry]
                        let mRow = (ry - rY0) * rW
                        for dx in 0..<rW {
                            var acc: Float = 0
                            for k in 0...(h - l) {
                                acc += ay.w3[ry * 3 + k] * tmp[(l + k - cY0) * rW + dx]
                            }
                            crop[mRow + dx] = acc > 0 ? 1 : 0
                        }
                    }
                    mCrop = crop
                } else {
                    mRect = (0, 0, 0, 0)
                    mCrop = []
                }
            }

            out.append(MayakuDetection(x1: x1, y1: y1, x2: x2, y2: y2, score: cd.score,
                                       classId: cd.label, className: cname,
                                       maskRect: mRect, maskCrop: mCrop))
        }
        return out
    }
}
