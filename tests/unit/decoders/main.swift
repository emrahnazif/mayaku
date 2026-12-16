// Runs deploy/swift/Mayaku.swift on a case `test_decoders.py` wrote to a
// folder (see harness.cpp). Swift's input is a BGRA canvas: it writes it
// as the planar RGB floats the others give.
import Foundation

let dir = URL(fileURLWithPath: CommandLine.arguments[1])
func read(_ name: String) -> Data { try! Data(contentsOf: dir.appendingPathComponent(name)) }
func text(_ name: String) -> String { String(decoding: read(name), as: UTF8.self) }
func floats(_ data: Data) -> [Float] { data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } }

let model = try Mayaku.Model(sidecar: text("sidecar.json"))
let size = text("image.txt").split(separator: " ").map { Int($0)! }
let (canvas, lb) = model.canvas([UInt8](read("image.bin")), height: size[0], width: size[1], channels: 3, bgr: true)
let plane = model.canvasHeight * model.canvasWidth
let input = (0..<3 * plane).map { Float(canvas[($0 % plane) * 4 + 2 - $0 / plane]) / 255 }
try input.withUnsafeBytes { Data($0) }.write(to: dir.appendingPathComponent("input.bin"))

var outputs: [String: [Float]] = [:]
for name in model.outputs { outputs[name] = floats(read(name + ".bin")) }
let rows: [[Any]] = try model.decode(outputs, letterbox: lb).map { d in
    let m = d.mask ?? Mayaku.Mask(x: 0, y: 0, width: 0, height: 0, data: [])
    return [d.x1, d.y1, d.x2, d.y2, d.score, d.label, m.x, m.y, m.width, m.height,
            m.data.map(String.init).joined()]
}
let result: [String: Any] = ["letterbox": [lb.ratio, lb.left, lb.top, lb.width, lb.height], "detections": rows]
try JSONSerialization.data(withJSONObject: result).write(to: dir.appendingPathComponent("result.json"))
