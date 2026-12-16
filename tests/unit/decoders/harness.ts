// Runs deploy/typescript/mayaku.ts on a case `test_decoders.py` wrote to a
// folder (see harness.cpp).
import { readFileSync, writeFileSync } from "node:fs";
import { Model } from "../../../deploy/typescript/mayaku.ts";

const dir = process.argv[2] + "/";
const read = (name: string) => readFileSync(dir + name);
const model = new Model(read("sidecar.json").toString());
const [h, w] = read("image.txt").toString().split(" ").map(Number);
const { data, letterbox: lb } = model.input(read("image.bin"), h, w, 3, true);
writeFileSync(dir + "input.bin", data);

const outputs: Record<string, Float32Array> = {};
for (const name of model.outputs) {
  const b = read(name + ".bin");
  outputs[name] = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
}
const rows = model.decode(outputs, lb).map((d) => {
  const m = d.mask ?? { x: 0, y: 0, width: 0, height: 0, data: new Uint8Array() };
  return [d.x1, d.y1, d.x2, d.y2, d.score, d.label, m.x, m.y, m.width, m.height, m.data.join("")];
});
writeFileSync(dir + "result.json", JSON.stringify({
  letterbox: [lb.ratio, lb.left, lb.top, lb.width, lb.height], detections: rows,
}));
