// Statistical check of the browser sim: warm transfer success (40 trials per cell, the
// confirmatory protocol) computed with the sim's own core code, next to the Python numbers in
// experiments/ag2s_confirm/RESULTS.md. Trial placements use a JS RNG, so cells are expected to
// agree within sampling noise (about ±0.15 at n = 40), not exactly.
// Usage: node experiments/perspective/sim_rates.mjs [v1|v2]
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import {fileURLToPath} from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const html = fs.readFileSync(path.join(ROOT, "sims/triplet-forager.html"), "utf8");
const ctx = {module: {exports: {}}, Math, Float64Array, Array, Object};
vm.runInNewContext(html.match(/<script id="core">([\s\S]*?)<\/script>/)[1], ctx);
const S = ctx.module.exports;
const data = JSON.parse(html.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/)[1]);
const model = process.argv[2] || "v1";

// Python warm transfer, v1 model (experiments/ag2s_confirm/RESULTS.md).
const PY = {8: [0.30, 0.45, 0.68], 9: [0.35, 0.85, 0.38], 10: [0.00, 0.10, 0.03], 11: [0.20, 0.15, 0.23],
  12: [0.12, 0.17, 0.35], 13: [0.70, 0.65, 0.33], 14: [0.68, 0.75, 0.57], 15: [0.10, 0.82, 0.10]};
const ARMS = ["untrained", "real", "shuffled"];
function mulberry(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const clip = (x, a, b) => Math.min(b, Math.max(a, x));
function place(pos, rng) {
  for (let k = 0; k < 200; k++) {
    const a = rng() * 2 * Math.PI, f = [pos[0] + 3 * Math.cos(a), pos[1] + 3 * Math.sin(a)];
    if (f[0] >= 0.5 && f[0] <= 9.5 && f[1] >= 0.5 && f[1] <= 9.5) return f;
  }
  return [clip(pos[0] + 3, 0.5, 9.5), clip(pos[1], 0.5, 9.5)];
}
function trial(agent, rng) {
  const DT = 0.05, b = S.makeBody();
  S.bodyReset(b, [5, 5], rng() * 2 * Math.PI);
  S.agentReset(agent);
  let food = place(b.pos, rng);
  for (let k = 0; k < 400; k++) { const m = S.agentAct(agent, S.bodyObserve(b, food, DT)); S.bodyStep(b, m[0], m[1], DT); }
  food = place(b.pos, rng);
  for (let k = 0; k < 1200; k++) {
    const m = S.agentAct(agent, S.bodyObserve(b, food, DT)); S.bodyStep(b, m[0], m[1], DT);
    if (Math.hypot(b.pos[0] - food[0], b.pos[1] - food[1]) < 0.3) return 1;
  }
  return 0;
}
const rows = [];
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
for (const w of Object.keys(data.wirings)) {
  const wd = data.wirings[w], row = {wiring: +w};
  ARMS.forEach((arm, i) => {
    const agent = S.makeAgent(wd, {model, gains: wd.gains[arm], vmax: 0.1, sensorGain: 6});
    const rng = mulberry(9000 + +w + 97 * i);
    let hits = 0; for (let t = 0; t < 40; t++) hits += trial(agent, rng);
    row[arm] = hits / 40; if (model === "v1") row["py_" + arm] = PY[w][i];
  });
  rows.push(row); console.log(JSON.stringify(row));
}
const summary = {model, sim: Object.fromEntries(ARMS.map(a => [a, +mean(rows.map(r => r[a])).toFixed(3)]))};
if (model === "v1") summary.python = Object.fromEntries(ARMS.map((a, i) => [a, +mean(rows.map(r => r["py_" + a])).toFixed(3)]));
console.log(JSON.stringify(summary));
fs.writeFileSync(path.join(ROOT, `experiments/perspective/results/sim_rates_${model}.json`), JSON.stringify({rows, summary}, null, 1));
