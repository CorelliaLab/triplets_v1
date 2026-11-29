// Runs the browser sim's own core code (extracted from sims/triplet-forager.html) on the same
// fixed trials as parity_reference.py and reports how closely it tracks the Python agent.
// Usage: node experiments/perspective/parity.mjs   (after python3 experiments/perspective/parity_reference.py)
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import {fileURLToPath} from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const html = fs.readFileSync(path.join(ROOT, "sims/triplet-forager.html"), "utf8");
const core = html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const data = JSON.parse(html.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/)[1]);
const ctx = {module: {exports: {}}, Math, Float64Array, Array, Object};
vm.runInNewContext(core, ctx);
const S = ctx.module.exports;
const ref = JSON.parse(fs.readFileSync(path.join(ROOT, "experiments/perspective/results/parity_reference.json"), "utf8"));

const DT = 0.05, WARM = 20, clip = (x, a, b) => Math.min(b, Math.max(a, x));
const foodAt = (p, a) => [clip(p[0] + 3 * Math.cos(a), 0.5, 9.5), clip(p[1] + 3 * Math.sin(a), 0.5, 9.5)];
const report = [];
let ok = true;
for (const r of ref) {
  const [s, gname, model, th, aD, aF] = r.case;
  const wd = data.wirings[String(s)];
  const agent = S.makeAgent(wd, {model, gains: wd.gains[gname], vmax: 0.1, sensorGain: 6});
  const body = S.makeBody();
  S.bodyReset(body, [5, 5], th);
  let food = foodAt(body.pos, aD);
  let firstDiv = null, maxEarly = 0, maxMot5s = 0;
  const N = r.pos.length;
  let endErr = 0;
  for (let k = 0; k < N; k++) {
    if (k === Math.round(WARM / DT)) food = foodAt(body.pos, aF);
    const [mL, mR] = S.agentAct(agent, S.bodyObserve(body, food, DT));
    S.bodyStep(body, mL, mR, DT);
    const e = Math.hypot(body.pos[0] - r.pos[k][0], body.pos[1] - r.pos[k][1]);
    if (k < 100) maxMot5s = Math.max(maxMot5s, Math.abs(mL - r.mot[k][0]), Math.abs(mR - r.mot[k][1]));
    if (k < 400) maxEarly = Math.max(maxEarly, e);
    if (firstDiv === null && e > 1e-3) firstDiv = k;
    if (k === N - 1) endErr = e;
  }
  const row = {wiring: s, gains: gname, model, max_motor_err_first_5s: maxMot5s, max_pos_err_first_20s: maxEarly,
    first_step_off_by_1mm: firstDiv, python_self_first_1mm: r.python_self_first_1mm, final_pos_err: endErr, steps: N};
  // v2: the whole 80 s trial must match. v1: motors must match for 5 s; after that a v1 trial can
  // diverge at rounding level, which Python itself does (python_self_first_1mm).
  const pass = model === "v2" ? (firstDiv === null && endErr < 1e-6) : maxMot5s < 1e-6;
  row.pass = pass;
  report.push(row);
  if (!pass) ok = false;
  console.log(JSON.stringify(row));
}
fs.writeFileSync(path.join(ROOT, "experiments/perspective/results/parity.json"), JSON.stringify(report, null, 1));
console.log(ok ? "PARITY OK: v2 matches Python over whole trials; v1 matches for 5 s, then rounding-level chaos (Python shows it too)"
               : "PARITY FAIL");
process.exit(ok ? 0 : 1);
