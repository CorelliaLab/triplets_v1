"""Reference trajectories from the Python agent, for checking the browser sim's port.

Runs a fixed, RNG-free warm trial (20 s toward a decoy, then 60 s toward the real food) with the
confirmatory-run agent on both junction models, and writes positions and wheel commands to
results/parity_reference.json. parity.mjs then runs the sim's own code on the same inputs. Each case also records when
Python diverges from *itself* if the start heading is nudged by 1e-12 rad: v1 trials are
sensitive at rounding level (bridges grow on the sign of a tiny voltage change), v2 trials are not.
Usage: python3 experiments/perspective/parity_reference.py
"""
import json, pathlib, sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.chemotaxis import Body, World  # noqa: E402
from rc_lab.agents.kick import Ag2SAgent  # noqa: E402

GAINS = json.loads((ROOT / "experiments/ag2s_confirm/results/learned_gains.json").read_text())
V2 = dict(model_version="v2", growth_rate=1e-11, model_kw={"v_set": 0.05})
CASES = [  # (wiring, gains, model, start heading, decoy angle, food angle)
    (15, "real", "v1", 0.7, 2.0, 4.0),
    (9, "real", "v1", 2.5, 0.3, 1.2),
    (15, "untrained", "v2", 0.7, 2.0, 4.0),
    (12, "shuffled", "v2", 5.0, 3.5, 0.6),
]
DT, WARM, TMAX = 0.05, 20.0, 60.0


def food_at(pos, ang):
    return np.clip(pos + 3.0 * np.array([np.cos(ang), np.sin(ang)]), 0.5, 9.5)


def run(case):
    s, gname, model, th, a_decoy, a_food = case
    kw = V2 if model == "v2" else {}
    a = Ag2SAgent(seed=s, loop_gain=1.0, sensor_gain=6.0, v_max=0.1, link_mode="soft", **kw)
    a.g = np.full(6, 4.0) if gname == "untrained" else np.array(GAINS[str(s)][gname])
    world, body = World(), Body(v_base=0.5, v_max=1.2)
    body.reset(np.array([5.0, 5.0]), th)
    a.reset_state()
    world.food = food_at(body.pos, a_decoy)
    pos, mot = [], []
    for k in range(int((WARM + TMAX) / DT)):
        if k == int(WARM / DT):
            world.food = food_at(body.pos, a_food)
        mL, mR = a.act(body.observe(world, DT), 1.0, DT)
        body.step(mL, mR, DT, world)
        pos.append(body.pos.round(12).tolist())
        mot.append([round(float(mL), 12), round(float(mR), 12)])
    return {"case": list(case), "pos": pos, "mot": mot}


if __name__ == "__main__":
    out = ROOT / "experiments/perspective/results"
    out.mkdir(exist_ok=True)
    refs = []
    for c in CASES:
        r = run(c)
        # Python's own sensitivity: the same trial with the start heading nudged by 1e-12 rad.
        nudged = run((c[0], c[1], c[2], c[3] + 1e-12, c[4], c[5]))
        e = np.linalg.norm(np.array(r["pos"]) - np.array(nudged["pos"]), axis=1)
        r["python_self_first_1mm"] = int(np.argmax(e > 1e-3)) if (e > 1e-3).any() else None
        refs.append(r)
    (out / "parity_reference.json").write_text(json.dumps(refs))
    print("wrote", out / "parity_reference.json")
