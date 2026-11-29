"""Ag2S storage-learnability map. Usage: run.py WIRING  (writes results/map_w{WIRING}.json)"""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.kick import Ag2SAgent, Ag2STriplet, kick_test  # noqa: E402
from rc_lab.agents.link_learning import trial_score  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
OUT.mkdir(parents=True, exist_ok=True)
SHAPES = [("hard", 0.1), ("hard", 1.0), ("hard", 2.0), ("soft", 0.1), ("soft", 1.0)]
GAINS = [1.0, 2.0, 4.0, 6.0]
s = int(sys.argv[1])


def agent(mode, vm, g):
    a = Ag2SAgent(seed=s, loop_gain=1.0, sensor_gain=3.0, v_max=vm, link_mode=mode)
    a.g = np.full(6, g)
    return a


def mean_score(a, gains, trial_seed, n=8):
    a.g = gains
    return float(np.mean([trial_score(a, np.random.default_rng(trial_seed + i)) for i in range(n)]))


rows = []
for mode, vm in SHAPES:
    for g in GAINS:
        def make():
            t = Ag2STriplet(seed=s, loop_gain=1.0, v_max=vm, link_mode=mode)
            t.link_gains = np.full(6, g)
            return t
        k = kick_test(make, 0.5 * vm)
        index = float(k["between"][-1] / max(k["within"][-1], 1e-12))
        active = float(k["norm"][-1])
        a = agent(mode, vm, g)
        a.tri.pin_count = a.tri.link_count = 0
        base = mean_score(a, np.full(6, g), 5000)
        pinned = a.tri.pin_count / max(a.tri.link_count, 1)
        rng = np.random.default_rng(s)
        slopes = []
        for d in range(3):
            delta = 0.1 * g * rng.choice([-1.0, 1.0], 6)
            sp = mean_score(a, np.full(6, g) + delta, 6000 + 100 * d)
            sm = mean_score(a, np.full(6, g) - delta, 6000 + 100 * d)
            slopes.append(abs(sp - sm) / 2)
        row = {"mode": mode, "v_max": vm, "gain": g, "index": index, "state_size": active,
               "pinned": pinned, "slope": float(np.mean(slopes)), "baseline_score": base}
        rows.append(row)
        print(f"w{s} {mode} {vm:g} V gain {g:g}: memory index {index:6.2f} (state {active:5.2f}) | "
              f"slope {row['slope']:.3f} | pinned {100 * pinned:4.0f}% | baseline score {base:.2f}", flush=True)
(OUT / f"map_w{s}.json").write_text(json.dumps(rows, indent=1))
