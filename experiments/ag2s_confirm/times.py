"""Exploratory: time to food and distances (start, closest, end) per warm trial, untrained vs real vs shuffled (replays the exact 40 trials).

    python experiments/ag2s_confirm/times.py [WIRINGS]   -> results/times_w{s}.json
"""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.kick import Ag2SAgent  # noqa: E402
from rc_lab.agents.link_learning import warm_trial  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
BODY = {"v_base": 0.5, "v_max": 1.2}
for s in [int(x) for x in sys.argv[1].split(",")]:
    res = {}
    for arm, g in (("untrained", np.full(6, 4.0)), ("real", np.load(OUT / f"w{s}_real.npz")["g_final"]),
                   ("shuffled", np.load(OUT / f"w{s}_shuffled.npz")["g_final"])):
        a = Ag2SAgent(seed=s, loop_gain=1.0, sensor_gain=6.0, v_max=0.1, link_mode="soft")
        a.g = g
        rng = np.random.default_rng(9000 + s)        # same seed as the warm transfer test
        out = [warm_trial(a, rng, warm=True, body_kw=BODY, record=True) for _ in range(40)]
        d = [np.linalg.norm(o[2]["path"] - o[2]["food"], axis=1) for o in out]
        res[arm] = {"reached": [bool(o[0]) for o in out], "time": [float(o[1]) for o in out],
                    "d_start": [float(x[0]) for x in d], "d_min": [float(x.min()) for x in d],
                    "d_end": [float(x[-1]) for x in d]}
    (OUT / f"times_w{s}.json").write_text(json.dumps(res))
    print(f"wiring {s}: " + " | ".join(f"{k} {np.mean(v['reached']):.2f}" for k, v in res.items()), flush=True)
