"""Why don't Ag2S triplets forage? Motor variability and sensor->turn coupling by loop gain.

    python experiments/ag2s_agent/diagnose.py
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents import World, Body  # noqa: E402
from rc_lab.agents.kick import Ag2SAgent  # noqa: E402

for g in (1.0, 2.0, 4.0, 6.0):
    sd_turn, corr, link_sat = [], [], []
    for seed in range(8):
        a = Ag2SAgent(seed=seed, loop_gain=g, sensor_gain=3.0)
        rng = np.random.default_rng(seed); w = World(); b = Body()
        b.reset(np.array([5.0, 5.0]), rng.uniform(0, 2 * np.pi)); w.place_food(b.pos, 3.0, rng); a.reset_state()
        S, T, sat = [], [], []
        for _ in range(1200):
            o = b.observe(w, 0.05); mL, mR = a.act(o, 1.0, 0.05); b.step(mL, mR, 0.05, w)
            S.append(o[0] - o[1]); T.append(mR - mL)
            sat.append(np.mean([np.clip(a.tri.g * a.tri.w[p] @ a.tri.h[p[1]], 0, 1) >= 0.999 for p in a.tri.PAIRS]))
        S, T = np.array(S[200:]), np.array(T[200:])
        sd_turn.append(T.std()); link_sat.append(np.mean(sat[200:]))
        corr.append(np.corrcoef(S, T)[0, 1] if T.std() > 1e-9 else 0.0)
    print(f"loop gain {g:g}: turn std {np.mean(sd_turn):.3f} | corr(sensor diff, turn) {np.mean(corr):+.2f} "
          f"(|corr| {np.mean(np.abs(corr)):.2f}) | links pinned at 1 V {100*np.mean(link_sat):.0f}% of the time")
