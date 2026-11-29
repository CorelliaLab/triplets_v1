"""Low-voltage (soft cap, 0.1 V) Ag2S node-perturbation test. Usage: run.py PHASE WIRINGS
PHASE = real | shuffled. WIRINGS = comma list. Each wiring writes results/w{s}_{phase}.npz.
Shuffled runs need real runs of wiring (s+1) % 8 first.
"""
import sys, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.kick import Ag2SAgent  # noqa: E402
from rc_lab.agents.link_learning import NodePerturbation, run_learning, transfer_success, frozen_life_meals  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
OUT.mkdir(parents=True, exist_ok=True)
import os
ETA, SIG, MIN = float(os.environ['ETA']), float(os.environ['SIG']), 240.0
phase, wirings = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]


def make(s):
    w = NodePerturbation(Ag2SAgent(seed=s, loop_gain=1.0, sensor_gain=3.0, v_max=0.1, link_mode="soft"),
                         eta=ETA, sigma_xi=SIG, g_min=0, g_max=8, seed=s)
    w.g = np.full(6, 4.0)
    return w


def frozen(w):
    return [frozen_life_meals(w, 7000 + k) for k in range(3)]


for s in wirings:
    w = make(s)
    w.learning = False
    before, fz_before = transfer_success(w, 9000 + s), frozen(w)
    w.learning = True
    override = None
    if phase == "shuffled":
        override = np.load(OUT / f"w{(s + 1) % 8}_real.npz")["r"]
    out = run_learning(w, s, minutes=MIN, reward_override=override)
    w.learning = False
    after, fz_after = transfer_success(w, 9000 + s), frozen(w)
    m = out["meals"]
    mph = [int(((m >= i * 3600) & (m < (i + 1) * 3600)).sum()) for i in range(4)]
    np.savez(OUT / f"w{s}_{phase}.npz", r=out["r"], g_log=out["g"], g_final=w.g, before=before, after=after,
             fz_before=fz_before, fz_after=fz_after, mph=mph)
    print(f"{phase} wiring {s}: transfer {before:.2f} -> {after:.2f} | frozen-life meals {fz_before} -> {fz_after} | "
          f"meals/h during life {mph} | gains {np.round(w.g, 2)}", flush=True)
