"""Exploratory: keep vs swapping in a POST-MEAL state from a different layout's run.

    python experiments/ag2s_agent/postmeal_control.py

If keep = post-meal swap, eating itself puts the triplet into a good foraging mode (a generic
attractor). If keep > post-meal swap, the state carries something specific to this run.
"""
import pathlib, sys
import numpy as np
from scipy.stats import wilcoxon
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents import run_multifood  # noqa: E402
from rc_lab.agents.kick import Ag2SAgent, WarmSwapAgent  # noqa: E402

CFG = {"seed": 11, "loop_gain": 4.0, "sensor_gain": 3.0}
LAYOUTS = list(range(100, 130))
keep = {L: run_multifood(Ag2SAgent(**CFG), L, record_state=True) for L in LAYOUTS}
post = {}
for L in LAYOUTS:
    pool = [keep[M]["record"]["x"][i] for M in LAYOUTS if M != L for i in keep[M]["record"]["meals"]]
    post[L] = run_multifood(WarmSwapAgent(np.array(pool), np.random.default_rng(L), **CFG), L, wipe=True)
k = np.array([keep[L]["n_eaten"] for L in LAYOUTS])
p = np.array([post[L]["n_eaten"] for L in LAYOUTS])
print(f"post-meal states in pool: {sum(len(keep[M]['record']['meals']) for M in LAYOUTS)}")
print(f"keep mean {k.mean():.2f} (>=2 foods: {(k >= 2).sum()}/30) | post-meal swap mean {p.mean():.2f} (>=2 foods: {(p >= 2).sum()}/30)")
print(f"keep > post-meal swap: paired Wilcoxon p = {wilcoxon(k, p, alternative='greater').pvalue:.3f}" if np.any(k - p) else "identical")
print(f"post-meal swap > wipe baseline (0.43, from keep_wipe_warm.py) by mean: {p.mean() - 0.433:+.2f}")
