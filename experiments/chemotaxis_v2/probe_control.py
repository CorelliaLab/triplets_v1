"""Control for the in-run memory probe: same probe on MEMORYLESS features of the current step.

If 300 random tanh features of the current observation alone score about as well as the
reservoir state, the in-run 'memory gain' reflects the world's smoothness, not memory.

    python experiments/chemotaxis_v2/probe_control.py
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from paired_runs import forager, FIT, TEST, LAG  # noqa: E402
from rc_lab.agents import run_multifood  # noqa: E402
from rc_lab.agents.memory import r2_columns  # noqa: E402
from rc_lab.training import Ridge  # noqa: E402

R = np.random.default_rng(0).normal(0, 1.5, (300, 7))


def feats(rec, kind):
    if kind == "reservoir":
        return rec["x"]
    o = np.hstack([rec["obs"], np.ones((len(rec["obs"]), 1))])
    return np.tanh(o @ R.T)          # memoryless: current step only


for sensing in ("log", "raw"):
    runs = {L: run_multifood(forager(), L, sensing=sensing, record_state=True) for L in list(FIT) + list(TEST)}
    for kind in ("reservoir", "memoryless"):
        Xf = np.vstack([feats(runs[L]["record"], kind)[LAG:] for L in FIT])
        yf = np.concatenate([runs[L]["record"]["sdiff"][:-LAG] for L in FIT])
        mu, sd = Xf.mean(0), Xf.std(0) + 1e-12
        p = Ridge(1e-2).fit((Xf - mu) / sd, yf)
        Xt = np.vstack([feats(runs[L]["record"], kind)[LAG:] for L in TEST])
        yt = np.concatenate([runs[L]["record"]["sdiff"][:-LAG] for L in TEST])
        r2 = r2_columns(yt[:, None], p.predict((Xt - mu) / sd))[0]
        print(f"{sensing:3s} sensing, {kind:10s} features: R² for sensor difference 5 s ago = {r2:.3f}")
