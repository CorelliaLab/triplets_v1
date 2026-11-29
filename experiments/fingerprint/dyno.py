"""Closed-loop test bench ("dyno"): the agent in an endless linear gradient, no food, no walls.

log concentration = (p . g_hat) / lam, the same local gradient as the food world away from food.
After WARM_S of warm-up in the field, measure for MEAS_S: drift along the gradient (units/s),
lateral spread, and the same in a flat field (no gradient) as the agent's intrinsic motion.
Drift / sqrt(speed variability) is not used; we keep the raw quantities.
Usage: dyno.py WIRINGS TAG
"""
import pathlib, sys, pickle
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from rc_lab.agents import Body
from rc_lab.agents.kick import Ag2SAgent
BODY = {"v_base": 0.5, "v_max": 1.2}
R = pathlib.Path(__file__).parent / "results"
DT, WARM_S, MEAS_S, N = 0.05, 20.0, 60.0, 12


class Field:
    def __init__(self, g_hat, lam):
        self.g, self.lam, self.size = np.asarray(g_hat), lam, 1e9

    def log_conc(self, p):
        return 0.0 if self.lam is None else float(p @ self.g) / self.lam


def learned(s):
    p = ROOT / "experiments" / ("ag2s_confirm" if s >= 8 else "ag2s_lowv") / "results" / f"w{s}_real.npz"
    return np.load(p)["g_final"]


def run(a, rng, lam):
    ang = rng.uniform(0, 2 * np.pi); g = np.array([np.cos(ang), np.sin(ang)])
    f = Field(g, lam); b = Body(**BODY); start = np.array([5e8, 5e8])
    b.reset(start.copy(), rng.uniform(0, 2 * np.pi)); a.reset_state()
    for _ in range(int(WARM_S / DT)):
        mL, mR = a.act(b.observe(f, DT), 1.0, DT); b.step(mL, mR, DT, f)
    p0 = b.pos.copy(); P = [p0]
    for _ in range(int(MEAS_S / DT)):
        mL, mR = a.act(b.observe(f, DT), 1.0, DT); b.step(mL, mR, DT, f); P.append(b.pos.copy())
    P = np.array(P) - p0
    along = P @ g; lat = P @ np.array([-g[1], g[0]])
    return {"drift": along[-1] / MEAS_S, "lat": lat[-1], "path": np.linalg.norm(np.diff(P, axis=0), axis=1).sum(),
            "along": along[::20], "lat_t": lat[::20]}


if __name__ == "__main__":
    tag = sys.argv[2]
    for s in [int(x) for x in sys.argv[1].split(",")]:
        a = Ag2SAgent(seed=s, loop_gain=1.0, sensor_gain=6.0, v_max=0.1, link_mode="soft")
        a.g = np.full(6, 4.0) if tag == "untrained" else learned(s)
        rng = np.random.default_rng(77000 + s)
        out = {"grad": [run(a, rng, 1.0) for _ in range(N)], "flat": [run(a, rng, None) for _ in range(N // 2)]}
        pickle.dump(out, open(R / f"dyno_w{s}_{tag}.pkl", "wb")); print(s, tag, flush=True)
