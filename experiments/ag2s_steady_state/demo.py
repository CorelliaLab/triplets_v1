"""What the current Ag2S bridge rule does under steady DC, jitter, and a ramp (and what a
level-driven rule does instead). Usage: python demo.py  -> results/demo.png, printed table."""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from rc_lab.models.ag2s_nwn import Ag2SNWN, L_GAP, V_THRESH, BETA, G_ON, G_OFF

DT, T = 0.05, 1200          # 60 s, the agent's step size
SEEDS = range(5)


def level_rule_step(n, u, v_reset=0.001, b=10.0):
    """Same network, bridge driven by junction voltage LEVEL (thresholds as in Baccetti et al. 2023):
    grow while |V| > V_THRESH, hold between thresholds, decay below v_reset."""
    u = np.atleast_1d(u)
    Gm = n._edge_matrix(n._G); Gn = np.diag(Gm.sum(1)) - Gm
    unk, known = n._unknown, n._known
    n.V[n.in_nodes] = u
    n.V[unk] = np.linalg.lstsq(Gn[np.ix_(unk, unk)], -Gn[np.ix_(unk, known)] @ np.append(u, 0.0), rcond=None)[0]
    n.V[n.ground_node] = 0.0
    v = np.abs(n.V[n._iu] - n.V[n._ju])
    rate = n.growth_rate * np.exp(np.minimum(BETA * v, 20.0)) * n.dt
    dl = np.where(v > V_THRESH, rate, np.where(v < v_reset, -b * rate, 0.0))
    n._L = np.clip(n._L + dl, 0.0, L_GAP)
    n._G = np.where((n._L >= L_GAP) & (v >= V_THRESH), G_ON, G_OFF)
    n.V_prev = n.V.copy()


def drive(u, rule):
    full, mean = [], []
    for s in SEEDS:
        n = Ag2SNWN(n_wires=20, n_inputs=1, n_outputs=5, dt=DT, seed=100 + s)
        f = []
        for x in u:
            n.step(x) if rule == "current" else level_rule_step(n, x)
            f.append(np.mean(n._L >= L_GAP * 0.999))
        full.append(f); mean.append(n._L.mean() / L_GAP)
    return np.mean(full, 0), float(np.mean(mean))


rng = np.random.default_rng(0)
t = np.arange(T) * DT
inputs = {
    "steady 50 mV DC": np.full(T, 0.05),
    "50 mV + 2 mV jitter": np.clip(0.05 + rng.normal(0, 0.002, T), 0, None),
    "slow ramp 0 -> 100 mV": np.linspace(0, 0.1, T),
    "zero input": np.zeros(T),
}
rows = {}
for name, u in inputs.items():
    for rule in ("current", "level"):
        rows[(name, rule)] = drive(u, rule)
        f, m = rows[(name, rule)]
        print(f"{name:24s} {rule:8s} bridges ON at 60 s: {100 * f[-1]:5.1f}%   mean length {100 * m:5.1f}% of gap")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C = {"current": "#eb6834", "level": "#2a78d6"}
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4), sharey=True, facecolor="#fcfcfb")
for a, name in zip(ax, inputs):
    for rule in ("current", "level"):
        a.plot(t, 100 * rows[(name, rule)][0], color=C[rule], lw=2,
               label="current rule (grow on rising V)" if rule == "current" else "level rule (grow while |V| > threshold)")
    a.set_title(name, loc="left", fontsize=10, fontweight="bold"); a.set_xlabel("s")
    a.set_facecolor("#fcfcfb"); a.grid(color="#e6e5e0", lw=0.6)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
ax[0].set_ylabel("junctions ON (%)"); ax[0].legend(fontsize=8, frameon=False, loc="upper left")
fig.suptitle("Ag2S network (20 wires, 5 seeds), 60 s of each input", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
(pathlib.Path(__file__).parent / "results").mkdir(exist_ok=True)
fig.savefig(pathlib.Path(__file__).parent / "results" / "demo.png", dpi=150, bbox_inches="tight")
