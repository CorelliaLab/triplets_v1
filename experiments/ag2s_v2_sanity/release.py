"""Memory after input stops: 20 s of 50 mV, then a 0.5 mV read voltage for 150 s.
Tracks mean bridge length, junctions ON, and the network conductance seen from the input
electrode (current out of the input / input voltage). Usage: python release.py -> results/release.png"""
import pathlib, sys, warnings
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
from rc_lab.models import Ag2SNWNv2
from rc_lab.models.ag2s_nwn import L_GAP
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

DT, SEEDS = 0.05, (101, 102, 103, 104, 105)
DRIVE, READ = 0.05, 0.0005
t = np.arange(int(170 / DT)) * DT
u = np.where(t < 20, DRIVE, READ)
VARIANTS = {"fast dissolve (1.5 s, previous v2)": dict(t_dissolve=1.53),
            "slow dissolve (120 s)": dict(t_dissolve=120.0),
            "slow dissolve + stay ON to half gap": dict(t_dissolve=120.0, on_hold=0.5)}
COL = ["#eb6834", "#2a78d6", "#1baf7a"]


def conductance(n, v_in):
    Gm = n.G; i = n.in_nodes[0]
    return float(Gm[i] @ (n.V[i] - n.V)) / v_in


res = {}
for name, kw in VARIANTS.items():
    L, ON, C = [], [], []
    for s in SEEDS:
        n = Ag2SNWNv2(dt=DT, seed=s, **kw); l, o, c = [], [], []
        for x in u:
            n.step(x); l.append(n._L.mean() / L_GAP); o.append(np.mean(n._L >= L_GAP)); c.append(conductance(n, x))
        L.append(l); ON.append(o); C.append(c)
    res[name] = (np.mean(L, 0), np.mean(ON, 0), np.exp(np.mean(np.log(C), 0)))

out = pathlib.Path(__file__).parent / "results"
for name, (L, ON, C) in res.items():
    k = lambda s: int((20 + s) / DT) - 1
    print(f"{name:38s} length at release {100*L[k(0)]:5.1f}%  +10 s {100*L[k(10)]:5.1f}%  +60 s {100*L[k(60)]:5.1f}% | "
          f"conductance at release {C[k(0)]:.2e} S  +10 s {C[k(10)]:.2e}  +60 s {C[k(60)]:.2e}  (fresh {C[0]:.2e})")

fig, ax = plt.subplots(1, 3, figsize=(16, 4), facecolor="#fcfcfb")
for (name, (L, ON, C)), col in zip(res.items(), COL):
    ax[0].plot(t, 100 * L, color=col, lw=2, label=name)
    ax[1].plot(t, 100 * ON, color=col, lw=1.4)
    ax[2].semilogy(t, C, color=col, lw=1.6)
for a, ttl, yl in zip(ax, ("Bridge length", "Junctions ON", "Network conductance (from the input)"),
                      ("% of gap", "%", "S")):
    a.axvspan(0, 20, color="#e6e5e0", alpha=0.6, lw=0); a.set_title(ttl, loc="left", fontweight="bold", fontsize=10)
    a.set_xlabel("s (shaded: 50 mV drive; after: 0.5 mV read)"); a.set_ylabel(yl)
    a.set_facecolor("#fcfcfb"); a.grid(color="#e6e5e0", lw=0.6)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
ax[0].legend(fontsize=8, frameon=False)
fig.suptitle("Memory after the input stops (v2, 20-wire network, mean of 5 wirings)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(out / "release.png", dpi=150, bbox_inches="tight")
