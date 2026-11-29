"""Idealized-input sanity check: v1 vs v2 (no decay) vs v2 (tau_decay = 5 s).
Inputs: steady DC, zero, step, ramp, DC + 2 mV jitter, drive-then-release.
Usage: python sanity.py -> results/sanity.png, results/sanity.txt"""
import pathlib, sys, warnings
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
from rc_lab.models import Ag2SNWN, Ag2SNWNv2
from rc_lab.models.ag2s_nwn import L_GAP
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

DT, T, SEEDS = 0.05, 1600, (101, 102, 103, 104, 105)
t = np.arange(T) * DT
rng = np.random.default_rng(0)
INPUTS = {
    "steady 50 mV": np.full(T, 0.05),
    "zero": np.zeros(T),
    "step 0 → 50 mV at 10 s": np.where(t >= 10, 0.05, 0.0),
    "ramp 0 → 100 mV": np.linspace(0, 0.1, T),
    "50 mV + 2 mV jitter": np.clip(0.05 + rng.normal(0, 0.002, T), 0, None),
    "50 mV for 40 s, then 0": np.where(t < 40, 0.05, 0.0),
}
MODELS = {"v1 (current)": lambda s: Ag2SNWN(dt=DT, seed=s),
          "v2": lambda s: Ag2SNWNv2(dt=DT, seed=s),
          "v2, tau_decay = 5 s": lambda s: Ag2SNWNv2(dt=DT, seed=s, tau_decay=5.0)}
COL = {"v1 (current)": "#eb6834", "v2": "#2a78d6", "v2, tau_decay = 5 s": "#1baf7a"}

res = {}
for iname, u in INPUTS.items():
    for mname, mk in MODELS.items():
        L, on = [], []
        for s in SEEDS:
            n = mk(s); l, o = [], []
            for x in u:
                n.step(x); l.append(n._L.mean() / L_GAP); o.append(np.mean(n._L >= L_GAP))
            L.append(l); on.append(o)
        res[(iname, mname)] = (np.mean(L, 0), np.mean(on, 0))

lines = [f"{'input':26s} {'model':22s} {'mean length @end':>17s} {'ON @end':>8s}"]
for (i, m), (L, on) in res.items():
    lines.append(f"{i:26s} {m:22s} {100 * L[-1]:16.1f}% {100 * on[-1]:7.1f}%")
out = pathlib.Path(__file__).parent / "results"
(out / "sanity.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))

fig, ax = plt.subplots(2, len(INPUTS), figsize=(19, 5.6), sharex=True, facecolor="#fcfcfb")
for c, (iname, u) in enumerate(INPUTS.items()):
    for m in MODELS:
        L, on = res[(iname, m)]
        ax[0, c].plot(t, 100 * L, color=COL[m], lw=2, label=m)
        ax[1, c].plot(t, 100 * on, color=COL[m], lw=1.6)
    a2 = ax[0, c].twinx(); a2.plot(t, 1000 * u, color="#8a8984", lw=1, ls=":"); a2.set_ylim(0, 150)
    a2.set_yticks([]) if c < len(INPUTS) - 1 else a2.set_ylabel("input (mV, dotted)", color="#52514e")
    for sp in ("top",): a2.spines[sp].set_visible(False)
    ax[0, c].set_title(iname, loc="left", fontsize=10, fontweight="bold")
    ax[1, c].set_xlabel("s")
    for r in (0, 1):
        a = ax[r, c]; a.set_facecolor("#fcfcfb"); a.grid(color="#e6e5e0", lw=0.6)
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
ax[0, 0].set_ylabel("mean bridge length\n(% of gap)"); ax[1, 0].set_ylabel("junctions ON (%)")
ax[0, 0].legend(fontsize=8, frameon=False, loc="upper left")
fig.suptitle("Idealized inputs, 20-wire network, mean of 5 wirings", x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(out / "sanity.png", dpi=150, bbox_inches="tight")
