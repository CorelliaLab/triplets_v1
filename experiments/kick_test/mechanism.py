"""Mechanism check for Ag2S storage (wiring 3, loop gain 4), plus a waterfall of bridge lengths.

    python experiments/kick_test/mechanism.py

1. Which junctions are ON in each history's lasting state, and how much those sets overlap.
2. Cut the loop (gain 0) for 20 s after the state has formed, then restore it: does the state
   need the circulating activity to survive?
3. Waterfall: every junction's bridge length over kick + silence, for 'left' vs 'right'.
"""
import pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.kick import Ag2STriplet, histories  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
SEED, GAIN, AMP, DT = 3, 4.0, 0.5, 0.05
TD, TS = 200, 1200          # 10 s kick, 60 s silence
H = histories(TD, AMP, np.random.default_rng(0))


def bridges(sys_):
    return np.concatenate([n._L / 1.53e-9 for n in sys_.nets])


def on_set(sys_):
    return np.concatenate([n._G > 1e-6 for n in sys_.nets])


def run(name, cut=None):
    s = Ag2STriplet(seed=SEED, loop_gain=GAIN)
    s.reset_state()
    trace = []
    for t in range(TD):
        s.step(*H[name][t])
        trace.append(bridges(s))
    for t in range(TS):
        if cut is not None:
            s.g = 0.0 if cut[0] <= t < cut[1] else GAIN
        s.step(0.0, 0.0)
        trace.append(bridges(s))
    return s, np.array(trace)


# 1. ON sets per history
sets = {}
for name in H:
    s, _ = run(name)
    sets[name] = on_set(s)
    print(f"{name:8s}: {sets[name].sum():3d} of {len(sets[name])} junctions ON after 60 s silence")
names = list(H)
print("Jaccard overlap of ON sets:")
for a in names:
    print("  " + " ".join(f"{(sets[a] & sets[b]).sum() / max((sets[a] | sets[b]).sum(), 1):.2f}" for b in names), a)

# 2. cut the loop from 30 s to 50 s of silence
for name in ("left", "right"):
    s, tr = run(name, cut=(600, 1000))
    print(f"cut loop ({name}): ON junctions before cut {int((tr[TD+599] >= 0.999).sum())}, "
          f"after 20 s cut {int((tr[TD+999] >= 0.999).sum())}, 10 s after restoring {int((tr[-1] >= 0.999).sum())}; "
          f"mean bridge after cut {tr[TD+999].mean():.3f}")

# 3. waterfall (cortex A only, first 30 s) and heatmap (all three cortices, all 70 s)
nA = len(Ag2STriplet(seed=SEED).nets[0]._L)
T30 = int(30 / DT)
fig, axes = plt.subplots(1, 2, figsize=(11, 9), sharey=True)
t = np.arange(TD + TS) * DT
runs = {name: run(name)[1] for name in ("left", "right")}
W10 = int(10 / DT)


def classify(tr):
    """Per junction, from the last 10 s: 0 = dissolved, 1 = flickering, 2 = steady held."""
    last = tr[-W10:]
    m, sd = last.mean(0), last.std(0)
    return np.where(sd > 0.01, 1, np.where(m > 0.5, 2, 0))


CLS = {name: classify(runs[name]) for name in runs}
for name in runs:
    c = CLS[name]
    print(f"{name}: steady {int((c == 2).sum())}, flickering {int((c == 1).sum())}, dissolved {int((c == 0).sum())} "
          f"of {len(c)} junctions (all cortices)")
print("junctions whose class differs between left and right:", int((CLS['left'] != CLS['right']).sum()))
COL = {2: "#2a78d6", 1: "#eb6834", 0: "#b4b2a9"}
order = np.lexsort((CLS["right"][:nA], CLS["left"][:nA]))
for ax, name in zip(axes, ("left", "right")):
    tr = runs[name][:T30, :nA]
    for rank, j in enumerate(order):
        ax.plot(t[:T30], rank * 1.25 + tr[:, j], lw=0.8, color=COL[int(CLS[name][j])])
    ax.axvline(TD * DT, color="#eb6834", lw=1, ls=":")
    c = CLS[name][:nA]
    ax.set_title(f"history '{name}': cortex A has {int((c == 2).sum())} steady, {int((c == 1).sum())} flickering, "
                 f"{int((c == 0).sum())} dissolved", loc="left", fontsize=10.5)
    ax.set_xlabel("time (s)   ·   dotted = sensory input stops", color="#52514e")
    ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("junctions of cortex A (each line = one bridge, 0 → full gap)", color="#52514e")
handles = [plt.Line2D([], [], color=COL[2], lw=2, label="steady (held)"),
           plt.Line2D([], [], color=COL[1], lw=2, label="flickering every step"),
           plt.Line2D([], [], color=COL[0], lw=2, label="dissolved")]
fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=9)
fig.suptitle("Waterfall: bridge lengths in cortex A, same wiring, two sensory histories", x=0.06, ha="left", fontsize=13)
fig.text(0.06, 0.01, "Ag₂S triplet, wiring 3, loop gain 4. Same junction order in both panels (sorted by end "
         "state in each history). Classes from the last 10 s of the 70 s run.", fontsize=8, color="#52514e")
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(OUT / "waterfall_bridges.png", dpi=130)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
order_all = np.argsort(runs["left"][-1] + 2 * runs["right"][-1])
for ax, name in zip(axes, ("left", "right")):
    im = ax.imshow(runs[name][:, order_all].T, aspect="auto", cmap="Blues", vmin=0, vmax=1,
                   extent=[0, t[-1], len(order_all), 0], interpolation="nearest")
    ax.axvline(TD * DT, color="#eb6834", lw=1, ls=":")
    ax.set_title(f"history '{name}'", loc="left", fontsize=11)
    ax.set_xlabel("time (s)   ·   dotted = sensory input stops", color="#52514e")
axes[0].set_ylabel("all 167 junctions (A, B, C), same order", color="#52514e")
cb = fig.colorbar(im, ax=axes, fraction=0.03)
cb.set_label("bridge length (fraction of gap)")
fig.suptitle("Heatmap: every bridge in the triplet over kick + 60 s silence", x=0.06, ha="left", fontsize=13)
fig.savefig(OUT / "heatmap_bridges.png", dpi=130, bbox_inches="tight")
