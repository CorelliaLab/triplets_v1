"""Map figure (memory index and slope by setting) and trajectories at the best low-voltage points."""
import json, pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "ag2s_links"))
from plot_trajectories import panel, MUTED  # noqa: E402
from rc_lab.agents import run_trial  # noqa: E402
from rc_lab.agents.kick import Ag2SAgent  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
rows = sum((json.loads((OUT / f"map_w{s}.json").read_text()) for s in (200, 201, 202)), [])
shapes = [("hard", 2.0), ("hard", 1.0), ("soft", 1.0), ("hard", 0.1), ("soft", 0.1)]
gains = [1.0, 2.0, 4.0, 6.0]
labels = [f"{m} cap, {v:g} V" for m, v in shapes]


def grid(key):
    G = np.zeros((len(shapes), len(gains)))
    for i, (m, v) in enumerate(shapes):
        for j, g in enumerate(gains):
            G[i, j] = np.median([r[key] for r in rows if r["mode"] == m and r["v_max"] == v and r["gain"] == g])
    return G


fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
for ax, key, title, fmt, cmap, norm in (
        (axes[0], "index", "Memory index (median of 3 wirings)", "{:.1f}", "Blues", matplotlib.colors.LogNorm(0.5, 200)),
        (axes[1], "slope", "Slope: score change for ±10% gain", "{:.2f}", "Blues", matplotlib.colors.Normalize(0, 0.25)),
        (axes[2], "baseline_score", "Baseline foraging score (8 trials)", "{:.2f}", "Blues", matplotlib.colors.Normalize(0, 1))):
    G = grid(key)
    ax.imshow(np.maximum(G, 0.5) if key == "index" else G, cmap=cmap, norm=norm, aspect="auto")
    for i in range(G.shape[0]):
        for j in range(G.shape[1]):
            v = G[i, j]
            dark = (norm(max(v, 0.5)) if key == "index" else norm(v)) > 0.55
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9, color="white" if dark else "#0b0b0b")
    ax.set_xticks(range(len(gains))); ax.set_xticklabels([f"gain {g:g}" for g in gains], fontsize=9)
    ax.set_yticks(range(len(shapes))); ax.set_yticklabels(labels if ax is axes[0] else [""] * len(shapes), fontsize=9)
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.add_patch(plt.Rectangle((1.5, 0.5), 1, 1, fill=False, ec="#eb6834", lw=2))
fig.suptitle("Ag₂S storage–learnability map: link cap shape × voltage scale × gain", x=0.02, ha="left", fontsize=13)
fig.text(0.02, 0.01, "Orange box = the setting where node-perturbation learning failed (hard cap, 1 V, gain 4). "
         "Memory index > 3 = lasting history-specific states. Wirings 200–202.", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 0.93))
fig.savefig(OUT / "map.png", dpi=130)
plt.close(fig)

for s, mode, vm, g, fname in ((202, "soft", 0.1, 4.0, "traj_low_voltage_w202.png"),
                              (201, "hard", 0.1, 4.0, "traj_low_voltage_w201.png")):
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.2))
    for row, (label, m, v) in enumerate(((f"old regime: hard cap, 1 V, gain {g:g}", "hard", 1.0),
                                         (f"low voltage: {mode} cap, {vm:g} V, gain {g:g}", mode, vm))):
        a = Ag2SAgent(seed=s, loop_gain=1.0, sensor_gain=3.0, v_max=v, link_mode=m)
        a.g = np.full(6, g)
        rng = np.random.default_rng(2026)
        for k in range(4):
            panel(axes[row, k], *run_trial(a, rng, record=True), k)
        fig.text(0.03, 0.515 if row == 0 else 0.075, label + "   (all six links equal, no learning)", fontsize=9, color=MUTED)
    fig.suptitle(f"Ag₂S triplet, wiring {s}: same wiring and trials, two voltage regimes", x=0.03, ha="left", fontsize=12.5)
    fig.text(0.03, 0.01, "Food at distance 3, 60 s. Sensors → A as v_max·(0.5 + 3·signal); wheels from fixed maps of B and C "
             "scaled by v_max.", fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.9, bottom=0.11, hspace=0.32, wspace=0.08)
    fig.savefig(OUT / fname, dpi=120)
    plt.close(fig)
