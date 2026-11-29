"""Before/after trajectory figures for Ag2S link learning (same four trials per wiring).

    python experiments/ag2s_links/plot_trajectories.py W1,W2,...

One figure per wiring: top row = starting gains (all 4), bottom row = learned gains, same four
single-food trials (distance 3, 60 s, learning off). Gains are printed under each row.
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents import World, run_trial  # noqa: E402
from rc_lab.agents.kick import Ag2SAgent  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
PATH_C, FOOD_C, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
PAIRS = ["A←B", "A←C", "B←A", "B←C", "C←A", "C←B"]


def panel(ax, reached, t, info, k):
    w = World()
    p = info["path"]
    ax.add_patch(plt.Rectangle((0, 0), w.size, w.size, fill=False, ec=MUTED, lw=0.8))
    ax.add_patch(plt.Circle(info["food"], w.r_eat, color=FOOD_C, alpha=0.25, lw=0))
    ax.plot(p[:, 0], p[:, 1], color=PATH_C, lw=1.3)
    ax.plot(*info["food"], marker="*", ms=13, color=FOOD_C, mec="white", mew=1, ls="none")
    ax.plot(*info["start"], marker="o", ms=7, color=INK, mec="white", mew=1, ls="none")
    h = info["heading"]
    ax.annotate("", xy=info["start"] + 0.7 * np.array([np.cos(h), np.sin(h)]), xytext=info["start"],
                arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    if not reached:
        ax.plot(*p[-1], marker="X", ms=8, color=INK, mec="white", mew=1, ls="none")
    ax.set_title(f"trial {k + 1}: " + (f"food in {t:.0f} s" if reached else "not reached"), loc="left", fontsize=9)
    ax.set_xlim(-0.3, 10.3); ax.set_ylim(-0.3, 10.3); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def figure(s):
    d = np.load(OUT / f"w{s}_real.npz")
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.2))
    for row, (label, g) in enumerate((("starting gains", np.full(6, 4.0)), ("learned gains", d["g_final"]))):
        a = Ag2SAgent(seed=s, loop_gain=4.0, sensor_gain=3.0)
        a.g = g
        rng = np.random.default_rng(2026)
        for k in range(4):
            panel(axes[row, k], *run_trial(a, rng, record=True), k)
        gtxt = "   ".join(f"{n} {v:.2f}" for n, v in zip(PAIRS, g))
        fig.text(0.03, 0.515 if row == 0 else 0.075, f"{label}:   {gtxt}", fontsize=9, color=MUTED)
    fig.suptitle(f"Ag₂S triplet, wiring {s}: before and after 4 h of node-perturbation learning on the links",
                 x=0.03, ha="left", fontsize=12.5)
    fig.text(0.03, 0.01, f"Same four trials in both rows (food at distance 3, 60 s, learning off). Cold-start transfer "
             f"over 40 trials: {float(d['before']):.2f} → {float(d['after']):.2f}. Three 20-wire networks; sensors → A "
             "as 0.5 V ± 3·signal; links clipped to 0–1 V.", fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.9, bottom=0.11, hspace=0.32, wspace=0.08)
    fig.savefig(OUT / f"traj_w{s}.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    for s in [int(x) for x in sys.argv[1].split(",")]:
        figure(s)
