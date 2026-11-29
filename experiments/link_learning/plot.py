"""Figures: before -> after transfer for each learner, and meals/hour over the 4-hour life.

    python experiments/link_learning/plot.py
"""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = pathlib.Path(__file__).parent / "results"
L1 = json.loads((OUT / "learner1.json").read_text())
L2 = json.loads((OUT / "learner2.json").read_text())
BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#b4b2a9", "#0b0b0b", "#52514e"

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.4]})
panels = [("Outside search (learner 1)", L1["before"], L1["after"], None),
          ("Local rule: node perturbation", L2["perturb"]["before"], L2["perturb"]["after"], L2["perturb"]["after_shuffled"]),
          ]
for ax, (title, b, a, sh) in zip(axes[:2], panels):
    for i in range(len(b)):
        ax.plot([0, 1], [b[i], a[i]], color=BLUE, lw=1.5, marker="o", ms=5)
        if sh is not None:
            ax.plot([0, 1], [b[i], sh[i]], color=ORANGE, lw=1, ls="--", alpha=0.7)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["before", "after"])
    ax.set_ylim(-0.03, 1.05); ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylabel("transfer success (40 fresh trials)", color=MUTED)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[1].plot([], [], color=BLUE, lw=1.5, label="real reward")
axes[1].plot([], [], color=ORANGE, lw=1, ls="--", label="shuffled reward")
axes[1].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
ax = axes[2]
for key, c, label in (("meals_per_hour", BLUE, "node perturbation, real reward"),
                      ("meals_per_hour_shuffled", ORANGE, "node perturbation, shuffled reward")):
    M = np.array(L2["perturb"][key])
    for row in M:
        ax.plot(range(1, 5), row, color=c, lw=0.8, alpha=0.35)
    ax.plot(range(1, 5), np.median(M, 0), color=c, lw=2.5, label=label + " (median)")
Ms = np.array(L2["sync"]["meals_per_hour"])
ax.plot(range(1, 5), np.median(Ms, 0), color=GREY, lw=2.5, label="synchrony rule, real reward (median)")
ax.set_xticks(range(1, 5)); ax.set_xlabel("hour of life", color=MUTED); ax.set_ylabel("meals per hour", color=MUTED)
ax.set_title("Learning during one continuous life", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=8.5)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.suptitle("Only the six links between frozen reservoirs change", x=0.04, ha="left", fontsize=13)
fig.text(0.04, 0.01, "ESN triplet, test seeds 0–7, initial gains uniform ±0.3. Transfer: food at distance 3, "
         "60 s, gains frozen. Random walk ≈ 0.05.", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.06, 1, 0.94))
fig.savefig(OUT / "link_learning.png", dpi=130)
