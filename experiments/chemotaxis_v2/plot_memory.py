"""Plot Part A memory curves against how long a search takes.

    python experiments/chemotaxis_v2/plot_memory.py   (after memory_curves.py)
"""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = pathlib.Path(__file__).parent / "results"
res = json.loads((OUT / "memory_curves.json").read_text())
SHOW = [("picked forager (seed 2, draw 19)", "forager (joint radius 1.37)", "#2a78d6"),
        ("leak x1, radius uncoupled", "uncoupled, default leak", "#1baf7a"),
        ("leak x0.3, radius uncoupled", "uncoupled, leak × 0.3", "#eda100"),
        ("leak x0.1, radius uncoupled", "uncoupled, leak × 0.1", "#e87ba4"),
        ("leak x1, radius 2.0", "joint radius 2.0", "#6250d6")]
fig, ax = plt.subplots(figsize=(9, 5))
ax.axvspan(20, 60, color="#eb6834", alpha=0.12, lw=0)
ax.text(34.6, 0.93, "one search\n(20–60 s)", ha="center", va="top", fontsize=9, color="#993c1d")
for key, label, c in SHOW:
    mc = np.array(res[key]["mc"])
    ax.plot(np.arange(1, len(mc) + 1) * 0.05, mc, color=c, lw=2, label=label)
ax.set_xscale("log")
ax.set_xlim(0.05, 60)
ax.set_ylim(0, 1)
ax.set_xlabel("how far back (seconds, log scale)", color="#52514e")
ax.set_ylabel("memory: R² recovering the input from then\n(measured out to 30 s)", color="#52514e")
ax.set_title("How long the triplet's workspace remembers its sensory input", loc="left", fontsize=13)
ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, 0.8))
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.tick_params(colors="#52514e")
fig.text(0.01, 0.01, "Linear MC (Simmons 2026, §3.4): i.i.d. input into A's sensors, ridge probe on all 300 states. "
         "Seed 2 reservoirs, 100 units each, cortex spectral radius 0.95.", fontsize=8, color="#52514e")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT / "memory_curves.png", dpi=130)
