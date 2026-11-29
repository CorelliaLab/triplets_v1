"""Plot between- and within-history distance over the silence, per system (from run.py).

    python experiments/kick_test/plot.py
"""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = pathlib.Path(__file__).parent / "results"
res = json.loads((OUT / "kick.json").read_text())
SHOW = [("ESN forager (joint radius 1.37)", "ESN forager: everything collapses to one state"),
        ("ESN joint radius 2.0", "ESN, joint radius 2.0: busy, but history is lost"),
        ("Ag2S loop gain 1", "Ag₂S, loop gain 1: bridges dissolve, back to rest"),
        ("Ag2S loop gain 4", "Ag₂S, loop gain 4: different histories stay apart")]
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
for ax, (key, title) in zip(axes.flat, SHOW):
    r = res[key]
    t = np.array(r["t"])
    ax.plot(t, r["between"], color="#2a78d6", lw=2, label="different histories")
    ax.plot(t, r["within"], color="#eb6834", lw=2, label="same history (±2% jitter)")
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.set_ylim(bottom=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors="#52514e", labelsize=9)
for ax in axes[1]:
    ax.set_xlabel("seconds of silence after a 10 s sensory history", color="#52514e")
for ax in axes[:, 0]:
    ax.set_ylabel("distance between final states", color="#52514e")
axes[0, 0].legend(frameon=False, fontsize=9)
fig.suptitle("Kick test: does the triplet keep a lasting trace of what it sensed?", x=0.06, ha="left", fontsize=13)
fig.text(0.06, 0.005, "6 histories × 4 repeats each. ESN state = all 300 activities; Ag₂S state = all bridge "
         "lengths (gap units) + node voltages, three 20-wire networks, wiring 3.", fontsize=8, color="#52514e")
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(OUT / "kick_test.png", dpi=130)
