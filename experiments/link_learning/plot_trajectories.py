"""Before/after trajectories for ESN node-perturbation learning (same four trials).

    python experiments/link_learning/plot_trajectories.py SEED,SEED
Learned gains = the last logged gains of that seed's 4-hour life (logged every 10 s).
"""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "ag2s_links"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from plot_trajectories import panel, PAIRS, MUTED  # noqa: E402
from rc_lab.agents import Triplet, run_trial  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
L2 = json.loads((OUT / "learner2.json").read_text())["perturb"]
for s in [int(x) for x in sys.argv[1].split(",")]:
    g0 = np.random.default_rng(s + 555).uniform(-0.3, 0.3, 6)
    g1 = np.array(L2["g_traj"][s][-1])
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.2))
    for row, (label, g) in enumerate((("starting gains", g0), ("learned gains", g1))):
        t = Triplet(s, plastic=False)
        t.g = g
        rng = np.random.default_rng(2026)
        for k in range(4):
            panel(axes[row, k], *run_trial(t, rng, record=True), k)
        fig.text(0.03, 0.515 if row == 0 else 0.075,
                 f"{label}:   " + "   ".join(f"{n} {v:+.2f}" for n, v in zip(PAIRS, g)), fontsize=9, color=MUTED)
    fig.suptitle(f"ESN triplet, seed {s}: before and after 4 h of node-perturbation learning on the links",
                 x=0.03, ha="left", fontsize=12.5)
    fig.text(0.03, 0.01, f"Same four trials in both rows (food at distance 3, 60 s, learning off). Transfer over 40 "
             f"trials: {L2['before'][s]:.2f} → {L2['after'][s]:.2f}. Reservoirs frozen: 3 × 100 units, spectral radius "
             "0.95, leaks 0.5/0.3/0.3.", fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.9, bottom=0.11, hspace=0.32, wspace=0.08)
    fig.savefig(OUT / f"traj_esn_seed{s}.png", dpi=120)
    plt.close(fig)
