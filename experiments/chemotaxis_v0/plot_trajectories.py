"""Trajectory figures for chemotaxis v0: untuned triplet, search-picked triplet, Braitenberg.

    python experiments/chemotaxis_v0/plot_trajectories.py

All three figures use the same four trials (same start, heading and food positions). Both
triplets use the same seed, so their reservoirs and fixed random maps are identical; only
the six coupling gains differ. The "search-picked" gains came from the random search in
diag3.py (seed 2, best of 40 draws at scale 0.3), i.e. selected by us, not by the agent.
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents import Braitenberg, Triplet, World, run_trial  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
SEED, N_SHOW, TRIAL_SEED = 2, 4, 2026
PATH_C, FOOD_C, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
PAIR_NAMES = ["A←B", "A←C", "B←A", "B←C", "C←A", "C←B"]


def searched_gains(seed=SEED, pick=19, scale=0.3):
    """Recreate the gain draw diag3.py made for this seed and return draw number `pick`."""
    r = np.random.default_rng(seed + 99)
    draws = [r.uniform(-1, 1, 6) * scale for _ in range(40)]
    return draws[pick]


def settings_text(c):
    if isinstance(c, Braitenberg):
        return (f"Braitenberg (no reservoirs): crossed wiring, "
                f"m_R = tanh({c.gain:g}·(s_L − s_R)), m_L = −m_R")
    e = c.esns
    gains = "   ".join(f"{n} {g:+.2f}" for n, g in zip(PAIR_NAMES, c.g))
    return (f"Reservoirs A, B, C: {e[0].n_reservoir} units, {c.k} electrodes, spectral radius "
            f"{e[0].spectral_radius:g}, leak rates {e[0].leak_rate:g} / {e[1].leak_rate:g} / "
            f"{e[2].leak_rate:g}, seed {SEED}.  Coupling: {c.coupling}.  Sensor gain "
            f"{c.sensor_gain:g}, motor gain {c.motor_gain:g}.  Plasticity off.\n"
            f"Coupling gains:   {gains}")


def figure(controller, title, fname):
    rng = np.random.default_rng(TRIAL_SEED)
    trials = [run_trial(controller, rng, record=True) for _ in range(N_SHOW)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 10.8))
    w = World()
    for ax, (reached, t, info), k in zip(axes.flat, trials, range(N_SHOW)):
        p = info["path"]
        ax.add_patch(plt.Rectangle((0, 0), w.size, w.size, fill=False, ec=MUTED, lw=0.8))
        ax.add_patch(plt.Circle(info["food"], w.r_eat, color=FOOD_C, alpha=0.25, lw=0))
        ax.plot(p[:, 0], p[:, 1], color=PATH_C, lw=1.6, solid_capstyle="round")
        ax.plot(*info["food"], marker="*", ms=16, color=FOOD_C, mec="white", mew=1, ls="none",
                label="food")
        ax.plot(*info["start"], marker="o", ms=9, color=INK, mec="white", mew=1, ls="none",
                label="start")
        h = info["heading"]
        ax.annotate("", xy=info["start"] + 0.7 * np.array([np.cos(h), np.sin(h)]),
                    xytext=info["start"], arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
        if not reached:
            ax.plot(*p[-1], marker="X", ms=9, color=INK, mec="white", mew=1, ls="none",
                    label="end (not reached)")
        outcome = f"reached food in {t:.1f} s" if reached else f"did not reach food ({t:.0f} s)"
        ax.set_title(f"Trial {k + 1}: {outcome}", color=INK, fontsize=11, loc="left")
        ax.set_xlim(-0.3, w.size + 0.3)
        ax.set_ylim(-0.3, w.size + 0.3)
        ax.set_aspect("equal")
        ax.set_xticks([0, 5, 10])
        ax.set_yticks([0, 5, 10])
        ax.tick_params(colors=MUTED, labelsize=9)
        for sp in ax.spines.values():
            sp.set_visible(False)
    handles = [plt.Line2D([], [], color=PATH_C, lw=1.6, label="path"),
               plt.Line2D([], [], marker="o", color=INK, ls="none", ms=8, label="start (arrow = heading)"),
               plt.Line2D([], [], marker="*", color=FOOD_C, ls="none", ms=13, label="food (shaded = eating radius)"),
               plt.Line2D([], [], marker="X", color=INK, ls="none", ms=8, label="end, if not reached")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.945))
    fig.suptitle(title, x=0.06, ha="left", fontsize=14, color=INK, y=0.985)
    fig.text(0.06, 0.02, settings_text(controller), fontsize=8.5, color=MUTED, ha="left",
             va="bottom", wrap=True)
    fig.subplots_adjust(top=0.9, bottom=0.11, left=0.06, right=0.98, hspace=0.18, wspace=0.12)
    fig.savefig(OUT / fname, dpi=130)
    plt.close(fig)
    return [(bool(r), round(t, 1)) for r, t, _ in trials]


def main():
    OUT.mkdir(exist_ok=True)
    untuned = Triplet(SEED, plastic=False)          # gains as drawn at init, ±1.5
    tuned = Triplet(SEED, plastic=False)
    tuned.g = searched_gains()
    print("untuned", figure(untuned, "Triplet, untuned gains (as initialised)", "traj_1_untuned.png"))
    print("searched", figure(tuned, "Triplet, gains picked by our random search", "traj_2_searched.png"))
    print("braitenberg", figure(Braitenberg(), "Braitenberg vehicle (positive control)", "traj_3_braitenberg.png"))


if __name__ == "__main__":
    main()
