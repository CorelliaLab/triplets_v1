"""Five-food trajectory figures: path coloured by search number.

    python experiments/chemotaxis_v1/plot_trajectories.py

Three figures on the same four layouts: the v0 search-picked triplet (seed 2, draw 19) with
state kept, the same triplet with state wiped after every meal, and Braitenberg.
"""

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents import Braitenberg, Triplet, joint_radius, run_multifood  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
LAYOUTS = [100, 101, 102, 103]
SEED, DRAW = 2, 19
# one colour per search (food 1 ... 5), fixed order
RAMP = ["#2a78d6", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]  # categorical palette slots, orange left for food
FOOD_C, INK, MUTED = "#eb6834", "#0b0b0b", "#52514e"
PAIR_NAMES = ["A←B", "A←C", "B←A", "B←C", "C←A", "C←B"]


def picked():
    r = np.random.default_rng(SEED + 99)
    t = Triplet(SEED, plastic=False)
    t.g = [r.uniform(-1, 1, 6) * 0.3 for _ in range(40)][DRAW]
    return t


def settings_text(c, wipe):
    if isinstance(c, Braitenberg):
        return f"Braitenberg (no reservoirs): crossed wiring, m_R = tanh({c.gain:g}·(s_L − s_R)), m_L = −m_R"
    e = c.esns
    gains = "   ".join(f"{n} {g:+.2f}" for n, g in zip(PAIR_NAMES, c.g))
    return (f"Reservoirs A, B, C: {e[0].n_reservoir} units, {c.k} electrodes, cortex spectral radius "
            f"{e[0].spectral_radius:g}, leak rates {e[0].leak_rate:g} / {e[1].leak_rate:g} / {e[2].leak_rate:g}, "
            f"seed {SEED}. Joint spectral radius {joint_radius(c):.2f}. Coupling: {c.coupling}. Sensor gain "
            f"{c.sensor_gain:g}, motor gain {c.motor_gain:g}.\nNo plasticity, no energy, no taste signal. "
            f"State after each meal: {'WIPED to zero' if wipe else 'kept'}.   Coupling gains:   {gains}")


def figure(make, title, fname, wipe=False):
    fig, axes = plt.subplots(2, 2, figsize=(10, 11))
    for ax, L in zip(axes.flat, LAYOUTS):
        c = make()
        out = run_multifood(c, L, wipe=wipe)
        p, sid = out["path"], out["seg_id"]
        ax.add_patch(plt.Rectangle((0, 0), 10, 10, fill=False, ec=MUTED, lw=0.8))
        for k in range(sid.max() + 1):
            m = np.where(sid == k)[0]
            if len(m) == 0:
                continue
            m = np.r_[max(m[0] - 1, 0), m]
            ax.plot(p[m, 0], p[m, 1], color=RAMP[min(k, 4)], lw=1.6, solid_capstyle="round")
        for f in out["foods"]:
            ax.plot(*f, marker="*", ms=15, color=FOOD_C, mec="white", mew=1, ls="none")
        for k, s in enumerate(out["segments"]):
            ax.annotate(str(k + 1), s["food"], xytext=(7, 5), textcoords="offset points",
                        fontsize=9, color=INK)
        ax.plot(*out["start"], marker="o", ms=9, color=INK, mec="white", mew=1, ls="none")
        dirs = ", ".join(f"{s['directness']:.2f}" for s in out["segments"])
        ax.set_title(f"Layout {L}: ate {out['n_eaten']}/5 in {out['t_end']:.0f} s\n"
                     f"directness by find: {dirs or '—'}", color=INK, fontsize=10, loc="left")
        ax.set_xlim(-0.3, 10.3)
        ax.set_ylim(-0.3, 10.3)
        ax.set_aspect("equal")
        ax.set_xticks([0, 5, 10])
        ax.set_yticks([0, 5, 10])
        ax.tick_params(colors=MUTED, labelsize=9)
        for sp in ax.spines.values():
            sp.set_visible(False)
    handles = [plt.Line2D([], [], color=RAMP[k], lw=2.5, label=f"search {k + 1}") for k in range(5)]
    handles += [plt.Line2D([], [], marker="o", color=INK, ls="none", ms=8, label="start"),
                plt.Line2D([], [], marker="*", color=FOOD_C, ls="none", ms=12, label="food (number = order eaten)")]
    fig.legend(handles=handles, loc="upper center", ncol=7, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.95))
    fig.suptitle(title, x=0.06, ha="left", fontsize=14, color=INK, y=0.985)
    c = make()
    fig.text(0.06, 0.015, settings_text(c, wipe), fontsize=8, color=MUTED, ha="left", va="bottom", wrap=True)
    fig.subplots_adjust(top=0.88, bottom=0.11, left=0.06, right=0.98, hspace=0.3, wspace=0.12)
    fig.savefig(OUT / fname, dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    figure(picked, "Triplet (v0 search-picked), state kept between meals", "five_1_keep.png")
    figure(picked, "Same triplet, state wiped after every meal", "five_2_wipe.png", wipe=True)
    figure(Braitenberg, "Braitenberg vehicle on the same layouts", "five_3_braitenberg.png")


if __name__ == "__main__":
    main()
