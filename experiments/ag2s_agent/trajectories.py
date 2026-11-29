"""Trajectories with memory for the best Ag2S agent: path, every bridge over time, flicker count.

    python experiments/ag2s_agent/trajectories.py
"""
import pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents import run_multifood  # noqa: E402
from rc_lab.agents.kick import Ag2SAgent  # noqa: E402

CFG = {"seed": 11, "loop_gain": 4.0, "sensor_gain": 3.0}
SHOW = [106, 113]
OUT = pathlib.Path(__file__).parent / "results"
COLORS = ["#2a78d6", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
FOOD_C, INK, MUTED = "#eb6834", "#0b0b0b", "#52514e"


def bridge_cols(agent):
    cols, i = [], 0
    for n in agent.tri.nets:
        cols.extend(range(i, i + len(n._L)))
        i += len(n._L) + n.n_wires
    return np.array(cols)


def figure(wipe, fname):
    fig = plt.figure(figsize=(11, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[2.1, 1.3, 0.8], hspace=0.38, wspace=0.18)
    for col, L in enumerate(SHOW):
        agent = Ag2SAgent(**CFG)
        run = run_multifood(agent, L, wipe=wipe, record_state=True)
        rec, p, psid = run["record"], run["path"], run["seg_id"]
        B = rec["x"][:, bridge_cols(agent)]
        t = np.arange(len(B)) * 0.05
        ax = fig.add_subplot(gs[0, col])
        ax.add_patch(plt.Rectangle((0, 0), 10, 10, fill=False, ec=MUTED, lw=0.8))
        for k in range(psid.max() + 1):
            m = np.where(psid == k)[0]
            if len(m):
                m = np.r_[max(m[0] - 1, 0), m]
                ax.plot(p[m, 0], p[m, 1], color=COLORS[min(k, 4)], lw=1.5)
        for f in run["foods"]:
            ax.plot(*f, marker="*", ms=14, color=FOOD_C, mec="white", mew=1, ls="none")
        for k, s in enumerate(run["segments"]):
            ax.annotate(str(k + 1), s["food"], xytext=(7, 5), textcoords="offset points", fontsize=9)
        ax.plot(*run["start"], marker="o", ms=8, color=INK, mec="white", mew=1, ls="none")
        ax.set_title(f"Layout {L}: ate {run['n_eaten']}/5 in {run['t_end']:.0f} s", loc="left", fontsize=10.5)
        ax.set_xlim(-0.3, 10.3); ax.set_ylim(-0.3, 10.3); ax.set_aspect("equal")
        ax.set_xticks([0, 5, 10]); ax.set_yticks([0, 5, 10]); ax.tick_params(colors=MUTED, labelsize=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
        h = fig.add_subplot(gs[1, col])
        h.imshow(B.T, aspect="auto", cmap="Blues", vmin=0, vmax=1, extent=[0, t[-1], B.shape[1], 0],
                 interpolation="nearest")
        for mi in rec["meals"]:
            h.axvline(mi * 0.05, color=FOOD_C, lw=1.2, ls=":")
        h.set_ylabel("bridges (A, B, C)", fontsize=8, color=MUTED)
        h.tick_params(colors=MUTED, labelsize=8)
        fl = fig.add_subplot(gs[2, col], sharex=h)
        flick = (np.abs(np.diff(B, axis=0)) > 0.005).sum(1)
        sm = np.convolve(flick, np.ones(20) / 20, mode="same")
        sid = np.zeros(len(sm), dtype=int)
        for mi in rec["meals"]:
            sid[mi:] += 1
        for k in range(sid.max() + 1):
            m = sid == k
            fl.plot(t[1:][m], sm[m], color=COLORS[min(k, 4)], lw=1.2)
        for mi in rec["meals"]:
            fl.axvline(mi * 0.05, color=FOOD_C, lw=1.2, ls=":")
        fl.set_ylabel("flickering\njunctions (1 s avg)", fontsize=8, color=MUTED)
        fl.set_xlabel("time (s)   ·   dotted = meal", fontsize=8, color=MUTED)
        fl.tick_params(colors=MUTED, labelsize=8)
        for sp in ("top", "right"):
            fl.spines[sp].set_visible(False)
    handles = [plt.Line2D([], [], color=COLORS[k], lw=2.5, label=f"search {k + 1}") for k in range(5)]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"Ag₂S triplet agent (wiring 11, loop gain 4): state {'WIPED after each meal' if wipe else 'kept'}",
                 x=0.06, ha="left", fontsize=13, y=0.99)
    fig.text(0.06, 0.01, "Three 20-wire Ag₂S networks; sensors → A as 0.5 V ± 3·signal; wheels from fixed positive maps "
             "of B and C. Heatmap: every bridge's length (white = 0, dark = full gap). No training, no plasticity rule.",
             fontsize=7.5, color=MUTED, wrap=True)
    fig.subplots_adjust(top=0.9, bottom=0.07, left=0.08, right=0.98)
    fig.savefig(OUT / fname, dpi=120)
    plt.close(fig)


OUT.mkdir(parents=True, exist_ok=True)
figure(False, "ag2s_traj_keep.png")
figure(True, "ag2s_traj_wipe.png")
