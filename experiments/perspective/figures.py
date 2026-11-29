"""Make every figure in paper/figures/ (and the site's copies).

New figures are computed here from rc_lab code or from results files; figures that already exist
in an experiment folder are copied from there, unchanged (each was made by that folder's script).
Usage: python3 experiments/perspective/figures.py        (~1 min)
"""
import json, pathlib, shutil, sys, warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.models import Ag2SNWN, Ag2SNWNv2  # noqa: E402
from rc_lab.models.ag2s_nwn import L_GAP, G_ON  # noqa: E402

FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
INK, MUTED, TEAL, GOLD, RUST, LINE = "#2b2d35", "#6b6e78", "#2f8f88", "#c99a1e", "#b4552f", "#e4ded2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
warnings.filterwarnings("ignore", category=UserWarning)


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", FIG / name)


# ------------------------------------------------------------------ 1. architecture

def fig_teaser():
    fig, ax = plt.subplots(figsize=(9.5, 3.7))
    ax.set_xlim(0, 19); ax.set_ylim(-0.6, 7.4); ax.axis("off")
    boxes = {"A": (7.3, 4.6), "B": (4.2, 1.2), "C": (10.4, 1.2)}
    labels = {"A": "A  sensory", "B": "B  left motor", "C": "C  right motor"}
    rng = np.random.default_rng(3)
    for k, (x, y) in boxes.items():
        ax.add_patch(FancyBboxPatch((x, y), 3.4, 1.9, boxstyle="round,pad=0.08,rounding_size=0.25",
                                    fc="#faf8f3", ec=INK, lw=1.3))
        pts = np.c_[x + 0.35 + 2.7 * rng.random(9), y + 0.3 + 1.3 * rng.random(9)]
        for i in range(9):
            for j in range(i + 1, 9):
                if rng.random() < 0.28:
                    ax.plot(*pts[[i, j]].T, color=TEAL if rng.random() < 0.25 else "#b9b4aa",
                            lw=1.6 if rng.random() < 0.25 else 0.8, zorder=1)
        ax.scatter(*pts.T, s=10, color=INK, zorder=2)
        ly = y + 2.2 if k == "A" else y - 0.5
        ax.text(x + 1.7, ly, labels[k], ha="center", fontsize=10.5, color=INK, weight="bold")

    def arrow(p, q, rad, txt=None, col=GOLD, tx=None):
        a = FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=12,
                            lw=1.5, color=col)
        ax.add_patch(a)
        if txt:
            ax.text(*tx, txt, fontsize=8.5, color=MUTED, ha="center")
    arrow((7.6, 4.5), (6.4, 3.2), 0.25); arrow((5.6, 3.2), (7.0, 4.6), 0.25)
    arrow((10.4, 4.5), (11.6, 3.2), -0.25); arrow((12.4, 3.2), (10.9, 4.6), -0.25)
    arrow((7.7, 1.9), (10.3, 1.9), -0.25); arrow((10.3, 1.5), (7.7, 1.5), -0.25)
    ax.text(9.0, 3.6, "6 links", ha="center", fontsize=9, color=GOLD, weight="bold")
    # sensors and wheels
    ax.annotate("", xy=(7.3, 5.6), xytext=(5.6, 6.6), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
    ax.text(3.0, 6.55, "two chemical sensors\n(adapting log concentration)", fontsize=8.5, color=INK)
    ax.annotate("", xy=(2.6, 1.6), xytext=(4.1, 1.9), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
    ax.annotate("", xy=(15.4, 1.6), xytext=(13.9, 1.9), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
    ax.text(0.2, 1.05, "left wheel", fontsize=8.5, color=INK)
    ax.text(15.6, 1.05, "right wheel", fontsize=8.5, color=INK)
    ax.text(0.2, -0.25, "Each link drives an input electrode: 0.1 V · tanh(gᵢⱼ · wᵢⱼ·hⱼ / 0.1 V). Learning changes only the six gains gᵢⱼ.\n"
            "No trained readout: the wheels read fixed positive mixes of B's and C's electrodes.",
            fontsize=8.5, color=MUTED)
    # body inset
    bx, by = 16.6, 4.9
    ax.add_patch(Circle((bx, by), 0.9, fc=TEAL, ec="none"))
    for s in (+1, -1):
        ax.plot([bx + 0.6, bx + 1.25], [by + 0.45 * s, by + 0.75 * s], color=INK, lw=1.2)
        ax.add_patch(Circle((bx + 1.3, by + 0.78 * s), 0.12, fc=GOLD, ec=INK, lw=0.8))
    ax.add_patch(Circle((18.4, 6.7), 0.32, fc=GOLD, ec="none"))
    ax.text(18.4, 6.05, "food", ha="center", fontsize=8.5, color=INK)
    ax.text(16.6, 3.55, "two-wheeled body", ha="center", fontsize=8.5, color=INK)
    save(fig, "fig_teaser.png")


# ------------------------------------------------------------------ 2. v1 vs v2 bridge rule

def bridge_run(Net, u, seed, **kw):
    net = Net(n_wires=20, n_inputs=1, n_outputs=5, dt=0.05, seed=seed, **kw)
    net.reset()
    L, on = [], []
    for x in u:
        net.step([x])
        L.append(np.mean(net._L) / L_GAP)
        on.append(np.mean(net._G == G_ON))
    return np.array(L), np.array(on)


def fig_v1_v2():
    dt, t_on, t_off = 0.05, 40.0, 80.0
    n_on, n_off = int(t_on / dt), int(t_off / dt)
    t = np.arange(n_on + n_off) * dt
    rng = np.random.default_rng(0)
    inputs = {"steady 50 mV": np.r_[np.full(n_on, 0.05), np.zeros(n_off)]}
    jit = np.r_[0.05 + rng.normal(0, 0.002, n_on), np.zeros(n_off)]
    inputs["50 mV + 2 mV jitter"] = np.clip(jit, 0, None)
    seeds = range(5)
    res = {}
    for name, u in inputs.items():
        for ver, Net in (("v1", Ag2SNWN), ("v2", Ag2SNWNv2)):
            runs = [bridge_run(Net, u, s) for s in seeds]
            res[(name, ver)] = (np.mean([r[0] for r in runs], 0), np.mean([r[1] for r in runs], 0))
    out = {f"{n} | {v}": {"mean_length_end_of_drive": float(r[0][n_on - 1]), "on_end_of_drive": float(r[1][n_on - 1]),
                          "mean_length_60s_after": float(r[0][n_on + int(60 / dt) - 1]),
                          "on_60s_after": float(r[1][n_on + int(60 / dt) - 1])} for (n, v), r in res.items()}
    (ROOT / "experiments/perspective/results").mkdir(exist_ok=True)
    (ROOT / "experiments/perspective/results/v1_v2_bridges.json").write_text(json.dumps(out, indent=1))

    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3))
    style = {("steady 50 mV", "v1"): (RUST, "-"), ("50 mV + 2 mV jitter", "v1"): (RUST, ":"),
             ("steady 50 mV", "v2"): (TEAL, "-"), ("50 mV + 2 mV jitter", "v2"): (TEAL, ":")}
    for k, (title, idx) in enumerate([("mean bridge length (fraction of gap)", 0), ("junctions ON (fraction)", 1)]):
        ax = axs[k]
        ax.axvspan(0, t_on, color=LINE, alpha=0.6, lw=0)
        for key, (c, ls) in style.items():
            ax.plot(t, res[key][idx], color=c, ls=ls, lw=2, label=f"{key[1]}: {key[0]}")
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.set_xlabel("seconds (input on for the first 40 s, then 0 V)")
        ax.set_ylim(-0.02, 1.0 if idx == 0 else 0.6)
    axs[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("v1 grows bridges only on rising voltage; v2 grows them while driven and keeps them for minutes",
                 fontsize=10.5, x=0.02, ha="left", color=INK)
    fig.text(0.02, -0.06, "One 20-wire network, mean of 5 wirings, dt = 0.05 s, library defaults "
             "(v2: v_set 10 mV, v_reset 1 mV, t_dissolve 120 s, on_hold 0.5).", fontsize=8, color=MUTED)
    save(fig, "fig_v1_v2.png")


# ------------------------------------------------------------------ 3. confirmatory run

def fig_confirm():
    d = json.loads((ROOT / "experiments/ag2s_confirm/results/confirm_summary.json").read_text())
    ws = sorted(d, key=int)
    arms = [("untrained", MUTED), ("real", TEAL), ("shuffled", GOLD)]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.2), gridspec_kw={"width_ratios": [3, 1.1]})
    ax = axs[0]
    for k, (a, c) in enumerate(arms):
        ax.scatter(np.arange(8) + (k - 1) * 0.22, [d[w]["warm"][a] for w in ws], color=c, s=34, label=a, zorder=3)
    for i, w in enumerate(ws):
        ax.plot([i - 0.22, i, i + 0.22], [d[w]["warm"][a] for a, _ in arms], color=LINE, lw=1, zorder=1)
    ax.set_xticks(range(8), [f"w{w}" for w in ws])
    ax.set_ylabel("warm transfer (40 trials)")
    ax.set_ylim(-0.03, 1.0)
    ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper left")
    ax.set_title("Per wiring: learning helps a lot on w9 and w15, not at all on others", fontsize=10, loc="left", color=INK)
    ax = axs[1]
    means = [np.mean([d[w]["warm"][a] for w in ws]) for a, _ in arms]
    ax.bar(range(3), means, color=[c for _, c in arms], width=0.65)
    for i, m in enumerate(means):
        ax.text(i, m + 0.015, f"{m:.2f}", ha="center", fontsize=9, color=INK)
    ax.axhline(0.5, color=RUST, lw=1, ls="--")
    ax.text(2.45, 0.51, "pre-registered\n0.5 bar", fontsize=7.5, color=RUST, ha="right", va="bottom")
    ax.set_xticks(range(3), [a for a, _ in arms], fontsize=8.5)
    ax.set_ylim(0, 0.68)
    ax.set_title("Mean of 8", fontsize=10, loc="left", color=INK)
    save(fig, "fig_confirm.png")


# ------------------------------------------------------------------ 4. v2 sim rates (if computed)

def fig_v2_rates():
    p1 = ROOT / "experiments/perspective/results/sim_rates_v1.json"
    p2 = ROOT / "experiments/perspective/results/sim_rates_v2.json"
    if not (p1.exists() and p2.exists()):
        print("skip fig_v2_rates: run sim_rates.mjs v1 and v2 first")
        return
    r1, r2 = json.loads(p1.read_text()), json.loads(p2.read_text())
    arms = [("untrained", MUTED), ("real", TEAL), ("shuffled", GOLD)]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    x = np.arange(3)
    py = [r1["summary"]["python"][a] for a, _ in arms]
    s1 = [r1["summary"]["sim"][a] for a, _ in arms]
    s2 = [r2["summary"]["sim"][a] for a, _ in arms]
    ax.bar(x - 0.27, py, 0.25, color=[c for _, c in arms], alpha=0.45, label="v1, Python (confirmatory run)")
    ax.bar(x, s1, 0.25, color=[c for _, c in arms], label="v1, browser sim")
    ax.bar(x + 0.27, s2, 0.25, color=[c for _, c in arms], hatch="///", edgecolor="white", label="v2, browser sim")
    for xs, vals in ((x - 0.27, py), (x, s1), (x + 0.27, s2)):
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 0.01, f"{v:.2f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x, [a for a, _ in arms])
    ax.set_ylabel("warm transfer, mean of w8–15")
    ax.set_ylim(0, 0.7)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.set_title("Same agents, same gains (learned on v1), swapped junction model", fontsize=9.5, loc="left", color=INK)
    save(fig, "fig_v2_rates.png")


# ------------------------------------------------------------------ copies of experiment figures

COPIES = {
    "fig_kick.png": "experiments/kick_test/results/kick_test.png",
    "fig_map.png": "experiments/ag2s_map/results/map.png",
    "fig_traj_w15.png": "experiments/ag2s_confirm/results/traj_w15.png",
    "fig_bench.png": "experiments/fingerprint/results/figs/fig6_confirm.png",
    "fig_link_learning.png": "experiments/link_learning/results/link_learning.png",
    "fig_chemotaxis_v0.png": "experiments/chemotaxis_v0/results/traj_2_searched.png",
}

if __name__ == "__main__":
    fig_teaser()
    fig_v1_v2()
    fig_confirm()
    fig_v2_rates()
    for dst, src in COPIES.items():
        shutil.copyfile(ROOT / src, FIG / dst)
        print("copied", src, "->", FIG / dst)
