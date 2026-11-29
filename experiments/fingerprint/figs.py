"""Figures for the fingerprint study. Usage: figs.py [names...]  (default: all available)"""
import json, pathlib, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr
import fp

R = pathlib.Path(__file__).parent / "results"
OUT = R / "figs"; OUT.mkdir(exist_ok=True)

# Reference palette (dataviz skill, light mode)
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#f19c7e", "#c43e3d"])
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "lines.linewidth": 2, "legend.frameon": False})


def outcome():
    import mb_analyse
    return mb_analyse.outcome()


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ fig 1: three fingerprint cards
def fig_cards(wirings=(5, 4, 2)):
    y = outcome()
    labels = {5: "best", 4: "drifts down-gradient", 2: "dead", 9: "strong learner", 13: "innately good"}
    fig, ax = plt.subplots(5, len(wirings), figsize=(4.1 * len(wirings), 15.5),
                           gridspec_kw={"height_ratios": [1, 1, 1.15, 1.25, 1.25]})
    for c, s in enumerate(wirings):
        mb = pickle.load(open(R / f"mb_w{s}_untrained.pkl", "rb"))
        one = pickle.load(open(R / f"fp_w{s}_untrained.pkl", "rb"))
        head = f"Wiring {s} — {labels.get(s, '')}\nfood success {y[s]:.0%}"
        # row 0: warm-up — bridge lengths over the warm-up on the shared baseline
        base = fp.baseline(seed=3000)
        tri = fp.make(s)
        U = fp.segment(base, 0.0, int((fp.WARM_S + fp.WIN_S) / fp.DT))
        _, Ls = fp.drive(tri, U, record_state=True)
        t = np.arange(len(U)) * fp.DT
        a = ax[0, c]
        full = np.convolve((Ls >= 0.999).mean(1) * 100, np.ones(20) / 20, "same")
        a.plot(t, full, color=C[0], label="bridges at full length (%, 1-s mean)")
        a.plot(t, Ls.mean(1) * 100, color=C[1], label="mean bridge length (% of gap)")
        a.axvline(fp.WARM_S, color=MUTED, lw=1, ls="--")
        a.text(fp.WARM_S + 0.5, a.get_ylim()[1] * 0.92, "measuring starts", color=INK2, fontsize=8)
        a.set_title(head + "\n\nWarm-up: how far the bridges grow", fontsize=10)
        a.set_xlabel("time on the shared baseline (s)")
        if c == 0:
            a.legend(loc="upper left", fontsize=8)
        a.set_ylim(0, max(60, a.get_ylim()[1]))
        # row 1: inputs (first 10 s of the window)
        a = ax[1, c]
        k = slice(int(fp.WARM_S / fp.DT), int((fp.WARM_S + 10) / fp.DT))
        a.plot(t[k], U[k, 0] * 1000, color=C[0], label="left sensor")
        a.plot(t[k], U[k, 1] * 1000, color=C[1], label="right sensor", lw=1.5)
        a.set_ylabel("mV"); a.set_xlabel("s")
        a.set_title("The shared input (same for every wiring)")
        if c == 0:
            a.legend(loc="upper right", fontsize=8)
        # row 2: forgetting curves, left-vs-right kick
        a = ax[2, c]
        curves = []
        for p in mb["per"]:
            fg = p["forget"]["left_vs_right"]
            for sep in fg["sep"]:
                a.plot(fg["t"], np.maximum(sep, 1e-2), color=C[0], alpha=0.12, lw=1)
                curves.append(sep)
        a.plot(fg["t"], np.maximum(np.nanmedian(curves, 0), 1e-2), color=C[0], lw=2.2, label="median")
        a.axhline(1, color=C[7], lw=1.2, ls="--")
        a.text(fg["t"][-1], 1.25, "voltmeter can't tell apart", color=C[7], fontsize=8, ha="right")
        a.axvspan(-2, 0, color=GRID, alpha=0.8, lw=0)
        a.text(-1.9, 2e2, "kick", color=INK2, fontsize=8)
        a.set_yscale("log"); a.set_ylim(1e-2, 5e3); a.set_xlim(-2, 40)
        a.set_xlabel("seconds after the kick ends"); a.set_ylabel("separation (× readout noise)")
        a.set_title("Memory: 2 s of left-only vs right-only,\nthen identical input. Do the copies merge?")
        # row 3: resolution map, along diff
        a = ax[3, c]
        dd = np.mean([p["res_d"] for p in mb["per"]], 0)
        im = a.imshow(np.log10(dd).T, origin="lower", cmap=SEQ, vmin=0, vmax=3,
                      extent=[-3.5, 3.5, -3.5, 3.5])
        a.set_xticks(fp.GRID); a.set_yticks(fp.GRID)
        a.set_xticklabels([f"{int(g * 25)}" for g in fp.GRID]); a.set_yticklabels([f"{int(g * 25)}" for g in fp.GRID])
        a.set_xlabel("common offset (mV)"); a.set_ylabel("left−right offset (mV)")
        a.grid(False)
        for i in range(7):
            for j in range(7):
                a.text(fp.GRID[i], fp.GRID[j], f"{dd[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                       color="white" if np.log10(dd[i, j]) > 1.8 else INK)
        a.set_title("Resolution: can it tell a 25 mV left−right\nstep apart? (d′, mean of 8 baselines)")
        # row 4: closed-loop test bench
        a = ax[4, c]
        d = pickle.load(open(R / f"dyno_w{s}_untrained.pkl", "rb"))
        for r in d["grad"]:
            a.plot(r["lat_t"], r["along"], color=C[0], lw=1.1, alpha=0.65)
        for r in d["flat"]:
            a.plot(r["lat_t"], r["along"], color=MUTED, lw=0.9, alpha=0.6)
        a.plot(0, 0, "o", color=INK, ms=4)
        a.set_xlim(-14, 14); a.set_ylim(-12, 18); a.set_aspect("equal")
        a.set_xlabel("sideways (units)"); a.set_ylabel("uphill (units)")
        eff = np.mean([r["drift"] for r in d["grad"]]) / (np.mean([r["path"] for r in d["grad"]]) / 60)
        a.set_title(f"Closed loop: 60 s in a linear gradient, uphill = up\n"
                    f"blue: gradient, gray: flat field; drift eff {eff:+.2f}")
    fig.tight_layout(h_pad=2.2)
    save(fig, "fig1_cards")


# ------------------------------------------------------------------ fig 2: reliability
def fig_reliability():
    J = json.load(open(R / "mb_features_untrained.json"))
    rows = [r for r in J["rows"]]
    order = np.argsort([r["reliability"] for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1.3, 1]})
    a = ax[0]
    rel = np.array([rows[i]["reliability"] for i in order]); nm = [rows[i]["feature"] for i in order]
    a.barh(range(len(rel)), rel, color=C[0], height=0.65)
    a.axvline(0.7, color=MUTED, ls="--", lw=1)
    a.set_yticks(range(len(rel))); a.set_yticklabels(nm, fontsize=8)
    a.set_xlim(0, 1); a.set_xlabel("split-half reliability across baselines (Spearman–Brown)")
    a.set_title("Averaged over 8 baselines, most features reproduce")
    a = ax[1]
    single, multi = 1, J["ident"]
    a.bar([0, 1], [single, multi], color=[C[1], C[0]], width=0.55)
    a.axhline(1, color=MUTED, ls="--", lw=1); a.text(1.32, 1.2, "chance", color=INK2, fontsize=8)
    for x, v in ((0, single), (1, multi)):
        a.text(x, v + 0.3, f"{v}/16", ha="center", fontsize=10, color=INK)
    a.set_xticks([0, 1]); a.set_xticklabels(["one baseline\n(skin geometry)", "8 baselines\n(feature vector)"])
    a.set_ylim(0, 16); a.set_ylabel("wirings matched to themselves")
    a.set_title("Can the fingerprint recognise the wiring\non a different input?")
    fig.tight_layout()
    save(fig, "fig2_reliability")


# ------------------------------------------------------------------ fig 3: the gap
def fig_gap():
    J = json.load(open(R / "mb_features_untrained.json"))
    M = np.array(J["M"]).mean(1); keys = J["keys"]; y = np.array(J["y"])
    Dy = np.load(R / "dyno_untrained.npy")
    pick = [("fim_m_diff", "sensitivity to left−right\n(motor FIM, log10)"),
            ("left_vs_right_keep", "memory: fraction of kick\nleft after 30–40 s"),
            ("res_diff", "left−right resolution\n(log10 d′)"),
            ("warm_full", "warm-up: bridges at\nfull length (fraction)")]
    fig, ax = plt.subplots(1, len(pick) + 2, figsize=(18, 3.7), sharey=True)
    for a, (k, lab) in zip(ax, pick):
        x = M[:, keys.index(k)]
        a.scatter(x, y, s=46, color=C[0], edgecolor=SURF, lw=1.5, zorder=3)
        for s in range(16):
            a.annotate(str(s), (x[s], y[s]), xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK2)
        r, p = spearmanr(x, y)
        a.set_title(f"ρ = {r:+.2f} (p = {p:.2f})", fontsize=9)
        a.set_xlabel(lab)
    ax[0].set_ylabel("food success (untrained, 80 trials)")
    H = np.load(R / "dyno_heading.npy")
    a = ax[-1]
    x = np.abs(H[:, 4])
    a.scatter(x, y, s=46, color=C[2], edgecolor=SURF, lw=1.5, zorder=3)
    for s in range(16):
        a.annotate(str(s), (x[s], y[s]), xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK2)
    r, p = spearmanr(x, y)
    a.set_title(f"closed loop: ρ = {r:+.2f} (p = {p:.3f})", fontsize=9)
    a.set_xlabel("heading: angle of net travel\naway from straight uphill (deg)")
    a.set_xlim(0, 180)
    a = ax[-2]
    x = Dy[:, 6]
    a.scatter(x, y, s=46, color=C[2], edgecolor=SURF, lw=1.5, zorder=3)
    for s in range(16):
        a.annotate(str(s), (x[s], y[s]), xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK2)
    r, p = spearmanr(x, y)
    a.set_title(f"closed loop: ρ = {r:+.2f} (p = {p:.3f})", fontsize=9, color=INK)
    a.set_xlabel("test-bench drift efficiency\n(up-gradient per distance travelled)")
    a.axvline(0, color=MUTED, lw=1)
    fig.suptitle("Open-loop substrate features (blue) vs. the closed-loop test bench (green), 16 wirings",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig3_gap")


# ------------------------------------------------------------------ fig 4: dyno paths
def fig_dyno(tag="untrained"):
    y = outcome()
    order = np.argsort(-y)
    fig, ax = plt.subplots(2, 8, figsize=(16, 4.9))
    for a, s in zip(ax.ravel(), order):
        d = pickle.load(open(R / f"dyno_w{s}_{tag}.pkl", "rb"))
        for r in d["grad"]:
            a.plot(r["lat_t"], r["along"], color=C[0], lw=1, alpha=0.6)
        for r in d["flat"]:
            a.plot(r["lat_t"], r["along"], color=MUTED, lw=0.8, alpha=0.5)
        a.plot(0, 0, "o", color=INK, ms=3)
        a.set_xlim(-12, 12); a.set_ylim(-12, 18); a.set_aspect("equal")
        a.set_xticks([]); a.set_yticks([])
        eff = np.mean([r["drift"] for r in d["grad"]]) / (np.mean([r["path"] for r in d["grad"]]) / 60)
        a.set_title(f"w{s}  food {y[s]:.0%}\ndrift eff {eff:+.2f}", fontsize=8.5)
    ax[0, 0].annotate("", xy=(-10, 16), xytext=(-10, 6), arrowprops=dict(arrowstyle="->", color=C[2], lw=2))
    ax[0, 0].text(-9, 11, "uphill", color=C[2], fontsize=8)
    fig.suptitle(f"Test bench, {tag} gains: 60 s in an endless linear gradient (uphill = up). "
                 "Blue: 12 runs in the gradient. Gray: 6 runs, no gradient. Sorted by food success.",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    save(fig, f"fig4_dyno_{tag}")


# ------------------------------------------------------------------ fig 5: what learning changed
def fig_learning():
    import mb_analyse
    y = outcome()
    eff = {}
    for tag in ("untrained", "learned"):
        for s in range(16):
            d = pickle.load(open(R / f"dyno_w{s}_{tag}.pkl", "rb"))
            eff[(s, tag)] = np.mean([r["drift"] for r in d["grad"]]) / (np.mean([r["path"] for r in d["grad"]]) / 60)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    a = ax[0]
    for s in range(8, 16):
        z = np.load(R.parents[1] / "ag2s_confirm/results" / f"w{s}_real.npz")
        zs = np.load(R.parents[1] / "ag2s_confirm/results" / f"w{s}_shuffled.npz")
        gain = float(z["warm"]) - float(zs["warm"])
        col = C[2] if gain > 0.2 else (C[7] if gain < -0.1 else MUTED)
        a.annotate("", xy=(eff[(s, "learned")], float(z["warm"])), xytext=(eff[(s, "untrained")], float(z["warm_untrained"])),
                   arrowprops=dict(arrowstyle="->", color=col, lw=2))
        a.text(eff[(s, "learned")], float(z["warm"]) + 0.02, f"w{s}", fontsize=8, color=INK2)
    a.set_xlabel("test-bench drift efficiency"); a.set_ylabel("food success (warm, 40 trials)")
    a.set_title("Learning moves agents on the test bench (wirings 8–15)\n"
                "green: learning beat shuffled reward by > 0.2; red: shuffled won")
    a.axvline(0, color=MUTED, lw=1)
    a.set_xlim(-0.15, 0.4); a.set_ylim(0, 1)
    # right: change in drift efficiency vs real-minus-shuffled
    a = ax[1]
    xs, ys = [], []
    for s in range(8, 16):
        z = np.load(R.parents[1] / "ag2s_confirm/results" / f"w{s}_real.npz")
        zs = np.load(R.parents[1] / "ag2s_confirm/results" / f"w{s}_shuffled.npz")
        xs.append(eff[(s, "learned")] - eff[(s, "untrained")]); ys.append(float(z["warm"]) - float(zs["warm"]))
        a.scatter(xs[-1], ys[-1], s=50, color=C[0], edgecolor=SURF, lw=1.5, zorder=3)
        a.annotate(f"w{s}", (xs[-1], ys[-1]), xytext=(4, 3), textcoords="offset points", fontsize=8, color=INK2)
    r, p = spearmanr(xs, ys)
    a.axhline(0, color=MUTED, lw=1); a.axvline(0, color=MUTED, lw=1)
    a.set_xlabel("change in drift efficiency (learned − untrained)")
    a.set_ylabel("learning benefit (real − shuffled success)")
    a.set_title(f"Does the bench see what learning did?  ρ = {r:+.2f} (p = {p:.2f}, n = 8)")
    fig.tight_layout()
    save(fig, "fig5_learning")
    return {s: (eff[(s, 'untrained')], eff[(s, 'learned')]) for s in range(16)}


# ------------------------------------------------------------------ fig 6: confirmation
def fig_confirm():
    recs = [json.load(open(p)) for p in sorted(R.glob("confirm_w*.json"))]
    X = {k: np.array([r[k] for r in recs]) for k in recs[0]}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    for a, (xk, yk, lab) in zip(ax, (("drift_eff", "success", "P1: bench → success"),
                                    ("warm_full", "drift_eff", "P2: warm-up → bench"),
                                    ("left_vs_right_end", "drift_eff", "P3: left/right separation → bench"))):
        a.scatter(X[xk], X[yk], s=50, color=C[0], edgecolor=SURF, lw=1.5, zorder=3)
        for r in recs:
            a.annotate(str(r["seed"]), (r[xk], r[yk]), xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK2)
        rho, p2 = spearmanr(X[xk], X[yk])
        p1 = p2 / 2 if rho > 0 else 1 - p2 / 2
        a.set_title(f"{lab}\nρ = {rho:+.2f}, one-sided p = {p1:.3f}", fontsize=9.5)
        a.set_xlabel(xk); a.set_ylabel(yk)
    fig.suptitle(f"Pre-registered check on fresh wirings 16–31 (n = {len(recs)})", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig6_confirm")


if __name__ == "__main__":
    names = sys.argv[1:] or ["cards", "reliability", "gap", "dyno"]
    for n in names:
        globals()[f"fig_{n}"]()
