"""Part B: five-food runs with memory and sensor->motor coupling tracked over time.

    python experiments/chemotaxis_v2/paired_runs.py

See PREDICTIONS.md. Config: seed 2, draw 19 (the v0 forager). Probe fitted on layouts
100-119, evaluated on 120-129 (never scores the run it was fitted on).
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents import Triplet, run_multifood  # noqa: E402
from rc_lab.agents.memory import r2_columns, rolling_corr  # noqa: E402
from rc_lab.training import Ridge  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
SEED, DRAW = 2, 19
FIT, TEST = range(100, 120), range(120, 130)
LAG, WIN = 100, 100           # 5 s lag, 5 s rolling window (steps of 0.05 s)
SHOW = [120, 121]
COLORS = ["#2a78d6", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
FOOD_C, INK, MUTED = "#eb6834", "#0b0b0b", "#52514e"


def forager():
    r = np.random.default_rng(SEED + 99)
    t = Triplet(SEED, plastic=False)
    t.g = [r.uniform(-1, 1, 6) * 0.3 for _ in range(40)][DRAW]
    return t


def design(rec):
    """Rows usable for the lag: state X, current obs O, target y = sdiff(t - LAG)."""
    x, o, s = rec["x"], rec["obs"], rec["sdiff"]
    return x[LAG:], o[LAG:], s[:-LAG]


def fit_probes(runs):
    X = np.vstack([design(r["record"])[0] for r in runs])
    O = np.vstack([design(r["record"])[1] for r in runs])
    y = np.concatenate([design(r["record"])[2] for r in runs])
    mu, sd = X.mean(0), X.std(0) + 1e-12
    full = Ridge(1e-2).fit((X - mu) / sd, y)
    base = Ridge(1e-6).fit(O, y)
    return lambda x: full.predict((x - mu) / sd)[:, 0], lambda o: base.predict(o)[:, 0]


def segment_ids(n, meals):
    sid = np.zeros(n, dtype=int)
    for m in meals:
        sid[m + 1:] += 1
    return sid


def analyse(run, probe, base):
    rec = run["record"]
    n = len(rec["sdiff"])
    coupling = rolling_corr(rec["sdiff"], rec["turn"], WIN)
    x, o, y = design(rec)
    pf, pb = probe(x), base(o)
    mem = np.full(n, np.nan)
    rf = rolling_corr(pf, y, WIN) ** 2
    rb = rolling_corr(pb, y, WIN) ** 2
    mem[LAG:] = rf - rb
    sid = segment_ids(n, rec["meals"])
    per_seg = []
    for k in range(len(run["segments"])):
        m = sid == k
        mm = m.copy()
        mm[:LAG] = False
        r2f = r2_columns(y[mm[LAG:]][:, None], pf[mm[LAG:]][:, None])[0] if mm.sum() > 20 else np.nan
        r2b = r2_columns(y[mm[LAG:]][:, None], pb[mm[LAG:]][:, None])[0] if mm.sum() > 20 else np.nan
        c = np.corrcoef(rec["sdiff"][m], rec["turn"][m])[0, 1] if m.sum() > 20 else np.nan
        per_seg.append({"coupling": float(c), "memory_gain": float(r2f - r2b)})
    return coupling, mem, sid, per_seg


def plot(cond, runs, probe, base, fname):
    fig = plt.figure(figsize=(11, 10.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[2.2, 1, 1], hspace=0.45, wspace=0.18)
    for col, L in enumerate(SHOW):
        run = runs[L]
        rec = run["record"]
        coupling, mem, sid, _ = analyse(run, probe, base)
        p, psid = run["path"], run["seg_id"]
        ax = fig.add_subplot(gs[0, col])
        ax.add_patch(plt.Rectangle((0, 0), 10, 10, fill=False, ec=MUTED, lw=0.8))
        for k in range(psid.max() + 1):
            m = np.where(psid == k)[0]
            if len(m):
                m = np.r_[max(m[0] - 1, 0), m]
                ax.plot(p[m, 0], p[m, 1], color=COLORS[min(k, 4)], lw=1.6)
        for f in run["foods"]:
            ax.plot(*f, marker="*", ms=14, color=FOOD_C, mec="white", mew=1, ls="none")
        for k, s in enumerate(run["segments"]):
            ax.annotate(str(k + 1), s["food"], xytext=(7, 5), textcoords="offset points", fontsize=9)
        ax.plot(*run["start"], marker="o", ms=8, color=INK, mec="white", mew=1, ls="none")
        ax.set_title(f"Layout {L}: ate {run['n_eaten']}/5 in {run['t_end']:.0f} s", loc="left",
                     fontsize=10, color=INK)
        ax.set_xlim(-0.3, 10.3)
        ax.set_ylim(-0.3, 10.3)
        ax.set_aspect("equal")
        ax.set_xticks([0, 5, 10])
        ax.set_yticks([0, 5, 10])
        ax.tick_params(colors=MUTED, labelsize=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
        t = np.arange(len(coupling)) * 0.05
        for row, (series, label, lim) in enumerate([
                (coupling, "sensor→turn coupling\n(rolling 5 s correlation)", (-1, 1)),
                (mem, "memory of sensors 5 s ago\n(probe R² beyond current sensors)", (-0.2, 1))]):
            a = fig.add_subplot(gs[1 + row, col])
            for k in range(sid.max() + 1):
                m = sid == k
                a.plot(t[m], series[m], color=COLORS[min(k, 4)], lw=1.2)
            for mi in rec["meals"]:
                a.axvline(mi * 0.05, color=FOOD_C, lw=0.8, ls=":")
            a.axhline(0, color=MUTED, lw=0.5)
            a.set_ylim(*lim)
            a.set_xlim(0, t[-1] if len(t) else 1)
            a.set_ylabel(label, fontsize=8, color=MUTED)
            a.tick_params(colors=MUTED, labelsize=8)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
            if row == 1:
                a.set_xlabel("time (s)   ·   dotted = meal", fontsize=8, color=MUTED)
    handles = [plt.Line2D([], [], color=COLORS[k], lw=2.5, label=f"search {k + 1}") for k in range(5)]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.955))
    sensing, arm = cond
    fig.suptitle(f"Forager (seed 2, draw 19): {sensing} sensing, state "
                 f"{'kept' if arm == 'keep' else 'wiped after each meal'}",
                 x=0.06, ha="left", fontsize=13, color=INK, y=0.99)
    fig.text(0.06, 0.01, "Reservoirs 100 units × 3, 8 electrodes, cortex spectral radius 0.95, leaks "
             "0.5/0.3/0.3, joint radius 1.37, gains A←B −0.04 A←C −0.10 B←A −0.28 B←C +0.09 C←A −0.24 "
             "C←B −0.16. No plasticity. Probe fitted on layouts 100–119; shown layouts are unseen.",
             fontsize=7.5, color=MUTED, wrap=True)
    fig.subplots_adjust(top=0.9, bottom=0.08, left=0.08, right=0.98)
    fig.savefig(OUT / fname, dpi=120)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for sensing in ("log", "raw"):
        for arm in ("keep", "wipe"):
            runs = {L: run_multifood(forager(), L, wipe=(arm == "wipe"), sensing=sensing,
                                     record_state=True) for L in list(FIT) + list(TEST)}
            probe, base = fit_probes([runs[L] for L in FIT])
            segs = [analyse(runs[L], probe, base)[3] for L in TEST]
            by_k = {k: [s[k] for s in segs if len(s) > k] for k in range(5)}
            eaten = [runs[L]["n_eaten"] for L in list(FIT) + list(TEST)]
            row = {"eaten_mean": float(np.mean(eaten)),
                   "coupling_by_search": [float(np.nanmean([d["coupling"] for d in by_k[k]])) if by_k[k] else None for k in range(5)],
                   "memory_by_search": [float(np.nanmean([d["memory_gain"] for d in by_k[k]])) if by_k[k] else None for k in range(5)]}
            summary[f"{sensing}_{arm}"] = row
            fmt = lambda v: " ".join("  -  " if x is None else f"{x:+.2f}" for x in v)
            print(f"{sensing:3s} {arm:4s}: eaten {row['eaten_mean']:.1f}/5 | coupling by search {fmt(row['coupling_by_search'])}"
                  f" | memory gain by search {fmt(row['memory_by_search'])}", flush=True)
            plot((sensing, arm), runs, probe, base, f"paired_{sensing}_{arm}.png")
    (OUT / "paired_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
