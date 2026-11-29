"""Exploratory: how close agents got to the food, by arm and by success/failure.

closest progress = (d_start - d_min) / (d_start - r_eat): 0 = never closer than the start, 1 = reached.
end progress     = (d_start - d_end) / d_start: negative = ended farther away than it started.
"""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon, mannwhitneyu
OUT = pathlib.Path(__file__).parent / "results"
W = list(range(8, 16)); arms = ("untrained", "real", "shuffled"); R_EAT = 0.3
D = {s: json.loads((OUT / f"times_w{s}.json").read_text()) for s in W}


def metrics(s, a):
    x = D[s][a]
    ds, dm, de = (np.array(x[k]) for k in ("d_start", "d_min", "d_end"))
    return (np.clip((ds - dm) / (ds - R_EAT), 0, 1), (ds - de) / ds, np.array(x["reached"]), np.array(x["time"]))


pool = {a: [np.concatenate(v) for v in zip(*[metrics(s, a) for s in W])] for a in arms}
print("All 320 trials per arm (8 wirings x 40):")
print(f"{'':10s} {'closest progress':>17s} {'end progress':>13s} | failures only: {'closest':>8s} {'end':>6s} | success: {'n':>4s} {'mean time':>9s}")
for a in arms:
    cp, ep, ok, t = pool[a]
    print(f"{a:10s} {cp.mean():17.2f} {ep.mean():13.2f} | {'':15s}{cp[~ok].mean():8.2f} {ep[~ok].mean():6.2f} | "
          f"{'':9s}{ok.sum():4d} {t[ok].mean():8.1f} s")
print("\nPer wiring, mean closest-approach progress (all 40 trials):")
per = {a: np.array([metrics(s, a)[0].mean() for s in W]) for a in arms}
perf = {a: np.array([metrics(s, a)[0][~metrics(s, a)[2]].mean() if (~metrics(s, a)[2]).any() else np.nan for s in W]) for a in arms}
for i, s in enumerate(W):
    print(f"  wiring {s}: untrained {per['untrained'][i]:.2f}  real {per['real'][i]:.2f}  shuffled {per['shuffled'][i]:.2f}"
          f"   | failures only: untrained {perf['untrained'][i]:.2f}  real {perf['real'][i]:.2f}  shuffled {perf['shuffled'][i]:.2f}")
print(f"\nreal > shuffled, closest progress, per wiring: {int((per['real'] > per['shuffled']).sum())}/8, "
      f"paired Wilcoxon p = {wilcoxon(per['real'], per['shuffled'], alternative='greater').pvalue:.4f}")
print(f"real > untrained, per wiring: {int((per['real'] > per['untrained']).sum())}/8, "
      f"p = {wilcoxon(per['real'], per['untrained'], alternative='greater').pvalue:.4f}")
ok_f = ~np.isnan(perf['real']) & ~np.isnan(perf['shuffled'])
print(f"failures only, real > shuffled per wiring: {int((perf['real'][ok_f] > perf['shuffled'][ok_f]).sum())}/{ok_f.sum()}, "
      f"p = {wilcoxon(perf['real'][ok_f], perf['shuffled'][ok_f], alternative='greater').pvalue:.4f}")
print(f"failures pooled, real vs shuffled closest progress: Mann-Whitney p = "
      f"{mannwhitneyu(pool['real'][0][~pool['real'][2]], pool['shuffled'][0][~pool['shuffled'][2]], alternative='greater').pvalue:.4f}")

# figure: per-wiring mean closest progress, failures only and all trials
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
cols = {"untrained": "#b4b2a9", "real": "#2a78d6", "shuffled": "#eb6834"}
for ax, data, title in ((axes[0], per, "All trials"), (axes[1], perf, "Failed trials only")):
    x = np.arange(len(W))
    for j, a in enumerate(arms):
        ax.plot(x + (j - 1) * 0.22, data[a], "o", ms=8, color=cols[a], label=a)
    for i in range(len(W)):
        ax.plot([i - 0.22, i + 0.22], [data["untrained"][i], data["shuffled"][i]], color="#d3d1c7", lw=0.8, zorder=0)
    ax.set_xticks(x); ax.set_xticklabels([f"wiring {s}" for s in W], fontsize=8.5, rotation=30)
    ax.set_ylim(0, 1.02); ax.set_title(title, loc="left", fontsize=11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("closest-approach progress\n(0 = never closer than start, 1 = reached)", color="#52514e")
axes[0].legend(frameon=False, fontsize=9, loc="lower left")
fig.suptitle("How close the agents got to the food (warm trials, fresh wirings 8–15)", x=0.02, ha="left", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(OUT / "closest_progress.png", dpi=130)

# capture: of trials that came within 1.0 unit, what fraction reached the food?
print("\nCapture: trials that came within 1.0 unit of the food, and how many of those reached it")
cap = {}
for a in arms:
    near = np.concatenate([np.array(D[s][a]["d_min"]) < 1.0 for s in W])
    ok = np.concatenate([np.array(D[s][a]["reached"]) for s in W])
    cap[a] = np.array([np.mean(np.array(D[s][a]["reached"])[np.array(D[s][a]["d_min"]) < 1.0])
                       if (np.array(D[s][a]["d_min"]) < 1.0).any() else np.nan for s in W])
    print(f"  {a:9s}: came near {near.mean():.2f} of trials; captured {ok[near].mean():.2f} of those")
r, sh = cap["real"], cap["shuffled"]
m = ~np.isnan(r) & ~np.isnan(sh)
print(f"  per wiring capture, real > shuffled on {int((r[m] > sh[m]).sum())}/{m.sum()}, "
      f"paired Wilcoxon p = {wilcoxon(r[m], sh[m], alternative='greater').pvalue:.4f}")
print("  per wiring capture (untrained / real / shuffled):",
      [f"{s}: {cap['untrained'][i]:.2f}/{cap['real'][i]:.2f}/{cap['shuffled'][i]:.2f}" for i, s in enumerate(W)])
