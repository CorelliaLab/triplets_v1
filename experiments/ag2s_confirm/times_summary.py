"""Summarise times_w*.json (exploratory)."""
import json, pathlib
import numpy as np
from scipy.stats import wilcoxon, mannwhitneyu
OUT = pathlib.Path(__file__).parent / "results"
W = range(8, 16)
D = {s: json.loads((OUT / f"times_w{s}.json").read_text()) for s in W}
arms = ("untrained", "real", "shuffled")
print("Mean time to food on successful trials (s), and number of successes of 40:")
print("wiring | " + " | ".join(f"{a:>17s}" for a in arms))
per = {a: [] for a in arms}
for s in W:
    cells = []
    for a in arms:
        t = np.array(D[s][a]["time"]); r = np.array(D[s][a]["reached"])
        m = t[r].mean() if r.any() else np.nan
        per[a].append(m)
        cells.append(f"{m:6.1f} s (n={r.sum():2d})" if r.any() else "     —  (n= 0)")
    print(f"{s:6d} | " + " | ".join(f"{c:>17s}" for c in cells))
pool = {a: np.concatenate([np.array(D[s][a]["time"])[np.array(D[s][a]["reached"])] for s in W]) for a in arms}
print("\nAll successful trials pooled:")
for a in arms:
    print(f"  {a:9s}: n {len(pool[a]):3d}, mean {pool[a].mean():5.1f} s, median {np.median(pool[a]):5.1f} s")
p = mannwhitneyu(pool["real"], pool["shuffled"], alternative="less").pvalue
print(f"  real faster than shuffled (pooled successes, one-sided Mann-Whitney): p = {p:.4f}")
r, sh = np.array(per["real"]), np.array(per["shuffled"])
ok = ~np.isnan(r) & ~np.isnan(sh)
print(f"  per-wiring means, real < shuffled on {int((r[ok] < sh[ok]).sum())} of {ok.sum()} wirings; "
      f"paired Wilcoxon p = {wilcoxon(r[ok], sh[ok], alternative='less').pvalue:.4f}")
print("\nCounting a miss as 60 s (mean over all 40 trials, all wirings):")
for a in arms:
    allt = np.concatenate([np.where(D[s][a]["reached"], D[s][a]["time"], 60.0) for s in W])
    print(f"  {a:9s}: {allt.mean():5.1f} s")
