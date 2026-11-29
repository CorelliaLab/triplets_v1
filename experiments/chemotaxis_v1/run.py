"""Run the pre-registered chemotaxis v1 sweep. See PREREGISTRATION.md.

    python experiments/chemotaxis_v1/run.py

Writes results/results.json.
"""

import json
import pathlib
import sys

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents import Braitenberg, Triplet, run_multifood, set_joint_radius  # noqa: E402

TARGETS = [1.0, 1.2, 1.4, 1.7, 2.0]
SEEDS = range(20)
OUT = pathlib.Path(__file__).parent / "results"


def slope(dirs):
    k = np.arange(1, len(dirs) + 1)
    return float(np.polyfit(k, dirs, 1)[0])


def summarise(run):
    d = [s["directness"] for s in run["segments"]]
    return {"n_eaten": run["n_eaten"], "directness": d,
            "slope": slope(d) if len(d) >= 3 else None}


def holm(ps):
    order = np.argsort(ps)
    adj, running = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def main():
    OUT.mkdir(exist_ok=True)
    res = {"braitenberg": [summarise(run_multifood(Braitenberg(), s)) for s in SEEDS]}
    raw_p = []
    for rho in TARGETS:
        arms = {}
        for arm in ("keep", "wipe"):
            arms[arm] = []
            for s in SEEDS:
                t = Triplet(s, plastic=False)
                set_joint_radius(t, rho)
                arms[arm].append(summarise(run_multifood(t, s, wipe=(arm == "wipe"))))
        sk = [r["slope"] for r in arms["keep"] if r["slope"] is not None]
        sw = [r["slope"] for r in arms["wipe"] if r["slope"] is not None]
        p = float(mannwhitneyu(sk, sw, alternative="greater").pvalue) if len(sk) >= 5 and len(sw) >= 5 else None
        raw_p.append(p)
        res[f"rho_{rho}"] = {**arms, "n_qualify": [len(sk), len(sw)], "p_raw": p}
        eaten_k = [r["n_eaten"] for r in arms["keep"]]
        eaten_w = [r["n_eaten"] for r in arms["wipe"]]
        print(f"rho_J {rho:.1f}: eaten keep median {np.median(eaten_k):.0f} (max {max(eaten_k)}), "
              f"wipe median {np.median(eaten_w):.0f} (max {max(eaten_w)}); qualifying "
              f"{len(sk)}/{len(sw)}; median slope keep {np.median(sk) if sk else float('nan'):+.3f} "
              f"wipe {np.median(sw) if sw else float('nan'):+.3f}; p_raw {p}", flush=True)
    valid = [p for p in raw_p if p is not None]
    adj = holm(valid) if valid else []
    it = iter(adj)
    for rho, p in zip(TARGETS, raw_p):
        res[f"rho_{rho}"]["p_holm"] = next(it) if p is not None else None
    b = res["braitenberg"]
    print("braitenberg eaten median", np.median([r["n_eaten"] for r in b]),
          "median slope", np.median([r["slope"] for r in b if r["slope"] is not None]))
    print("holm-adjusted:", {f"rho_{r}": res[f"rho_{r}"]["p_holm"] for r in TARGETS})
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
