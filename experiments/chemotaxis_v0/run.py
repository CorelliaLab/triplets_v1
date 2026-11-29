"""Run the pre-registered chemotaxis v0 experiment. See PREREGISTRATION.md.

    python experiments/chemotaxis_v0/run.py

Writes results/results.json and results/runs.npz next to this file.
"""

import json
import pathlib
import sys

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents import make_controller, run_lifetime, run_trial  # noqa: E402

SEEDS = range(20)
N_TRIALS = 20
CONDITIONS = ["triplet_us", "triplet_us_diff", "triplet_frozen", "random_walk", "braitenberg"]
OUT = pathlib.Path(__file__).parent / "results"


def transfer(name, seed, gains=None):
    c = make_controller(name, seed)
    if gains is not None:
        c.g = gains.copy()
    rng = np.random.default_rng(10_000 + seed)
    return float(np.mean([run_trial(c, rng)[0] for _ in range(N_TRIALS)]))


def main():
    OUT.mkdir(exist_ok=True)
    meals, lifetimes, succ, ate_any, logs = {}, {}, {}, {}, {}
    for name in CONDITIONS:
        meals[name], lifetimes[name], succ[name], ate_any[name] = [], [], [], []
        for s in SEEDS:
            r = run_lifetime(make_controller(name, s), seed=s)
            meals[name].append(r["meals"])
            lifetimes[name].append(r["lifetime"])
            ate_any[name].append(r["meals"] > 0)
            # Plastic triplets are tested with the gains they had at their last meal
            # (their initial gains if they never ate). Others use their own fixed setup.
            g = r["g_last_meal"] if name.startswith("triplet_us") else None
            succ[name].append(transfer(name, s, g))
            if name == "triplet_us":
                logs[s] = r["log"]
        print(f"{name:16s} meals median {np.median(meals[name]):5.1f}  "
              f"transfer mean {np.mean(succ[name]):.3f}", flush=True)

    def mwu(a, b):
        return float(mannwhitneyu(a, b, alternative="greater").pvalue)

    tests = {
        "H1_meals_us_gt_frozen": mwu(meals["triplet_us"], meals["triplet_frozen"]),
        "H2a_transfer_us_gt_random": mwu(succ["triplet_us"], succ["random_walk"]),
        "H2b_transfer_us_gt_frozen": mwu(succ["triplet_us"], succ["triplet_frozen"]),
        "explore_meals_diff_gt_frozen": mwu(meals["triplet_us_diff"], meals["triplet_frozen"]),
        "explore_transfer_diff_gt_random": mwu(succ["triplet_us_diff"], succ["random_walk"]),
        "explore_transfer_frozen_gt_random": mwu(succ["triplet_frozen"], succ["random_walk"]),
    }
    results = {"meals": meals, "lifetimes": lifetimes, "transfer_success": succ,
               "ate_any": ate_any, "p_values_one_sided_mwu": tests}
    (OUT / "results.json").write_text(json.dumps(results, indent=1, default=float))
    np.savez_compressed(OUT / "runs.npz", **{f"seed{s}_{k}": v for s, lg in logs.items()
                                             for k, v in lg.items()})
    for k, p in tests.items():
        print(f"{k:36s} p = {p:.4g}")


if __name__ == "__main__":
    main()
