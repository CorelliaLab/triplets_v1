"""Learner 1 on test seeds 0-7. See PREREGISTRATION.md (change log).

    python experiments/link_learning/run_learner1.py
"""
import json, pathlib, sys
import numpy as np
from scipy.stats import wilcoxon
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents import Triplet  # noqa: E402
from rc_lab.agents.link_learning import elitist_train, transfer_success  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
OUT.mkdir(parents=True, exist_ok=True)
res = {"before": [], "after": [], "hist": [], "g_before": [], "g_after": []}
for s in range(8):
    t = Triplet(s, plastic=False)
    t.g = np.random.default_rng(s + 555).uniform(-0.3, 0.3, 6)
    res["g_before"].append(t.g.tolist())
    res["before"].append(transfer_success(t, 9000 + s))
    res["hist"].append(elitist_train(t, seed=s).tolist())
    res["g_after"].append(t.g.tolist())
    res["after"].append(transfer_success(t, 9000 + s))
    print(f"seed {s}: before {res['before'][-1]:.2f} after {res['after'][-1]:.2f}", flush=True)
b, a = np.array(res["before"]), np.array(res["after"])
res["p_H1"] = float(wilcoxon(a, b, alternative="greater").pvalue)
res["median_after"] = float(np.median(a))
print(f"H1 p = {res['p_H1']:.4f}; median after {res['median_after']:.2f} (H1b bar 0.5)")
(OUT / "learner1.json").write_text(json.dumps(res, indent=1))
