"""Learner 2 (local rules) on test seeds 0-7, with shuffled-reward controls. See PREREGISTRATION.md.

    python experiments/link_learning/run_learner2.py
"""
import json, pathlib, sys
import numpy as np
from scipy.stats import wilcoxon
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.link_learning import ThreeFactorTriplet, run_learning, transfer_success  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
MIN = 240.0
RULES = {"sync": dict(mode="sync", eta=0.01, tau_e=2.0), "perturb": dict(mode="perturb", eta=0.1, sigma_xi=0.05)}


def make(s, kw):
    t = ThreeFactorTriplet(s, **kw)
    t.g = np.random.default_rng(s + 555).uniform(-0.3, 0.3, 6)
    return t


def evaluate(t, s):
    t.learning = False
    v = transfer_success(t, 9000 + s)
    t.learning = True
    return v


res, p_main = {}, []
for name, kw in RULES.items():
    R = {"before": [], "after": [], "after_shuffled": [], "meals_per_hour": [], "meals_per_hour_shuffled": [],
         "g_traj": []}
    rseries = {}
    for s in range(8):
        t = make(s, kw)
        R["before"].append(evaluate(t, s))
        out = run_learning(t, s, minutes=MIN)
        rseries[s] = out["r"]
        R["after"].append(evaluate(t, s))
        m = out["meals"]
        R["meals_per_hour"].append([int(((m >= i * 3600) & (m < (i + 1) * 3600)).sum()) for i in range(4)])
        R["g_traj"].append(out["g"].tolist())
        print(f"{name} seed {s}: before {R['before'][-1]:.2f} after {R['after'][-1]:.2f} meals/h {R['meals_per_hour'][-1]}", flush=True)
    for s in range(8):
        t = make(s, kw)
        out = run_learning(t, s, minutes=MIN, reward_override=rseries[(s + 1) % 8])
        R["after_shuffled"].append(evaluate(t, s))
        m = out["meals"]
        R["meals_per_hour_shuffled"].append([int(((m >= i * 3600) & (m < (i + 1) * 3600)).sum()) for i in range(4)])
        print(f"{name} seed {s} SHUFFLED: after {R['after_shuffled'][-1]:.2f} meals/h {R['meals_per_hour_shuffled'][-1]}", flush=True)
    b, a, sh = (np.array(R[k]) for k in ("before", "after", "after_shuffled"))
    p1 = float(wilcoxon(a, b, alternative="greater").pvalue) if np.any(a - b) else 1.0
    p2 = float(wilcoxon(a - b, sh - b, alternative="greater").pvalue) if np.any(a - sh) else 1.0
    R["p_after_gt_before"], R["p_real_gt_shuffled"] = p1, p2
    p_main.append(max(p1, p2))  # a rule passes only if both hold
    res[name] = R
    print(f"{name}: mean before {b.mean():.2f} after {a.mean():.2f} shuffled {sh.mean():.2f} | "
          f"p(after>before) {p1:.4f}  p(real>shuffled) {p2:.4f}", flush=True)
order = np.argsort(p_main)
adj = {}
running = 0.0
for rank, i in enumerate(order):
    running = max(running, (len(p_main) - rank) * p_main[i])
    adj[list(RULES)[i]] = min(1.0, running)
res["holm"] = adj
print("Holm-adjusted (each rule = max of its two p-values):", adj)
(OUT / "learner2.json").write_text(json.dumps(res))
