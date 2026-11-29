"""Step 1: capacity search for Ag2S foragers (selection by us). See PREREGISTRATION.md.

    python experiments/ag2s_agent/search.py
"""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents import run_trial  # noqa: E402
from rc_lab.agents.kick import Ag2SAgent  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
rng = np.random.default_rng(2026)
configs = [{"seed": s, "loop_gain": float(rng.choice([1, 2, 3, 4, 6])), "sensor_gain": float(rng.choice([1, 3]))}
           for s in range(40)]


def score(cfg, n, trial_seed):
    a = Ag2SAgent(**cfg)
    r = np.random.default_rng(trial_seed)
    return float(np.mean([run_trial(a, r)[0] for _ in range(n)]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for c in configs:
        c["score8"] = score(c, 8, 5000 + c["seed"])
        print(f"seed {c['seed']:2d} gain {c['loop_gain']:g} k {c['sensor_gain']:g}: {c['score8']:.2f}", flush=True)
    top = sorted(configs, key=lambda c: -c["score8"])[:3]
    for c in top:
        c["score40_fresh"] = score({k: c[k] for k in ("seed", "loop_gain", "sensor_gain")}, 40, 9000 + c["seed"])
        print(f"TOP seed {c['seed']} gain {c['loop_gain']:g} k {c['sensor_gain']:g}: "
              f"selection {c['score8']:.2f} -> fresh {c['score40_fresh']:.2f}", flush=True)
    (OUT / "search.json").write_text(json.dumps({"configs": configs, "top": top}, indent=1))


if __name__ == "__main__":
    main()
