"""Re-run node perturbation (Learner 2', test seed 3) with real and shuffled reward and save the
final link gains, which run_learner2.py did not store for the shuffled arm. Used by the video.
Same construction, seeds and reward pairing as run_learner2.py (shuffled seed 3 uses seed 4's reward).
Usage: python3 experiments/link_learning/rerun_seed3_gains.py   (~3 min)
"""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.link_learning import ThreeFactorTriplet, run_learning, transfer_success  # noqa: E402

KW = dict(mode="perturb", eta=0.1, sigma_xi=0.05)


def make(s):
    t = ThreeFactorTriplet(s, **KW)
    t.g = np.random.default_rng(s + 555).uniform(-0.3, 0.3, 6)
    return t


def ev(t, s):
    t.learning = False
    v = transfer_success(t, 9000 + s)
    t.learning = True
    return v


s = 3
start = make(s)
before = ev(start, s)
real = make(s)
run_learning(real, s, minutes=240.0)
r4 = run_learning(make(4), 4, minutes=240.0)["r"]
shuf = make(s)
run_learning(shuf, s, minutes=240.0, reward_override=r4)
out = {"seed": s, "untrained": start.g.tolist(), "real": real.g.tolist(), "shuffled": shuf.g.tolist(),
       "transfer": {"untrained": before, "real": ev(real, s), "shuffled": ev(shuf, s)}}
(pathlib.Path(__file__).parent / "results" / "seed3_gains.json").write_text(json.dumps(out, indent=1))
print(out)
