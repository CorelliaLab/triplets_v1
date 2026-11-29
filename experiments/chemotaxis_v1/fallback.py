"""Pre-registered fallback (descriptive): v0 search-picked configs on the five-food task.

    python experiments/chemotaxis_v1/fallback.py
"""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents import Triplet, Braitenberg, run_multifood, joint_radius  # noqa: E402

PICKS = {0: 38, 1: 39, 2: 19}
LAYOUTS = range(100, 130)


def picked(seed, draw):
    r = np.random.default_rng(seed + 99)
    t = Triplet(seed, plastic=False)
    t.g = [r.uniform(-1, 1, 6) * 0.3 for _ in range(40)][draw]
    return t


def table(make, wipe=False):
    D = [[] for _ in range(5)]
    eaten = []
    for L in LAYOUTS:
        out = run_multifood(make(), L, wipe=wipe)
        eaten.append(out["n_eaten"])
        for k, s in enumerate(out["segments"]):
            D[k].append(s["directness"])
    return eaten, D


def fmt(D):
    return "  ".join(f"#{k+1}: {np.mean(d):.2f} (n={len(d)})" if d else f"#{k+1}: -" for k, d in enumerate(D))


res = {}
for s, d in PICKS.items():
    t = picked(s, d)
    print(f"seed {s} draw {d}: joint radius {joint_radius(t):.2f}")
    for arm in ("keep", "wipe"):
        eaten, D = table(lambda: picked(s, d), wipe=(arm == "wipe"))
        print(f"   {arm}: eaten mean {np.mean(eaten):.1f}, all-5 in {sum(e == 5 for e in eaten)}/30 | mean directness by find  {fmt(D)}")
        res[f"seed{s}_{arm}"] = {"eaten": eaten, "directness": D}
eaten, D = table(Braitenberg)
print(f"braitenberg: eaten mean {np.mean(eaten):.1f} | {fmt(D)}")
res["braitenberg"] = {"eaten": eaten, "directness": D}
(pathlib.Path(__file__).parent / "results" / "fallback.json").write_text(json.dumps(res, default=float))
