"""Part A: linear memory curves of the coupled triplet (see PREDICTIONS.md).

    python experiments/chemotaxis_v2/memory_curves.py
"""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents import Triplet, joint_radius, set_joint_radius  # noqa: E402
from rc_lab.agents.memory import memory_curve  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
SEED, DRAW = 2, 19
BASE_LEAKS = (0.5, 0.3, 0.3)
LEAK_MULT = [1.0, 0.3, 0.1]
RADII = [None, 1.2, 1.4, 2.0]   # None = uncoupled


def make(leak_mult, radius):
    t = Triplet(SEED, plastic=False, leaks=tuple(l * leak_mult for l in BASE_LEAKS))
    if radius is None:
        t.g = t.g * 0.0
    else:
        set_joint_radius(t, radius)
    return t


def picked():
    r = np.random.default_rng(SEED + 99)
    t = Triplet(SEED, plastic=False)
    t.g = [r.uniform(-1, 1, 6) * 0.3 for _ in range(40)][DRAW]
    return t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for m in LEAK_MULT:
        for rad in RADII:
            t = make(m, rad)
            mc, tot, hor = memory_curve(t)
            key = f"leak x{m:g}, radius {'uncoupled' if rad is None else rad}"
            res[key] = {"mc": mc.tolist(), "total": tot, "horizon": hor, "radius": joint_radius(t)}
            print(f"{key:34s} joint radius {joint_radius(t):.2f}  total MC {tot:5.1f}  "
                  f"MC at 1 s {mc[19]:.3f}  5 s {mc[99]:.3f}  20 s {mc[399]:.3f}", flush=True)
    mc, tot, hor = memory_curve(picked())
    res["picked forager (seed 2, draw 19)"] = {"mc": mc.tolist(), "total": tot, "horizon": hor,
                                               "radius": joint_radius(picked())}
    print(f"picked forager: total MC {tot:.1f}  MC at 1 s {mc[19]:.3f}  5 s {mc[99]:.3f}  20 s {mc[399]:.3f}")
    (OUT / "memory_curves.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
