"""Kick test across ESN and Ag2S triplets. See PREDICTIONS.md.

    python experiments/kick_test/run.py
"""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents import Triplet, set_joint_radius  # noqa: E402
from rc_lab.agents.kick import Ag2STriplet, ESNTripletKick, kick_test  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"


def forager():
    r = np.random.default_rng(2 + 99)
    t = Triplet(2, plastic=False)
    t.g = [r.uniform(-1, 1, 6) * 0.3 for _ in range(40)][19]
    return t


def esn_radius2():
    t = Triplet(2, plastic=False)
    set_joint_radius(t, 2.0)
    return t


def esn_slow():
    t = Triplet(2, plastic=False, leaks=(0.05, 0.03, 0.03))
    t.g = t.g * 0.0
    return t


SYSTEMS = {
    "ESN forager (joint radius 1.37)": (lambda: ESNTripletKick(forager()), 0.3),
    "ESN joint radius 2.0": (lambda: ESNTripletKick(esn_radius2()), 0.3),
    "ESN uncoupled, leak x0.1": (lambda: ESNTripletKick(esn_slow()), 0.3),
}
for g in (0.5, 1.0, 2.0, 4.0):
    SYSTEMS[f"Ag2S loop gain {g:g}"] = (lambda g=g: Ag2STriplet(seed=3, loop_gain=g), 0.5)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, (make, amp) in SYSTEMS.items():
        r = kick_test(make, amp)
        b, w, n = r["between"], r["within"], r["norm"]
        idx = b[-1] / max(w[-1], 1e-12)
        res[name] = {"t": r["t"].tolist(), "between": b.tolist(), "within": w.tolist(), "norm": n.tolist()}
        print(f"{name:34s} end of kick: between {b[0]:.3f} within {w[0]:.3f} | after 60 s silence: "
              f"between {b[-1]:.2e} within {w[-1]:.2e} state size {n[-1]:.2e} | index {idx:.2f}", flush=True)
    (OUT / "kick.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
