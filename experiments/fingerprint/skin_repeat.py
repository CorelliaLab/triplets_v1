"""Skins on a second, independent baseline (seed 2027) for identifiability. Usage: skin_repeat.py WIRINGS"""
import pathlib, sys, pickle
import numpy as np
import fp
R = pathlib.Path(__file__).parent / "results"
for s in [int(x) for x in sys.argv[1].split(",")]:
    base = fp.baseline(seed=2027)
    W, _ = fp.warm_state(s, None, base)
    X, meta = fp.skin(W, base)
    pickle.dump({"skin": X, "meta": meta}, open(R / f"skin2_w{s}.pkl", "wb"))
    print(s, flush=True)
