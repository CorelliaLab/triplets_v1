"""Fingerprint every wiring (untrained gains 4; learned gains too where they exist). Usage: run.py WIRINGS"""
import pathlib, sys, pickle
import numpy as np
import fp
R = pathlib.Path(__file__).parent / "results"
ROOT = pathlib.Path(__file__).resolve().parents[2]


def learned(s):
    p = ROOT / "experiments" / ("ag2s_confirm" if s >= 8 else "ag2s_lowv") / "results" / f"w{s}_real.npz"
    return np.load(p)["g_final"] if p.exists() else None


BR = tuple(np.arange(0, 26, 5.0))
for s in [int(x) for x in sys.argv[1].split(",")]:
    for tag, g in (("untrained", None), ("learned", learned(s))):
        if tag == "learned" and g is None:
            continue
        W, base = fp.warm_state(s, g)
        L = np.concatenate([n._L for n in W.nets]) / 1.53e-9
        F = fp.fim(W, base, s)
        out = {"seed": s, "tag": tag, "gains": None if g is None else np.asarray(g),
               "warm_full": float(np.mean(L >= 0.999)), "warm_meanL": float(L.mean()),
               "fim_e": F["electrodes"], "fim_m": F["motors"],
               "forget": {k: fp.forgetting(W, base, kick=k, t_branch=BR) for k in fp.KICKS},
               "res": fp.resolution(W, base)}
        X, meta = fp.skin(W, base)
        out["skin"], out["skin_meta"] = X, meta
        pickle.dump(out, open(R / f"fp_w{s}_{tag}.pkl", "wb"))
        print(s, tag, "done", flush=True)
