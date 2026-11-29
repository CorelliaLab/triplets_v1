"""Fingerprint measurements over many independent baselines, so they describe the wiring, not one input.

Usage: multi_base.py WIRINGS TAG   (TAG = untrained | learned)  -> results/mb_w{s}_{TAG}.pkl
Per baseline seed: FIM (per window), forgetting for both kicks, resolution maps, warm bridge state.
"""
import pathlib, sys, pickle
import numpy as np
import fp

R = pathlib.Path(__file__).parent / "results"
ROOT = pathlib.Path(__file__).resolve().parents[2]
SEEDS = range(3000, 3008)
BR = (0.0, 8.0, 16.0, 24.0)


def learned(s):
    p = ROOT / "experiments" / ("ag2s_confirm" if s >= 8 else "ag2s_lowv") / "results" / f"w{s}_real.npz"
    return np.load(p)["g_final"]


tag = sys.argv[2]
for s in [int(x) for x in sys.argv[1].split(",")]:
    g = None if tag == "untrained" else learned(s)
    per = []
    for b in SEEDS:
        base = fp.baseline(seed=b)
        W, _ = fp.warm_state(s, g, base)
        L = np.concatenate([n._L for n in W.nets]) / 1.53e-9
        F = fp.fim(W, base, s)
        fg = {k: fp.forgetting(W, base, kick=k, t_branch=BR) for k in fp.KICKS}
        dc, dd = fp.resolution_maps(fp.resolution(W, base))
        per.append({"base": b, "warm_full": float(np.mean(L >= 0.999)), "warm_meanL": float(L.mean()),
                    "fim_e": F["electrodes"], "fim_m": F["motors"],
                    "forget": {k: {"t": v["t"], "sep": np.array([x["sep"] for x in v["branches"]]),
                                   "dl": np.array([x["dl"] for x in v["branches"]]),
                                   "summary": fp.forgetting_summary(v)} for k, v in fg.items()},
                    "res_c": dc, "res_d": dd})
    pickle.dump({"seed": s, "tag": tag, "gains": g, "per": per}, open(R / f"mb_w{s}_{tag}.pkl", "wb"))
    print(s, tag, flush=True)
