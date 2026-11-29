"""Scalar features from the fingerprint pickles, plus outcomes. Usage: features.py  -> results/features.json"""
import json, pathlib, pickle
import numpy as np
import fp

R = pathlib.Path(__file__).parent / "results"
ROOT = pathlib.Path(__file__).resolve().parents[2]


def outcomes():
    o = {int(k): {"untrained": v} for k, v in json.load(open(R / "outcomes_w0_7.json")).items()}
    for s in range(8, 16):
        z = np.load(ROOT / "experiments/ag2s_confirm/results" / f"w{s}_real.npz")
        zs = np.load(ROOT / "experiments/ag2s_confirm/results" / f"w{s}_shuffled.npz")
        o[s] = {"untrained": float(z["warm_untrained"]), "real": float(z["warm"]), "shuffled": float(zs["warm"])}
    return o


def load(s, tag="untrained"):
    p = R / f"fp_w{s}_{tag}.pkl"
    return pickle.load(open(p, "rb")) if p.exists() else None


def feats(d):
    f = {"warm_full": d["warm_full"], "warm_meanL": d["warm_meanL"]}
    Fm = d["fim_m"]
    for i, a in enumerate(fp.ATTRS):
        f[f"fim_m_{a}"] = float(np.log10(np.median(Fm[:, i, i]) + 1e-9))
    f["fim_m_diff_vs_common"] = f["fim_m_diff"] - f["fim_m_common"]
    for k, fg in d["forget"].items():
        S = fp.forgetting_summary(fg)
        late = np.array([x["late_sep"] for x in S]); end = np.array([x["end_kick"] for x in S])
        ok = end > 0.5                                   # branches where the kick registered at all
        f[f"{k}_holds"] = float(np.mean(late[ok] > 1)) if ok.any() else np.nan
        f[f"{k}_late"] = float(np.log10(np.median(late[ok]) + 1e-3)) if ok.any() else np.nan
        f[f"{k}_grows"] = float(np.mean(late[ok] > end[ok])) if ok.any() else np.nan
        f[f"{k}_late_bridge"] = float(np.median([x["late_bridge"] for x in S]))
    dc, dd = fp.resolution_maps(d["res"])
    f["res_common"] = float(np.log10(np.median(dc))); f["res_diff"] = float(np.log10(np.median(dd)))
    f["blind_diff"] = float(np.mean(dd < 1)); f["blind_common"] = float(np.mean(dc < 1))
    D = fp.pdist(d["skin"])
    f["skin_span"] = float(np.log10(np.median(D[np.triu_indices(len(D), 1)]) / fp.SIG_OBS))
    _, w = fp.diffusion_map(D, k=10)
    f["skin_dim"] = float((w[1:].sum() ** 2) / (w[1:] ** 2).sum())   # participation ratio of the spectrum
    return f


if __name__ == "__main__":
    O = outcomes()
    out = {}
    for s in range(16):
        for tag in ("untrained", "learned"):
            d = load(s, tag)
            if d is not None:
                out[f"{s}_{tag}"] = {"seed": s, "tag": tag, **feats(d), **{f"out_{k}": v for k, v in O[s].items()}}
    json.dump(out, open(R / "features.json", "w"), indent=1)
    from scipy.stats import spearmanr
    U = [v for v in out.values() if v["tag"] == "untrained"]
    y = np.array([v["out_untrained"] for v in U])
    print(f"n = {len(U)} wirings; Spearman rho with untrained warm success:")
    for k in U[0]:
        if k.startswith("out_") or k in ("seed", "tag"):
            continue
        x = np.array([v[k] for v in U], float)
        m = np.isfinite(x)
        r, p = spearmanr(x[m], y[m])
        print(f"  {k:28s} rho {r:+.2f}  p {p:.3f}")
