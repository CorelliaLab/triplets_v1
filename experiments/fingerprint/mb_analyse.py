"""Reliability (split-half across baselines) and validity (vs. task outcome) of multi-baseline features.

Usage: mb_analyse.py [TAG]  -> results/mb_features_{TAG}.json, prints tables.
"""
import json, pathlib, pickle, sys
import numpy as np
from scipy.stats import spearmanr
import fp

R = pathlib.Path(__file__).parent / "results"
TAG = sys.argv[1] if len(sys.argv) > 1 else "untrained"


def per_base_features(p):
    f = {"warm_full": p["warm_full"], "warm_meanL": p["warm_meanL"]}
    for i, a in enumerate(fp.ATTRS):
        f[f"fim_m_{a}"] = np.log10(np.mean(p["fim_m"][:, i, i]) + 1e-6)
        f[f"fim_e_{a}"] = np.log10(np.mean(p["fim_e"][:, i, i]) + 1e-6)
    for k, v in p["forget"].items():
        S = v["summary"]
        end = np.array([x["end_kick"] for x in S]); late = np.array([x["late_sep"] for x in S])
        f[f"{k}_end"] = np.log10(np.mean(end) + 1e-3)
        f[f"{k}_late"] = np.log10(np.mean(late) + 1e-3)
        f[f"{k}_keep"] = np.mean(late) / (np.mean(end) + 1e-9)          # fraction of the kick still there
        f[f"{k}_late_bridge"] = float(np.mean([x["late_bridge"] for x in S]))
    f["res_common"] = np.log10(np.mean(p["res_c"])); f["res_diff"] = np.log10(np.mean(p["res_d"]))
    f["res_diff_vs_common"] = f["res_diff"] - f["res_common"]
    return f


def outcome():
    a = {int(k): v for k, v in json.load(open(R / "outcomes_w0_7.json")).items()}
    for s in range(8, 16):
        a[s] = float(np.load(R.parents[1] / "ag2s_confirm/results" / f"w{s}_real.npz")["warm_untrained"])
    b = {**json.load(open(R / "retest_a.json")), **json.load(open(R / "retest_b.json"))}
    return np.array([(a[s] + b[str(s)]) / 2 for s in range(16)])   # 80 trials each


if __name__ == "__main__":
    D = [pickle.load(open(R / f"mb_w{s}_{TAG}.pkl", "rb")) for s in range(16)]
    pf = [[per_base_features(p) for p in d["per"]] for d in D]
    keys = list(pf[0][0])
    M = np.array([[[x[k] for k in keys] for x in w] for w in pf])     # (wiring, baseline, feature)
    y = outcome()
    nb = M.shape[1]
    h1, h2 = M[:, : nb // 2].mean(1), M[:, nb // 2:].mean(1)
    rows = []
    print(f"{'feature':26s} {'split-half r':>12s} {'reliab (SB)':>11s} {'rho vs success':>15s} {'p':>6s}")
    for j, k in enumerate(keys):
        r = spearmanr(h1[:, j], h2[:, j])[0]
        sb = 2 * r / (1 + r) if r > -1 else np.nan
        rho, p = spearmanr(M[:, :, j].mean(1), y)
        rows.append({"feature": k, "split_half": r, "reliability": sb, "rho": rho, "p": p})
        print(f"{k:26s} {r:12.2f} {sb:11.2f} {rho:15.2f} {p:6.3f}")
    # identification from the whole feature vector (z-scored across wirings), half vs half
    Z = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-12)
    a, b = Z(h1), Z(h2)
    C = np.array([[np.corrcoef(a[i], b[j])[0, 1] for j in range(16)] for i in range(16)])
    acc = int(np.sum(np.argmax(C, 1) == np.arange(16)))
    print(f"identification from feature vector, half vs half: {acc}/16 (chance 1)")
    json.dump({"keys": keys, "M": M.tolist(), "y": y.tolist(), "rows": rows, "ident": acc, "C": C.tolist()},
              open(R / f"mb_features_{TAG}.json", "w"))
