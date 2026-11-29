"""Tests and storage check for low-voltage Ag2S link learning (after run.py real + shuffled, wirings 0-7)."""
import json, pathlib, sys
import numpy as np
from scipy.stats import wilcoxon
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.kick import Ag2STriplet, kick_test  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
W = range(8)
R = {s: dict(np.load(OUT / f"w{s}_real.npz")) for s in W}
S = {s: dict(np.load(OUT / f"w{s}_shuffled.npz")) for s in W}
b = np.array([float(R[s]["before"]) for s in W]); a = np.array([float(R[s]["after"]) for s in W])
sh = np.array([float(S[s]["after"]) for s in W])
p1 = float(wilcoxon(a, b, alternative="greater").pvalue) if np.any(a - b) else 1.0
p2 = float(wilcoxon(a - b, sh - b, alternative="greater").pvalue) if np.any(a - sh) else 1.0
res = {"before": b.tolist(), "after": a.tolist(), "after_shuffled": sh.tolist(), "p_H1": p1, "p_H2": p2,
       "n_ge_070": int((a >= 0.7).sum())}
print(f"transfer: before {b.mean():.3f} after {a.mean():.3f} shuffled {sh.mean():.3f} | H1 p {p1:.4f} | H2 p {p2:.4f} | "
      f"wirings >= 0.70: {(a >= 0.7).sum()}/8")
for s in W:
    print(f"  wiring {s}: {b[s]:.2f} -> real {a[s]:.2f} | shuffled {sh[s]:.2f} | frozen-life meals "
          f"{list(R[s]['fz_before'])} -> {list(R[s]['fz_after'])} | meals/h {list(R[s]['mph'])} | gains {np.round(R[s]['g_final'], 2)}")
G = np.array([R[s]["g_final"] for s in W])
names = ["A←B", "A←C", "B←A", "B←C", "C←A", "C←B"]
print("mean learned gain per link (start 4):", {n: round(float(v), 2) for n, v in zip(names, G.mean(0))})


def kick_index(s, g):
    def make():
        t = Ag2STriplet(seed=s, loop_gain=1.0, v_max=0.1, link_mode="soft")
        t.link_gains = np.asarray(g, float).copy()
        return t
    r = kick_test(make, 0.05)
    return float(r["between"][-1] / max(r["within"][-1], 1e-12))


res["kick_start"] = [kick_index(s, np.full(6, 4.0)) for s in W]
res["kick_learned"] = [kick_index(s, G[s]) for s in W]
print("memory index start -> learned:", [f"{x:.1f}->{y:.1f}" for x, y in zip(res["kick_start"], res["kick_learned"])])
res["gains_final"] = G.tolist()
(OUT / "analysis.json").write_text(json.dumps(res, indent=1))
