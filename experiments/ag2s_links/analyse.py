"""Tests, storage check, noise arm and desync side test for Ag2S link learning.

    python experiments/ag2s_links/analyse.py      (after run.py real + shuffled for wirings 0-7)
"""
import json, pathlib, sys
import numpy as np
from scipy.stats import wilcoxon
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.kick import Ag2SAgent, Ag2STriplet, kick_test  # noqa: E402
from rc_lab.agents.link_learning import ThreeFactorTriplet, run_learning, transfer_success  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
W = range(8)
R = {s: dict(np.load(OUT / f"w{s}_real.npz")) for s in W}
S = {s: dict(np.load(OUT / f"w{s}_shuffled.npz")) for s in W}
res = {}

b = np.array([float(R[s]["before"]) for s in W])
a = np.array([float(R[s]["after"]) for s in W])
sh = np.array([float(S[s]["after"]) for s in W])
p1 = float(wilcoxon(a, b, alternative="greater").pvalue) if np.any(a - b) else 1.0
p2 = float(wilcoxon(a - b, sh - b, alternative="greater").pvalue) if np.any(a - sh) else 1.0
res.update(before=b.tolist(), after=a.tolist(), after_shuffled=sh.tolist(), p_H1=p1, p_H2=p2)
print(f"transfer: before {b.mean():.3f} after {a.mean():.3f} shuffled {sh.mean():.3f} | H1 p {p1:.3f} | H2 p {p2:.3f}")
fz_b = [float(np.mean(R[s]["fz_before"])) for s in W]
fz_a = [float(np.mean(R[s]["fz_after"])) for s in W]
fz_sh = [float(np.mean(S[s]["fz_after"])) for s in W]
mph_r = np.array([R[s]["mph"] for s in W]); mph_s = np.array([S[s]["mph"] for s in W])
res.update(frozen_before=fz_b, frozen_after=fz_a, frozen_after_shuffled=fz_sh,
           mph_real=mph_r.tolist(), mph_shuffled=mph_s.tolist())
print(f"frozen-life meals/h: before {np.mean(fz_b):.1f} after {np.mean(fz_a):.1f} shuffled {np.mean(fz_sh):.1f}")
print(f"meals/h during life (median by hour): real {np.median(mph_r, 0)} shuffled {np.median(mph_s, 0)}")

# learned gain pattern
G = np.array([R[s]["g_final"] for s in W])
names = ["A←B", "A←C", "B←A", "B←C", "C←A", "C←B"]
res["gains_final"] = G.tolist()
print("mean learned gain per link (start 4):", {n: round(float(v), 2) for n, v in zip(names, G.mean(0))})


# storage check (kick test) at start vs learned gains
def kick_index(s, g):
    def make():
        t = Ag2STriplet(seed=s, loop_gain=1.0)
        t.link_gains = np.asarray(g, float).copy()
        return t
    r = kick_test(make, 0.5)
    return float(r["between"][-1] / max(r["within"][-1], 1e-12)), float(r["norm"][-1])


res["kick_start"], res["kick_learned"] = [], []
for s in W:
    k0, k1 = kick_index(s, np.full(6, 4.0)), kick_index(s, G[s])
    res["kick_start"].append(k0); res["kick_learned"].append(k1)
    print(f"wiring {s}: memory index start {k0[0]:.1f} (state {k0[1]:.1f}) -> learned {k1[0]:.1f} (state {k1[1]:.1f}); "
          f"transfer {b[s]:.2f} -> {a[s]:.2f}", flush=True)

# noise arm (exploratory)
res["noise"] = {}
for sig in (0.0, 0.02, 0.1):
    v = []
    for s in W:
        ag = Ag2SAgent(seed=s, loop_gain=4.0, sensor_gain=3.0)
        ag.tri.input_noise = sig
        v.append(transfer_success(ag, 9000 + s))
    res["noise"][str(sig)] = v
    print(f"input noise {sig} V, gains 4, no learning: mean transfer {np.mean(v):.3f}", flush=True)

# desync side test (exploratory, ESN pilot seeds only)
res["desync"] = []
for s in (100, 101, 102, 103):
    t = ThreeFactorTriplet(s, mode="sync", eta=-0.01, tau_e=2.0)
    t.g = np.random.default_rng(s + 555).uniform(-0.3, 0.3, 6)
    t.learning = False; bb = transfer_success(t, 9000 + s, n=20); t.learning = True
    run_learning(t, s, minutes=240)
    t.learning = False; aa = transfer_success(t, 9000 + s, n=20)
    res["desync"].append([bb, aa])
    print(f"ESN desync rule (eta -0.01) pilot seed {s}: {bb:.2f} -> {aa:.2f}", flush=True)
(OUT / "analysis.json").write_text(json.dumps(res, indent=1))
