"""Tests, storage check and trajectory figures for the confirmatory run (wirings 8-15)."""
import json, pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "ag2s_links"))
from plot_trajectories import panel, PAIRS, MUTED  # noqa: E402
from rc_lab.agents.kick import Ag2SAgent, Ag2STriplet, kick_test  # noqa: E402
from rc_lab.agents.link_learning import warm_trial  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
BODY = {"v_base": 0.5, "v_max": 1.2}
W = list(range(8, 16))
R = {s: dict(np.load(OUT / f"w{s}_real.npz")) for s in W}
S = {s: dict(np.load(OUT / f"w{s}_shuffled.npz")) for s in W}
res = {}
for mode in ("warm", "cold"):
    u = np.array([float(R[s][f"{mode}_untrained"]) for s in W])
    r = np.array([float(R[s][mode]) for s in W])
    sh = np.array([float(S[s][mode]) for s in W])
    p1 = float(wilcoxon(r, u, alternative="greater").pvalue) if np.any(r - u) else 1.0
    p2 = float(wilcoxon(r, sh, alternative="greater").pvalue) if np.any(r - sh) else 1.0
    res[mode] = {"untrained": u.tolist(), "real": r.tolist(), "shuffled": sh.tolist(), "p_real_gt_untrained": p1,
                 "p_real_gt_shuffled": p2, "n_ge_070": int((r >= 0.7).sum())}
    print(f"{mode.upper()}: untrained {u.mean():.3f} | real {r.mean():.3f} | shuffled {sh.mean():.3f} | "
          f"p(real>untrained) {p1:.4f} | p(real>shuffled) {p2:.4f} | wirings >= 0.70: {(r >= 0.7).sum()}/8")
    for i, s in enumerate(W):
        print(f"   wiring {s}: untrained {u[i]:.2f}  real {r[i]:.2f}  shuffled {sh[i]:.2f}")


def kick_index(s, g):
    def make():
        t = Ag2STriplet(seed=s, loop_gain=1.0, v_max=0.1, link_mode="soft")
        t.link_gains = np.asarray(g, float).copy()
        return t
    k = kick_test(make, 0.05)
    return float(k["between"][-1] / max(k["within"][-1], 1e-12))


res["kick_untrained"] = [kick_index(s, np.full(6, 4.0)) for s in W]
res["kick_real"] = [kick_index(s, R[s]["g_final"]) for s in W]
print("memory index untrained -> learned:", [f"{a:.1f}->{b:.1f}" for a, b in zip(res["kick_untrained"], res["kick_real"])])
(OUT / "analysis.json").write_text(json.dumps(res, indent=1))


def agent(s, g):
    a = Ag2SAgent(seed=s, loop_gain=1.0, sensor_gain=6.0, v_max=0.1, link_mode="soft")
    a.g = g
    return a


order = sorted(W, key=lambda s: -float(R[s]["warm"]))
for s in order[:2] + order[-1:]:
    fig, axes = plt.subplots(3, 4, figsize=(13, 10.4))
    rows = (("untrained gains", np.full(6, 4.0)), ("learned, real reward", R[s]["g_final"]),
            ("learned, SHUFFLED reward", S[s]["g_final"]))
    for row, (label, g) in enumerate(rows):
        rng = np.random.default_rng(2026)
        for k in range(4):
            panel(axes[row, k], *warm_trial(agent(s, g), rng, warm=True, body_kw=BODY, record=True), k)
        fig.text(0.03, (0.655, 0.36, 0.065)[row], f"{label}:   " + "   ".join(f"{n} {v:.2f}" for n, v in zip(PAIRS, g)),
                 fontsize=9, color=MUTED)
    fig.suptitle(f"Confirmatory run, wiring {s} (fresh): warm-start trials, sensor gain 6, wheel speed ×2",
                 x=0.03, ha="left", fontsize=12.5)
    fig.text(0.03, 0.01, f"Same four trials in every row. Warm transfer over 40 trials: untrained "
             f"{float(R[s]['warm_untrained']):.2f}, real {float(R[s]['warm']):.2f}, shuffled {float(S[s]['warm']):.2f}. "
             "Soft link cap 0.1 V.", fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.93, bottom=0.09, hspace=0.38, wspace=0.08)
    fig.savefig(OUT / f"traj_w{s}.png", dpi=120)
    plt.close(fig)
