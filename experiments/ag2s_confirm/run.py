"""Confirmatory run. Usage: run.py PHASE WIRINGS  (PHASE = real | shuffled). See PREREGISTRATION.md."""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.kick import Ag2SAgent  # noqa: E402
from rc_lab.agents.link_learning import NodePerturbation, run_learning, warm_transfer  # noqa: E402

OUT = pathlib.Path(__file__).parent / "results"
OUT.mkdir(parents=True, exist_ok=True)
BODY = {"v_base": 0.5, "v_max": 1.2}
phase, wirings = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]


def make(s):
    w = NodePerturbation(Ag2SAgent(seed=s, loop_gain=1.0, sensor_gain=6.0, v_max=0.1, link_mode="soft"),
                         eta=0.5, sigma_xi=0.3, g_min=0, g_max=8, seed=s)
    w.g = np.full(6, 4.0)
    return w


def evaluate(w, s):
    return warm_transfer(w, 9000 + s, warm=True, body_kw=BODY), warm_transfer(w, 9500 + s, warm=False, body_kw=BODY)


for s in wirings:
    w = make(s)
    extra = {}
    if phase == "real":
        extra["warm_untrained"], extra["cold_untrained"] = evaluate(w, s)
        override = None
    else:
        partner = 8 + ((s - 8 + 1) % 8)
        override = np.load(OUT / f"w{partner}_real.npz")["r"]
    w.learning = True
    out = run_learning(w, s, minutes=240.0, reward_override=override, body_kw=BODY)
    warm, cold = evaluate(w, s)
    m = out["meals"]
    mph = [int(((m >= i * 3600) & (m < (i + 1) * 3600)).sum()) for i in range(4)]
    np.savez(OUT / f"w{s}_{phase}.npz", r=out["r"], g_final=w.g, warm=warm, cold=cold, mph=mph, **extra)
    pre = f"untrained warm {extra['warm_untrained']:.2f} cold {extra['cold_untrained']:.2f} | " if extra else ""
    print(f"{phase} wiring {s}: {pre}learned warm {warm:.2f} cold {cold:.2f} | meals/h {mph} | gains {np.round(w.g, 2)}",
          flush=True)
