"""Pilot node perturbation on Ag2S (wirings 100-103 only). Usage: pilot.py ETA SIGMA"""
import sys, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.kick import Ag2SAgent  # noqa: E402
from rc_lab.agents.link_learning import NodePerturbation, run_learning, transfer_success  # noqa: E402

eta, sig = float(sys.argv[1]), float(sys.argv[2])
for s in (100, 101, 102, 103):
    w = NodePerturbation(Ag2SAgent(seed=s, loop_gain=1.0, sensor_gain=3.0, v_max=0.1, link_mode="soft"), eta=eta, sigma_xi=sig, g_min=0, g_max=8, seed=s); w.g = np.full(6, 4.0)
    w.learning = False; b = transfer_success(w, 9000 + s, n=20); w.learning = True
    out = run_learning(w, s, minutes=240)
    w.learning = False; a = transfer_success(w, 9000 + s, n=20)
    m = out["meals"]
    q = [int(((m >= i * 3600) & (m < (i + 1) * 3600)).sum()) for i in range(4)]
    print(f"eta {eta} sigma {sig} wiring {s}: before {b:.2f} after {a:.2f} meals/h {q} gains {np.round(w.g, 2)}", flush=True)
