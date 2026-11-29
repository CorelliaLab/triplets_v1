"""Check the Ag2S loop-gain storage result: longer silence, other wirings, which states.

    python experiments/kick_test/verify_ag2s.py
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.kick import Ag2STriplet, kick_test  # noqa: E402

for seed in (3, 4, 5, 6):
    for g in (3.0, 4.0, 6.0):
        r = kick_test(lambda: Ag2STriplet(seed=seed, loop_gain=g), 0.5, t_silence=300.0, sample_every=100)
        b, w, n = r["between"], r["within"], r["norm"]
        fs = r["final_states"]
        names = sorted({k[0] for k in fs})
        cent = {h: np.mean([fs[(h, i)] for i in range(4)], 0) for h in names}
        # group histories whose centroids are within 2x the mean within-history spread
        tol = max(2 * w[-1], 1e-6)
        groups = []
        for h in names:
            for gr in groups:
                if np.linalg.norm(cent[h] - cent[gr[0]]) < tol:
                    gr.append(h); break
            else:
                groups.append([h])
        print(f"wiring {seed} gain {g:g}: after 60 s between/within {b[3]:.2f}/{w[3]:.2f}; after 300 s "
              f"{b[-1]:.2f}/{w[-1]:.2f} (index {b[-1]/max(w[-1],1e-12):.1f}), state size {n[-1]:.1f} | "
              f"distinct end states: {len(groups)} -> {groups}", flush=True)
