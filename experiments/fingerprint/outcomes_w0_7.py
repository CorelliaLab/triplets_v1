"""Untrained warm transfer for wirings 0-7 at the confirmatory settings, so all 16 wirings share one outcome."""
import pathlib, sys, json
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.kick import Ag2SAgent
from rc_lab.agents.link_learning import warm_transfer
BODY = {"v_base": 0.5, "v_max": 1.2}
out = {}
for s in range(8):
    a = Ag2SAgent(seed=s, loop_gain=1.0, sensor_gain=6.0, v_max=0.1, link_mode="soft")
    a.g = np.full(6, 4.0)
    out[s] = warm_transfer(a, 9000 + s, n=40, warm=True, body_kw=BODY)
    print(s, out[s], flush=True)
json.dump(out, open(pathlib.Path(__file__).parent / "results" / "outcomes_w0_7.json", "w"))
