"""Chance level: same v2 agents and trials, sensors blinded (always see zero gradient). Usage: blind_control.py WIRINGS"""
import json, pathlib, sys
import numpy as np
import fp, dyno
from rc_lab.agents.kick import Ag2SAgent
from rc_lab.agents.link_learning import warm_transfer
R = pathlib.Path(__file__).parent / "results" / "v2"


class Blind(Ag2SAgent):
    def act(self, obs, energy, dt):
        o = np.array(obs, float); o[:2] = 0.0
        return super().act(o, energy, dt)


for s in [int(x) for x in sys.argv[1].split(",")]:
    a = Blind(seed=s, loop_gain=1.0, sensor_gain=6.0, v_max=0.1, link_mode="soft", **fp.V2); a.g = np.full(6, 4.0)
    out = {"seed": s, "blind_success": warm_transfer(a, 9000 + s, n=40, warm=True, body_kw=dyno.BODY)}
    json.dump(out, open(R / f"blind_w{s}.json", "w")); print(out, flush=True)
