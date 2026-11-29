import numpy as np, sys
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parents[2].as_posix())
from rc_lab.agents import Triplet, run_trial, World, Body
import rc_lab.agents.chemotaxis as ch
class Blind(Triplet):
    def act(self, obs, energy, dt):
        obs=obs.copy(); obs[:2]=0.0; return super().act(obs,energy,dt)
picks={0:38,1:39,2:19}
for s,k in picks.items():
    r=np.random.default_rng(s+99); G=[r.uniform(-1,1,6)*0.3 for _ in range(40)]
    for cls in (Triplet,Blind):
        c=cls(s,plastic=False); c.g=G[k]; fresh=np.random.default_rng(4242+s)
        out=[run_trial(c,fresh) for _ in range(40)]
        succ=np.mean([o[0] for o in out]); tt=np.median([o[1] for o in out if o[0]] or [np.nan])
        print(f"seed {s} {cls.__name__:8s} success {succ:.2f}  median time-to-food {tt:.1f}s")
