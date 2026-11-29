import numpy as np, sys
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parents[2].as_posix())
from rc_lab.agents import Triplet, run_trial, RandomWalk
for s in range(3):
    c=Triplet(s,plastic=False); r=np.random.default_rng(s+99)
    scores=[]; G=[]
    for k in range(40):
        g=r.uniform(-1,1,6)*0.3; c.g=g
        tr=np.random.default_rng(5000+k)
        scores.append(np.mean([run_trial(c,tr)[0] for _ in range(8)])); G.append(g)
    top=np.argsort(scores)[-3:]
    for k in top:
        c.g=G[k]; fresh=np.random.default_rng(777+s)
        f=np.mean([run_trial(c,fresh)[0] for _ in range(40)])
        print(f"seed {s} config {k}: selection {scores[k]:.2f} -> fresh 40 trials {f:.2f}")
rw=RandomWalk(0); fresh=np.random.default_rng(777)
print("random walk fresh:",np.mean([run_trial(rw,fresh)[0] for _ in range(40)]))
