import numpy as np, sys
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parents[2].as_posix())
from rc_lab.agents import make_controller, run_trial, Triplet, World, Body
from rc_lab.agents.chemotaxis import run_lifetime
# 1) what does the frozen triplet do? motor stats + sensor->turn correlation
def behav(c, seed, T=60, dt=0.05):
    rng=np.random.default_rng(seed); w=World(); b=Body()
    b.reset(np.array([5.,5.]), rng.uniform(0,2*np.pi)); c.reset_state(); w.place_food(b.pos,3.0,rng)
    S=[];M=[]
    for _ in range(int(T/dt)):
        o=b.observe(w,dt); mL,mR=c.act(o,1.0,dt); b.step(mL,mR,dt,w); S.append(o[0]-o[1]); M.append((mL,mR))
    M=np.array(M); S=np.array(S); turn=M[:,1]-M[:,0]
    return np.mean(np.abs(M)), np.std(turn), np.corrcoef(S[100:],turn[100:])[0,1], np.mean(np.abs(M)>0.95)
for s in range(5):
    c=make_controller("triplet_frozen",s); c.plastic=False
    print("seed",s,"mean|m| %.2f std(turn) %.2f corr(sensorDiff,turn) %.2f frac saturated %.2f"%behav(c,s))
