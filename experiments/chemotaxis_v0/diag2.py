import numpy as np, sys
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parents[2].as_posix())
from rc_lab.agents import Triplet, run_trial, World, Body
# input magnitudes: sensor channels vs coupling channels into A
c=Triplet(0,plastic=False); rng=np.random.default_rng(0); w=World(); b=Body()
b.reset(np.array([5.,5.]),0.3); w.place_food(b.pos,3.0,rng); sens=[];coup=[]
for _ in range(1000):
    o=b.observe(w,0.05); 
    sens.append(np.abs(o[:2]*c.sensor_gain).mean())
    coup.append(np.mean([np.abs(g*(c.M[(0,j)]@c.h[j])).mean() for g,(i,j) in zip(c.g,c.PAIRS) if i==0]))
    mL,mR=c.act(o,1.0,0.05); b.step(mL,mR,0.05,w)
print("mean |sensor input| %.3f   mean |coupling input into A| %.3f"%(np.mean(sens),np.mean(coup)))
# gain-space search: does ANY gain vector give chemotaxis? sample at several gain scales
for scale in [0.0, 0.1, 0.3, 1.5]:
    best=[]
    for s in range(3):
        c=Triplet(s,plastic=False); r=np.random.default_rng(s+99)
        res=[]
        for k in range(40):
            c.g = r.uniform(-1,1,6)*scale
            tr=np.random.default_rng(5000+k)
            res.append(np.mean([run_trial(c,tr,t_max=60)[0] for _ in range(8)]))
        best.append((max(res), np.mean(res)))
    print("gain scale",scale,"best/mean success per seed",[("%.2f/%.2f"%b) for b in best])
