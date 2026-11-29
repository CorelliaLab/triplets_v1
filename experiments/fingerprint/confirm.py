"""Fresh wirings: the two pre-specified substrate features, the dyno, and success. Usage: confirm.py WIRINGS"""
import pathlib, sys, json, pickle
import numpy as np
import fp, dyno
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from rc_lab.agents.kick import Ag2SAgent
from rc_lab.agents.link_learning import warm_transfer
R = pathlib.Path(__file__).parent / "results"
for s in [int(x) for x in sys.argv[1].split(",")]:
    wf, lr = [], []
    for b in range(3000, 3008):
        base = fp.baseline(seed=b); W, _ = fp.warm_state(s, None, base)
        L = np.concatenate([n._L for n in W.nets]) / 1.53e-9; wf.append(np.mean(L >= 0.999))
        S = fp.forgetting_summary(fp.forgetting(W, base, kick="left_vs_right", t_branch=(0.0, 8.0, 16.0, 24.0), after_s=2.0))
        lr.append(np.mean([x["end_kick"] for x in S]))
    a = Ag2SAgent(seed=s, loop_gain=1.0, sensor_gain=6.0, v_max=0.1, link_mode="soft"); a.g = np.full(6, 4.0)
    rng = np.random.default_rng(77000 + s)
    g = [dyno.run(a, rng, 1.0) for _ in range(dyno.N)]
    eff = np.mean([r["drift"] for r in g]) / (np.mean([r["path"] for r in g]) / dyno.MEAS_S)
    succ = warm_transfer(a, 9000 + s, n=40, warm=True, body_kw=dyno.BODY)
    rec = {"seed": s, "warm_full": float(np.mean(wf)), "left_vs_right_end": float(np.log10(np.mean(lr) + 1e-3)),
           "drift_eff": float(eff), "success": succ}
    json.dump(rec, open(R / f"confirm_w{s}.json", "w")); print(rec, flush=True)
