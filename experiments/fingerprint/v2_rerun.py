"""Re-run food success, test bench and substrate features on the v2 model. Usage: v2_rerun.py WIRINGS"""
import json, pathlib, sys
import numpy as np
import fp, dyno
fp.MODEL = fp.V2
from rc_lab.agents.kick import Ag2SAgent
from rc_lab.agents.link_learning import warm_transfer
R = pathlib.Path(__file__).parent / "results" / "v2"; R.mkdir(parents=True, exist_ok=True)
for s in [int(x) for x in sys.argv[1].split(",")]:
    a = Ag2SAgent(seed=s, loop_gain=1.0, sensor_gain=6.0, v_max=0.1, link_mode="soft", **fp.V2)
    a.g = np.full(6, 4.0)
    succ = warm_transfer(a, 9000 + s, n=40, warm=True, body_kw=dyno.BODY)
    rng = np.random.default_rng(77000 + s)
    g = [dyno.run(a, rng, 1.0) for _ in range(dyno.N)]
    A = np.mean([r["along"][-1] for r in g]); Lt = np.mean([r["lat_t"][-1] for r in g]); P = np.mean([r["path"] for r in g])
    wf, lr = [], []
    for b in range(3000, 3008):
        base = fp.baseline(seed=b); W, _ = fp.warm_state(s, None, base)
        L = np.concatenate([n._L for n in W.nets]) / 1.53e-9; wf.append(np.mean(L >= 0.999))
        S = fp.forgetting_summary(fp.forgetting(W, base, kick="left_vs_right", t_branch=(0.0, 8.0, 16.0, 24.0), after_s=2.0))
        lr.append(np.mean([x["end_kick"] for x in S]))
    rec = {"seed": s, "success": succ, "drift_eff": float(A / P), "heading_deg": float(np.degrees(np.arctan2(Lt, A))),
           "path_speed": float(P / dyno.MEAS_S), "warm_full": float(np.mean(wf)),
           "left_vs_right_end": float(np.log10(np.mean(lr) + 1e-3)),
           "paths": [{"along": r["along"].tolist(), "lat_t": r["lat_t"].tolist()} for r in g]}
    json.dump(rec, open(R / f"w{s}.json", "w"))
    print(s, {k: round(v, 3) for k, v in rec.items() if k not in ("seed", "paths")}, flush=True)
