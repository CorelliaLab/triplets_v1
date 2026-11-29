"""Pull the final learned link gains and transfer scores out of the confirmatory run's .npz files into a small JSON.

The .npz files (about 2 MB each) live in the source repo (CorelliaLab/rc_lab,
experiments/ag2s_confirm/results/); run.py regenerates them. Usage:
    python3 experiments/ag2s_confirm/extract_learned_gains.py PATH_TO_NPZ_DIR
"""
import json, pathlib, sys

import numpy as np

src = pathlib.Path(sys.argv[1])
out, summ = {}, {}
for s in range(8, 16):
    z = {ph: np.load(src / f"w{s}_{ph}.npz") for ph in ("real", "shuffled")}
    out[str(s)] = {ph: z[ph]["g_final"].round(6).tolist() for ph in z}
    summ[str(s)] = {"warm": {"untrained": float(z["real"]["warm_untrained"]), "real": float(z["real"]["warm"]),
                             "shuffled": float(z["shuffled"]["warm"])},
                    "cold": {"untrained": float(z["real"]["cold_untrained"]), "real": float(z["real"]["cold"]),
                             "shuffled": float(z["shuffled"]["cold"])},
                    "meals_per_hour": {ph: [int(x) for x in z[ph]["mph"]] for ph in z}}
res = pathlib.Path(__file__).parent / "results"
(res / "learned_gains.json").write_text(json.dumps(out, indent=1))
(res / "confirm_summary.json").write_text(json.dumps(summ, indent=1))
print("wrote", res / "learned_gains.json", "and", res / "confirm_summary.json")
