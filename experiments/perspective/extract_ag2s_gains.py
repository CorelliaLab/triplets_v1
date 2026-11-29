"""Copy start / learned (real) / learned (shuffled) link gains and transfer scores out of the
ag2s_links and ag2s_lowv run files (.npz, kept in CorelliaLab/rc_lab) into a small JSON for the video.
Usage: python3 experiments/perspective/extract_ag2s_gains.py PATH_TO_RC_LAB_EXPERIMENTS
"""
import json, pathlib, sys
import numpy as np

src = pathlib.Path(sys.argv[1])
out = {}
for exp, start in (("ag2s_links", None), ("ag2s_lowv", 4.0)):
    out[exp] = {}
    for w in range(8):
        r, sh = (np.load(src / exp / "results" / f"w{w}_{ph}.npz") for ph in ("real", "shuffled"))
        out[exp][str(w)] = {"untrained": [4.0] * 6, "real": r["g_final"].round(6).tolist(),
                            "shuffled": sh["g_final"].round(6).tolist(),
                            "transfer": {"untrained": float(r["before"]), "real": float(r["after"]),
                                         "shuffled": float(sh["after"])}}
dst = pathlib.Path(__file__).parent / "results" / "ag2s_link_gains.json"
dst.write_text(json.dumps(out, indent=1))
print("wrote", dst)
