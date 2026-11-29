"""Write the wirings and link gains the browser sim needs into sims/triplet-forager.html.

The sim embeds, for wirings 8-15 (the confirmatory run), each Ag2S network's junction list and
electrode layout, the link and wheel weights, and three gain sets: untrained (all 4), learned
with real reward, learned with shuffled reward. All of it is produced by the same rc_lab code
the experiments use, so the sim and the Python agents share wiring exactly.

Learned gains come from experiments/ag2s_confirm/results/learned_gains.json (extracted from the
run's .npz files by extract_learned_gains.py; the .npz files themselves stay in rc_lab).
Usage: python3 experiments/perspective/export_sim_data.py
"""
import json, pathlib, re, sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.kick import Ag2SAgent  # noqa: E402
from rc_lab.agents.kick import Ag2STriplet  # noqa: E402

WIRINGS = list(range(8, 16))
SIM = ROOT / "sims" / "triplet-forager.html"
GAINS = json.loads((ROOT / "experiments/ag2s_confirm/results/learned_gains.json").read_text())


def net_dict(n):
    return {"n": int(n.n_wires), "iu": n._iu.tolist(), "ju": n._ju.tolist(),
            "inp": n.in_nodes.tolist(), "gnd": int(n.ground_node), "out": n.out_nodes.tolist()}


def main():
    data = {"pairs": Ag2STriplet.PAIRS, "wirings": {}}
    for s in WIRINGS:
        a = Ag2SAgent(seed=s, loop_gain=1.0, sensor_gain=6.0, v_max=0.1, link_mode="soft")
        data["wirings"][str(s)] = {
            "nets": [net_dict(n) for n in a.tri.nets],
            "w": [a.tri.w[p].round(10).tolist() for p in Ag2STriplet.PAIRS],
            "wL": a.wL.round(10).tolist(), "wR": a.wR.round(10).tolist(),
            "gains": {"untrained": [4.0] * 6,
                      "real": GAINS[str(s)]["real"], "shuffled": GAINS[str(s)]["shuffled"]},
        }
    blob = json.dumps(data, separators=(",", ":"))
    html = SIM.read_text()
    new = re.sub(r"(<script id=\"data\" type=\"application/json\">).*?(</script>)",
                 lambda m: m.group(1) + blob + m.group(2), html, flags=re.S)
    SIM.write_text(new)
    print(f"wrote {len(blob)} bytes of wiring data into {SIM.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
