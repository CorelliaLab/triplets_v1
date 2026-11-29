"""Exploratory (step 2 was not pre-registered to run): best Ag2S agent, keep vs wipe vs warm swap.

    python experiments/ag2s_agent/keep_wipe_warm.py

warm = after each meal, load an active state taken at a random moment from a different layout's
'keep' run. If keep beats warm, the post-meal state carries something specific to this run's
experience; if keep = warm > wipe, the gain is just from not starting cold.
"""
import json, pathlib, sys
import numpy as np
from scipy.stats import wilcoxon
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents import run_multifood  # noqa: E402
from rc_lab.agents.kick import Ag2SAgent, WarmSwapAgent  # noqa: E402

CFG = {"seed": 11, "loop_gain": 4.0, "sensor_gain": 3.0}
LAYOUTS = list(range(100, 130))
OUT = pathlib.Path(__file__).parent / "results"


def main():
    keep = {L: run_multifood(Ag2SAgent(**CFG), L, record_state=True) for L in LAYOUTS}
    wipe = {L: run_multifood(Ag2SAgent(**CFG), L, wipe=True) for L in LAYOUTS}
    warm = {}
    for L in LAYOUTS:
        pool = np.vstack([keep[M]["record"]["x"][200::50] for M in LAYOUTS if M != L])
        a = WarmSwapAgent(pool, np.random.default_rng(L), **CFG)
        warm[L] = run_multifood(a, L, wipe=True)
    res = {}
    for name, runs in (("keep", keep), ("wipe", wipe), ("warm", warm)):
        e = np.array([runs[L]["n_eaten"] for L in LAYOUTS])
        res[name] = e.tolist()
        later = [s["time"] for L in LAYOUTS for s in runs[L]["segments"][1:]]
        print(f"{name}: foods eaten mean {e.mean():.2f}, runs with >= 2 foods {int((e >= 2).sum())}/30, "
              f"median time for searches after the first {np.median(later) if later else float('nan'):.0f} s (n={len(later)})")
    k, w, m = (np.array(res[n]) for n in ("keep", "wipe", "warm"))
    for a, b, an, bn in ((k, w, "keep", "wipe"), (k, m, "keep", "warm"), (m, w, "warm", "wipe")):
        d = a - b
        p = wilcoxon(a, b, alternative="greater").pvalue if np.any(d) else 1.0
        print(f"{an} > {bn}: paired Wilcoxon p = {p:.3f} (exploratory)")
    (OUT / "keep_wipe_warm.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
