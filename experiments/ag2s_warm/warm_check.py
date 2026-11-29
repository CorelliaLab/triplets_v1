"""Quick look (4 trials, learned gains only): cold-start vs warmed-up trials. Exploratory.

Warm = before the real food appears, the agent forages for 20 s toward a decoy food (random
direction, distance 3), so its bridges grow the way they do while moving. Then the decoy is
replaced by the real food at distance 3 from wherever the agent is, with nothing reset.
(A first version warmed by sitting still with neutral sensors; that grew only 2% of bridges vs
14% while moving, so it did not warm anything.)

    python experiments/ag2s_warm/warm_check.py
"""
import pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "ag2s_links"))
from plot_trajectories import panel, PAIRS, MUTED  # noqa: E402
from rc_lab.agents import World, Body  # noqa: E402
from rc_lab.agents.kick import Ag2SAgent  # noqa: E402

import os
RES = ROOT / "experiments" / "ag2s_lowv" / "results"
SG = float(os.environ.get("SENSOR_GAIN", "3"))   # sensor gain at test time (learning used 3)
SPEED = float(os.environ.get("SPEED", "1"))      # scales both wheel-speed settings (v_base, v_max)
SUFFIX = ("" if SG == 3 else f"_sg{SG:g}") + ("" if SPEED == 1 else f"_speed{SPEED:g}")
OUT = pathlib.Path(__file__).parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def trial(agent, rng, warm, d=3.0, t_max=60.0, dt=0.05):
    world, body = World(), Body(v_base=0.25 * SPEED, v_max=0.6 * SPEED)
    body.reset(np.array([5.0, 5.0]), rng.uniform(0, 2 * np.pi))
    agent.reset_state()
    heading = body.theta
    if warm:
        decoy = np.random.default_rng(int(rng.integers(1 << 30)))
        world.place_food(body.pos, d, decoy)
        for _ in range(int(20 / dt)):
            mL, mR = agent.act(body.observe(world, dt), 1.0, dt)
            body.step(mL, mR, dt, world)
        heading = body.theta
    world.place_food(body.pos, d, rng)
    info = {"start": body.pos.copy(), "heading": heading, "food": world.food.copy(), "path": [body.pos.copy()]}
    t = 0.0
    while t < t_max:
        mL, mR = agent.act(body.observe(world, dt), 1.0, dt)
        body.step(mL, mR, dt, world)
        t += dt
        info["path"].append(body.pos.copy())
        if world.dist(body.pos) < world.r_eat:
            info["path"] = np.array(info["path"]); return True, t, info
    info["path"] = np.array(info["path"]); return False, t, info


def agent(s):
    a = Ag2SAgent(seed=s, loop_gain=1.0, sensor_gain=SG, v_max=0.1, link_mode="soft")
    a.g = np.load(RES / f"w{s}_real.npz")["g_final"]
    return a


for s in range(8):
    hits = {}
    for warm in (False, True):
        rng = np.random.default_rng(2026)
        hits[warm] = sum(trial(agent(s), rng, warm)[0] for _ in range(4))
    print(f"sensor gain {SG:g} speed x{SPEED:g} | wiring {s}: cold {hits[False]}/4, warm {hits[True]}/4", flush=True)

for s in (6, 4):
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.2))
    for row, warm in enumerate((False, True)):
        rng = np.random.default_rng(2026)
        for k in range(4):
            panel(axes[row, k], *trial(agent(s), rng, warm), k)
        fig.text(0.03, 0.515 if row == 0 else 0.075,
                 ("cold start (bridges dissolved when the food appears)" if not warm else
                  "warmed up: 20 s foraging toward a decoy, then the real food appears (nothing reset)"), fontsize=9, color=MUTED)
    g = agent(s).g
    fig.suptitle(f"Low-voltage Ag₂S, wiring {s}, learned gains, sensor gain {SG:g}, wheel speed ×{SPEED:g}: cold vs warm start",
                 x=0.03, ha="left", fontsize=12.5)
    fig.text(0.03, 0.01, "Same four trials in both rows. Learned gains: " + "   ".join(f"{n} {v:.2f}" for n, v in zip(PAIRS, g)),
             fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.9, bottom=0.11, hspace=0.32, wspace=0.08)
    fig.savefig(OUT / f"warm_w{s}{SUFFIX}.png", dpi=120)
    plt.close(fig)
