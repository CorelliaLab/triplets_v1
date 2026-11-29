"""Closed-loop mechanics of each untrained wiring: what does a successful agent do differently?

Per wiring, N warm trials (same protocol as warm_trial), recording pose and sensor voltages.
Per trial: reached, approach (came within 1 unit), speed, |turn rate|, taxis gain (turn rate x
sign of bearing to food: > 0 means turning toward it), and the sensor voltage statistics the
agent generated for itself. Usage: closed_loop.py WIRINGS TAG
"""
import pathlib, sys, pickle
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from rc_lab.agents import World, Body
from rc_lab.agents.kick import Ag2SAgent
BODY = {"v_base": 0.5, "v_max": 1.2}
R = pathlib.Path(__file__).parent / "results"
N = 30


def trial(a, rng, dt=0.05, warm_s=20.0, t_max=60.0, d=3.0):
    world, body = World(), Body(**BODY)
    body.reset(np.array([5.0, 5.0]), rng.uniform(0, 2 * np.pi)); a.reset_state()
    decoy = np.random.default_rng(int(rng.integers(1 << 30))); world.place_food(body.pos, d, decoy)
    for _ in range(int(warm_s / dt)):
        mL, mR = a.act(body.observe(world, dt), 1.0, dt); body.step(mL, mR, dt, world)
    world.place_food(body.pos, d, rng)
    rec = []
    t = 0.0
    while t < t_max:
        o = body.observe(world, dt)
        vm = a.tri.v_max
        vL = float(np.clip(vm * (0.5 + a.k * o[0]), 0, vm)); vR = float(np.clip(vm * (0.5 + a.k * o[1]), 0, vm))
        th0, p0 = body.theta, body.pos.copy()
        mL, mR = a.act(o, 1.0, dt); body.step(mL, mR, dt, world)
        to = world.food - p0
        bearing = np.angle(np.exp(1j * (np.arctan2(to[1], to[0]) - th0)))
        rec.append((t, *p0, th0, (body.theta - th0) / dt, np.linalg.norm(body.pos - p0) / dt, bearing,
                    world.dist(p0), vL, vR))
        t += dt
        if world.dist(body.pos) < world.r_eat:
            break
    return np.array(rec), world.dist(body.pos) < world.r_eat, world.food.copy()


for s in [int(x) for x in sys.argv[1].split(",")]:
    a = Ag2SAgent(seed=s, loop_gain=1.0, sensor_gain=6.0, v_max=0.1, link_mode="soft")
    a.g = np.full(6, 4.0)
    rng = np.random.default_rng(9000 + s)
    out = [trial(a, rng) for _ in range(N)]
    pickle.dump(out, open(R / f"cl_w{s}.pkl", "wb")); print(s, flush=True)
