"""Chemotaxis v0: a readout-free reservoir triplet driving a two-wheeled vehicle.

Exploratory research code, outside the Stage 1 notebook pipeline. It wires three
`rc_lab.models.ESN` instances together by hand (no general netlist), so it does not
implement Stage 3 — see DEV_NOTES.md (2026-11-21).

Pieces:
    World       10x10 box, one food source, concentration c = exp(-d / lam)
    Body        differential drive, two adapting chemical sensors, wheels with inertia
    Triplet     A (sensory) <-> B (left motor) <-> C (right motor), signed coupling gains,
                optional ultrastable gain walk driven by energy. Nothing is trained.
    RandomWalk  smoothed-noise wheel commands (chance baseline)
    Braitenberg hand-wired crossed sensor->motor wiring (positive control)

    run_lifetime(controller, seed)  one life with energy, meals and a food curriculum
    run_trial(controller, rng)      one fixed-distance food trial, no energy, no plasticity

See experiments/chemotaxis_v0/PREREGISTRATION.md for the experiment these support.
"""

import numpy as np

from rc_lab.models import ESN


# ---------------------------------------------------------------- world and body

class World:
    def __init__(self, size=10.0, lam=1.0, r_eat=0.3, d0=1.5, d_step=0.25, d_max=4.0):
        self.size, self.lam, self.r_eat = float(size), float(lam), float(r_eat)
        self.d0, self.d_step, self.d_max = float(d0), float(d_step), float(d_max)
        self.food = np.array([size / 2, size / 2])

    def place_food(self, pos, d, rng, margin=0.5):
        """Put food at distance d from pos in a random direction, inside the box."""
        lo, hi = margin, self.size - margin
        for _ in range(200):
            a = rng.uniform(0, 2 * np.pi)
            f = pos + d * np.array([np.cos(a), np.sin(a)])
            if lo <= f[0] <= hi and lo <= f[1] <= hi:
                self.food = f
                return f
        # Could not fit at exactly d: fall back to the farthest corner-safe point.
        self.food = np.clip(pos + d * np.array([1.0, 0.0]), lo, hi)
        return self.food

    def log_conc(self, p):
        return -np.linalg.norm(p - self.food) / self.lam

    def dist(self, p):
        return float(np.linalg.norm(p - self.food))


class Body:
    def __init__(self, wheelbase=0.2, sensor_offset=0.25, sensor_angle=0.5, v_base=0.25,
                 v_max=0.6, tau_m=0.2, tau_adapt=2.0, sensing="log"):
        if sensing not in ("log", "raw"):
            raise ValueError(f"sensing must be 'log' or 'raw', got {sensing!r}")
        self.sensing = sensing
        self.wheelbase, self.sensor_offset, self.sensor_angle = wheelbase, sensor_offset, sensor_angle
        self.v_base, self.v_max, self.tau_m, self.tau_adapt = v_base, v_max, tau_m, tau_adapt
        self.reset(np.array([5.0, 5.0]), 0.0)

    def reset(self, pos, theta):
        self.pos, self.theta = np.array(pos, dtype=float), float(theta)
        self.vL = self.vR = self.v_base
        self.mL = self.mR = 0.0
        self.baseline = None

    def _sensor_pos(self, side):
        a = self.theta + side * self.sensor_angle
        return self.pos + self.sensor_offset * np.array([np.cos(a), np.sin(a)])

    def observe(self, world, dt):
        """Adapted sensors + wheel state. Returns [sL, sR, vL, vR, eL, eR] (command units)."""
        lL, lR = world.log_conc(self._sensor_pos(+1)), world.log_conc(self._sensor_pos(-1))
        if self.sensing == "raw":  # concentration itself: loud near food, near zero far away
            lL, lR = np.exp(lL), np.exp(lR)
        mean = 0.5 * (lL + lR)
        if self.baseline is None:
            self.baseline = mean
        self.baseline += (mean - self.baseline) * dt / self.tau_adapt
        vLn, vRn = (self.vL - self.v_base) / self.v_max, (self.vR - self.v_base) / self.v_max
        return np.array([lL - self.baseline, lR - self.baseline, vLn, vRn,
                         self.mL - vLn, self.mR - vRn])

    def step(self, mL, mR, dt, world):
        self.mL, self.mR = float(np.clip(mL, -1, 1)), float(np.clip(mR, -1, 1))
        tL, tR = self.v_base + self.v_max * self.mL, self.v_base + self.v_max * self.mR
        self.vL += (tL - self.vL) * dt / self.tau_m
        self.vR += (tR - self.vR) * dt / self.tau_m
        v, w = 0.5 * (self.vL + self.vR), (self.vR - self.vL) / self.wheelbase
        self.theta += w * dt
        self.pos = np.clip(self.pos + v * dt * np.array([np.cos(self.theta), np.sin(self.theta)]),
                           0.0, world.size)


# ---------------------------------------------------------------- controllers

def esn_step(esn, x, u):
    """One leaky-integrator update using an ESN's own matrices (same equation as ESN.run)."""
    pre = esn.W_in[:, 0] + esn.W_in[:, 1:] @ u + esn.W @ x
    return (1.0 - esn.leak_rate) * x + esn.leak_rate * np.tanh(pre)


class Triplet:
    """A = sensory, B = left motor, C = right motor. All six ordered pairs coupled.

    coupling="directed":  input to i from j is g_ij * (M_ij @ h_j), M_ij fixed random
    coupling="diffusive": input to i from j is g_ij * (h_j - h_i)
    """
    PAIRS = [(i, j) for i in range(3) for j in range(3) if i != j]  # (target, source)
    N_EXT = (4, 1, 1)  # A: sL, sR, vL, vR   B: left wheel error   C: right wheel error

    def __init__(self, seed=0, n=100, k=8, leaks=(0.5, 0.3, 0.3), spectral_radius=0.95,
                 coupling="directed", plastic=True, g_max=1.5, sigma_g=0.3, e_th=0.5,
                 sensor_gain=3.0, motor_gain=2.0):
        if coupling not in ("directed", "diffusive"):
            raise ValueError(f"coupling must be 'directed' or 'diffusive', got {coupling!r}")
        self.k, self.coupling, self.plastic = k, coupling, plastic
        self.g_max, self.sigma_g, self.e_th = g_max, sigma_g, e_th
        self.sensor_gain, self.motor_gain = sensor_gain, motor_gain
        self.esns = [ESN(n_reservoir=n, n_inputs=self.N_EXT[i] + 2 * k, n_outputs=k,
                         leak_rate=leaks[i], spectral_radius=spectral_radius,
                         seed=1000 * seed + i) for i in range(3)]
        self.rng = np.random.default_rng(1000 * seed + 7)
        self.M = {p: self.rng.normal(0, 1 / np.sqrt(k), (k, k)) for p in self.PAIRS}
        self.g = self.rng.uniform(-g_max, g_max, len(self.PAIRS))
        self.wL = self.rng.normal(0, 1 / np.sqrt(k), k)
        self.wR = self.rng.normal(0, 1 / np.sqrt(k), k)
        self.reset_state()

    def reset_state(self):
        self.x = [np.zeros(e.n_reservoir) for e in self.esns]
        self.h = np.zeros((3, self.k))

    def act(self, obs, energy, dt):
        sL, sR, vL, vR, eL, eR = obs
        ext = [np.array([sL * self.sensor_gain, sR * self.sensor_gain, vL, vR]),
               np.array([eL]), np.array([eR])]
        incoming = [[], [], []]
        for g, (i, j) in zip(self.g, self.PAIRS):
            if self.coupling == "directed":
                incoming[i].append(g * (self.M[(i, j)] @ self.h[j]))
            else:
                incoming[i].append(g * (self.h[j] - self.h[i]))
        h_new = np.empty_like(self.h)
        for i, esn in enumerate(self.esns):
            u = np.concatenate([ext[i]] + incoming[i])
            self.x[i] = esn_step(esn, self.x[i], u)
            h_new[i] = esn.W_out @ self.x[i]
        self.h = h_new
        if self.plastic:
            drive = np.clip((self.e_th - energy) / self.e_th, 0.0, 1.0)
            if drive > 0:
                self.g += self.sigma_g * drive * np.sqrt(dt) * self.rng.normal(size=self.g.shape)
                # reflect at the walls
                self.g = np.where(self.g > self.g_max, 2 * self.g_max - self.g, self.g)
                self.g = np.where(self.g < -self.g_max, -2 * self.g_max - self.g, self.g)
        return (np.tanh(self.motor_gain * self.wL @ self.h[1]),
                np.tanh(self.motor_gain * self.wR @ self.h[2]))


class RandomWalk:
    plastic = False

    def __init__(self, seed=0, tau=1.0, sigma=0.8):
        self.rng, self.tau, self.sigma = np.random.default_rng(1000 * seed + 7), tau, sigma
        self.reset_state()

    def reset_state(self):
        self.m = np.zeros(2)

    def act(self, obs, energy, dt):
        self.m += -self.m * dt / self.tau + self.sigma * np.sqrt(dt) * self.rng.normal(size=2)
        return np.tanh(self.m[0]), np.tanh(self.m[1])


class Braitenberg:
    """Crossed wiring: more signal on the left speeds the right wheel, so it turns toward food."""
    plastic = False

    def __init__(self, seed=0, gain=8.0):
        self.gain = gain

    def reset_state(self):
        pass

    def act(self, obs, energy, dt):
        d = self.gain * (obs[0] - obs[1])
        return np.tanh(-d), np.tanh(d)


def make_controller(name, seed):
    if name == "triplet_us":
        return Triplet(seed, coupling="directed", plastic=True)
    if name == "triplet_us_diff":
        return Triplet(seed, coupling="diffusive", plastic=True)
    if name == "triplet_frozen":
        return Triplet(seed, coupling="directed", plastic=False)
    if name == "random_walk":
        return RandomWalk(seed)
    if name == "braitenberg":
        return Braitenberg(seed)
    raise ValueError(f"unknown controller {name!r}")


# ---------------------------------------------------------------- runs

def run_lifetime(controller, seed, world=None, body=None, t_max=600.0, dt=0.05, t_energy=60.0,
                 log_every=10):
    """One life. Energy drains to 0 in t_energy seconds; a meal resets it to 1."""
    rng = np.random.default_rng(seed)
    world, body = world or World(), body or Body()
    body.reset(np.array([world.size / 2, world.size / 2]), rng.uniform(0, 2 * np.pi))
    controller.reset_state()
    d_ep = world.d0
    world.place_food(body.pos, d_ep, rng)
    energy, meals, t, step = 1.0, 0, 0.0, 0
    meal_times, g_last_meal = [], getattr(controller, "g", np.zeros(0)).copy()
    log = {"t": [], "pos": [], "energy": [], "g": [], "food": []}
    while t < t_max and energy > 0:
        obs = body.observe(world, dt)
        mL, mR = controller.act(obs, energy, dt)
        body.step(mL, mR, dt, world)
        energy -= dt / t_energy
        if world.dist(body.pos) < world.r_eat:
            meals += 1
            meal_times.append(t)
            energy = 1.0
            if hasattr(controller, "g"):
                g_last_meal = controller.g.copy()
            d_ep = min(d_ep + world.d_step, world.d_max)
            world.place_food(body.pos, d_ep, rng)
        if step % log_every == 0:
            log["t"].append(t)
            log["pos"].append(body.pos.copy())
            log["energy"].append(energy)
            log["g"].append(getattr(controller, "g", np.zeros(0)).copy())
            log["food"].append(world.food.copy())
        t += dt
        step += 1
    log = {key: np.array(v) for key, v in log.items()}
    return {"meals": meals, "lifetime": t, "meal_times": meal_times,
            "g_last_meal": g_last_meal, "log": log}


def run_trial(controller, rng, d=3.0, t_max=60.0, dt=0.05, world=None, body=None, record=False):
    """Food at distance d, random start heading, no energy rule. Returns (reached, time).

    record=True returns (reached, time, info) with the path (T, 2), start, heading and food.
    """
    world, body = world or World(), body or Body()
    body.reset(np.array([world.size / 2, world.size / 2]), rng.uniform(0, 2 * np.pi))
    controller.reset_state()
    world.place_food(body.pos, d, rng)
    info = {"start": body.pos.copy(), "heading": body.theta, "food": world.food.copy(),
            "path": [body.pos.copy()]}
    plastic = getattr(controller, "plastic", False)
    controller.plastic = False
    t = 0.0
    try:
        while t < t_max:
            obs = body.observe(world, dt)
            mL, mR = controller.act(obs, 1.0, dt)
            body.step(mL, mR, dt, world)
            t += dt
            if record:
                info["path"].append(body.pos.copy())
            if world.dist(body.pos) < world.r_eat:
                return (True, t, _finish(info)) if record else (True, t)
        return (False, t, _finish(info)) if record else (False, t)
    finally:
        controller.plastic = plastic


def _finish(info):
    info["path"] = np.array(info["path"])
    return info
