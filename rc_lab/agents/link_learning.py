"""Learning on the inter-reservoir links only (reservoirs frozen).

Learner 1 (`es_train`): evolution strategy on the six gains, scored per episode. An outside
optimiser; proof of concept that the interconnect can store a task.

Learner 2 (`ThreeFactorTriplet` + `run_learning`): an online local rule, dg = eta * (r - r_bar) * e,
where e is a slow trace of synchrony fluctuations on each link and r is a world-supplied
approach/meal signal. No episodes, no evaluator.

See experiments/link_learning/PREREGISTRATION.md.
"""

import numpy as np

from .chemotaxis import Body, Triplet, World, esn_step


# ------------------------------------------------------------------ scoring

def trial_score(controller, rng, d=3.0, t_max=60.0, dt=0.05):
    """1 + time left / t_max if food reached, else fraction of the start distance closed."""
    world, body = World(), Body()
    body.reset(np.array([5.0, 5.0]), rng.uniform(0, 2 * np.pi))
    controller.reset_state()
    world.place_food(body.pos, d, rng)
    t = 0.0
    while t < t_max:
        obs = body.observe(world, dt)
        mL, mR = controller.act(obs, 1.0, dt)
        body.step(mL, mR, dt, world)
        t += dt
        if world.dist(body.pos) < world.r_eat:
            return 1.0 + (t_max - t) / t_max
    return max(0.0, (d - world.dist(body.pos)) / d)


def transfer_success(controller, seed, n=40, d=3.0, t_max=60.0):
    rng = np.random.default_rng(seed)
    return float(np.mean([trial_score(controller, rng, d, t_max) >= 1.0 for _ in range(n)]))


# ------------------------------------------------------------------ learner 1

def es_train(t, iters=60, sigma=0.1, lr=0.05, k=4, g_max=1.5, seed=0):
    """Antithetic ES on t.g. Returns the per-iteration mean score of the two probes."""
    rng = np.random.default_rng(seed)
    t.plastic = False
    hist = []
    for it in range(iters):
        delta = rng.normal(0, sigma, t.g.shape)
        trial_seed = int(rng.integers(1 << 30))
        g0 = t.g.copy()
        t.g = np.clip(g0 + delta, -g_max, g_max)
        sp = np.mean([trial_score(t, r) for r in [np.random.default_rng(trial_seed + i) for i in range(k)]])
        t.g = np.clip(g0 - delta, -g_max, g_max)
        sm = np.mean([trial_score(t, r) for r in [np.random.default_rng(trial_seed + i) for i in range(k)]])
        t.g = np.clip(g0 + lr * (sp - sm) / (2 * sigma) * delta / sigma, -g_max, g_max)
        hist.append(0.5 * (sp + sm))
    return np.array(hist)


# ------------------------------------------------------------------ learner 2

class ThreeFactorTriplet(Triplet):
    """Triplet whose link gains follow dg = eta * (r - r_bar) * e (local three-factor rule)."""

    def __init__(self, seed=0, eta=0.5, tau_e=2.0, tau_c=20.0, tau_r=20.0, mode="sync",
                 sigma_xi=0.05, tau_xi=1.0, **kw):
        """mode="sync": e traces synchrony fluctuations (the pre-registered rule).
        mode="perturb": each link jitters its own gain (OU noise xi); e traces xi (node perturbation).
        """
        if mode not in ("sync", "perturb"):
            raise ValueError("mode must be 'sync' or 'perturb'")
        kw.setdefault("plastic", False)  # the v0 energy walk is off; learning is via learn()
        super().__init__(seed, **kw)
        self.eta, self.tau_e, self.tau_c, self.tau_r = eta, tau_e, tau_c, tau_r
        self.mode, self.sigma_xi, self.tau_xi = mode, sigma_xi, tau_xi
        self.noise_rng = np.random.default_rng(1000 * seed + 31)
        self.learning = True
        self.reset_traces()

    def reset_traces(self):
        n = len(self.PAIRS)
        self.c_bar, self.e, self.r_bar = np.zeros(n), np.zeros(n), 0.0
        self.xi = np.zeros(n)

    def act(self, obs, energy, dt):
        if self.mode == "perturb":
            if self.learning:
                self.xi += -self.xi * dt / self.tau_xi + self.sigma_xi * np.sqrt(2 * dt / self.tau_xi) \
                    * self.noise_rng.normal(size=self.xi.shape)
            else:
                self.xi[:] = 0.0
            g = self.g
            self.g = g + self.xi
            mL, mR = super().act(obs, energy, dt)
            self.g = g
            self.e += (self.xi - self.e) * dt / self.tau_e
            return mL, mR
        h_old = self.h.copy()
        mL, mR = super().act(obs, energy, dt)
        c = np.empty(len(self.PAIRS))
        for k, (i, j) in enumerate(self.PAIRS):
            pre = self.M[(i, j)] @ h_old[j] if self.coupling == "directed" else h_old[j]
            post = self.h[i]
            c[k] = pre @ post / (np.linalg.norm(pre) * np.linalg.norm(post) + 1e-9)
        self.c_bar += (c - self.c_bar) * dt / self.tau_c
        self.e += ((c - self.c_bar) - self.e) * dt / self.tau_e
        return mL, mR

    def learn(self, r, dt):
        if not self.learning:
            return
        self.g = np.clip(self.g + self.eta * (r - self.r_bar) * self.e * dt, -self.g_max, self.g_max)
        self.r_bar += (r - self.r_bar) * dt / self.tau_r


def run_learning(controller, seed, minutes=30.0, dt=0.05, meal_bonus=5.0, reward_override=None,
                 log_every=200, body_kw=None):
    """Continuous life with respawning food (v0 curriculum), no energy. Returns logs.

    r(t) = (distance closed per second) / v_max + meal_bonus/dt at a meal step.
    reward_override: a precomputed r series to use instead (shuffled-reward control).
    body_kw: keyword arguments for Body (e.g. wheel speeds).
    """
    rng = np.random.default_rng(seed)
    world, body = World(), Body(**(body_kw or {}))
    body.reset(np.array([5.0, 5.0]), rng.uniform(0, 2 * np.pi))
    controller.reset_state()
    d_ep = world.d0
    world.place_food(body.pos, d_ep, rng)
    steps = int(minutes * 60 / dt)
    r_series, meals, g_log = np.zeros(steps), [], []
    d_prev = world.dist(body.pos)
    for s in range(steps):
        obs = body.observe(world, dt)
        mL, mR = controller.act(obs, 1.0, dt)
        body.step(mL, mR, dt, world)
        d_now = world.dist(body.pos)
        r = (d_prev - d_now) / dt / (body.v_base + body.v_max)
        if d_now < world.r_eat:
            r += meal_bonus / dt * dt  # a pulse of size meal_bonus on this step
            meals.append(s * dt)
            d_ep = min(d_ep + world.d_step, world.d_max)
            world.place_food(body.pos, d_ep, rng)
            d_now = world.dist(body.pos)
        d_prev = d_now
        r_series[s] = r
        controller.learn(r if reward_override is None else reward_override[s], dt)
        if s % log_every == 0:
            g_log.append(controller.g.copy())
    return {"r": r_series, "meals": np.array(meals), "g": np.array(g_log)}


def elitist_train(t, iters=40, lam=6, sigma=0.15, k=6, g_max=1.5, seed=0):
    """(1 + lambda) search on t.g: try lam nearby gain vectors, keep the best if it beats the current.

    Scores use fresh trial seeds every iteration; the incumbent is re-scored on the same trials,
    so a lucky score cannot stick. Returns the incumbent's score per iteration.
    """
    rng = np.random.default_rng(seed)
    t.plastic = False
    hist = []
    for it in range(iters):
        ts = int(rng.integers(1 << 30))

        def score(g):
            t.g = g
            return np.mean([trial_score(t, np.random.default_rng(ts + i)) for i in range(k)])

        g0 = t.g.copy()
        best_g, best_s = g0, score(g0)
        for _ in range(lam):
            cand = np.clip(g0 + rng.normal(0, sigma, g0.shape), -g_max, g_max)
            s = score(cand)
            if s > best_s:
                best_g, best_s = cand, s
        t.g = best_g
        hist.append(best_s)
    return np.array(hist)


class NodePerturbation:
    """Wrap any controller with a `.g` gain vector in the node-perturbation link rule.

    Each link jitters its own gain with OU noise xi; e = slow trace of xi; learn() applies
    dg = eta * (r - r_bar) * e. Gains clipped to [g_min, g_max]. Same rule as
    ThreeFactorTriplet(mode="perturb"), usable for Ag2S agents too.
    """

    def __init__(self, controller, eta=0.1, sigma_xi=0.05, tau_xi=1.0, tau_e=2.0, tau_r=20.0,
                 g_min=-1.5, g_max=1.5, seed=0):
        self.c = controller
        self.eta, self.sigma_xi, self.tau_xi, self.tau_e, self.tau_r = eta, sigma_xi, tau_xi, tau_e, tau_r
        self.g_min, self.g_max = g_min, g_max
        self.rng = np.random.default_rng(seed + 4242)
        self.learning = True
        self.plastic = False
        n = len(np.atleast_1d(controller.g))
        self.xi, self.e, self.r_bar = np.zeros(n), np.zeros(n), 0.0

    @property
    def g(self):
        return np.array(self.c.g, dtype=float)

    @g.setter
    def g(self, v):
        self.c.g = np.asarray(v, dtype=float).copy()

    @property
    def x(self):
        return self.c.x

    def reset_state(self):
        self.c.reset_state()

    def act(self, obs, energy, dt):
        if self.learning:
            self.xi += -self.xi * dt / self.tau_xi + self.sigma_xi * np.sqrt(2 * dt / self.tau_xi) \
                * self.rng.normal(size=self.xi.shape)
        else:
            self.xi[:] = 0.0
        g = self.g
        self.c.g = np.clip(g + self.xi, self.g_min, self.g_max)
        out = self.c.act(obs, energy, dt)
        self.c.g = g
        self.e += (self.xi - self.e) * dt / self.tau_e
        return out

    def learn(self, r, dt):
        if not self.learning:
            return
        self.g = np.clip(self.g + self.eta * (r - self.r_bar) * self.e * dt, self.g_min, self.g_max)
        self.r_bar += (r - self.r_bar) * dt / self.tau_r


def frozen_life_meals(controller, seed, minutes=60.0):
    """Meals in one continuous life with learning (and any jitter) off. Warm-state measure."""
    learning = getattr(controller, "learning", None)
    if learning is not None:
        controller.learning = False
    out = run_learning(controller, seed, minutes=minutes) if hasattr(controller, "learn") else None
    if learning is not None:
        controller.learning = learning
    return int(len(out["meals"]))


def warm_trial(controller, rng, warm=True, d=3.0, t_max=60.0, dt=0.05, warm_s=20.0, body_kw=None,
               record=False):
    """One test trial. warm=True: forage warm_s seconds toward a decoy food first, then the real
    food appears at distance d from wherever the agent is, with nothing reset.
    Returns reached (and (reached, t, info) if record)."""
    world, body = World(), Body(**(body_kw or {}))
    body.reset(np.array([5.0, 5.0]), rng.uniform(0, 2 * np.pi))
    controller.reset_state()
    learning = getattr(controller, "learning", None)
    if learning is not None:
        controller.learning = False
    try:
        if warm:
            decoy = np.random.default_rng(int(rng.integers(1 << 30)))
            world.place_food(body.pos, d, decoy)
            for _ in range(int(warm_s / dt)):
                mL, mR = controller.act(body.observe(world, dt), 1.0, dt)
                body.step(mL, mR, dt, world)
        world.place_food(body.pos, d, rng)
        info = {"start": body.pos.copy(), "heading": body.theta, "food": world.food.copy(),
                "path": [body.pos.copy()]}
        t = 0.0
        while t < t_max:
            mL, mR = controller.act(body.observe(world, dt), 1.0, dt)
            body.step(mL, mR, dt, world)
            t += dt
            if record:
                info["path"].append(body.pos.copy())
            if world.dist(body.pos) < world.r_eat:
                break
        reached = world.dist(body.pos) < world.r_eat
        if record:
            info["path"] = np.array(info["path"])
            return reached, t, info
        return reached
    finally:
        if learning is not None:
            controller.learning = learning


def warm_transfer(controller, seed, n=40, warm=True, body_kw=None):
    rng = np.random.default_rng(seed)
    return float(np.mean([warm_trial(controller, rng, warm=warm, body_kw=body_kw) for _ in range(n)]))
