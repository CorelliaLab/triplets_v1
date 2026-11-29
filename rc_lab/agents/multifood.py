"""Chemotaxis v1: several foods at once, fixed substrate, joint spectral radius as the dial.

See experiments/chemotaxis_v1/PREREGISTRATION.md. Reuses Body, Triplet and Braitenberg
from chemotaxis.py unchanged.
"""

import numpy as np

from .chemotaxis import Body


class MultiWorld:
    def __init__(self, size=10.0, lam=1.0, r_eat=0.3):
        self.size, self.lam, self.r_eat = float(size), float(lam), float(r_eat)
        self.foods = np.zeros((0, 2))

    def place(self, start, n, rng, min_start=1.5, min_sep=1.0, margin=1.0):
        foods = []
        while len(foods) < n:
            f = rng.uniform(margin, self.size - margin, 2)
            if np.linalg.norm(f - start) < min_start:
                continue
            if any(np.linalg.norm(f - g) < min_sep for g in foods):
                continue
            foods.append(f)
        self.foods = np.array(foods)
        return self.foods.copy()

    def log_conc(self, p):
        if len(self.foods) == 0:
            return -50.0
        d = np.linalg.norm(self.foods - p, axis=1)
        return float(np.log(np.sum(np.exp(-d / self.lam))))

    def eat(self, p):
        """Remove and return the food within reach of p, or None."""
        if len(self.foods) == 0:
            return None
        d = np.linalg.norm(self.foods - p, axis=1)
        i = int(np.argmin(d))
        if d[i] < self.r_eat:
            f = self.foods[i].copy()
            self.foods = np.delete(self.foods, i, axis=0)
            return f
        return None


# ------------------------------------------------------------ joint spectral radius

def joint_matrix(t):
    """Linearisation of a Triplet at rest (tanh' = 1): the whole coupled system as one map."""
    n = [e.n_reservoir for e in t.esns]
    off = np.cumsum([0] + n)
    J = np.zeros((off[-1], off[-1]))
    for i, e in enumerate(t.esns):
        a = e.leak_rate
        J[off[i]:off[i + 1], off[i]:off[i + 1]] = (1 - a) * np.eye(n[i]) + a * e.W
        col = 1 + t.N_EXT[i]
        for g, (ti, j) in zip(t.g, t.PAIRS):
            if ti != i:
                continue
            win = e.W_in[:, col:col + t.k]
            col += t.k
            if t.coupling == "directed":
                J[off[i]:off[i + 1], off[j]:off[j + 1]] += a * g * (win @ t.M[(i, j)] @ t.esns[j].W_out)
            else:  # diffusive: g * (h_j - h_i)
                J[off[i]:off[i + 1], off[j]:off[j + 1]] += a * g * (win @ t.esns[j].W_out)
                J[off[i]:off[i + 1], off[i]:off[i + 1]] -= a * g * (win @ e.W_out)
    return J


def joint_radius(t):
    return float(np.max(np.abs(np.linalg.eigvals(joint_matrix(t)))))


def set_joint_radius(t, target, tol=1e-3):
    """Scale t.g (keeping its direction) so the joint spectral radius equals target.

    Bisection on the scale; assumes the radius grows with the scale over the bracket,
    which holds for these triplets (checked in tests). Returns the achieved radius.
    """
    direction = t.g / np.max(np.abs(t.g))
    t.g = direction * 0.0
    if joint_radius(t) >= target:
        return joint_radius(t)
    lo, hi = 0.0, 0.1
    t.g = direction * hi
    while joint_radius(t) < target:
        lo, hi = hi, hi * 2
        t.g = direction * hi
        if hi > 100:
            raise RuntimeError("could not reach target joint radius")
    while hi - lo > 1e-6:
        mid = 0.5 * (lo + hi)
        t.g = direction * mid
        r = joint_radius(t)
        if abs(r - target) < tol:
            return r
        lo, hi = (mid, hi) if r < target else (lo, mid)
    t.g = direction * 0.5 * (lo + hi)
    return joint_radius(t)


# ------------------------------------------------------------ run

def run_multifood(controller, seed, n_food=5, t_max=300.0, dt=0.05, wipe=False, sensing="log",
                  record_state=False):
    """One run with n_food foods present at once. Returns per-find segments and the path.

    wipe=True resets the controller's internal state right after every meal.
    record_state=True also returns per-step reservoir states (Triplet only), sensor
    difference (L - R), turn command (right - left) and meal step indices.
    """
    rng = np.random.default_rng(seed)
    world, body = MultiWorld(), Body(sensing=sensing)
    start = np.array([world.size / 2, world.size / 2])
    body.reset(start, rng.uniform(0, 2 * np.pi))
    foods0 = world.place(start, n_food, rng)
    controller.reset_state()
    if hasattr(controller, "plastic"):
        controller.plastic = False
    path, seg_id = [body.pos.copy()], [0]
    segments, seg_start, seg_len, seg_t0 = [], body.pos.copy(), 0.0, 0.0
    t = 0.0
    rec = {"x": [], "sdiff": [], "turn": [], "obs": [], "meals": []}
    while t < t_max and len(world.foods):
        obs = body.observe(world, dt)
        mL, mR = controller.act(obs, 1.0, dt)
        if record_state:
            rec["x"].append(np.concatenate(controller.x))
            rec["sdiff"].append(obs[0] - obs[1])
            rec["turn"].append(mR - mL)
            rec["obs"].append(obs.copy())
        prev = body.pos.copy()
        body.step(mL, mR, dt, world)
        t += dt
        seg_len += float(np.linalg.norm(body.pos - prev))
        path.append(body.pos.copy())
        seg_id.append(len(segments))
        f = world.eat(body.pos)
        if f is not None:
            straight = float(np.linalg.norm(f - seg_start))
            segments.append({"food": f, "start": seg_start, "time": t - seg_t0,
                             "length": seg_len, "directness": straight / max(seg_len, 1e-9)})
            seg_start, seg_len, seg_t0 = body.pos.copy(), 0.0, t
            rec["meals"].append(len(rec["x"]) - 1)
            if wipe:
                controller.reset_state()
    out_rec = {k: np.array(v) for k, v in rec.items()} if record_state else None
    return {"record": out_rec, "segments": segments, "n_eaten": len(segments), "t_end": t, "start": start,
            "foods": foods0, "path": np.array(path), "seg_id": np.array(seg_id)}
