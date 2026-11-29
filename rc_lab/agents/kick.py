"""Kick test: does a triplet keep different lasting states after different sensory histories?

See experiments/kick_test/PREDICTIONS.md. Also provides Ag2STriplet, a triplet of Ag2S
nanowire networks coupled through their electrode voltages.
"""

import numpy as np

from rc_lab.models import Ag2SNWN, Ag2SNWNv2


class Ag2STriplet:
    """Three Ag2S networks. A: 2 sensor electrodes + 1 per neighbour; B, C: 1 per neighbour.

    Link voltage i<-j = clip(g * w_ij . h_j, 0, v_max), w_ij positive, summing to 1, so g is the
    loop gain on the mean output voltage. Sensors are voltages in [0, v_max].
    """
    PAIRS = [(i, j) for i in range(3) for j in range(3) if i != j]

    def __init__(self, seed=0, n_wires=20, n_outputs=5, connectivity=0.3, dt=0.05,
                 growth_rate=1e-10, loop_gain=1.0, v_max=1.0, input_noise=0.0, link_mode="hard",
                 model_version="v1", model_kw=None):
        n_in = (4, 2, 2)
        if model_version not in ("v1", "v2"):
            raise ValueError("model_version must be 'v1' or 'v2'")
        self.model_version = model_version             # v1: trend-driven bridges; v2: level-driven
        Net = Ag2SNWN if model_version == "v1" else Ag2SNWNv2
        extra = dict(model_kw or {})
        if model_version == "v1" and extra:
            raise ValueError("model_kw is only for model_version='v2'")
        self.nets = [Net(n_wires=n_wires, n_inputs=n_in[i], n_outputs=n_outputs,
                         connectivity=connectivity, dt=dt, growth_rate=growth_rate,
                         seed=1000 * seed + 11 + i, **extra) for i in range(3)]
        rng = np.random.default_rng(1000 * seed + 17)
        self.w = {p: (lambda v: v / v.sum())(rng.uniform(0.2, 1.0, n_outputs)) for p in self.PAIRS}
        self.g, self.v_max = float(loop_gain), float(v_max)
        self.link_gains = np.ones(len(self.PAIRS))   # per-link multipliers on g
        self.input_noise = float(input_noise)        # std (V) of noise on every input electrode
        if link_mode not in ("hard", "soft"):
            raise ValueError("link_mode must be 'hard' or 'soft'")
        self.link_mode = link_mode                   # hard: clip to [0, v_max]; soft: v_max*tanh(x/v_max)
        self.pin_count, self.link_count = 0, 0
        self.noise_rng = np.random.default_rng(1000 * seed + 29)
        self.reset_state()

    def reset_state(self):
        for n in self.nets:
            n.reset()
        self.h = np.zeros((3, self.nets[0].n_outputs))

    def step(self, sL, sR):
        raw = {p: self.g * lg * self.w[p] @ self.h[p[1]] for p, lg in zip(self.PAIRS, self.link_gains)}
        if self.link_mode == "hard":
            link = {p: float(np.clip(x, 0, self.v_max)) for p, x in raw.items()}
            self.pin_count += sum(x >= 0.999 * self.v_max for x in raw.values())
        else:
            link = {p: float(self.v_max * np.tanh(max(x, 0.0) / self.v_max)) for p, x in raw.items()}
            self.pin_count += sum(v > 0.95 * self.v_max for v in link.values())
        self.link_count += len(raw)
        ins = [[sL, sR, link[(0, 1)], link[(0, 2)]],
               [link[(1, 0)], link[(1, 2)]],
               [link[(2, 0)], link[(2, 1)]]]
        if self.input_noise > 0:
            ins = [np.asarray(u) + self.noise_rng.normal(0, self.input_noise, len(u)) for u in ins]
        self.h = np.array([n.step(np.clip(u, 0, self.v_max)) for n, u in zip(self.nets, ins)])

    def state(self):
        """Full physical state: bridge lengths (in gap units) and node voltages of all three."""
        return np.concatenate([np.r_[n._L / 1.53e-9, n.V] for n in self.nets])


class ESNTripletKick:
    """Adapter so a chemotaxis Triplet can be driven by raw sensor values."""

    def __init__(self, triplet):
        self.t = triplet
        self.t.plastic = False

    def reset_state(self):
        self.t.reset_state()

    def step(self, sL, sR):
        self.t.act(np.array([sL, sR, 0.0, 0.0, 0.0, 0.0]), 1.0, 0.05)

    def state(self):
        return np.concatenate(self.t.x)


def histories(T, amp, rng, n_random=3):
    """Named sensory histories, each (T, 2): left, right, both, and smooth random patterns."""
    H = {"left": np.tile([amp, 0.0], (T, 1)), "right": np.tile([0.0, amp], (T, 1)),
         "both": np.tile([amp, amp], (T, 1))}
    for k in range(n_random):
        x = rng.normal(size=(T, 2))
        for _ in range(3):  # smooth with a moving average
            x = np.vstack([x[:1], 0.8 * x[1:] + 0.2 * x[:-1]])
            x = np.cumsum(x, 0) * 0.05
            x -= x.mean(0)
        x = (x - x.min(0)) / (np.ptp(x, 0) + 1e-12) * amp
        H[f"random{k + 1}"] = x
    return H


def kick_test(make, amp, t_drive=10.0, t_silence=60.0, dt=0.05, n_rep=4, jitter=0.02, seed=0,
              silent=0.0, sample_every=20):
    """Run every history n_rep times (amplitude jitter), then silence. Returns distances over time.

    Returns dict with 't' (seconds into silence), 'between', 'within' (mean pairwise distances
    between final-state trajectories of different / same histories) and 'final_states'.
    """
    rng = np.random.default_rng(seed)
    Td, Ts = int(t_drive / dt), int(t_silence / dt)
    H = histories(Td, amp, rng)
    traj = {}
    for name, h in H.items():
        for r in range(n_rep):
            sys_ = make()
            sys_.reset_state()
            scale = 1 + jitter * rng.uniform(-1, 1)
            for t in range(Td):
                sys_.step(*(h[t] * scale))
            snaps = [sys_.state()]
            for t in range(Ts):
                sys_.step(silent, silent)
                if (t + 1) % sample_every == 0:
                    snaps.append(sys_.state())
            traj[(name, r)] = np.array(snaps)
    keys = list(traj)
    n_snap = len(traj[keys[0]])
    between, within = np.zeros(n_snap), np.zeros(n_snap)
    nb = nw = 0
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            d = np.linalg.norm(traj[keys[a]] - traj[keys[b]], axis=1)
            if keys[a][0] == keys[b][0]:
                within += d
                nw += 1
            else:
                between += d
                nb += 1
    return {"t": np.arange(n_snap) * sample_every * dt, "between": between / nb,
            "within": within / nw, "final_states": {k: v[-1] for k, v in traj.items()},
            "norm": np.mean([np.linalg.norm(v, axis=1) for v in traj.values()], axis=0)}


class Ag2SAgent:
    """Ag2STriplet in a body. Sensors -> A as voltages; wheels from fixed positive maps of B and C."""

    def __init__(self, seed=0, loop_gain=4.0, sensor_gain=1.0, **kw):
        self.tri = Ag2STriplet(seed=seed, loop_gain=loop_gain, **kw)
        rng = np.random.default_rng(1000 * seed + 23)
        n = self.tri.nets[0].n_outputs
        self.wL = (lambda v: v / v.sum())(rng.uniform(0.2, 1.0, n))
        self.wR = (lambda v: v / v.sum())(rng.uniform(0.2, 1.0, n))
        self.k = float(sensor_gain)
        self.plastic = False

    def reset_state(self):
        self.tri.reset_state()

    @property
    def g(self):
        """Effective per-link gains (loop gain × per-link multiplier), PAIRS order."""
        return self.tri.g * self.tri.link_gains

    @g.setter
    def g(self, value):
        self.tri.g = 1.0
        self.tri.link_gains = np.asarray(value, dtype=float).copy()

    @property
    def x(self):  # for record_state: the physical state
        return [self.tri.state()]

    def act(self, obs, energy, dt):
        vm = self.tri.v_max
        vL = float(np.clip(vm * (0.5 + self.k * obs[0]), 0, vm))
        vR = float(np.clip(vm * (0.5 + self.k * obs[1]), 0, vm))
        self.tri.step(vL, vR)
        return 2 * self.wL @ self.tri.h[1] / vm - 1, 2 * self.wR @ self.tri.h[2] / vm - 1


def set_ag2s_state(tri, vec):
    """Load a vector produced by Ag2STriplet.state() back into the triplet."""
    from rc_lab.models.ag2s_nwn import G_OFF, G_ON, L_GAP, V_THRESH
    i = 0
    for n in tri.nets:
        m = len(n._L)
        n._L = vec[i:i + m] * L_GAP
        i += m
        n.V = vec[i:i + n.n_wires].copy()
        i += n.n_wires
        n.V_prev = n.V.copy()
        v_j = np.abs(n.V[n._iu] - n.V[n._ju])
        if getattr(n, "version", "v1") == "v2":   # v2: ON depends on the bridge only
            n._G = np.where(n._L >= L_GAP * 0.999, G_ON, G_OFF)
        else:
            n._G = np.where((n._L >= L_GAP * 0.999) & (v_j >= V_THRESH), G_ON, G_OFF)
    tri.h = np.array([n.V[n.out_nodes] for n in tri.nets])


class WarmSwapAgent(Ag2SAgent):
    """Starts from rest like any agent; every later reset loads a warm state from a pool instead.

    The pool comes from other runs at random moments: active, but carrying none of this run's
    experience. Used as a control for keep vs wipe.
    """

    def __init__(self, pool, rng, **kw):
        super().__init__(**kw)
        self.pool, self.rng, self._started = pool, rng, False

    def reset_state(self):
        if not self._started:
            self._started = True
            return super().reset_state()
        set_ag2s_state(self.tri, self.pool[self.rng.integers(len(self.pool))])
