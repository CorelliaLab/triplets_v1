"""Ag2S nanowire network, version 2: level-driven bridge growth.

Same network, Kirchhoff solve, constants and interface as Ag2SNWN (v1, rc_lab/models/ag2s_nwn.py).
The bridge update and the ON condition differ. See experiments/ag2s_steady_state/FINDINGS.md.

v1 grew a bridge only while its junction voltage was *rising*, so a steady voltage froze the
network, and it counted a full-length bridge as ON only while >= V_THRESH sat across it, which
made ON junctions flicker. v2:

  Fix A (level-driven). Per junction, with v = |junction voltage| and
  rate = growth_rate * exp(BETA * v) * dt (the v1 magnitude):
      v > v_set             grow by rate
      v_reset <= v <= v_set hold (or decay slowly, see tau_decay)
      v < v_reset           dissolve slowly: a full bridge disappears in t_dissolve seconds
  The three-band structure and the default thresholds (v_set = 10 mV, v_reset = 1 mV) follow
  the polarity-dependent threshold model written out in Baccetti, Zhu, Kuncic & Caravelli 2023
  (arXiv:2310.09530, App. A). Polarity is not modelled: inputs are rectified (non-negative), as
  in v1. The dissolve speed is a heuristic: Ag2S networks hold their state for well over a
  minute after a few seconds of input (Kuncic group, 2018 simulations), so the default
  t_dissolve = 120 s. Linear, not exponential: the shape matters little for the triplet.

  Fix B. A junction conducts as ON whenever its bridge spans the gap (L >= L_GAP), whatever the
  voltage across it. Incomplete bridges leak at G_OFF, as in v1. Sharp cutoff on purpose: a
  completed bridge shorts its junction, drops below v_reset, dissolves a little and reconnects,
  so ON junctions flicker near contact. That is kept as realistic.

  on_hold (default 0.5): once ON, a junction stays ON until its bridge has shrunk below
  on_hold * L_GAP (hysteresis). Chosen so that network conductance stays high for over a minute
  after input stops, as in the Kuncic group's 2018 simulations (their Fig. 3); with
  t_dissolve = 120 s a full bridge takes ~60 s to fall to half.
  ALTERNATIVE: on_hold=None gives an exact cutoff at L_GAP. Then a completed bridge shorts its
  junction, dissolves a sliver and drops OFF, so ON junctions flicker every step under drive
  (~10 switches/step in a 20-wire network) and conductance falls back to the fresh level within
  seconds of the input stopping, even though bridge length is remembered for minutes. Whether
  real Ag2S networks behave like the 2018 figure is unverified; see
  experiments/ag2s_v2_sanity/release.py and experiments/ag2s_steady_state/FINDINGS.md.

  Slow decay (optional). tau_decay (s): in the hold band the bridge relaxes toward zero with this
  time constant, giving volatile memory (short-term plasticity as in Ohno et al. 2011).
  None = perfect retention in the hold band.

Polarity (fix C) and gap-dependent tunnelling leakage are not implemented.
"""

import warnings

import numpy as np

from .ag2s_nwn import BETA, G_OFF, G_ON, L_GAP, V_THRESH

# STAGE 3: netlist topology — not implemented


class Ag2SNWNv2:
    info = "Needs non-negative input: choose a 'unipolar' input conditioning."
    version = "v2"

    def __init__(self, n_wires=20, n_inputs=1, n_outputs=5, connectivity=0.3, dt=0.01,
                 growth_rate=1e-10, v_set=V_THRESH, v_reset=0.001, t_dissolve=120.0, tau_decay=None,
                 on_hold=0.5,
                 sigma_process=0.0, sigma_measure=0.0, washout=200, seed=42):
        if n_inputs < 1 or n_outputs < 1:
            raise ValueError("n_inputs and n_outputs must be >= 1")
        if n_inputs + n_outputs >= n_wires:
            raise ValueError(
                f"n_inputs + n_outputs ({n_inputs} + {n_outputs}) must be less than n_wires "
                f"({n_wires}): one wire is reserved as ground.")
        if not 0.0 < connectivity <= 1.0:
            raise ValueError(f"connectivity must be in (0, 1], got {connectivity}")
        if not 0.0 <= v_reset <= v_set:
            raise ValueError(f"need 0 <= v_reset <= v_set, got v_reset={v_reset}, v_set={v_set}")
        if tau_decay is not None and tau_decay <= 0:
            raise ValueError("tau_decay must be positive or None")
        if t_dissolve <= 0:
            raise ValueError("t_dissolve must be positive")
        if on_hold is not None and not 0.0 < on_hold <= 1.0:
            raise ValueError("on_hold must be in (0, 1] or None")
        if washout < 0:
            raise ValueError("washout must be >= 0")
        self.n_wires, self.n_inputs, self.n_outputs = int(n_wires), int(n_inputs), int(n_outputs)
        self.connectivity, self.dt, self.growth_rate = float(connectivity), float(dt), float(growth_rate)
        self.v_set, self.v_reset, self.t_dissolve = float(v_set), float(v_reset), float(t_dissolve)
        self.on_hold = None if on_hold is None else float(on_hold)
        self.tau_decay = None if tau_decay is None else float(tau_decay)
        self.sigma_process, self.sigma_measure = float(sigma_process), float(sigma_measure)
        self.washout, self.seed = int(washout), int(seed)

        # Same random draws as v1, so a given seed gives the same wiring in both versions.
        self.rng = np.random.default_rng(self.seed)
        N = self.n_wires
        A = np.triu(self.rng.random((N, N)) < self.connectivity, k=1)
        self.A = (A + A.T).astype(float)
        self._iu, self._ju = np.nonzero(A)

        self.in_nodes = np.arange(self.n_inputs)
        self.ground_node = self.n_inputs
        self.out_nodes = np.arange(N - self.n_outputs, N)
        self._known = np.append(self.in_nodes, self.ground_node)
        self._unknown = np.setdiff1d(np.arange(N), self._known)

        lap = np.diag(self.A.sum(axis=1)) - self.A
        if np.linalg.matrix_rank(lap) < N - 1:
            warnings.warn("Ag2SNWNv2 graph is disconnected; increase connectivity or change seed.")
        dead = [int(n) for n in self.out_nodes if self.A[n].sum() == 0]
        if dead:
            warnings.warn(f"Ag2SNWNv2 output node(s) {dead} have no junctions and will read 0 V; "
                          f"increase connectivity or change seed.")
        self.trainer = None
        self.reset()

    @classmethod
    def param_schema(cls) -> dict:
        return {
            "n_wires": {"type": int, "default": 20, "min": 5, "max": 60,
                        "description": "Number of nanowires (slow above about 30)"},
            "n_inputs": {"type": int, "default": 1, "min": 1, "max": 10,
                         "description": "Input electrodes (must match the dataset)"},
            "n_outputs": {"type": int, "default": 5, "min": 1, "max": 50,
                          "description": "Output electrodes the readout can see"},
            "connectivity": {"type": float, "default": 0.3, "min": 0.05, "max": 1.0, "step": 0.05,
                             "description": "Probability that two wires form a junction"},
            "dt": {"type": float, "default": 0.01, "min": 1e-4, "max": 1.0, "log": True,
                   "description": "Seconds per input sample"},
            "growth_rate": {"type": float, "default": 1e-10, "min": 1e-13, "max": 1e-6, "log": True,
                            "description": "Bridge growth rate (m/s at 0 V)"},
            "v_set": {"type": float, "default": V_THRESH, "min": 1e-4, "max": 0.5, "log": True,
                      "description": "Junction voltage above which bridges grow (V)"},
            "v_reset": {"type": float, "default": 0.001, "min": 0.0, "max": 0.5, "step": 1e-4,
                        "description": "Junction voltage below which bridges decay (V)"},
            "t_dissolve": {"type": float, "default": 120.0, "min": 0.1, "max": 3600.0, "log": True,
                           "description": "Seconds for a full bridge to dissolve when undriven"},
            "sigma_process": {"type": float, "default": 0.0, "min": 0.0, "max": 1e-6, "step": 1e-9,
                              "description": "Noise on bridge growth (m/s)"},
            "sigma_measure": {"type": float, "default": 0.0, "min": 0.0, "max": 0.05, "step": 0.001,
                              "description": "Noise on electrode readings (V)"},
            "washout": {"type": int, "default": 200, "min": 0, "max": 2000, "step": 10,
                        "description": "Initial training steps discarded while the network settles"},
            "seed": {"type": int, "default": 42, "description": "Random seed (sets the wiring)"},
        }

    # --- state -----------------------------------------------------------
    def reset(self):
        """All bridges OFF, all node voltages zero."""
        n_edges = len(self._iu)
        self._L = np.zeros(n_edges)
        self._G = np.full(n_edges, G_OFF)
        self.V = np.zeros(self.n_wires)
        self.V_prev = np.zeros(self.n_wires)   # kept for interface parity with v1; unused by v2

    def _edge_matrix(self, values):
        M = np.zeros((self.n_wires, self.n_wires))
        M[self._iu, self._ju] = values
        M[self._ju, self._iu] = values
        return M

    @property
    def L(self):
        """Bridge lengths as a symmetric (n_wires, n_wires) matrix. This is the device's memory."""
        return self._edge_matrix(self._L)

    @property
    def G(self):
        """Junction conductances as a symmetric (n_wires, n_wires) matrix."""
        return self._edge_matrix(self._G)

    # --- dynamics --------------------------------------------------------
    def step(self, u) -> np.ndarray:
        """Apply one input sample u: (n_inputs,) volts >= 0. Returns (n_outputs,) volts."""
        u = np.atleast_1d(np.asarray(u, dtype=float))
        iu, ju = self._iu, self._ju

        Gm = self._edge_matrix(self._G)
        G_node = np.diag(Gm.sum(axis=1)) - Gm
        known_v = np.append(u, 0.0)
        unk, known = self._unknown, self._known
        rhs = -G_node[np.ix_(unk, known)] @ known_v
        self.V[self.in_nodes] = u
        self.V[unk] = np.linalg.lstsq(G_node[np.ix_(unk, unk)], rhs, rcond=None)[0]
        self.V[self.ground_node] = 0.0

        # Fix A: level-driven growth, hold, decay.
        v_j = np.abs(self.V[iu] - self.V[ju])
        grow = self.growth_rate * np.exp(np.minimum(BETA * v_j, 20.0)) * self.dt
        hold = 0.0 if self.tau_decay is None else -self._L * (self.dt / self.tau_decay)
        dl = np.where(v_j > self.v_set, grow,
                      np.where(v_j < self.v_reset, -L_GAP * self.dt / self.t_dissolve, hold))
        if self.sigma_process > 0:
            dl = dl + self.rng.normal(0, self.sigma_process, size=len(iu)) * self.dt
        self._L = np.clip(self._L + dl, 0.0, L_GAP)
        # Fix B: a bridge that spans the gap conducts, whatever the voltage across it.
        on = self._L >= L_GAP
        if self.on_hold is not None:       # hysteresis: stay ON until shrunk below on_hold * gap
            on |= (self._G == G_ON) & (self._L >= self.on_hold * L_GAP)
        self._G = np.where(on, G_ON, G_OFF)
        self.V_prev = self.V.copy()

        h = self.V[self.out_nodes].copy()
        if self.sigma_measure > 0:
            h += self.rng.normal(0, self.sigma_measure, size=h.shape)
        return h

    def _check_input(self, u):
        u = np.asarray(u, dtype=float)
        if u.ndim == 1:
            u = u[:, None]
        if u.shape[1] != self.n_inputs:
            raise ValueError(
                f"Input has {u.shape[1]} channel(s) but this Ag2SNWNv2 has n_inputs={self.n_inputs}. "
                f"Set the model's n_inputs to {u.shape[1]}.")
        if u.size and u.min() < 0:
            raise ValueError(
                f"Ag2SNWNv2 needs non-negative input voltages (minimum here is {u.min():.3g}). "
                f"Choose a 'unipolar' input conditioning.")
        return u

    def run(self, u, reset=True) -> np.ndarray:
        """Drive the network. u: (T,) or (T, n_inputs). Returns electrode voltages (T, n_outputs)."""
        u = self._check_input(u)
        if reset:
            self.reset()
        H = np.empty((len(u), self.n_outputs))
        for t in range(len(u)):
            H[t] = self.step(u[t])
        return H

    def fit(self, X_train, y_train, trainer=None):
        """Run on X_train from rest, drop the washout, fit the readout (default: Ridge)."""
        if trainer is None:
            from rc_lab.training import Ridge
            trainer = Ridge()
        H = self.run(X_train, reset=True)
        if self.washout >= len(H):
            raise ValueError(f"washout ({self.washout}) must be shorter than the training data ({len(H)})")
        trainer.fit(H[self.washout:], np.asarray(y_train)[self.washout:])
        self.trainer = trainer
        return self

    def predict(self, X_test) -> np.ndarray:
        """Predict on data that continues directly after the training data."""
        if self.trainer is None:
            raise RuntimeError("predict called before fit")
        return self.trainer.predict(self.run(X_test, reset=False))
