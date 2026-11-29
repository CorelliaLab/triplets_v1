"""Ag2S nanowire network (silver sulfide atomic-switch network).

Adapted from reference/prc_toolkit/dut/ag2s_nwn.py. Nanowires are nodes of a
random graph; each junction is an atomic switch whose silver-sulfide bridge
grows or shrinks with the local junction voltage. When a bridge spans the gap
the junction switches ON. Node voltages are solved each step from Kirchhoff's
current law, with the input nodes driven and one node held at 0 V as ground.

Differences from the reference: the per-junction Python loops are replaced by
array operations over the edge list (same maths, same random draw order), and
there is no base class. Outputs agree with the reference Ag2SNWN on shared
inputs (see tests/test_ag2s_nwn.py).

The device is rectifying: inputs must be non-negative voltages. Rescaling is
deliberately NOT done here; choose an input conditioning step upstream, as you
would for a physical device.
"""

import warnings

import numpy as np

# Physical constants (Hasegawa 2011, Nayak 2011). Fixed, not tunable.
L_GAP = 1.53e-9      # gap distance (m)
G_ON = 1 / 12500     # ON conductance (S), about the conductance quantum
G_OFF = 1e-9         # OFF (leakage) conductance (S)
BETA = 32.9          # exponential voltage sensitivity (1/V)
V_THRESH = 0.01      # switching threshold (V), tuned low for network operation

# STAGE 3: netlist topology — not implemented


class Ag2SNWN:
    info = "Needs non-negative input: choose a 'unipolar' input conditioning."

    def __init__(self, n_wires=20, n_inputs=1, n_outputs=5, connectivity=0.3, dt=0.01,
                 growth_rate=1e-10, sigma_process=0.0, sigma_measure=0.0, washout=200, seed=42):
        if n_inputs < 1 or n_outputs < 1:
            raise ValueError("n_inputs and n_outputs must be >= 1")
        if n_inputs + n_outputs >= n_wires:
            raise ValueError(
                f"n_inputs + n_outputs ({n_inputs} + {n_outputs}) must be less than n_wires "
                f"({n_wires}): one wire is reserved as ground.")
        if not 0.0 < connectivity <= 1.0:
            raise ValueError(f"connectivity must be in (0, 1], got {connectivity}")
        if washout < 0:
            raise ValueError("washout must be >= 0")
        self.n_wires, self.n_inputs, self.n_outputs = int(n_wires), int(n_inputs), int(n_outputs)
        self.connectivity, self.dt, self.growth_rate = float(connectivity), float(dt), float(growth_rate)
        self.sigma_process, self.sigma_measure = float(sigma_process), float(sigma_measure)
        self.washout, self.seed = int(washout), int(seed)

        self.rng = np.random.default_rng(self.seed)
        N = self.n_wires
        A = np.triu(self.rng.random((N, N)) < self.connectivity, k=1)
        self.A = (A + A.T).astype(float)
        self._iu, self._ju = np.nonzero(A)  # edge list, row-major (same order as the reference loops)

        self.in_nodes = np.arange(self.n_inputs)
        self.ground_node = self.n_inputs
        self.out_nodes = np.arange(N - self.n_outputs, N)
        known = np.append(self.in_nodes, self.ground_node)
        self._known = known
        self._unknown = np.setdiff1d(np.arange(N), known)

        lap = np.diag(self.A.sum(axis=1)) - self.A
        if np.linalg.matrix_rank(lap) < N - 1:
            warnings.warn("Ag2SNWN graph is disconnected; increase connectivity or change seed.")
        dead = [int(n) for n in self.out_nodes if self.A[n].sum() == 0]
        if dead:
            warnings.warn(f"Ag2SNWN output node(s) {dead} have no junctions and will read 0 V; "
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
        self.V_prev = np.zeros(self.n_wires)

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

        # Kirchhoff solve for the floating nodes.
        Gm = self._edge_matrix(self._G)
        G_node = np.diag(Gm.sum(axis=1)) - Gm
        known_v = np.append(u, 0.0)
        unk, known = self._unknown, self._known
        rhs = -G_node[np.ix_(unk, known)] @ known_v
        self.V[self.in_nodes] = u
        self.V[unk] = np.linalg.lstsq(G_node[np.ix_(unk, unk)], rhs, rcond=None)[0]
        self.V[self.ground_node] = 0.0

        # Bridge growth / annihilation on every junction.
        v_j = np.abs(self.V[iu] - self.V[ju])
        dv = v_j - np.abs(self.V_prev[iu] - self.V_prev[ju])
        rate = self.growth_rate * np.exp(np.minimum(BETA * v_j, 20.0)) * self.dt
        dl = np.where(v_j < V_THRESH, -rate, np.sign(dv) * rate)
        if self.sigma_process > 0:
            dl = dl + self.rng.normal(0, self.sigma_process, size=len(iu)) * self.dt
        self._L = np.clip(self._L + dl, 0.0, L_GAP)
        self._G = np.where((self._L >= L_GAP) & (v_j >= V_THRESH), G_ON, G_OFF)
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
                f"Input has {u.shape[1]} channel(s) but this Ag2SNWN has n_inputs={self.n_inputs}. "
                f"Set the model's n_inputs to {u.shape[1]}.")
        if u.size and u.min() < 0:
            raise ValueError(
                f"Ag2SNWN needs non-negative input voltages (minimum here is {u.min():.3g}). "
                f"Choose a 'unipolar' input conditioning.")
        return u

    def run(self, u, reset=True) -> np.ndarray:
        """Drive the network. u: (T,) or (T, n_inputs). Returns electrode voltages (T, n_outputs).

        reset=False continues from the current state (use for test data that follows training data).
        """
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
