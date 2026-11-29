"""Leaky-integrator Echo State Network.

Adapted from reference/prc_toolkit/dut/liesn.py. State update:

    x(n) = (1 - a) x(n-1) + a tanh(W_in [1; u(n)] + W x(n-1) + process noise)
    h(n) = W_out x(n) + measurement noise

W_out is a fixed random projection onto `n_outputs` "electrodes": like a physical
device, the reservoir is only observed through a few output channels, and the
trained readout sees only those. Set n_outputs = n_reservoir to give the readout
a full view of the state (the classic ESN).

With equal parameters and seed this produces the same electrode signals as the
reference LIESN (see tests/test_esn.py).
"""

import numpy as np

# STAGE 3: netlist topology — not implemented


class ESN:
    info = "Any input range works; best when inputs are roughly within ±1."

    def __init__(self, n_reservoir=200, n_inputs=1, n_outputs=5, leak_rate=0.3,
                 spectral_radius=0.9, input_scaling=1.0, sigma_process=0.0,
                 sigma_measure=0.0, washout=200, seed=42):
        if n_reservoir < 1 or n_inputs < 1 or n_outputs < 1:
            raise ValueError("n_reservoir, n_inputs and n_outputs must be >= 1")
        if not 0.0 < leak_rate <= 1.0:
            raise ValueError(f"leak_rate must be in (0, 1], got {leak_rate}")
        if washout < 0:
            raise ValueError("washout must be >= 0")
        self.n_reservoir, self.n_inputs, self.n_outputs = int(n_reservoir), int(n_inputs), int(n_outputs)
        self.leak_rate, self.spectral_radius = float(leak_rate), float(spectral_radius)
        self.input_scaling = float(input_scaling)
        self.sigma_process, self.sigma_measure = float(sigma_process), float(sigma_measure)
        self.washout, self.seed = int(washout), int(seed)

        # Draw order (W_in, W, W_out) matches the reference so seeds are comparable.
        self.rng = np.random.default_rng(self.seed)
        self.W_in = self.rng.uniform(-1.0, 1.0, size=(self.n_reservoir, 1 + self.n_inputs))
        self.W_in[:, 1:] *= self.input_scaling
        W = self.rng.normal(0.0, 1.0, size=(self.n_reservoir, self.n_reservoir))
        self.W = W * (self.spectral_radius / np.max(np.abs(np.linalg.eigvals(W))))
        self.W_out = self.rng.uniform(-1.0, 1.0, size=(self.n_outputs, self.n_reservoir))
        self.x = np.zeros(self.n_reservoir)
        self.trainer = None

    @classmethod
    def param_schema(cls) -> dict:
        return {
            "n_reservoir": {"type": int, "default": 200, "min": 10, "max": 1000, "step": 10,
                            "description": "Reservoir size (hidden neurons)"},
            "n_inputs": {"type": int, "default": 1, "min": 1, "max": 10,
                         "description": "Input channels (must match the dataset)"},
            "n_outputs": {"type": int, "default": 5, "min": 1, "max": 1000,
                          "description": "Output electrodes the readout can see"},
            "leak_rate": {"type": float, "default": 0.3, "min": 0.01, "max": 1.0, "step": 0.01,
                          "description": "Leaking integration rate"},
            "spectral_radius": {"type": float, "default": 0.9, "min": 0.1, "max": 2.0, "step": 0.05,
                                "description": "Eigenvalue scaling of recurrent weights"},
            "input_scaling": {"type": float, "default": 1.0, "min": 0.01, "max": 5.0, "step": 0.01,
                              "description": "Gain on input weights"},
            "sigma_process": {"type": float, "default": 0.0, "min": 0.0, "max": 0.1, "step": 0.001,
                              "description": "Noise inside the reservoir"},
            "sigma_measure": {"type": float, "default": 0.0, "min": 0.0, "max": 0.1, "step": 0.001,
                              "description": "Noise on electrode readings"},
            "washout": {"type": int, "default": 200, "min": 0, "max": 2000, "step": 10,
                        "description": "Initial training steps discarded while the reservoir settles"},
            "seed": {"type": int, "default": 42, "description": "Random seed"},
        }

    def reset(self):
        self.x = np.zeros(self.n_reservoir)

    def _check_input(self, u):
        u = np.asarray(u, dtype=float)
        if u.ndim == 1:
            u = u[:, None]
        if u.shape[1] != self.n_inputs:
            raise ValueError(
                f"Input has {u.shape[1]} channel(s) but this ESN has n_inputs={self.n_inputs}. "
                f"Set the model's n_inputs to {u.shape[1]}.")
        return u

    def run(self, u, reset=True) -> np.ndarray:
        """Drive the reservoir. u: (T,) or (T, n_inputs). Returns electrode signals (T, n_outputs).

        reset=False continues from the current state (use for test data that follows training data).
        """
        u = self._check_input(u)
        if reset:
            self.reset()
        a, x = self.leak_rate, self.x
        H = np.empty((len(u), self.n_outputs))
        for t in range(len(u)):
            pre = self.W_in[:, 0] + self.W_in[:, 1:] @ u[t] + self.W @ x
            if self.sigma_process > 0.0:
                pre = pre + self.rng.normal(0.0, self.sigma_process, size=self.n_reservoir)
            x = (1.0 - a) * x + a * np.tanh(pre)
            h = self.W_out @ x
            if self.sigma_measure > 0.0:
                h = h + self.rng.normal(0.0, self.sigma_measure, size=self.n_outputs)
            H[t] = h
        self.x = x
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
