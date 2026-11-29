"""Ridge regression readout. Adapted from reference/prc_toolkit/analysis/readout.py."""

import numpy as np


class Ridge:
    """Linear readout with an intercept, fitted by ridge regression.

    A ones column is appended to the electrode signals so the readout can absorb
    any DC offset (essential for non-zero-mean signals such as rectified inputs).
    The intercept is not regularised. Weights `W` have shape
    (n_features + 1, n_targets); the last row is the intercept.
    """

    info = "Linear readout with intercept."

    def __init__(self, alpha=1e-4):
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        self.alpha = float(alpha)
        self.W = None

    @classmethod
    def param_schema(cls) -> dict:
        return {
            "alpha": {"type": float, "default": 1e-4, "min": 1e-10, "max": 1e2, "log": True,
                      "description": "Regularisation strength"},
        }

    @staticmethod
    def _with_bias(H):
        H = np.asarray(H, dtype=float)
        return np.hstack([H, np.ones((H.shape[0], 1))])

    def fit(self, H, y):
        """H: (T, n_features) electrode signals. y: (T, n_targets)."""
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        Hb = self._with_bias(H)
        if Hb.shape[0] != y.shape[0]:
            raise ValueError(f"H has {Hb.shape[0]} rows but y has {y.shape[0]}")
        reg = np.eye(Hb.shape[1]) * self.alpha
        reg[-1, -1] = 0.0  # do not regularise the intercept
        self.W = np.linalg.solve(Hb.T @ Hb + reg, Hb.T @ y)
        return self

    def predict(self, H) -> np.ndarray:
        if self.W is None:
            raise RuntimeError("Ridge.predict called before fit")
        return self._with_bias(H) @ self.W
