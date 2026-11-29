"""Goodness-of-fit metrics. Adapted from reference/prc_toolkit/analysis/readout.py."""

import numpy as np


def _as_2d(a):
    a = np.asarray(a, dtype=float)
    return a.reshape(-1, 1) if a.ndim == 1 else a


def nrmse(y_true, y_pred) -> float:
    """RMSE / std(y_true), averaged over target columns.

    A column with (near-)zero variance contributes 0.0, as in the reference.
    """
    y_true, y_pred = _as_2d(y_true), _as_2d(y_pred)
    out = []
    for k in range(y_true.shape[1]):
        std = np.std(y_true[:, k])
        if std < 1e-12:
            out.append(0.0)
            continue
        out.append(np.sqrt(np.mean((y_true[:, k] - y_pred[:, k]) ** 2)) / std)
    return float(np.mean(out))


def nmse(y_true, y_pred) -> float:
    """MSE / var(y_true), averaged over target columns."""
    y_true, y_pred = _as_2d(y_true), _as_2d(y_pred)
    out = []
    for k in range(y_true.shape[1]):
        var = np.var(y_true[:, k])
        if var < 1e-12:
            out.append(0.0)
            continue
        out.append(np.mean((y_true[:, k] - y_pred[:, k]) ** 2) / var)
    return float(np.mean(out))


def r_squared(y_true, y_pred) -> float:
    """1 - NMSE."""
    return 1.0 - nmse(y_true, y_pred)


def compute_metrics(y_true, y_pred) -> dict:
    """The metric set written to metrics.json."""
    return {
        "nrmse": nrmse(y_true, y_pred),
        "nmse": nmse(y_true, y_pred),
        "r2": r_squared(y_true, y_pred),
    }
