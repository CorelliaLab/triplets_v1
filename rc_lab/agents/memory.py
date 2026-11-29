"""Measurement instruments for triplets: linear memory curve and time-resolved probes.

The ridge probes here are instruments, never part of an agent (the agents stay readout-free).
Method follows the linear MC test in Simmons (2026), "A Toolkit for System Identification of
Black-box Physical Reservoir Computers", Section 3.4.
"""

import numpy as np

from rc_lab.training import Ridge


def r2_columns(y, yhat):
    """Squared correlation per column (the MC_k definition)."""
    y, yhat = y - y.mean(0), yhat - yhat.mean(0)
    num = (y * yhat).sum(0) ** 2
    den = (y ** 2).sum(0) * (yhat ** 2).sum(0)
    return np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)


def lagged(u, k_max):
    """Y[t, k-1] = u[t - k] for t >= k_max; rows before k_max are dropped by the caller."""
    T = len(u)
    Y = np.zeros((T, k_max))
    for k in range(1, k_max + 1):
        Y[k:, k - 1] = u[:-k]
    return Y


def memory_curve(triplet, k_max=600, T=8000, washout=700, amp=0.15, alpha=1e-6, seed=0, dt=0.05):
    """MC_k for k = 1..k_max of a Triplet driven through A's sensor channels.

    u(t) ~ U(-1, 1) i.i.d., fed as sensors (+amp*u, -amp*u). Probe = ridge on all internal
    states. Returns (mc_k array, total MC, horizon in steps: first k with MC_k < 0.1).
    """
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1, 1, T)
    triplet.reset_state()
    plastic, triplet.plastic = triplet.plastic, False
    X = np.empty((T, sum(e.n_reservoir for e in triplet.esns)))
    for t in range(T):
        triplet.act(np.array([amp * u[t], -amp * u[t], 0, 0, 0, 0]), 1.0, dt)
        X[t] = np.concatenate(triplet.x)
    triplet.plastic = plastic
    start = max(washout, k_max)
    Y = lagged(u, k_max)[start:]
    X = X[start:]
    n_tr = int(0.7 * len(X))
    mu, sd = X[:n_tr].mean(0), X[:n_tr].std(0) + 1e-12   # standardise: slow states move very little
    X = (X - mu) / sd
    probe = Ridge(alpha).fit(X[:n_tr], Y[:n_tr])
    mc = r2_columns(Y[n_tr:], probe.predict(X[n_tr:]))
    below = np.where(mc < 0.1)[0]
    horizon = int(below[0] + 1) if len(below) else k_max
    return mc, float(mc.sum()), horizon


def rolling_corr(a, b, w):
    """Correlation of a and b in trailing windows of w steps (nan until w samples)."""
    out = np.full(len(a), np.nan)
    for t in range(w, len(a) + 1):
        x, y = a[t - w:t] - a[t - w:t].mean(), b[t - w:t] - b[t - w:t].mean()
        d = np.sqrt((x ** 2).sum() * (y ** 2).sum())
        out[t - 1] = (x * y).sum() / d if d > 0 else np.nan
    return out
