import numpy as np

from rc_lab.agents import Triplet
from rc_lab.agents.memory import lagged, memory_curve, r2_columns, rolling_corr
from rc_lab.agents.multifood import run_multifood


def test_lagged_shifts_correctly():
    Y = lagged(np.arange(10.0), 3)
    assert Y[5, 0] == 4 and Y[5, 2] == 2


def test_memory_curve_recent_past_is_recoverable_and_decays():
    t = Triplet(seed=2, plastic=False)
    t.g = t.g * 0.0
    mc, total, horizon = memory_curve(t, k_max=200, T=3000, washout=300)
    assert mc[0] > 0.8          # last step is nearly perfectly recoverable
    assert mc[-1] < 0.1         # 10 s ago is gone
    assert 1 <= horizon <= 200 and total > 1


def test_r2_and_rolling_corr():
    y = np.random.default_rng(0).normal(size=(100, 2))
    np.testing.assert_allclose(r2_columns(y, 2 * y + 1), [1.0, 1.0])
    rc = rolling_corr(y[:, 0], y[:, 0], 10)
    assert np.isnan(rc[8]) and abs(rc[9] - 1) < 1e-12


def test_raw_sensing_and_state_recording():
    out = run_multifood(Triplet(seed=0, plastic=False), seed=1, t_max=5, sensing="raw", record_state=True)
    rec = out["record"]
    assert rec["x"].shape == (len(rec["sdiff"]), 300)
