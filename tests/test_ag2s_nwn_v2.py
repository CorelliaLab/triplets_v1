"""Ag2SNWNv2: level-driven bridge growth (see experiments/ag2s_steady_state/FINDINGS.md)."""
import numpy as np
import pytest

from rc_lab.models import REGISTRY, Ag2SNWN, Ag2SNWNv2
from rc_lab.models.ag2s_nwn import L_GAP

SEEDS = (101, 102, 103)   # connected 20-wire graphs


def on_fraction(net, u, steps):
    net.reset()
    for _ in range(steps):
        net.step(u)
    return float(np.mean(net._L >= L_GAP))


def test_registered_and_shapes():
    assert REGISTRY["ag2s_nwn_v2"] is Ag2SNWNv2
    net = Ag2SNWNv2(n_wires=10, n_inputs=1, n_outputs=2, seed=0)
    H = net.run(np.random.default_rng(1).uniform(0, 0.5, (50, 1)))
    assert H.shape == (50, 2) and np.all(np.isfinite(H))
    assert np.all(net._L >= 0) and np.all(net._L <= L_GAP)


def test_same_wiring_as_v1():
    a, b = Ag2SNWN(seed=7), Ag2SNWNv2(seed=7)
    assert np.array_equal(a.A, b.A)


def test_steady_dc_grows_bridges():
    # The v1 bug: steady voltage froze the network. v2 must switch junctions on under DC.
    grown = [on_fraction(Ag2SNWNv2(dt=0.05, seed=s), 0.05, 1200) for s in SEEDS]
    frozen = [on_fraction(Ag2SNWN(dt=0.05, seed=s), 0.05, 1200) for s in SEEDS]
    assert np.mean(grown) > 0.02
    assert np.mean(frozen) < 0.005


def test_undriven_bridges_dissolve_slowly():
    # Undriven bridges dissolve at L_GAP / t_dissolve per second: still mostly there after 10 s,
    # gone after t_dissolve.
    net = Ag2SNWNv2(dt=0.05, seed=101, t_dissolve=120.0)
    for _ in range(1200):
        net.step(0.05)
    start = net._L.mean()
    assert start > 0
    for _ in range(200):          # 10 s at zero
        net.step(0.0)
    assert net._L.mean() > 0.5 * start
    for _ in range(2400):         # +120 s
        net.step(0.0)
    assert net._L.max() == 0.0


def test_on_hold_keeps_conductance_after_release():
    from rc_lab.models.ag2s_nwn import G_ON
    net = Ag2SNWNv2(dt=0.05, seed=101, t_dissolve=120.0, on_hold=0.5)
    for _ in range(400):
        net.step(0.05)
    n_on = np.sum(net._G == G_ON)
    assert n_on > 0
    for _ in range(200):          # 10 s of a tiny read voltage
        net.step(0.0005)
    assert np.sum(net._G == G_ON) == n_on


def test_jitter_does_not_stop_growth():
    # v1: 2 mV jitter randomised the growth direction and nothing grew. v2: bridge length under
    # jitter matches DC. (The ON count itself is sensitive to which bridge completes first,
    # because every switch redistributes the network's voltages, so compare mean lengths.)
    rng = np.random.default_rng(0)
    dc, jit = [], []
    for s in SEEDS:
        net = Ag2SNWNv2(dt=0.05, seed=s)
        on_fraction(net, 0.05, 1200)
        dc.append(net._L.mean())
        net.reset()
        for _ in range(1200):
            net.step(max(0.05 + rng.normal(0, 0.002), 0.0))
        jit.append(net._L.mean())
    assert np.mean(jit) == pytest.approx(np.mean(dc), rel=0.25)


def test_on_state_depends_on_bridge_only():
    # ON is set by the bridge, never by the voltage across it: a full bridge is always ON, and
    # with on_hold=None nothing short of the full gap is ON.
    from rc_lab.models.ag2s_nwn import G_ON
    for hold in (0.5, None):
        net = Ag2SNWNv2(dt=0.05, seed=101, on_hold=hold)
        for _ in range(1200):
            net.step(0.05)
            on = net._G == G_ON
            assert np.all(on[net._L >= L_GAP])
            if hold is None:
                assert np.all(net._L[on] >= L_GAP)
            else:
                assert np.all(net._L[on] >= hold * L_GAP)


def test_tau_decay_forgets_in_hold_band():
    # Same drive, then a level inside the hold band: with tau_decay bridges shrink, without they hold.
    out = {}
    for tau in (None, 2.0):
        net = Ag2SNWNv2(dt=0.05, seed=101, tau_decay=tau, v_reset=0.0)
        for _ in range(600):
            net.step(0.05)
        before = net._L.copy()
        net.v_set = 10.0            # everything now sits in the hold band
        for _ in range(100):
            net.step(0.05)
        out[tau] = (before.sum(), net._L.sum())
    assert out[None][1] == pytest.approx(out[None][0])
    assert out[2.0][1] < 0.2 * out[2.0][0]


def test_bad_params():
    with pytest.raises(ValueError):
        Ag2SNWNv2(v_set=0.001, v_reset=0.01)
    with pytest.raises(ValueError):
        Ag2SNWNv2(tau_decay=0)
    with pytest.raises(ValueError):
        Ag2SNWNv2(t_dissolve=0)
    with pytest.raises(ValueError):
        Ag2SNWNv2(on_hold=1.5)
