import numpy as np

from rc_lab.agents import Braitenberg, Triplet, World, Body, make_controller, run_lifetime, run_trial
from rc_lab.agents.chemotaxis import esn_step


def test_esn_step_matches_esn_run():
    t = Triplet(seed=3)
    esn = t.esns[0]
    u = np.random.default_rng(0).uniform(-1, 1, (50, esn.n_inputs))
    H = esn.run(u, reset=True)
    x = np.zeros(esn.n_reservoir)
    for k in range(len(u)):
        x = esn_step(esn, x, u[k])
    np.testing.assert_allclose(esn.W_out @ x, H[-1], atol=1e-12)


def test_lifetime_is_deterministic():
    a = run_lifetime(make_controller("triplet_us", 1), seed=1, t_max=20)
    b = run_lifetime(make_controller("triplet_us", 1), seed=1, t_max=20)
    np.testing.assert_array_equal(a["log"]["pos"], b["log"]["pos"])
    np.testing.assert_array_equal(a["log"]["g"], b["log"]["g"])


def test_frozen_gains_never_move_and_plastic_gains_stay_bounded():
    frozen = make_controller("triplet_frozen", 2)
    g0 = frozen.g.copy()
    run_lifetime(frozen, seed=2, t_max=60)
    np.testing.assert_array_equal(frozen.g, g0)
    us = make_controller("triplet_us", 2)
    out = run_lifetime(us, seed=2, t_max=120)
    assert np.all(np.abs(out["log"]["g"]) <= us.g_max + 1e-12)


def test_gains_do_not_move_while_well_fed():
    us = make_controller("triplet_us", 4)
    out = run_lifetime(us, seed=4, t_max=25)  # energy stays above 0.5 for the first 30 s
    assert np.all(out["log"]["g"] == out["log"]["g"][0])


def test_energy_runs_out_without_food():
    out = run_lifetime(make_controller("random_walk", 0), seed=0, t_max=600,
                       world=World(r_eat=0.0))
    assert out["meals"] == 0
    assert 59.9 <= out["lifetime"] <= 60.1


def test_braitenberg_reaches_food():
    rng = np.random.default_rng(0)
    reached = [run_trial(Braitenberg(), rng, d=3.0)[0] for _ in range(10)]
    assert sum(reached) >= 8


def test_trial_restores_plasticity_flag():
    t = make_controller("triplet_us", 0)
    run_trial(t, np.random.default_rng(0), t_max=1.0)
    assert t.plastic is True
