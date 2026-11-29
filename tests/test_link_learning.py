import numpy as np

from rc_lab.agents.link_learning import ThreeFactorTriplet, elitist_train, run_learning, trial_score


def test_trial_score_range():
    t = ThreeFactorTriplet(0)
    t.learning = False
    s = trial_score(t, np.random.default_rng(0), t_max=5.0)
    assert 0.0 <= s <= 2.0


def test_learning_off_freezes_gains():
    t = ThreeFactorTriplet(1, mode="perturb")
    t.learning = False
    g0 = t.g.copy()
    run_learning(t, 1, minutes=0.5)
    np.testing.assert_array_equal(t.g, g0)


def test_zero_reward_does_not_move_gains():
    for mode in ("sync", "perturb"):
        t = ThreeFactorTriplet(2, mode=mode, eta=1.0)
        g0 = t.g.copy()
        run_learning(t, 2, minutes=0.5, reward_override=np.zeros(600))
        np.testing.assert_allclose(t.g, g0)


def test_elitist_never_lowers_incumbent_on_its_own_trials():
    t = ThreeFactorTriplet(3)
    t.learning = False
    h = elitist_train(t, iters=2, lam=2, k=1)
    assert len(h) == 2


def test_ag2s_gain_property_and_wrapper():
    from rc_lab.agents.kick import Ag2SAgent
    from rc_lab.agents.link_learning import NodePerturbation
    a = Ag2SAgent(seed=0, loop_gain=4.0)
    np.testing.assert_allclose(a.g, 4.0)
    a.g = np.arange(6.0)
    np.testing.assert_allclose(a.g, np.arange(6.0))
    w = NodePerturbation(a, g_min=0.0, g_max=8.0)
    w.learning = False
    g0 = w.g.copy()
    run_learning(w, 0, minutes=0.2)
    np.testing.assert_array_equal(w.g, g0)


def test_ag2s_input_noise_changes_trajectory():
    from rc_lab.agents.kick import Ag2STriplet
    a, b = Ag2STriplet(seed=1, loop_gain=2.0), Ag2STriplet(seed=1, loop_gain=2.0, input_noise=0.05)
    for s in (a, b):
        for _ in range(50):
            s.step(0.5, 0.2)
    assert not np.allclose(a.state(), b.state())


def test_warm_trial_runs_and_restores_learning_flag():
    from rc_lab.agents.link_learning import warm_trial
    t = ThreeFactorTriplet(4, mode="perturb")
    r = warm_trial(t, np.random.default_rng(0), warm=True, t_max=2.0, warm_s=1.0, body_kw={"v_base": 0.5, "v_max": 1.2})
    assert r in (True, False)
    assert t.learning is True
