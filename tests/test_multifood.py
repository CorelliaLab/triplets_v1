import numpy as np

from rc_lab.agents import Braitenberg, Triplet, joint_radius, set_joint_radius, run_multifood
from rc_lab.agents.multifood import joint_matrix


def test_joint_matrix_matches_linearised_step():
    t = Triplet(seed=1, plastic=False)
    t.g = t.g * 0.05  # small: stay near the linear regime
    rng = np.random.default_rng(0)
    xs = [rng.normal(0, 1e-6, e.n_reservoir) for e in t.esns]
    t.x = [x.copy() for x in xs]
    t.h = np.array([e.W_out @ x for e, x in zip(t.esns, xs)])
    # remove the bias so rest is a fixed point of the map being linearised
    saved = [e.W_in[:, 0].copy() for e in t.esns]
    for e in t.esns:
        e.W_in[:, 0] = 0.0
    t.act(np.zeros(6), 1.0, 0.05)
    for e, s in zip(t.esns, saved):
        e.W_in[:, 0] = s
    np.testing.assert_allclose(np.concatenate(t.x), joint_matrix(t) @ np.concatenate(xs), rtol=1e-4, atol=1e-15)


def test_set_joint_radius_hits_target():
    t = Triplet(seed=3, plastic=False)
    for target in (1.0, 1.4, 2.0):
        assert abs(set_joint_radius(t, target) - target) < 1e-2
        assert abs(joint_radius(t) - target) < 1e-2


def test_wipe_and_keep_share_layout_and_braitenberg_eats_all():
    out = run_multifood(Braitenberg(), seed=5)
    assert out["n_eaten"] == 5
    a = run_multifood(Triplet(seed=5, plastic=False), seed=5, t_max=20)
    b = run_multifood(Triplet(seed=5, plastic=False), seed=5, t_max=20, wipe=True)
    np.testing.assert_array_equal(a["foods"], b["foods"])
    assert len(out["path"]) == len(out["seg_id"])
