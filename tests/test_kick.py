import numpy as np

from rc_lab.agents import Triplet
from rc_lab.agents.kick import Ag2STriplet, ESNTripletKick, histories, kick_test


def test_histories_shape_and_range():
    H = histories(50, 0.5, np.random.default_rng(0))
    assert set(H) == {"left", "right", "both", "random1", "random2", "random3"}
    for h in H.values():
        assert h.shape == (50, 2) and h.min() >= -1e-12 and h.max() <= 0.5 + 1e-12


def test_ag2s_triplet_low_gain_returns_to_rest():
    r = kick_test(lambda: Ag2STriplet(seed=3, loop_gain=0.5), 0.5, t_drive=2.0, t_silence=30.0, n_rep=2)
    assert r["norm"][-1] < 1e-9


def test_uncoupled_esn_forgets():
    def make():
        t = Triplet(2, plastic=False)
        t.g = t.g * 0
        return ESNTripletKick(t)
    r = kick_test(make, 0.3, t_drive=2.0, t_silence=30.0, n_rep=2)
    assert r["between"][-1] < 1e-6
