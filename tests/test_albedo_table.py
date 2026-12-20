"""server.mean_reflectance: the reflectance table of the far-surface shortcut from single BSDF samples."""
import numpy as np
import pytest

from opticalnav_sim.server import mean_reflectance


def test_a_lobe_picked_rarely_and_weighed_up_keeps_its_reflectance():
    """pplastic as it samples: diffuse 1 time in 4.3 (its weight the reflectance over that share), else the coat's 4 %."""
    rng = np.random.default_rng(0)
    share, true = 1.0 / 4.3, np.array([0.2, 0.15, 0.1, 0.6])
    diffuse = rng.random(40_000) < share
    lanes = np.where(diffuse[:, None], true / share, 0.0)
    table, count = mean_reflectance(np.full(len(lanes), 2), lanes)
    assert count[2] == len(lanes) and table[2] == pytest.approx(true, rel=0.03)
    old = np.clip(lanes, 0.0, 1.0).mean(0)
    assert old[3] < 0.5 * true[3] and old[:3] == pytest.approx(true[:3], rel=0.03)      # what went wrong: near-infrared alone


def test_limits_and_shapes_hardly_met():
    ids = np.array([1] * 10 + [3] * 2)
    lanes = np.concatenate([np.full((10, 4), 1.4), np.full((2, 4), 0.1)])
    table, _ = mean_reflectance(ids, lanes)
    assert np.all(table[1] == 1.0)                                                       # no surface gives back more than it gets
    assert table[3] == pytest.approx(min(lanes.mean(), 1.0)) and table[0] == pytest.approx(table[3])
    assert mean_reflectance(np.zeros(0, np.int64), np.zeros((0, 4)))[0].shape == (1, 4)
