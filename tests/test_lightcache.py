"""The light cache's table without a GPU: its box, and how sides few samples met take their neighbours' light."""
import numpy as np

from opticalnav_sim import lightcache as lc


def test_box_reaches_past_the_lights_but_not_the_scene():
    lo, cell, dims = lc.box([0, 0, 0], [10, 3, 10], [-100, -1, -2], [100, 50, 100])
    assert cell == lc.CELL_M
    assert np.allclose(lo, [-8, -1.1, -2.1])
    assert np.all(lo + cell * dims >= [18, 6, 18])


def test_box_of_a_large_scene_keeps_the_table_small():
    _, cell, dims = lc.box([0, 0, 0], [500, 10, 500], [-1e4] * 3, [1e4] * 3)
    assert cell > lc.CELL_M and np.prod(dims) <= lc.MAX_CELLS * 1.1


def table(cells):
    return np.zeros((cells * 6, 4)), np.zeros((cells * 6, 4)), np.zeros(cells * 6)


def test_known_sides_keep_their_mean():
    total, weight, count = table(4)
    total[2 * 6 + 1], weight[2 * 6 + 1], count[2 * 6 + 1] = 50 * np.array([1, 2, 3, 4]), 50, 100
    out = lc.spread(total, weight, count, (4, 1, 1))
    assert np.allclose(out[2, 1], [1, 2, 3, 4])


def test_unmet_sides_take_the_same_side_of_their_neighbours():
    total, weight, count = table(5)
    total[0 * 6 + 3], weight[0 * 6 + 3], count[0 * 6 + 3] = 100 * np.ones(4), 100, 100
    total[0 * 6 + 0], weight[0 * 6 + 0], count[0 * 6 + 0] = 700 * np.ones(4), 100, 100
    out = lc.spread(total, weight, count, (5, 1, 1))
    assert np.allclose(out[:, 3], 1) and np.allclose(out[:, 0], 7)
    assert np.all(out > 0)   # sides nobody met anywhere: the scene's mean, never a black hole


def test_an_empty_table_is_dark_and_finite():
    assert np.all(lc.spread(*table(8), (2, 2, 2)) == 0)
