"""hw.motion: the one rule for how many poses a camera's motion within an interval needs."""
import math

import numpy as np

from opticalnav_sim.hw import motion


def test_steps_power_of_two_capped_and_sample_aware():
    assert motion.steps(1.0) == 1 and motion.steps(2.0) == 2 and motion.steps(5.0) == 4 and motion.steps(100.0) == 8
    assert motion.steps(100.0, spp=32) == 4          # 8 poses would leave 4 samples each
    assert motion.steps(100.0, spp=24) == 2          # 4 poses would leave 6 samples each
    assert motion.steps(100.0, most=16, px_per_step=1.0) == 16


def test_blur_and_between():
    m0 = np.eye(4)
    m1 = np.eye(4); c, s = math.cos(0.1), math.sin(0.1); m1[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; m1[:3, 3] = (0.4, 0, 0)
    turn, move = motion.turn_and_move(m0, m1)
    assert abs(turn - 0.1) < 1e-9 and abs(move - 0.4) < 1e-9
    assert abs(motion.blur_px(100.0, turn, move) - 100.0 * (0.1 + 0.2)) < 1e-9
    half = motion.between(m0, m1, 0.5)
    assert np.allclose(half[:3, 3], (0.2, 0, 0)) and abs(motion.turn_and_move(m0, half)[0] - 0.05) < 1e-9
