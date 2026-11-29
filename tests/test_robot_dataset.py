"""opticalnav_sim/robot_dataset.py: the IMU a logged drive gives (truth from the poses, then noise)."""
from __future__ import annotations

import math

import numpy as np

from opticalnav_sim import robot_dataset as rd


def _poses(times, xyz, yaw, pitch=None):
    out = []
    for i, t in enumerate(times):
        c, s = math.cos(yaw[i]), math.sin(yaw[i])
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        p = 0.0 if pitch is None else pitch[i]
        Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1.0, 0], [-math.sin(p), 0, math.cos(p)]])
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = Rz @ Ry, xyz[i]
        out.append(m)
    return np.array(out)


def test_imu_at_rest_reads_gravity_up():
    t = np.arange(0, 2.0, 0.05)
    _, g, a = rd.imu_truth(t, _poses(t, np.zeros((len(t), 3)), np.zeros(len(t))), 100.0)
    assert np.allclose(g, 0, atol=1e-9) and np.allclose(a, [0, 0, rd.GRAVITY], atol=1e-9)


def test_imu_on_a_circle_reads_its_turn_rate_and_the_centripetal_pull():
    """0.5 m/s on a 2 m circle, the IMU facing along the path: yaw rate 0.25 rad/s, 0.125 m/s^2 towards the centre (+y)."""
    w, r = 0.25, 2.0
    t = np.arange(0, 8.0, 0.05)
    xyz = np.stack([r * np.sin(w * t), r * (1 - np.cos(w * t)), np.zeros_like(t)], -1)
    ti, g, a = rd.imu_truth(t, _poses(t, xyz, w * t), 100.0)
    mid = (ti > 1.0) & (ti < 7.0)   # away from the splines' ends
    assert np.allclose(g[mid], [0, 0, w], atol=2e-3)
    assert np.allclose(a[mid], [0, w * w * r, rd.GRAVITY], atol=5e-3)


def test_imu_on_a_slope_sees_gravity_tilted():
    """Standing pitched 10 degrees nose down (Ry(+10)): gravity's reaction has a forward part g sin 10."""
    p = math.radians(10.0)
    t = np.arange(0, 2.0, 0.05)
    _, _, a = rd.imu_truth(t, _poses(t, np.zeros((len(t), 3)), np.zeros(len(t)), np.full(len(t), p)), 100.0)
    assert np.allclose(a, [-rd.GRAVITY * math.sin(p), 0, rd.GRAVITY * math.cos(p)], atol=1e-6)


def test_imu_noise_has_the_datasheet_white_noise_and_a_bias():
    t = np.arange(0, 60.0, 0.01)
    zero = np.zeros((len(t), 3))
    g, a = rd.imu_noise(t, zero, zero, seed=3)
    white = np.std(np.diff(g, axis=0), axis=0) / math.sqrt(2)   # the bias drops out of the differences
    assert np.allclose(white, rd.IMU_NOISE["gyro_noise_density"] / math.sqrt(0.01), rtol=0.05)
    assert np.all(np.abs(g.mean(0)) < 5 * rd.IMU_NOISE["gyro_bias_sigma"])
