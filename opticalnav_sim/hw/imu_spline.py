"""An IMU's output from poses recorded at uneven times: a spline through them, read off at the IMU's own rate.

``hw.sensing.Imu.read`` takes the last three poses of the world's tick (20 Hz in the viewer) and differences them: a
reading a tick, a staircase of acceleration. Given the poses of a recording (any 4x4 poses at increasing times: the drive's
substeps, a dataset's frames) this makes the readings between them: position by a cubic spline (its second derivative
is the acceleration), rotation by a spline on SO(3) (scipy's RotationSpline, its first derivative the angular rate),
both in the IMU's own frame. Only what the poses hold can come out: a motion faster than half their rate is not in them
and the spline draws it wrong (a pose every T s: nothing is right above 1 / 2T Hz).
"""
from __future__ import annotations

import numpy as np

G = 9.80665   # standard gravity, m/s^2, along the world's -z (as hw.sensing.G)


def imu_from_poses(times, poses, out_times) -> tuple[np.ndarray, np.ndarray]:
    """(specific force, angular rate), N x 3 each, in the frame of the pose at each of ``out_times`` (inside the poses' span):
    ``poses`` K x 4 x 4 (the IMU's frame in the world) at ``times`` (K >= 3, strictly increasing). A level IMU at rest
    reads (0, 0, +G), turning at w about its z axis (0, 0, w)."""
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation, RotationSpline

    t = np.asarray(times, np.float64)
    m = np.asarray(poses, np.float64).reshape(-1, 4, 4)
    if len(t) != len(m) or len(t) < 3 or np.any(np.diff(t) <= 0.0):
        raise ValueError("imu_from_poses: at least 3 poses at strictly increasing times")
    q = np.atleast_1d(np.asarray(out_times, np.float64))
    if q.size and (q.min() < t[0] - 1e-9 or q.max() > t[-1] + 1e-9):
        raise ValueError("imu_from_poses: out_times outside the poses' span")
    q = np.clip(q, t[0], t[-1])
    accel = CubicSpline(t, m[:, :3, 3])(q, 2)
    rot = RotationSpline(t, Rotation.from_matrix(m[:, :3, :3]))
    r = rot(q)
    body = r.inv()
    f = body.apply(accel + np.array([0.0, 0.0, G]))
    w = rot(q, 1)   # scipy's rate is already in the rotating frame's own axes (the IMU's)
    return f, w
