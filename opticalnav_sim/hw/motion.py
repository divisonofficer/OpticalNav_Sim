"""A camera's motion within an interval, as the sensors that need it share it: how far the picture moves (the turn, and
the move at a surface 2 m away, in pixels), how many poses that needs (a power of two: few batch sizes on the render
server), and the poses between two (the turn by slerp, the position straight). Used by the camera's motion blur
(SimWorld.shutter_path), a render view's "camera": {"motion"} (server.Renderer.camera_motion_path) and the event
camera's sub-frames (hw.sensing.EventCamera)."""
from __future__ import annotations

import math

import numpy as np

SURFACE_M = 2.0   # the distance at which a camera's move is turned into pixels


def blur_px(focal_px: float, turn_rad: float, move_m: float) -> float:
    """How far the picture moves, in pixels, for a turn and a move of the camera (the move at a surface SURFACE_M away)."""
    return float(focal_px) * (float(turn_rad) + float(move_m) / SURFACE_M)


def turn_and_move(m0: np.ndarray, m1: np.ndarray) -> tuple[float, float]:
    """The turn (radians) and the move (metres) from pose ``m0`` to ``m1`` (4 x 4)."""
    from scipy.spatial.transform import Rotation
    m0, m1 = np.asarray(m0, np.float64), np.asarray(m1, np.float64)
    turn = float(np.linalg.norm(Rotation.from_matrix(m0[:3, :3].T @ m1[:3, :3]).as_rotvec()))
    return turn, float(np.linalg.norm(m1[:3, 3] - m0[:3, 3]))


def steps(px: float, px_per_step: float = 1.5, most: int = 8, spp: int | None = None, least_samples: int = 8) -> int:
    """How many poses for ``px`` pixels of motion: one per ``px_per_step`` pixels, rounded up to a power of two, at most
    ``most``; with ``spp``, only as many as share the samples evenly with at least ``least_samples`` each."""
    k = 1
    while k < most and k < math.ceil(px / px_per_step):
        if spp is not None and (spp % (2 * k) or spp // (2 * k) < least_samples):
            break
        k *= 2
    return min(k, max(1, most))


def between(m0: np.ndarray, m1: np.ndarray, a: float) -> np.ndarray:
    """The pose a share ``a`` of the way from ``m0`` to ``m1``: the turn by slerp, the position straight."""
    if a >= 1.0:
        return np.array(m1, dtype=np.float64)
    from scipy.spatial.transform import Rotation, Slerp
    m0, m1 = np.asarray(m0, np.float64), np.asarray(m1, np.float64)
    m = np.eye(4)
    m[:3, :3] = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([m0[:3, :3], m1[:3, :3]])))([a]).as_matrix()[0]
    m[:3, 3] = m0[:3, 3] + a * (m1[:3, 3] - m0[:3, 3])
    return m
