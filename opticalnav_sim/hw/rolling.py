"""A rolling shutter: each row of the sensor is exposed a little later than the one above it, so a camera that moves while it
is read out sees the scene from a different pose in every row (the skew of a turning camera, the wobble of a fast one).

The render server draws one view, at the pose of the frame's end (the last row). The rows exposed earlier saw the scene from where
the camera was before: ``apply`` makes each band of rows by moving that render to the band's pose by its depth
(hw.events.warp: every pixel to where it lands, the nearest one seen), the way the event camera's sub-frames are made. It is an
approximation: a surface a pose could not see (just uncovered by the move) keeps the reference's pixel, and the bands are cut in the
pinhole image before the lens bends them (exact for a lens without distortion; with a strong barrel lens the bands curve). Cost:
one render with its depth, and one warp a band (a power of two, at most 32, one per ~1.5 px of skew).
"""
from __future__ import annotations

import numpy as np

from . import events, motion


def bands(skew_px: float, height: int, most: int = 32) -> int:
    """How many row bands for ``skew_px`` pixels of skew over the readout (1 per 1.5 px, a power of two); 1: not worth it."""
    if skew_px < 0.75:
        return 1
    return min(motion.steps(skew_px, px_per_step=1.5, most=most), max(1, height // 4))


def apply(out: dict, ref_pose, poses, hfov_deg: float) -> dict:
    """``out`` (the server's arrays: images H x W [x C] and ``depth`` H x W) with row band ``k`` as seen from ``poses[k]``
    (4x4 camera-to-world, the render server's convention; the last is the reference's own, ``ref_pose``). The images are the
    arrays whose first two sizes are the depth's, ``depth`` itself is kept."""
    depth = np.asarray(out["depth"], np.float64)
    h, w = depth.shape
    k = len(poses)
    edges = np.linspace(0, h, k + 1).round().astype(int)
    keys = [n for n, a in out.items() if n != "depth" and isinstance(a, np.ndarray) and a.ndim >= 2 and a.shape[:2] == (h, w)]
    new = {n: np.array(out[n], copy=True) for n in keys}
    index = np.arange(h * w, dtype=np.float64).reshape(h, w)
    for j in range(k):
        r0, r1 = edges[j], edges[j + 1]
        if r1 <= r0 or np.allclose(poses[j], ref_pose):
            continue
        src, _ = events.warp(index, depth, ref_pose, poses[j], hfov_deg)
        src = np.where(np.isnan(src), index, src).astype(np.int64)[r0:r1].ravel()
        for n in keys:
            flat = np.asarray(out[n]).reshape(h * w, -1)
            new[n][r0:r1] = flat[src].reshape((r1 - r0,) + np.asarray(out[n]).shape[1:])
    return dict(out, **new)
