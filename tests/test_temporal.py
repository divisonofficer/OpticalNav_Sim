import math

import numpy as np

from opticalnav_sim.gui import reproject


def camera(x: float) -> np.ndarray:
    """A camera at (x, 1, 0) looking along +z (columns right, up, -forward, as frames.camera_at_position)."""
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)
    m[:3, 3] = (x, 1.0, 0.0)
    return m


def wall_depth(W: int, H: int) -> np.ndarray:
    """A wall at z = 5 facing the camera: the same depth along the view axis everywhere."""
    return np.full((H, W), 5.0, np.float32)


def test_same_camera_is_identity():
    W, H = 64, 48
    view = {"camera_to_world": camera(0.0), "hfov_deg": 60.0}
    img = np.random.default_rng(0).random((H, W, 3)).astype(np.float32)
    valid, warped = reproject({"s0": img}, wall_depth(W, H), view, wall_depth(W, H), view)
    assert valid.all()
    assert np.array_equal(warped["s0"], img)


def test_sideways_move_shifts_pixels_and_drops_the_new_edge():
    W, H = 64, 48
    hfov = 60.0
    pitch = 2 * 5.0 * math.tan(math.radians(hfov) / 2) / W   # metres a pixel at the wall
    old = {"camera_to_world": camera(0.0), "hfov_deg": hfov}
    new = {"camera_to_world": camera(-3 * pitch), "hfov_deg": hfov}   # moved 3 pixels' worth to the camera's right
    img = np.tile(np.arange(W, dtype=np.float32)[None, :, None], (H, 1, 3))   # each column its own value
    valid, warped = reproject({"s0": img}, wall_depth(W, H), old, wall_depth(W, H), new)
    # the new camera's column x sees what the old one saw at x + 3; its last 3 columns were not seen before
    assert valid[:, : W - 3].all() and not valid[:, W - 3:].any()
    assert np.array_equal(warped["s0"][:, : W - 3, 0], img[:, 3:, 0])


def test_a_surface_at_another_depth_is_not_taken():
    W, H = 32, 24
    view = {"camera_to_world": camera(0.0), "hfov_deg": 60.0}
    prev = wall_depth(W, H)
    now = prev.copy()
    now[:, :8] = 2.0   # something closer now (moved in front): the old picture there shows the wall
    valid, _ = reproject({"s0": np.zeros((H, W, 3), np.float32)}, prev, view, now, view)
    assert not valid[:, :8].any() and valid[:, 8:].all()


def test_clip_history_holds_a_firefly_to_the_neighbourhood():
    from opticalnav_sim.gui import clip_history
    rng = np.random.default_rng(1)
    current = (0.5 + 0.05 * rng.standard_normal((16, 16, 3))).astype(np.float32)
    history = np.full((16, 16, 3), 0.5, np.float32)
    history[8, 8] = 50.0   # a firefly the old picture kept
    held = clip_history(history, current, 1.0)
    assert held[8, 8].max() < 0.7
    assert np.allclose(held[0, 0], 0.5, atol=0.1)


def test_gpu_path_matches_the_cpu_one():
    import pytest
    from opticalnav_sim import temporal
    from opticalnav_sim.gui import clip_history
    if not temporal.available():
        pytest.skip("no CUDA torch")
    W, H = 96, 72
    rng = np.random.default_rng(2)
    z = (5.0 + np.linspace(0, 1, W, dtype=np.float32)[None]).repeat(H, 0)
    moved = camera(0.05)
    moved[1, 3] += 0.013   # off the pixel grid vertically too: sample positions exactly on a pixel boundary round
    # differently in float32 (GPU) and float64 (CPU) and pick other taps
    old, new = {"camera_to_world": camera(0.0), "hfov_deg": 70.0}, {"camera_to_world": moved, "hfov_deg": 70.0}
    prev = {"s0": rng.random((H, W, 3)).astype(np.float32)}
    cur = {"s0": rng.random((H, W, 3)).astype(np.float32)}
    valid, warped = reproject(prev, z, old, z, new)
    want = np.where(valid[..., None], clip_history(warped["s0"], cur["s0"], 1.0), cur["s0"])
    got, frac = temporal.start(prev, z, old, z, new, cur, 0.02, 1.0)
    assert abs(frac - valid.mean()) < 1e-6
    assert np.abs(got["s0"] - want).max() < 1e-3
