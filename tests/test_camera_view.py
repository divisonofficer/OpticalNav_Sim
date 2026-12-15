"""A render view's "camera": the robot camera's image keeps a dark room dark and noisy, where the preview's per-frame
exposure makes every room equally bright (Renderer._camera_image)."""
import numpy as np
import pytest

from opticalnav_sim.server import Renderer


def room(level: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.uniform(0.2, 1.0, (96, 128, 3)) * level).astype(np.float32)


def test_dark_room_is_darker_with_more_gain():
    lit = Renderer._camera_image({"camera": True, "hfov_deg": 70, "seed": 1}, {"radiance": room(1.0)})
    dark = Renderer._camera_image({"camera": True, "hfov_deg": 70, "seed": 1}, {"radiance": room(0.0005)})
    assert lit["rgb"].dtype == np.uint8 and lit["rgb"].shape == (96, 128, 3)
    assert dark["exposure"][1] > lit["exposure"][1]            # more gain in the dark
    assert dark["rgb"].mean() < lit["rgb"].mean()              # and still darker


def test_fixed_exposure_and_seed():
    view = {"camera": {"exposure_s": 0.01, "gain_db": 6.0}, "hfov_deg": 70, "seed": 3}
    a = Renderer._camera_image(view, {"radiance": room(0.05)})
    b = Renderer._camera_image(view, {"radiance": room(0.05)})
    assert np.allclose(a["exposure"], [0.01, 6.0])
    assert np.array_equal(a["rgb"], b["rgb"])                  # the view's seed fixes the noise


def test_unknown_model():
    with pytest.raises(ValueError):
        Renderer._camera_image({"camera": "Webcam", "hfov_deg": 70}, {"radiance": room(1.0)})
