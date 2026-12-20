import numpy as np
import pytest

from opticalnav_sim.hw.jai_picture import JaiPictures


def _scene(level, nir, h=96, w=128):
    ramp = np.linspace(0.5, 1.5, w, dtype=np.float32)[None, :, None]
    return np.broadcast_to(level * ramp, (h, w, 3)).copy(), np.full((h, w), nir, np.float32)


def test_a_bright_scene_is_clean_and_each_channel_exposes_itself():
    out = JaiPictures()(*_scene(0.3, 0.02))
    assert out["rgb"].shape == (96, 128, 3) and out["nir"].shape == (96, 128) and out["rgb"].dtype == np.uint8
    rgb, nir = out["exposure"]["rgb"], out["exposure"]["nir"]
    assert rgb["gain_db"] == 0.0 and nir["exposure_ms"] == pytest.approx(30.0) and nir["gain_db"] > 3.0
    assert out["rgb"][:, 60:68].std() < 4.0
    assert out["rgb"][:, :10].mean() + 20 < out["rgb"][:, -10:].mean()      # the ramp is there


def test_blackout_leaves_the_black_level_at_full_gain():
    out = JaiPictures()(*_scene(0.0, 0.0))
    assert out["exposure"]["rgb"]["gain_db"] == 24.0 and out["exposure"]["nir"]["gain_db"] == 24.0
    grey = (16.0 / 1023.0) ** 0.45 * 255.0
    assert abs(out["rgb"].mean() - grey) < 3.0 and abs(out["nir"].mean() - grey) < 3.0
    assert 0.0 < out["nir"].std() < 4.0


def test_scaling_the_frame_down_takes_the_noise_with_it():
    dark = _scene(0.004, 0.004)
    whole, crop = (JaiPictures(full_sensor=f)(*dark)["nir"].astype(float).std() for f in (True, False))
    assert whole < 0.5 * crop


def test_the_seed_repeats_a_frame_and_changes_another():
    cam, dark = JaiPictures(), _scene(0.004, 0.004)
    a, b, c = cam(*dark, seed=3), cam(*dark, seed=3), cam(*dark, seed=4)
    assert np.array_equal(a["rgb"], b["rgb"]) and np.array_equal(a["nir"], b["nir"]) and not np.array_equal(a["nir"], c["nir"])
    still = JaiPictures(noise=False)(*dark)["nir"]
    assert still.std() < 1.0


def test_the_render_reply_must_have_both_bands():
    with pytest.raises(ValueError):
        JaiPictures()(np.zeros((8, 8, 3)), np.zeros((4, 4)))


def test_the_linear_output_is_the_light_without_the_black_level():
    cam = JaiPictures(camera="jai_fs1600d")
    radiance, nir = _scene(0.02, 0.02)
    nir[:, 64:] *= 3.0
    out = cam(radiance, nir)["nir_linear"].astype(float)
    assert out.shape == nir.shape and out[:, 70:].mean() / out[:, :58].mean() == pytest.approx(3.0, rel=0.03)
    assert cam(*_scene(0.0, 0.0))["nir_linear"].mean() < 0.002      # dark is dark


def test_it_runs_without_scipy():
    """The VLN laptop has numpy and Pillow alone."""
    import subprocess
    import sys
    code = ("import sys; sys.modules['scipy'] = None; sys.modules['scipy.ndimage'] = None\nimport numpy as np\n"
            "from opticalnav_sim.hw.jai_picture import JaiPictures\n"
            "o = JaiPictures('jai_fs1600d')(np.full((24, 32, 3), .1), np.full((24, 32), .1)); assert o['rgb'].shape == (24, 32, 3)")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(__import__("pathlib").Path(__file__).parents[1]))
