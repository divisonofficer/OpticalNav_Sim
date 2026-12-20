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


def test_motion_blur_path_from_the_camera_velocity():
    import math
    from scipy.spatial.transform import Rotation
    M = np.eye(4); M[:3, 3] = (1.0, 2.0, 1.2)
    view = {"camera_to_world": M.tolist(), "width": 512, "height": 384, "hfov_deg": 70.0, "spp": 128,
            "camera": {"motion": {"angular_velocity": [0.0, math.radians(30.0), 0.0], "velocity": [0.5, 0.0, 0.0]}}}
    path, t = Renderer.camera_motion_path(view)
    assert t == pytest.approx(0.03)                       # no exposure given: the auto exposure's longest time
    assert len(path) == 8                                 # 8.5 px of blur at 2 m: 8 poses of 16 samples
    last, first = np.array(path[-1]), np.array(path[0])
    # the exposure ends at camera_to_world: the poses sit at the middles of eight equal parts of it
    assert np.allclose(last[:3, 3], M[:3, 3] - np.array([0.5, 0, 0]) * t / 16)
    turn = Rotation.from_matrix(first[:3, :3]).as_rotvec()[1]
    assert turn == pytest.approx(-math.radians(30.0) * t * 15 / 16)
    still = dict(view, camera={"motion": {"velocity": [0.0, 0.0, 0.0]}})
    assert Renderer.camera_motion_path(still)[0] is None
    slow = dict(view, camera={"motion": {"velocity": [0.01, 0.0, 0.0]}, "exposure_s": 0.005})
    assert Renderer.camera_motion_path(slow) == (None, 0.005)    # under 0.75 px


def test_fixed_time_keeps_auto_gain():
    dark = {"radiance": room(0.0005)}
    free = Renderer._camera_image({"camera": True, "hfov_deg": 70, "seed": 1}, dark)
    fixed = Renderer._camera_image({"camera": {"exposure_s": 0.03, "auto_gain": True}, "hfov_deg": 70, "seed": 1}, dark)
    assert np.allclose(free["exposure"], fixed["exposure"], atol=0.05)


def test_datasheet_profile_adds_fixed_pattern_and_dark_current():
    dark = {"radiance": np.zeros((96, 128, 3), np.float32)}
    base = Renderer._camera_image({"camera": {"exposure_s": 0.5, "gain_db": 24, "noise": False}, "hfov_deg": 70}, dark)
    emva = Renderer._camera_image({"camera": {"exposure_s": 0.5, "gain_db": 24, "noise": False, "profile": "datasheet"},
                                   "hfov_deg": 70}, dark)
    assert base["rgb"].max() == 0                        # no dark current, no DSNU: black
    assert emva["rgb"].mean() > base["rgb"].mean()       # 2.79 e-/s for 0.5 s and DSNU lift the dark frame
    again = Renderer._camera_image({"camera": {"exposure_s": 0.5, "gain_db": 24, "noise": False, "profile": "datasheet"},
                                    "hfov_deg": 70}, dark)
    assert np.array_equal(emva["rgb"], again["rgb"])     # the fixed pattern is the same every frame


def test_binning_lowers_the_noise():
    flat = {"radiance": np.full((96, 128, 3), 0.002, np.float32)}

    def noise(binning):   # two seeds apart: the lens fall-off cancels, the noise does not
        a, b = (Renderer._camera_image({"camera": {"exposure_s": 0.03, "gain_db": 12, "seed": s, "binning": binning},
                                        "hfov_deg": 70}, flat)["rgb"].astype(np.float64) for s in (1, 2))
        return (a - b)[20:-20, 20:-20].std()
    assert noise(4) < 0.65 * noise(1)                        # 1/2 in amplitude, less what quantization adds


def test_lens_plan_holds_the_lens():
    view = {"width": 512, "height": 384, "camera": {"lens": True}}
    k, plan = Renderer.camera_lens_plan(view)
    assert (k.width, k.height) == (512, 384) and k.dist and k.dist[0] < 0        # barrel distortion of the Fujinon
    assert plan.width >= 512 and plan.height >= 384 and plan.map_x.shape == (384, 512)
    assert 60.0 < k.hfov_deg() < 63.0 and plan.hfov_deg > k.hfov_deg()           # 1/1.8" behind a 6 mm lens: ~61 deg (calibrated 61.3)
    with pytest.raises(ValueError):
        Renderer.camera_lens_plan({"width": 512, "height": 512, "camera": {"lens": True}})


def test_rescale_brings_a_smaller_render_to_the_size_asked_for():
    from types import SimpleNamespace
    out = {"radiance": np.random.default_rng(0).random((288, 384, 3), dtype=np.float32),
           "depth": np.full((288, 384), 2.0, np.float32), "instance": np.arange(288 * 384, dtype=np.int32).reshape(288, 384) % 7}
    got = Renderer._rescale(SimpleNamespace(), "rgb", dict(out), 512, 384, upscale=False)
    assert got["radiance"].shape == (384, 512, 3) and got["depth"].shape == (384, 512)
    assert np.allclose(got["depth"], 2.0)
    assert got["instance"].dtype == np.int32 and set(np.unique(got["instance"])) <= set(range(7))   # labels never blended
    assert abs(float(got["radiance"].mean()) - float(out["radiance"].mean())) < 0.01


def test_camera_models_from_the_configuration_registry():
    for name in ("LucidTRI032S", "lucid_tri032s", "oak_d_pro_rgb", "lucid_tdr054s"):
        got = Renderer._camera_image({"camera": name, "hfov_deg": 70, "seed": 1}, {"radiance": room(0.01)})
        assert got["rgb"].dtype == np.uint8 and got["rgb"].shape == (96, 128, 3)


def test_polarization_camera_needs_the_polar_mode_and_gets_the_pose():
    import math
    c2w = np.eye(4).tolist()
    with pytest.raises(ValueError, match="polar"):
        Renderer._camera_image({"camera": "FlirBFS51S5PC", "hfov_deg": 70, "camera_to_world": c2w}, {"radiance": room(0.5)})
    s0 = room(0.5)
    s1, s2 = (0.2 * s0).astype(np.float32), np.zeros_like(s0)
    got = Renderer._camera_image({"camera": {"model": "flir_bfs_51s5pc", "seed": 1}, "hfov_deg": 70, "camera_to_world": c2w},
                                 {"s0": s0, "s1": s1, "s2": s2})
    assert got["rgb"].dtype == np.uint8 and got["rgb"].ndim == 3   # the colour image of a 2x2-polarizer mosaic (half size)


def test_camera_from_render_inverts_camera_to_world():
    from opticalnav_sim.hw.transform import camera_from_render, camera_to_world, rpy_matrix
    m = np.eye(4); m[:3, :3] = rpy_matrix(0.1, -0.2, 0.7); m[:3, 3] = (1.0, 2.0, 0.5)
    assert np.allclose(camera_from_render(camera_to_world(m)), m)


def test_two_cameras_of_one_model_have_their_own_fixed_pattern():
    from types import SimpleNamespace
    from opticalnav_sim.hw import cameras, offload, sensor
    from opticalnav_sim.hw.optics import Intrinsics
    spec = cameras.LucidTRI032S(datasheet=True)
    k = Intrinsics(64, 48, 60.0, 60.0, 31.5, 23.5)
    light = sensor.irradiance(SimpleNamespace(s0=np.full((48, 64, 3), 0.0, np.float64), s1=None, s2=None, intrinsics=k, pose=None), spec)
    a, _ = offload.develop(spec, light, 0.5, 24.0, 1, 1.0, k, None, 0.0, noise=False, unit=1)
    b, _ = offload.develop(spec, light, 0.5, 24.0, 1, 1.0, k, None, 0.0, noise=False, unit=2)
    c, _ = offload.develop(spec, light, 0.5, 24.0, 1, 1.0, k, None, 0.0, noise=False, unit=1)
    assert not np.array_equal(a.data, b.data) and np.array_equal(a.data, c.data)   # DSNU differs by unit, holds per unit


def test_finish_passes_a_new_modality_through():
    out = {"radiance": np.ones((4, 5, 3), np.float32), "rgb_src": np.ones((4, 5, 3)), "tof_phasor": np.zeros((2, 4, 5), np.complex64)}
    got = Renderer._finish("rgb", out, np.float16, preview=False)
    assert "tof_phasor" in got and got["tof_phasor"].dtype == np.complex64 and "rgb_src" not in got
    pol = {k: np.ones((4, 5, 3), np.float32) for k in ("s0", "s1", "s2", "s3")}
    pol["rgb_src"] = np.ones((4, 5, 3), np.float32)
    got = Renderer._finish("polar", pol, np.float16, preview=False, s3=False)
    assert "s3" not in got and "s0" in got                       # what _finish leaves out on request stays out


def test_intensity_lanes_takes_a_numpy_film():
    from opticalnav_sim.server import Resident
    img = np.arange(4 * 5 * 20, dtype=np.float32).reshape(4, 5, 20)
    got = Resident.intensity_lanes(object(), img)
    assert got.shape == (4, 5, 4) and np.array_equal(got[..., 3], img[..., 7])


def test_edmund_35mm_lens_fits_its_datasheet():
    """One-term fit to Edmund #89-410: -20.95 % at the 1/1.8" corner, 102.4 degrees across its width."""
    import math
    from opticalnav_sim.hw import cameras
    lens = cameras.EdmundC35()
    k1, f = lens.dist[0], lens.focal_mm
    xu = math.sqrt(-0.2095 / k1)                                       # where the distortion reaches -20.95 %
    assert abs(f * xu * (1 + k1 * xu * xu) - 4.5) < 0.02               # ... is the corner (half of 9.0 mm)
    x = math.tan(math.radians(51.2))
    assert abs(f * x * (1 + k1 * x * x) - 3.6) < 0.02                  # 102.4 degrees over 7.2 mm


def test_intensity_lanes_with_and_without_phasor_channels():
    """The phasor channels are the film's last 2F+1: kept when there are some, and no empty piece without (dr.concat takes none)."""
    from opticalnav_sim.server import Resident
    plain = Resident.__new__(Resident)
    img = np.arange(4 * 5 * 20, dtype=np.float32).reshape(4, 5, 20)
    got = plain.intensity_lanes(img)
    assert got.shape == (4, 5, 4) and np.array_equal(got[..., 3], img[..., 7])
    phased = Resident.__new__(Resident)
    phased.phasor = (50e6, 90e6)
    film = np.arange(4 * 5 * 25, dtype=np.float32).reshape(4, 5, 25)       # 20 + 2 * 2 + 1
    got = phased.intensity_lanes(film)
    assert got.shape == (4, 5, 9) and np.array_equal(got[..., 4:], film[..., 20:])


def test_a_jai_fusion_gives_both_channels_and_leaves_the_light():
    rad, nir = room(0.02), room(0.01)[..., 0]
    out = {"radiance": rad, "nir": nir}
    got = Renderer._camera_image({"camera": "jai_fs1600d", "seed": 5}, out)
    assert got["rgb"].shape == (96, 128, 3) and got["rgb"].dtype == np.uint8 and got["nir_camera"].shape == (96, 128)
    assert got["nir_linear"].dtype == np.float32 and 0.0 < got["nir_linear"].mean() < 1.0
    assert "nir" not in got and "radiance" not in got                                   # the render's own stay in the reply
    assert np.corrcoef(got["nir_linear"].ravel(), nir.ravel())[0, 1] > 0.9
    again = Renderer._camera_image({"camera": {"model": "jai_fs1600d"}, "seed": 5}, out)
    assert np.array_equal(got["rgb"], again["rgb"]) and np.array_equal(got["nir_linear"], again["nir_linear"])


def test_a_jai_fusions_settings():
    out = {"radiance": np.zeros((48, 64, 3), np.float32), "nir": np.zeros((48, 64), np.float32)}
    take = lambda **cam: Renderer._camera_image({"camera": {"model": "jai_fs1600d", **cam}, "seed": 1}, out)
    assert take()["exposure"].tolist() == pytest.approx([0.03, 24.0]) and 30 < take()["rgb"].mean() < 50      # the black level, in the dark
    assert take(black_level=0.0)["rgb"].mean() < 15
    assert take(max_exposure_s=0.01, max_gain_db=12)["nir_exposure"].tolist() == pytest.approx([0.01, 12.0])
    assert take(exposure_s=0.005)["exposure"][0] == pytest.approx(0.005)
    for bad in (dict(gamma=2.2), dict(max_gain_db=48), dict(black_level=1.0), dict(lens=True)):
        with pytest.raises(ValueError):
            take(**bad)
    with pytest.raises(ValueError, match="both"):
        Renderer._camera_image({"camera": "jai_fs1600d"}, {"radiance": room(1.0)})


def test_a_mosaic_gives_the_polarization_cameras_picture():
    """The light behind each pixel's polarizer ("polar_paths": "mosaic") against the whole Stokes images: the same raw, the same picture."""
    from opticalnav_sim.hw import cameras, sensor
    from opticalnav_sim.hw.optics import Intrinsics
    from opticalnav_sim.hw.transform import camera_from_render, optical_pose
    h, w = 48, 64
    rng = np.random.default_rng(0)
    s0 = 0.2 + 0.3 * rng.random((h, w, 3))
    s1, s2 = 0.3 * s0, -0.2 * s0
    view = {"camera": {"model": "flir_bfs_51s5pc", "noise": False}, "hfov_deg": 70, "camera_to_world": np.eye(4).tolist()}
    whole = Renderer._camera_image(view, {"s0": s0, "s1": s1, "s2": s2})
    chip, f = cameras.IMX250MYR, (w / 2) / np.tan(np.radians(35))
    k, pose = Intrinsics(w, h, f, f, (w - 1) / 2, (h - 1) / 2), optical_pose(camera_from_render(np.eye(4).tolist()))
    a, b = sensor.to_sensor_frame(s1, s2, sensor.sensor_frame_rotation(k, pose))
    t, d = np.radians(2 * sensor.mosaic(chip.cfa, h, w, chip.polarizer_deg)[1])[..., None], (chip.extinction_ratio - 1) / (chip.extinction_ratio + 1)
    got = Renderer._camera_image(view, {"mosaic": 0.5 * (s0 + d * (np.cos(t) * a + np.sin(t) * b))})
    assert np.array_equal(got["rgb"], whole["rgb"]) and got["exposure"] == pytest.approx(whole["exposure"])
    assert got["camera_raw"].shape == (h, w) and got["camera_s0"].shape == (h // 2, w // 2, 3)
    dolp = np.hypot(got["camera_s1"], got["camera_s2"]) / got["camera_s0"]
    assert np.median(dolp) == pytest.approx(np.hypot(0.3, 0.2), abs=0.03)
    with pytest.raises(ValueError, match="polarization sensor"):
        Renderer._camera_image({"camera": True, "hfov_deg": 70}, {"mosaic": s0})
