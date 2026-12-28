"""hw.jai_gpu against hw.jai_picture: the same camera on the GPU."""
import numpy as np
import pytest

from opticalnav_sim.hw.jai_picture import JaiPictures


@pytest.fixture(scope="module")
def mi():
    mitsuba = pytest.importorskip("mitsuba")
    if not hasattr(mitsuba, "variants") or "cuda_rgbn" not in mitsuba.variants():
        pytest.skip("no cuda_rgbn variant in this Mitsuba")
    mitsuba.set_variant("cuda_rgbn")
    try:
        import drjit as dr
        dr.eval(dr.zeros(mitsuba.Float, 4) + 1.0)
    except RuntimeError as exc:
        pytest.skip(f"no CUDA here: {exc}")
    return mitsuba


def scene(level, nir, h=96, w=128):
    """A ramp with texture, a lamp far over saturation and a dark corner."""
    rng = np.random.default_rng(0)
    rgb = level * np.linspace(0.2, 1.8, w)[None, :, None] * (0.5 + rng.random((h, w, 1))) * np.array([1.0, 0.8, 0.5])
    n = nir * np.linspace(1.6, 0.4, w)[None] * (0.5 + rng.random((h, w)))
    rgb[10:16, 20:30], n[40:44, 60:70], rgb[-20:, -20:] = 400 * level, 300 * nir, 0.0
    return rgb.astype(np.float32), n.astype(np.float32)


@pytest.mark.parametrize("model", ["jai_fs1600d", "jai_fs3200d"])
@pytest.mark.parametrize("level", [0.0, 0.0005, 0.02, 1.0])
def test_without_noise_the_pictures_are_the_hosts(mi, model, level):
    from opticalnav_sim.hw.jai_gpu import JaiGpu
    cam, light = JaiPictures(model, noise=False), scene(level, level * 0.7)
    gpu, host = JaiGpu(mi).start(cam, *light)(), cam(*light)
    for band in ("rgb", "nir"):
        a, b = gpu["exposure"][band], host["exposure"][band]
        assert a["exposure_ms"] == pytest.approx(b["exposure_ms"], rel=0.01) and a["gain_db"] == pytest.approx(b["gain_db"], abs=0.05)
        d = np.abs(gpu[band].astype(int) - host[band].astype(int))
        assert gpu[band].shape == host[band].shape and gpu[band].dtype == np.uint8 and d.mean() < 0.4 and d.max() <= 4
    np.testing.assert_allclose(gpu["nir_linear"], host["nir_linear"], atol=0.006)


@pytest.mark.parametrize("level", [0.0005, 0.02])
def test_the_noise_has_the_hosts_strength(mi, level):
    from opticalnav_sim.hw.jai_gpu import JaiGpu
    cam, light, g = JaiPictures("jai_fs1600d"), scene(level, level * 0.7), JaiGpu(mi)
    for band in ("rgb", "nir", "nir_linear"):
        a, b = (np.stack([take(s)[band].astype(float) for s in range(12)]) for take in (lambda s: g.start(cam, *light, seed=s)(), lambda s: cam(*light, seed=s)))
        assert a.std(0).mean() == pytest.approx(b.std(0).mean(), rel=0.05) and a.mean() == pytest.approx(b.mean(), rel=0.01)


def test_the_seed_repeats_a_frame_and_changes_another(mi):
    from opticalnav_sim.hw.jai_gpu import JaiGpu
    cam, light, g = JaiPictures("jai_fs1600d"), scene(0.001, 0.001), JaiGpu(mi)
    a, b, c = (g.start(cam, *light, seed=s)() for s in (3, 3, 4))
    assert np.array_equal(a["rgb"], b["rgb"]) and np.array_equal(a["nir"], b["nir"]) and not np.array_equal(a["nir"], c["nir"])


@pytest.mark.parametrize("mean", [0.3, 4.0, 29.0, 31.0, 400.0, 9000.0])
def test_poisson(mi, mean):
    from scipy import stats
    from opticalnav_sim.hw.jai_gpu import poisson
    n = 400_000
    rng = mi.PCG32(size=n)
    u = rng.next_float32()
    k = np.array(poisson(mi, mi.Float(np.full(n, mean, np.float32)), u, mi.warp.square_to_std_normal(mi.Point2f(rng.next_float32(), rng.next_float32())).x))
    assert k.mean() == pytest.approx(mean, rel=0.01) and k.var() == pytest.approx(mean, rel=0.02)
    at = np.arange(max(0, int(mean - 4 * mean ** 0.5)), int(mean + 4 * mean ** 0.5) + 2)
    assert np.abs(np.searchsorted(np.sort(k), at, side="right") / n - stats.poisson.cdf(at, mean)).max() < 0.005


def test_what_the_gpu_cannot_do_is_left_to_the_host():
    from opticalnav_sim.hw.jai_gpu import JaiGpu
    assert JaiGpu.supports(JaiPictures("jai_fs1600d")) and not JaiGpu.supports(JaiPictures("jai_fs1600d", full_sensor=False))


def lens_view():
    from opticalnav_sim.hw import config, optics
    k = config.CAMERAS["jai_fs1600d"]().intrinsics(0.12)
    plan = optics.render_plan(k)
    return {"width": plan.width, "height": plan.height}, {"model": "jai_fs1600d", "noise": False, "optics": {
        "width": k.width, "height": k.height, "fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "dist": list(k.dist)}}


def test_the_lens_on_the_gpu_is_the_hosts(mi):
    from opticalnav_sim.hw.jai_gpu import JaiGpu
    from opticalnav_sim.server import Renderer
    view, cam = lens_view()
    light = scene(0.02, 0.014, view["height"], view["width"])
    lens, g = Renderer._prism_lens(view, cam), JaiGpu(mi)
    host = Renderer._prism_lit(view, cam, *light)
    for _ in range(2):   # recorded, then replayed
        rgb, nir, h, w = g.through_lens(mi.Float(light[0].ravel()), mi.Float(light[1].ravel()), *light[1].shape, lens)
    assert (w, h) == (cam["optics"]["width"], cam["optics"]["height"])
    for got, want in ((np.array(rgb), host[0]), (np.array(nir), host[1])):   # (OpenCV's remap steps by 1/32 pixel)
        assert np.abs(got - want.ravel()).mean() < 0.01 * want.mean()


def test_a_held_exposure_and_the_meter():
    """The setting a robot's auto exposure holds is the one used, and following the meter's level is what ExposureControl.next does."""
    from opticalnav_sim.hw.sensor import ExposureControl
    from opticalnav_sim.server import Renderer
    view, cam = lens_view()
    radiance, nir = scene(0.02, 0.014, view["height"], view["width"])
    out = Renderer._prism_image({**view}, {**cam, "exposure": [0.002, 3.0], "nir_exposure": [0.004, 0.0]}, {"radiance": radiance, "nir": nir})
    assert out["rgb"].shape[:2] == out["nir_camera"].shape == (cam["optics"]["height"], cam["optics"]["width"])
    np.testing.assert_allclose(out["exposure"], [0.002, 3.0], rtol=1e-3)
    np.testing.assert_allclose(out["nir_exposure"], [0.004, 0.0], atol=1e-6)
    from types import SimpleNamespace
    from opticalnav_sim.hw import config
    spec, light, frame = config.CAMERAS["jai_fs1600d"](), np.full((8, 8), 0.05), SimpleNamespace()
    a, b = (ExposureControl(exposure_s=0.002, gain_db=3.0) for _ in range(2))
    used = a.next(frame, spec, light)
    b.follow(used, b.level(frame, spec, *used, light))
    assert (a.exposure_s, a.gain_db) == pytest.approx((b.exposure_s, b.gain_db))


def test_the_meter_reads_the_same_on_the_gpu(mi):
    from opticalnav_sim.hw.jai_gpu import JaiGpu
    cam, light = JaiPictures("jai_fs1600d", noise=False), scene(0.02, 0.014)
    gpu, host = JaiGpu(mi).start(cam, *light)(), cam(*light)
    for band in ("rgb", "nir"):
        assert gpu["exposure"][band]["level"] == pytest.approx(host["exposure"][band]["level"], rel=0.02)


def test_a_robots_jai_camera_asks_for_its_picture_and_reads_it():
    """robot_view: the "camera" it sends is one the server makes a picture of, and that picture's reading moves the auto exposure on."""
    import threading
    from types import SimpleNamespace
    from opticalnav_sim.hw import config, isp, optics
    from opticalnav_sim.robot_view import RobotSession
    from opticalnav_sim.server import Renderer
    spec = config.CAMERAS["jai_fs1600d"](render_scale=0.12)
    actor, k = SimpleNamespace(name="fusion", spec=spec, state=spec.make_state()), spec.intrinsics()
    plan = optics.render_plan(k)
    view = {"width": plan.width, "height": plan.height, "seed": 5}
    request = {"view": view, "intrinsics": k, "time": 0.0, "pose": np.eye(4)}
    robot = object.__new__(RobotSession)
    robot.lock, robot.settings = threading.RLock(), {"fusion": {"ev": 1.0}}
    cam = robot._gpu_camera("fusion", actor, request)
    assert cam["model"] == "jai_fs1600d" and "exposure" not in cam and cam["target"] == pytest.approx([0.27, 0.27])   # EV +1 on both channels
    radiance, nir = scene(0.02, 0.014, plan.height, plan.width)
    out = Renderer._prism_image(view, cam, {"radiance": radiance, "nir": nir})
    reading = robot._read_gpu(actor, request, out)
    assert reading.picture.shape == (k.height, 2 * k.width, 3) and reading.picture.dtype == np.uint8
    held = robot._gpu_camera("fusion", actor, request)
    assert held["exposure"][0] == pytest.approx(actor.state.exposure.exposure_s) and "nir_exposure" in held
    spec.isp = isp.Isp(tone="reinhard")   # not the stock camera: made on the host
    assert robot._gpu_camera("fusion", actor, request) is None


def test_stray_light_lifts_the_dark_and_off_is_the_camera_as_it_was(mi):
    from opticalnav_sim.hw.jai_gpu import JaiGpu
    light, g = scene(0.02, 0.014), JaiGpu(mi)
    light = tuple(a * np.where(np.arange(a.shape[1]) < a.shape[1] // 4, 0.0, 1.0).reshape((1, -1) + (1,) * (a.ndim - 2)).astype(np.float32) for a in light)
    out = {}
    for veil in (0.0, 0.03):
        cam = JaiPictures("jai_fs1600d", noise=False, veil=veil)
        gpu, host = g.start(cam, *light)(), cam(*light)
        for band in ("rgb", "nir"):
            assert np.abs(gpu[band].astype(int) - host[band].astype(int)).mean() < 0.4, (veil, band)
        lin, lit = host["nir_linear"], light[1] > 0
        lit &= (lin > 0.05) & (lin < 0.9)                                       # not clipped: there the picture is the light
        gain = np.median(lin[lit] / (light[1][lit] + veil * light[1].mean()))
        share = lin[:, 4:20].mean() / gain / light[1].mean()
        assert gpu["nir_linear"][:, 4:20].mean() == pytest.approx(host["nir_linear"][:, 4:20].mean(), abs=0.002)
        out[veil] = share
    assert abs(out[0.0]) < 1e-3 and out[0.03] == pytest.approx(0.03, rel=0.05)
    plain = JaiPictures("jai_fs1600d", noise=False)(*light)
    assert np.array_equal(plain["nir"], JaiPictures("jai_fs1600d", noise=False, veil=0.0)(*light)["nir"])


def test_a_camera_that_collects_less_light_sees_a_dimmer_scene(mi):
    from opticalnav_sim.hw.jai_gpu import JaiGpu
    light, less = scene(0.2, 0.14), JaiPictures("jai_fs1600d", light=0.05)
    dim, full = JaiPictures("jai_fs1600d")(*(a * np.float32(0.05) for a in light), seed=3), JaiPictures("jai_fs1600d")(*light, seed=3)
    host, gpu = less(*light, seed=3), JaiGpu(mi).start(less, *light, seed=3)()
    for band in ("rgb", "nir"):
        assert np.abs(host[band].astype(int) - dim[band].astype(int)).mean() < 0.1
        asked = [10 ** (o["exposure"][band]["gain_db"] / 20) * o["exposure"][band]["exposure_ms"] for o in (gpu, host, full)]
        assert asked[0] == pytest.approx(asked[1], rel=0.02) and asked[1] > 5 * asked[2]   # a longer time, then more gain
