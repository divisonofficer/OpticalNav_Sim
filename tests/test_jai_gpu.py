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
