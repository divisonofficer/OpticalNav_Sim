import numpy as np
import pytest

from opticalnav_sim import server


class Fake:
    """A Renderer's denoising calls, each with the guide it was given."""
    kernel_history = False

    def __init__(self):
        self.seen = []

    def _denoise(self, mode, img, guide=None, upscale=False):
        self.seen.append(guide)
        return img

    def _denoise_stokes(self, mode, s0, s1, s2, guide=None):
        self.seen.append(guide)
        return s0, s1, s2


@pytest.mark.parametrize("mode, channels", [("rgb", 3), ("polar", 15)])
def test_the_near_infrared_image_is_denoised_with_its_own_guide(mode, channels):
    """It had none: the wood wall and the floor of a day's near-infrared came out wrinkled, 64 spp 5.5 of 255 against 3.2 with it."""
    img = np.ones((4, 6, channels), np.float32)
    key = ("s", "base", mode, 6, 4, 60.0, 16, 0, True)
    r = Fake()
    outs, *_ = server.Renderer._assemble(r, key, [np.eye(4)], {0: [[img]], 1: [[img]]}, {}, 0.0, ["rgb guide"], ["nir guide"])
    assert sorted(r.seen) == ["nir guide", "rgb guide"]
    assert any(k.startswith("nir") for k in outs[0])
    r = Fake()      # a server without guides
    server.Renderer._assemble(r, key, [np.eye(4)], {0: [[img]], 1: [[img]]}, {}, 0.0)
    assert r.seen == [None, None]


@pytest.fixture(scope="module")
def gpu():
    mi = pytest.importorskip("mitsuba")
    if not hasattr(mi, "variants") or "cuda_rgbn" not in mi.variants():
        pytest.skip("no cuda_rgbn variant in this Mitsuba")
    mi.set_variant("cuda_rgbn")
    try:
        import drjit as dr
        dr.eval(dr.zeros(mi.Float, 4) + 1.0)
    except RuntimeError as exc:
        pytest.skip(f"no CUDA here: {exc}")
    return mi


@pytest.mark.parametrize("bands", ["both", "rgb", "nir"])
def test_denoised_on_the_gpu_as_on_the_host(gpu, bands):
    """_denoise_gpu against _denoise: a noisy picture with fireflies (one in a corner), an infinity and a NaN."""
    import types
    h, w = 48, 64
    rng = np.random.default_rng(0)
    img = (rng.gamma(1.0, 0.5, (h, w, 4)) * np.linspace(0.2, 1.0, w)[None, :, None]).astype(np.float32)
    img[0, 0], img[20, 30], img[40, 10, 3], img[5, 5, 1], img[30, 50, 0] = 90.0, 500.0, 70.0, np.nan, -1.0
    albedo, nir_albedo = rng.random((h, w, 3)).astype(np.float32), rng.random((h, w)).astype(np.float32)
    normals = np.zeros((h, w, 3), np.float32)
    normals[..., 1] = 1.0
    r = types.SimpleNamespace(mi=gpu, denoisers={})
    guide = [gpu.Float(a.ravel()) for a in (albedo, normals, nir_albedo)]
    for _ in range(2):   # recorded, then replayed
        new = server.Renderer._denoise_gpu(r, gpu.TensorXf(img), guide, np.eye(4), bands)
    assert sorted(new) == {"both": [0, 1], "rgb": [0], "nir": [1]}[bands]
    want = {0: (img[..., :3], albedo), 1: (np.repeat(img[..., 3:], 3, 2), np.repeat(nir_albedo[..., None], 3, 2))}
    for band, tensor in new.items():
        old = server.Renderer._denoise(r, "rgb", want[band][0], (want[band][1], normals, np.eye(4)))
        assert np.array(tensor).shape == (h, w, 3)
        np.testing.assert_allclose(np.array(tensor), old, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("bands", ["both", "rgb", "nir"])
@pytest.mark.parametrize("half", [False, True])
def test_a_polarized_view_denoised_on_the_gpu_as_on_the_host(gpu, bands, half):
    """_denoise_gpu_stokes against _denoise_stokes: a partly polarized film with fireflies."""
    import types
    h, w = 48, 64
    rng = np.random.default_rng(1)
    s0 = (rng.gamma(1.0, 0.5, (h, w, 4)) * np.linspace(0.2, 1.0, w)[None, :, None]).astype(np.float32)
    s0[0, 0], s0[20, 30], s0[40, 10, 3] = 90.0, 500.0, 70.0
    s = [s0] + [(s0 * a * rng.uniform(0.5, 1.0, (h, w, 1))).astype(np.float32) for a in (0.3, -0.2, 0.01)]
    film = np.concatenate([s0[..., :3], *s], 2)
    albedo, nir_albedo = rng.random((h, w, 3)).astype(np.float32), rng.random((h, w)).astype(np.float32)
    normals = np.zeros((h, w, 3), np.float32)
    normals[..., 1] = 1.0
    r = types.SimpleNamespace(mi=gpu, denoisers={})
    r._denoise = lambda *a, **k: server.Renderer._denoise(r, *a, **k)
    guide = [gpu.Float(a.ravel()) for a in (albedo, normals, nir_albedo)]
    for _ in range(2):   # recorded, then replayed
        out, unpack = server.Renderer._denoise_gpu_stokes(r, gpu.TensorXf(film), guide, np.eye(4), bands, half)
    got = unpack(np.array(out))
    assert sorted(got) == {"both": [0, 1], "rgb": [0], "nir": [1]}[bands]
    for band, image in got.items():
        assert image.dtype == (np.float16 if half else np.float32)
        pick = (lambda a: a[..., :3]) if band == 0 else (lambda a: np.repeat(a[..., 3:], 3, 2))
        old = server.Renderer._denoise_stokes(r, "rgb", *(pick(a) for a in s[:3]),
                                              (albedo if band == 0 else np.repeat(nir_albedo[..., None], 3, 2), normals, np.eye(4)))
        want = np.concatenate([*old, pick(s[3])], 2) if band == 0 else np.stack([a @ server.LUMA for a in (*old, pick(s[3]))], 2)
        np.testing.assert_allclose(image, want, rtol=2e-3 if half else 1e-3, atol=2e-3 if half else 1e-4)


def test_the_last_views_jpeg_is_made_when_asked_for():
    r = Fake()
    server.Renderer._keep_last(r, ("s", "base", "rgb", 6, 4, 60.0, 16, 0, True), np.eye(4), {"radiance": np.ones((4, 6, 3), np.float32)}, {})
    assert "jpeg" not in r.last_view and r.last_view["meta"]["seq"] == 1
    assert server.Renderer.last_jpeg(r.last_view)[:2] == b"\xff\xd8" and "jpeg" in r.last_view
