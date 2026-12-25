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


@pytest.mark.parametrize("bands", ["both", "rgb", "nir"])
def test_a_mosaic_is_denoised_angle_by_angle(gpu, bands):
    """_denoise_gpu_mosaic: each polarizer's pixels as a picture of their own, against _denoise on the host."""
    import types
    h, w = 48, 64
    rng = np.random.default_rng(2)
    film = np.zeros((h, w, 19), np.float32)
    film[..., 3:7] = rng.gamma(1.0, 0.5, (h, w, 4)) * np.linspace(0.2, 1.0, w)[None, :, None]
    film[::2, ::2, 3:7] *= 3.0                                              # one angle far brighter: it must not leak into the others
    film[20, 30, 3:7] = 300.0
    albedo, nir_albedo, normals = rng.random((h, w, 3)).astype(np.float32), rng.random((h, w)).astype(np.float32), np.zeros((h, w, 3), np.float32)
    normals[..., 1] = 1.0
    r = types.SimpleNamespace(mi=gpu, denoisers={})
    for _ in range(2):   # recorded, then replayed
        out, unpack = server.Renderer._denoise_gpu_mosaic(r, gpu.TensorXf(film), [gpu.Float(a.ravel()) for a in (albedo, normals, nir_albedo)], np.eye(4), bands)
    got = unpack(np.array(out))
    assert {b: a.shape for b, a in got.items()} == {b: (h, w, 3 if b == 0 else 1) for b in {"both": (0, 1), "rgb": (0,), "nir": (1,)}[bands]}
    for band, image in got.items():
        angles = [film[..., 3:6][dy::2, dx::2] if band == 0 else film[..., 6][dy::2, dx::2] for dy in (0, 1) for dx in (0, 1)]
        gain = server.dot_gain([(a, server.despeckle(a)) for a in angles])      # one for the four angles, or it would pass for polarization
        assert gain > 1.0
        for dy in (0, 1):
            for dx in (0, 1):
                cut = np.s_[dy::2, dx::2]
                light = film[..., 3:6][cut] if band == 0 else np.repeat(film[..., 6:7][cut], 3, 2)
                guide = albedo[cut] if band == 0 else np.repeat(nir_albedo[cut][..., None], 3, 2)
                old = server.Renderer._denoise(r, "rgb", light, (guide, normals[cut], np.eye(4)), gain=gain)
                np.testing.assert_allclose(image[cut], old if band == 0 else (old @ server.LUMA)[..., None], rtol=1e-3, atol=1e-4)


def test_the_guides_show_what_is_behind_a_pane(gpu):
    """Stopped at the glass, everything behind it had the albedo 0 and the pane's normal."""
    mi = gpu
    T = mi.ScalarTransform4f
    wall = {"type": "rectangle", "to_world": T().translate([0, 0, -3]).rotate([0, 1, 0], 30).scale(4),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.6, 0.3, 0.1]}}}
    pane = {"type": "cube", "to_world": T().scale([5, 5, 0.01]), "bsdf": {"type": "dielectric"}}

    def guides(through, **more):
        r = server.Resident.__new__(server.Resident)
        r.mi, r.scene = mi, mi.load_dict({"type": "scene", "wall": wall, **more})
        c2w = np.eye(4)
        c2w[2, 3] = 2.0
        return [np.array(x) for x in r.guide_images(c2w, 16, 12, 40.0, through)]

    bare, seen, first = guides(False), guides(True, pane=pane), guides(False, pane=pane)
    for a, b in zip(bare, seen):
        np.testing.assert_allclose(b, a, atol=1e-3)
    assert bare[0].max() > 0.5 and first[0].max() == 0.0


@pytest.mark.parametrize("bands", ["both", "rgb", "nir"])
def test_lamps_seen_directly_keep_their_light(gpu, bands):
    """The guides mark the pixels showing an emitter, and those keep the denoiser's input, on the GPU as on the host."""
    import types
    mi = gpu
    r = server.Resident.__new__(server.Resident)
    r.mi, r.scene = mi, mi.load_dict({"type": "scene", "lamp": {"type": "rectangle", "to_world": mi.ScalarTransform4f().translate([0, 0, -1]).scale(0.2),
                                                               "emitter": {"type": "area", "radiance": {"type": "rgb", "value": 100.0}}}})
    h, w = 48, 64
    g = r.guide_images(np.eye(4), w, h, 60.0)
    lamps = np.array(g.lamps).reshape(h, w) > 0.5
    assert lamps[h // 2, w // 2] and not lamps[0, 0] and len(g) == 3

    img = np.random.default_rng(3).gamma(4.0, 0.25, (h, w, 4)).astype(np.float32)
    img[lamps] = 100.0
    albedo, nir_albedo, normals = np.full((h, w, 3), 0.5, np.float32), np.full((h, w), 0.5, np.float32), np.zeros((h, w, 3), np.float32)
    normals[..., 1] = 1.0
    d = types.SimpleNamespace(mi=mi, denoisers={})
    guide = server.Guides([mi.Float(a.ravel()) for a in (albedo, normals, nir_albedo)], g.lamps)
    new = server.Renderer._denoise_gpu(d, mi.TensorXf(img), guide, np.eye(4), bands)
    for band, tensor in new.items():
        light = img[..., :3] if band == 0 else np.repeat(img[..., 3:], 3, 2)
        old = server.Renderer._denoise(d, "rgb", light, (albedo, normals, np.eye(4), lamps))
        np.testing.assert_allclose(np.array(tensor), old, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(old[lamps], 100.0, rtol=2e-2)    # (despeckle's dot_gain aside)


def test_the_guides_pass_the_lights_the_camera_passes(gpu):
    """A hidden light in front of a wall: no lamp in the mask, and the wall in the guides."""
    mi = gpu
    T = mi.ScalarTransform4f
    wall = {"type": "rectangle", "to_world": T().translate([0, 0, -3]).scale(4), "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.6, 0.3, 0.1]}}}
    box = {"type": "rectangle", "id": "light_hidden_a", "to_world": T().translate([0, 0, -1]), "emitter": {"type": "area", "radiance": {"type": "rgb", "value": 5.0}}}
    r = server.Resident.__new__(server.Resident)
    r.mi, r.scene = mi, mi.load_dict({"type": "scene", "wall": wall, "light_hidden_a": box})
    for hidden, lamp in ((None, 1.0), (server.HIDDEN_LIGHT_PREFIX, 0.0)):
        r.hidden = hidden
        r.__dict__.pop("_unseen_table", None), r.__dict__.pop("_unseen_shapes", None)
        g = r.guide_images(np.eye(4), 16, 12, 40.0)
        assert np.array(g.lamps).mean() == lamp
        assert np.isclose(np.array(g[0]).max(), 0.0 if hidden is None else 0.6, atol=1e-3)


def test_a_lamps_rim_is_in_the_mask(gpu):
    """A pixel a lamp covers beside its centre: lit in the picture, so in the mask."""
    mi = gpu
    half = 11.3 / 32 * np.tan(np.radians(30.0))   # 11.3 pixels either side of the middle of 64: column 11.5's centre misses
    r = server.Resident.__new__(server.Resident)
    r.mi, r.scene = mi, mi.load_dict({"type": "scene", "lamp": {"type": "rectangle", "to_world": mi.ScalarTransform4f().translate([0, 0, -1]).scale(float(half)),
                                                               "emitter": {"type": "area", "radiance": {"type": "rgb", "value": 1.0}}}})
    lamps = np.array(r.guide_images(np.eye(4), 64, 48, 60.0).lamps).reshape(48, 64) > 0.5
    assert lamps[24].sum() == 24


def test_bright_surfaces_keep_their_light_by_s0(gpu):
    """A bright patch that is no emitter keeps the input; polarized, S0 decides for all four angles, each under the level."""
    import types
    mi = gpu
    h, w = 48, 64
    s0 = np.random.default_rng(4).gamma(4.0, 0.25, (h, w, 4)).astype(np.float32)
    s0[10:20, 10:20] = 15.0
    film = np.concatenate([s0[..., :3], s0, np.zeros((h, w, 12), np.float32)], 2)
    albedo, nir_albedo, normals = np.full((h, w, 3), 0.5, np.float32), np.full((h, w), 0.5, np.float32), np.zeros((h, w, 3), np.float32)
    normals[..., 1] = 1.0
    d = types.SimpleNamespace(mi=mi, denoisers={})
    d._denoise = lambda *a, **k: server.Renderer._denoise(d, *a, **k)
    out, unpack = server.Renderer._denoise_gpu_stokes(d, mi.TensorXf(film), [mi.Float(a.ravel()) for a in (albedo, normals, nir_albedo)], np.eye(4), "rgb")
    got = unpack(np.array(out))[0]
    old = server.Renderer._denoise_stokes(d, "rgb", s0[..., :3], np.zeros((h, w, 3), np.float32), np.zeros((h, w, 3), np.float32), (albedo, normals, np.eye(4)))
    for image in (got[..., :3], old[0]):
        np.testing.assert_allclose(image[12:18, 12:18], 15.0, rtol=2e-2)
    np.testing.assert_allclose(got[..., 3:6], 0.0, atol=1e-3)   # no polarization made up by the mask
