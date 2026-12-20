import numpy as np
import pytest

from opticalnav_sim.hw.sim import nir_as_stokes, suppress_fireflies


def _wall(seed=0, shape=(60, 80)):
    rng = np.random.default_rng(seed)
    return (3.0 * rng.gamma(40.0, 1.0 / 40.0, shape)).astype(np.float32)   # a flat wall, 16 % noise


def test_single_pixel_outliers_go_and_the_mean_stays():
    a = _wall()
    hot = a.copy()
    ys, xs = np.array([5, 20, 33, 47]), np.array([7, 40, 12, 66])
    hot[ys, xs] = 60.0
    (out,), share = suppress_fireflies([hot])
    assert np.all(out[ys, xs] < 6.0)
    assert 0 < share < 0.01
    assert abs(out.mean() / a.mean() - 1) < 0.01


def test_features_two_pixels_wide_lines_and_a_step_edge_stay():
    a = _wall()
    a[20:22, 10:12] = 30.0      # a 2 x 2 patch (a small lamp)
    a[40, 5:30] = 30.0          # a one pixel line (a wire)
    a[:, 60:] *= 4.0            # a step edge
    (out,), _ = suppress_fireflies([a])
    assert np.allclose(out[20:22, 10:12], 30.0)
    assert np.allclose(out[40, 5:30], 30.0)
    assert abs(out[:, 62:].mean() / a[:, 62:].mean() - 1) < 0.01      # noise outliers inside it may go, its level stays
    assert abs(out[:, :58].mean() / a[:, :58].mean() - 1) < 0.01
    assert out[:, 60:].min() > 4.0   # no dark pixels pulled in from the other side


def test_stokes_components_of_a_pixel_are_replaced_together():
    s0 = _wall(1)
    s1 = _wall(2) - 3.0
    s0[10, 10], s1[10, 10] = 80.0, 50.0
    (o0, o1), _ = suppress_fireflies([s0, s1])
    assert o0[10, 10] < 6.0 and abs(o1[10, 10]) < 6.0


def test_nir_as_stokes_filters_only_when_asked():
    nir = _wall(3)
    nir[8, 8] = 90.0
    raw = nir_as_stokes({"nir": nir})
    assert raw["s0"][8, 8, 0] == 90.0
    clean = nir_as_stokes({"nir": nir}, fireflies=True)
    assert clean["s0"][8, 8, 0] < 6.0 and clean["s0"].shape == (*nir.shape, 3)
    pol = nir_as_stokes({"nir_s0": nir, "nir_s1": np.zeros_like(nir)}, fireflies=True)
    assert pol["s0"][8, 8, 0] < 6.0 and "s1" in pol


# --- fireflies.PassCap: a frame's passes compared on the GPU ------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mi():
    mitsuba = pytest.importorskip("mitsuba")
    if not hasattr(mitsuba, "variants") or "cuda_rgbn_polarized" not in mitsuba.variants():   # (a bare package without its build)
        pytest.skip("no cuda_rgbn_polarized variant in this Mitsuba")
    mitsuba.set_variant("cuda_rgbn_polarized")
    try:
        import drjit as dr
        dr.eval(dr.zeros(mitsuba.Float, 4) + 1.0)
    except RuntimeError as exc:
        pytest.skip(f"no CUDA here: {exc}")
    return mitsuba


def _passes(k=16, shape=(64, 96), channels=19, seed=0):
    """A Stokes film of a noisy wall, 20 % polarized: R, G, B then S0..S3 as R, G, B, N."""
    rng = np.random.default_rng(seed)
    level = 0.2 * rng.gamma(4.0, 0.25, (k, *shape, 1))
    nir = 0.1 * rng.gamma(4.0, 0.25, (k, *shape, 1))
    s0 = np.concatenate([level, 0.8 * level, 0.5 * level, nir], -1)
    return np.concatenate([s0[..., :3], s0, 0.2 * s0, -0.1 * s0, 0.0 * s0], -1).astype(np.float32)


def _cap(mi, x, **kw):
    from opticalnav_sim.fireflies import PassCap
    c = PassCap(mi, **kw)
    for one in x:
        c.add(mi.TensorXf(one))
    return np.array(c.result())


def test_pass_cap_takes_a_light_of_one_pass_and_keeps_the_level(mi):
    x = _passes()
    clean = x.mean(0)
    hot = x.copy()
    ys, xs = np.array([5, 20, 33, 47, 60]), np.array([7, 40, 12, 66, 90])
    vis = [0, 1, 2] + [3 + 4 * s + c for s in range(4) for c in range(3)]
    for y, xx, p in zip(ys, xs, (0, 3, 7, 11, 15)):
        hot[p, y, xx, vis] *= 400.0
    out = _cap(mi, hot)
    assert np.all(hot.mean(0)[ys, xs, 0] > 2.0)                   # plainly averaged: dots
    assert np.all(out[ys, xs, 0] < 0.5)
    total = hot.mean(0)[..., 0].mean()
    assert abs(out[..., 0].mean() / total - 1) < 0.03             # their light stays in the picture
    assert abs(out[..., 6].mean() / clean[..., 6].mean() - 1) < 0.02   # the near-infrared lane knows nothing of it
    assert np.allclose(out[..., 7], 0.2 * out[..., 3], rtol=1e-3, atol=1e-5)    # S1 / S0 as rendered
    assert np.allclose(out[..., 11], -0.1 * out[..., 3], rtol=1e-3, atol=1e-5)


def test_pass_cap_keeps_small_steady_lights_and_edges(mi):
    x = _passes(seed=1)
    x[:, 30, 40] *= 200.0         # one pixel, in every pass: a distant lamp
    x[:, 10, 5:60] *= 30.0        # a one pixel line
    x[:, :, 70:] *= 10.0          # a step edge
    plain, out = x.mean(0), _cap(mi, x)
    assert abs(out[30, 40, 0] / plain[30, 40, 0] - 1) < 0.25      # only its brightest passes come down a little
    assert abs(out[10, 5:60, 0].mean() / plain[10, 5:60, 0].mean() - 1) < 0.05
    assert abs(out[:, 71:, 0].mean() / plain[:, 71:, 0].mean() - 1) < 0.03
    assert abs(out[:, 50:69, 0].mean() / plain[:, 50:69, 0].mean() - 1) < 0.05


def test_pass_cap_intensity_only_matches_the_whole_film_and_black_stays_black(mi):
    x = _passes(k=4, seed=2)
    x[:, :20] = 0.0
    x[2, 40, 40] *= 300.0
    whole, some = _cap(mi, x), _cap(mi, x, intensity_only=True)
    assert np.allclose(whole[..., [0, 1, 2, 6]], some[..., [0, 1, 2, 6]], rtol=1e-4, atol=1e-6)
    assert np.all(whole[:20] == 0.0)
    assert np.allclose(_cap(mi, x[:1]), x[0])                     # one pass: nothing to compare


def test_pass_cap_lights_no_patch_around_a_firefly(mi):
    x = _passes(k=4, seed=3)
    x[1, 20:24, 20:24:3] *= 500.0     # a few fireflies in one corner
    out, clean = _cap(mi, x)[..., 0], _passes(k=4, seed=3).mean(0)[..., 0]
    gain = lambda part: out[part].mean() / clean[part].mean()
    near, far = gain(np.s_[12:19, 12:32]), gain(np.s_[40:60, 60:90])
    assert abs(near / far - 1) < 0.05     # a gain around them made that corner flash in a video
