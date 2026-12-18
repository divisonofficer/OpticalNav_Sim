import numpy as np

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
