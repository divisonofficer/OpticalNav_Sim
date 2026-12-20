"""path_nocaustics's cheaper polarized paths against whole Mueller matrices: polar_first (matrices up to the first rough vertex, the
intensity from there on), stokes_rows (the rows S0..S2 need) and analyzer_deg (one row: a linear polarizer)."""
import numpy as np
import pytest


@pytest.fixture(scope="module")
def mi():
    mitsuba = pytest.importorskip("mitsuba")
    if not hasattr(mitsuba, "variants") or "cuda_rgbn_polarized" not in mitsuba.variants():
        pytest.skip("no cuda_rgbn_polarized variant in this Mitsuba")
    mitsuba.set_variant("cuda_rgbn_polarized")
    try:
        import drjit as dr
        dr.eval(dr.zeros(mitsuba.Float, 4) + 1.0)
        mitsuba.load_dict({"type": "path_nocaustics", "polar_first": True, "stokes_rows": 3})
    except RuntimeError as exc:
        pytest.skip(f"no CUDA, or a path_nocaustics without polar_first: {exc}")
    return mitsuba


@pytest.fixture(scope="module")
def room(mi):
    """A shiny plastic floor, two bright walls, a mirror and a lamp: light that bounces, polarized where the floor and the mirror reflect it."""
    T = mi.ScalarTransform4f
    wall = {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.8, 0.7, 0.6]}}
    return mi.load_dict({
        "type": "scene",
        "floor": {"type": "rectangle", "to_world": T().rotate([1, 0, 0], -90).scale(3),
                  "bsdf": {"type": "pplastic", "alpha": 0.15, "diffuse_reflectance": {"type": "rgb", "value": [0.5, 0.4, 0.3]}}},
        "back": {"type": "rectangle", "to_world": T().translate([0, 1, -3]).scale(3), "bsdf": wall},
        "side": {"type": "rectangle", "to_world": T().translate([-3, 1, 0]).rotate([0, 1, 0], 90).scale(3), "bsdf": wall},
        "mirror": {"type": "rectangle", "to_world": T().translate([1.6, 0.8, -1.5]).rotate([0, 1, 0], -50).scale(0.7), "bsdf": {"type": "conductor"}},
        "lamp": {"type": "rectangle", "to_world": T().translate([0, 3.2, 0]).rotate([1, 0, 0], 90).scale(0.6),
                 "emitter": {"type": "area", "radiance": {"type": "rgb", "value": 8.0}}},
        "sensor": {"type": "perspective", "fov": 60, "to_world": T().look_at(origin=[0, 1.2, 3.2], target=[0, 0.5, 0], up=[0, 1, 0]),
                   "film": {"type": "hdrfilm", "width": 96, "height": 72, "rfilter": {"type": "box"}}}})


def _stokes(mi, scene, seed, **options):
    it = mi.load_dict({"type": "stokes", "reference_axis": mi.ScalarVector3f(0, 1, 0), "integrator": {"type": "path_nocaustics", "max_depth": 8, "rr_depth": 20, "caustics": True, **options}})
    image = np.array(mi.render(scene, integrator=it, spp=2048, seed=seed), np.float64)
    s = image[..., -16:].reshape(72, 96, 4, 4)                                   # S0..S3 as R, G, B, near-infrared
    return s.reshape(9, 8, 12, 8, 4, 4).mean((1, 3))                             # 8 x 8 pixel blocks


def test_the_light_is_the_same_and_so_is_what_the_first_surface_polarizes(mi, room):
    full, again, first = _stokes(mi, room, 1), _stokes(mi, room, 2), _stokes(mi, room, 3, polar_first=True)
    s0 = full[:, :, 0]
    assert first[:, :, 0].mean() == pytest.approx(s0.mean(), rel=0.01)
    np.testing.assert_allclose(first[:, :, 0], s0, rtol=0.06)
    dolp = lambda s: np.hypot(s[:, :, 1], s[:, :, 2]) / s[:, :, 0]
    assert dolp(full).max() > 0.1                                                # there is something to keep
    assert np.abs(dolp(first) - dolp(full)).mean() < np.abs(dolp(again) - dolp(full)).mean() + 0.01


def test_three_rows_give_the_same_s0_s1_s2_path_by_path(mi, room):
    full, rows = _stokes(mi, room, 1), _stokes(mi, room, 1, stokes_rows=3)
    np.testing.assert_allclose(rows[:, :, :3], full[:, :, :3], rtol=1e-3, atol=1e-4)
    assert np.abs(full[:, :, 3]).max() > 0.0 and not rows[:, :, 3].any()
    np.testing.assert_allclose(_stokes(mi, room, 1, stokes_rows=4), full, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("degrees", [0.0, 45.0, 90.0, 135.0, 20.0])
def test_one_row_is_what_a_polarizer_lets_through(mi, room, degrees):
    full, seen = _stokes(mi, room, 1), _stokes(mi, room, 1, analyzer_deg=degrees)
    a = np.radians(2 * degrees)
    want = (full[:, :, 0] + np.cos(a) * full[:, :, 1] + np.sin(a) * full[:, :, 2]) / 2
    np.testing.assert_allclose(seen[:, :, 0], want, rtol=1e-3, atol=1e-4)


def test_the_two_shortcuts_together(mi, room):
    first, both = _stokes(mi, room, 1, polar_first=True), _stokes(mi, room, 1, polar_first=True, stokes_rows=3)
    np.testing.assert_allclose(both[:, :, :3], first[:, :, :3], rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("options", [{"polar_first": True}, {"polar_first": True, "stokes_rows": 3}])
def test_roulette_before_the_first_rough_surface_loses_no_light(mi, options):
    """A window: paths that leave through the glass had throughput 0 over a roulette probability of 0, and the NaN took their light with it."""
    T = mi.ScalarTransform4f
    scene = mi.load_dict({
        "type": "scene", "sky": {"type": "constant", "radiance": {"type": "rgb", "value": 1.0}},
        "pane": {"type": "cube", "to_world": T().translate([0, 0, 1]).scale([3, 3, 0.02]), "bsdf": {"type": "dielectric"}},
        "floor": {"type": "rectangle", "to_world": T().translate([0, -1, 0]).rotate([1, 0, 0], -90).scale(4),
                  "bsdf": {"type": "pplastic", "alpha": 0.2, "diffuse_reflectance": {"type": "rgb", "value": 0.4}}},
        "sensor": {"type": "perspective", "fov": 40, "to_world": T().look_at(origin=[0, 0.5, 4], target=[0, 0.3, 0], up=[0, 1, 0]),
                   "film": {"type": "hdrfilm", "width": 96, "height": 72, "rfilter": {"type": "box"}}}})
    full, cheap = _stokes(mi, scene, 1, rr_depth=1), _stokes(mi, scene, 1, rr_depth=1, **options)
    assert cheap[:, :, 0].mean() == pytest.approx(full[:, :, 0].mean(), rel=0.005)
    assert np.isfinite(cheap).all()


def test_rough_metal_does_not_end_the_polarized_part(mi):
    """Brushed steel that shows a shiny floor: it scatters light and keeps its polarization. Cut at the first rough surface, whatever
    it is (polar_keep without a limit), the steel's degree of polarization came out wrong by a quarter of itself."""
    T = mi.ScalarTransform4f
    rgb = lambda v: {"type": "rgb", "value": v}
    scene = mi.load_dict({
        "type": "scene",
        "floor": {"type": "rectangle", "to_world": T().rotate([1, 0, 0], -90).scale(4),
                  "bsdf": {"type": "pplastic", "alpha": 0.1, "diffuse_reflectance": rgb([.15, .12, .1])}},
        "steel": {"type": "sphere", "center": [0, 0.9, 0], "radius": 0.9, "bsdf": {"type": "roughconductor", "material": "Cr", "alpha": 0.2}},
        "flash": {"type": "rectangle", "to_world": T().look_at(origin=[0, 1.9, 4.4], target=[0, .6, 0], up=[0, 1, 0]).scale(.3),
                  "emitter": {"type": "area", "radiance": rgb(20.)}},
        "sky": {"type": "constant", "radiance": rgb(0.3)},
        "sensor": {"type": "perspective", "fov": 22, "to_world": T().look_at(origin=[0, 1.5, 4.3], target=[0, .75, 0], up=[0, 1, 0]),
                   "film": {"type": "hdrfilm", "width": 96, "height": 72, "rfilter": {"type": "box"}}}})
    dolp = lambda s: np.hypot(s[:, :, 1], s[:, :, 2]) / np.maximum(s[:, :, 0], 1e-9)
    full, again, first, blunt = (dolp(_stokes(mi, scene, k, **o)) for k, o in ((1, {}), (2, {}), (3, {"polar_first": True}), (4, {"polar_first": True, "polar_keep": 1e9})))
    on = np.s_[2:7, 3:9]                                                         # the sphere
    error = lambda d: np.abs(d - full)[on].mean()
    assert full[on].mean() > 0.04 and error(first) < error(again) + 0.005
    assert error(blunt) > 2 * error(first)
