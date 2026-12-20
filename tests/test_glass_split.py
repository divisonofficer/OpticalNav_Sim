"""path_nocaustics glass_split: a pane's reflection taken more often than Fresnel's 4 % a side: the same picture, less noise in what it mirrors."""
import numpy as np
import pytest

from test_polar_first import mi  # noqa: F401 - a fixture


@pytest.fixture(scope="module")
def window(mi):                       # noqa: F811
    """A pane in front of a dark wall, a lit red wall behind the camera that it mirrors."""
    T = mi.ScalarTransform4f
    wall = lambda v: {"type": "diffuse", "reflectance": {"type": "rgb", "value": v}}
    return mi.load_dict({
        "type": "scene",
        "pane": {"type": "cube", "to_world": T().scale([2, 2, 0.01]), "bsdf": {"type": "dielectric"}},
        "dark": {"type": "rectangle", "to_world": T().translate([0, 0, -2]).scale(4), "bsdf": wall([.02, .02, .03])},
        "lit": {"type": "rectangle", "to_world": T().translate([0, 0, 6]).rotate([0, 1, 0], 180).scale(6), "bsdf": wall([.8, .3, .2])},
        "lamp": {"type": "rectangle", "to_world": T().translate([0, 3.5, 3]).rotate([1, 0, 0], 50).scale(0.8),
                 "emitter": {"type": "area", "radiance": {"type": "rgb", "value": 12.0}}},
        "sensor": {"type": "perspective", "fov": 35, "to_world": T().look_at(origin=[0.3, 0, 3], target=[0, 0, 0], up=[0, 1, 0]),
                   "film": {"type": "hdrfilm", "width": 64, "height": 48, "rfilter": {"type": "box"}}}})


def _light(mi, scene, spp, seed, **o):  # noqa: F811
    it = mi.load_dict({"type": "stokes", "integrator": {"type": "path_nocaustics", "max_depth": 8, "caustics": True, **o}})
    return np.array(mi.render(scene, integrator=it, spp=spp, seed=seed), np.float64)[..., -16:]


@pytest.mark.parametrize("paths", [{}, {"unpolarized": True}, {"polar_first": True}, {"stokes_rows": 3}, {"runtime_settings": True}])
@pytest.mark.parametrize("rr", [2, 20])
def test_the_picture_stays_and_its_noise_goes(mi, window, paths, rr):  # noqa: F811
    plain, split = ([_light(mi, window, 256, k, rr_depth=rr, **paths, **o) for k in range(6)] for o in ({}, {"glass_split": 0.25}))
    a, b = np.mean(plain, 0)[..., 0], np.mean(split, 0)[..., 0]
    assert b.mean() == pytest.approx(a.mean(), rel=0.03)
    assert np.std(split, 0)[..., 0].mean() < 0.65 * np.std(plain, 0)[..., 0].mean()
    if "unpolarized" not in paths:
        assert np.mean(split, 0)[..., 4].mean() == pytest.approx(np.mean(plain, 0)[..., 4].mean(), abs=0.03 * a.mean())


def test_an_odd_chance_is_refused(mi):  # noqa: F811
    with pytest.raises(RuntimeError, match="glass_split"):
        mi.load_dict({"type": "path_nocaustics", "glass_split": 0.95})
