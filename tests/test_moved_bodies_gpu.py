"""A robot's links and lamps moved the short way (Resident.set_bodies: all transforms in one upload, one build of the scene's structure)
against a scene loaded with them there (GPU)."""
import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")
if not any(v == "cuda_rgbn_polarized" for v in mi.variants()):
    pytest.skip("needs the cuda_rgbn_polarized variant", allow_module_level=True)

from opticalnav_sim import server  # noqa: E402


def matrix(x, y, z, turn=0.0):
    c, s = np.cos(turn), np.sin(turn)
    return np.array([[c, 0, s, x], [0, 1, 0, y], [-s, 0, c, z], [0, 0, 0, 1]], float)


def scene(links: dict, lamp):
    T = mi.ScalarTransform4f
    d = {"type": "scene", "group": {"type": "shapegroup", "a": {"type": "cube", "to_world": T().scale([.2, .3, .1]),
                                                               "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [.7, .3, .2]}}}},
         "floor": {"type": "rectangle", "to_world": T().rotate([1, 0, 0], -90).scale(4), "bsdf": {"type": "diffuse"}},
         "body_r__light0": {"type": "rectangle", "to_world": T(lamp.tolist()), "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [9, 8, 7]}}},
         "sensor": {"type": "perspective", "fov": 60, "to_world": T().look_at([0, 1.5, 4], [0, .5, 0], [0, 1, 0]),
                    "film": {"type": "hdrfilm", "width": 96, "height": 64, "rfilter": {"type": "box"}}}}
    for k, m in links.items():
        d[k] = {"type": "instance", "to_world": T(m.tolist()), "g": {"type": "ref", "id": "group"}}
    return mi.load_dict(d)


THEN = {f"body_r_{k}": matrix(-1 + .5 * k, .3 + .1 * k, .2 * k, .4 * k) for k in range(5)}
AWAY = {k: matrix(0, -50, 0) for k in THEN}
LAMP = lambda x, z: matrix(x, 2.2, z) @ np.array([[.3, 0, 0, 0], [0, 0, -.3, 0], [0, .3, 0, 0], [0, 0, 0, 1.0]])


def look(s):
    return np.array(mi.render(s, integrator=mi.load_dict({"type": "path_nocaustics", "max_depth": 4, "unpolarized": True}), spp=64, seed=3))


@pytest.mark.parametrize("way", ["one upload", "one by one", "there and back"])
def test_moved_links_and_lamp_are_where_a_load_puts_them(way):
    """(One scene at a time: this build keeps one table of instance transforms for all, Shape::instance_rows.)"""
    mi.set_variant("cuda_rgbn_polarized")
    there = look(scene(THEN, LAMP(.6, .5)))
    moved = scene(AWAY, LAMP(0, 0))
    before = look(moved)
    r = object.__new__(server.Resident)
    r.mi, r.scene, r.body_pose, r.geometry_epoch = mi, moved, {}, 0
    r.body_shapes = {s.id(): s for s in moved.shapes() if s.id().startswith("body_")}
    assert len(r.body_shapes) == 6
    if way == "one by one":
        r._placed_known = {k: False for k in r.body_shapes}
    else:
        assert all(r._takes_placed(k) == ("light" not in k) for k in r.body_shapes)
    poses = {**THEN, "body_r__light0": LAMP(.6, .5)}
    r.set_bodies(poses, settle=False)
    r.settle_scene()
    if way == "there and back":
        r.set_bodies({**AWAY, "body_r__light0": LAMP(0, 0)})
        assert np.abs(look(moved) - before).max() < 1e-4
        r.set_bodies(poses)
    assert there.mean() > .01 and np.abs(before - there).mean() > .05 * there.mean()
    assert np.abs(look(moved) - there).max() < 1e-4
