"""Shapes that move in a scene full of copies (an instancer): the Mitsuba build writes the moved ones into its instance array. The pictures
must be those of a scene built with them in place."""
import numpy as np
import pytest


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


def scene(mi, lamp, link):
    """A floor, 900 copies of a cube, a lamp at ``lamp`` (an id the camera's flash has) and a two-mesh link at ``link``."""
    T = mi.ScalarTransform4f
    rows = [f"0.04 0 0 {x * 0.2 - 3} 0 {0.03 + 0.002 * (x + z)} 0 0.03 0 0 0.04 {z * 0.2 - 3}" for x in range(30) for z in range(30)]
    grey = lambda v: {"type": "diffuse", "reflectance": {"type": "rgb", "value": v}}
    return mi.load_dict({
        "type": "scene",
        "floor": {"type": "rectangle", "to_world": T().rotate([1, 0, 0], -90).scale(4), "bsdf": grey([.6, .5, .4])},
        "plant": {"type": "shapegroup", "leaf": {"type": "cube", "bsdf": grey([.2, .5, .2])}},
        "plants": {"type": "instancer", "group": {"type": "ref", "id": "plant"}, "transforms": " ".join(rows)},
        "robot": {"type": "shapegroup", "a": {"type": "cube", "to_world": T().scale(.3), "bsdf": grey([.8, .2, .2])},
                  "b": {"type": "sphere", "center": [0, .5, 0], "radius": .25, "bsdf": grey([.2, .2, .8])}},
        "link": {"type": "instance", "to_world": T(link.tolist()), "group": {"type": "ref", "id": "robot"}},
        "camera_assist_light": {"type": "rectangle", "to_world": T(lamp.tolist()), "emitter": {"type": "area", "radiance": {"type": "rgb", "value": 20.0}}},
        "sky": {"type": "constant", "radiance": {"type": "rgb", "value": 0.1}},
        "sensor": {"type": "perspective", "fov": 55, "to_world": T().look_at(origin=[0, 3, 4.5], target=[0, 0, 0], up=[0, 1, 0]),
                   "film": {"type": "hdrfilm", "width": 96, "height": 72, "rfilter": {"type": "box"}}}})


def at(x, y, z, turn=0.0, down=False):
    m = np.eye(4)
    c, s = np.cos(turn), np.sin(turn)
    m[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    if down:
        m[:3, :3] = m[:3, :3] @ [[.4, 0, 0], [0, 0, -.4], [0, .4, 0]] @ np.diag([1, 1, -1]) @ np.diag([1, 1, -1]) @ np.diag([1, -1, -1])
    m[:3, 3] = x, y, z
    return m


def picture(mi, s):
    return np.array(mi.render(s, integrator=mi.load_dict({"type": "path", "max_depth": 4}), spp=64, seed=3), np.float32)


def test_moved_shapes_are_where_a_new_scene_has_them(mi):
    lamps = [at(0, 2.5, 0, down=True), at(1.2, 2.0, .5, down=True), at(-1.5, 3.0, -1, down=True)]
    links = [at(0, .4, 1), at(1.0, .4, .2, .7), at(-1.2, .9, 1.5, 2.0)]
    s = scene(mi, lamps[0], links[0])
    start = picture(mi, s)
    for what in ("lamp", "link", "both", "back"):
        lamp, link = {"lamp": (1, 0), "link": (1, 1), "both": (2, 2), "back": (0, 0)}[what]
        for name, m in (("camera_assist_light", lamps[lamp]), ("link", links[link])):
            shape = next(x for x in s.shapes() if x.id() == name)
            p = mi.traverse(shape)
            p["to_world"] = mi.ScalarTransform4f(m.tolist())
            p.update()
        s.parameters_changed([])
        moved, fresh = picture(mi, s), picture(mi, scene(mi, lamps[lamp], links[link]))
        np.testing.assert_allclose(moved, fresh, rtol=1e-3, atol=1e-3, err_msg=what)
        assert (np.abs(moved - start).max() > 0.05) == (what != "back")
