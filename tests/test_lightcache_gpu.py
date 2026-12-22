"""The light cache in a small closed room (GPU): pictures that end their paths at it, against the same pictures traced on."""
import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")
if not any(v == "cuda_rgbn_polarized" for v in mi.variants()):
    pytest.skip("needs the cuda_rgbn_polarized variant", allow_module_level=True)


def wall(at, turn, angle, size, grey):
    T = mi.ScalarTransform4f
    return {"type": "rectangle", "to_world": T().translate(at).rotate(turn, angle).scale(size),
            "bsdf": {"type": "twosided", "b": {"type": "diffuse", "reflectance": {"type": "rgb", "value": grey}}}}


@pytest.fixture(scope="module")
def room():
    mi.set_variant("cuda_rgbn_polarized")
    white, red = [.7, .7, .7], [.6, .2, .2]
    return mi.load_dict({
        "type": "scene",
        "floor": wall([0, 0, 0], [1, 0, 0], -90, [3, 3, 1], [.4, .4, .4]), "ceiling": wall([0, 3, 0], [1, 0, 0], 90, [3, 3, 1], white),
        "back": wall([0, 1.5, -3], [0, 1, 0], 0, [3, 1.5, 1], white), "front": wall([0, 1.5, 3], [0, 1, 0], 180, [3, 1.5, 1], white),
        "left": wall([-3, 1.5, 0], [0, 1, 0], 90, [3, 1.5, 1], red), "right": wall([3, 1.5, 0], [0, 1, 0], -90, [3, 1.5, 1], white),
        "lamp": {"type": "rectangle", "to_world": mi.ScalarTransform4f().translate([.5, 2.6, 0]).rotate([1, 0, 0], 90).scale(.3),
                 "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [10, 9, 8]}}},
        # a lamp's housing: a closed box around a second lamp, glaring inside, unseen from the room
        **{f"housing{k}": wall([-1.5 + .2 * d[0], 2.7 + .2 * d[1], .2 * d[2]], t, a, .2, white) for k, (d, t, a) in enumerate(
            [((0, 1, 0), [1, 0, 0], 90), ((0, -1, 0), [1, 0, 0], -90), ((1, 0, 0), [0, 1, 0], 90), ((-1, 0, 0), [0, 1, 0], -90),
             ((0, 0, 1), [0, 1, 0], 0), ((0, 0, -1), [0, 1, 0], 180)])},
        "inner": {"type": "rectangle", "to_world": mi.ScalarTransform4f().translate([-1.5, 2.7, 0]).scale(.1),
                  "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [500, 500, 500]}}},
        "sensor": {"type": "perspective", "fov": 80, "to_world": mi.ScalarTransform4f().look_at([0, 1, 2.8], [0, 1.2, 0], [0, 1, 0]),
                   "film": {"type": "hdrfilm", "width": 64, "height": 48, "rfilter": {"type": "box"}}}})


def integrator(scene, **o):
    import drjit as dr
    it = mi.load_dict({"type": "path_nocaustics", "runtime_settings": True, "max_depth": 12, "rr_depth": 20, "unpolarized": True,
                       "far_albedo": True, "light_cache": True, **o})
    p = mi.traverse(it)
    ids = np.array(dr.reinterpret_array(mi.UInt32, scene.shapes_dr()))
    tab = np.full((ids.max() + 1, 4), .5, np.float32)
    for s, i in zip(scene.shapes(), ids):
        q = mi.traverse(s)
        v = next((np.array(q[k]).ravel()[:3] for k in q.keys() if k.endswith("reflectance.value")), np.zeros(3))
        v = np.resize(v, 3) if len(v) else np.zeros(3)   # (a grey is kept as one number)
        tab[i] = [*v, v.mean()]
    p["albedo_tab"], p["rt_far_near"], p["rt_far_far"] = mi.Float(tab.ravel()), mi.Float(0), mi.Float(.001)
    p.update()
    return it, p["albedo_tab"]


@pytest.fixture(scope="module")
def cached(room):
    from opticalnav_sim.lightcache import LightCache
    filler, albedo = integrator(room, cache_fill=True)
    cache = LightCache(mi, room, [-3, 0, -3], [3, 3, 3], albedo)
    cache.fill(filler)
    it, _ = integrator(room)
    p = mi.traverse(it)
    p["cache_meta"], p["cache_tab"] = cache.meta, cache.tab
    p.update()
    return it, p, cache


def picture(room, it, p, n, spp=2048):
    p["rt_cache"] = mi.UInt32(n)
    p.update()
    return np.array(mi.render(room, integrator=it, spp=spp, seed=n))[..., :3]


@pytest.mark.parametrize("n", [1, 2, 3])
def test_a_path_ended_at_the_table_keeps_the_light(room, cached, n):
    it, p, _ = cached
    whole, short = picture(room, it, p, 0), picture(room, it, p, n)
    block = lambda x: x.reshape(6, 8, 8, 8, 3).mean((1, 3))
    print(n, short.mean() / whole.mean(), np.abs(block(short) / block(whole) - 1).max())
    assert abs(short.mean() / whole.mean() - 1) < (.06 if n == 1 else .03)
    assert np.abs(block(short) / block(whole) - 1).max() < (.3 if n == 1 else .12)


def test_the_same_lights_fill_the_same_table(room, cached):
    _, _, cache = cached
    first = np.array(cache.tab)
    cache.fill(integrator(room, cache_fill=True)[0])
    assert np.allclose(first, np.array(cache.tab), rtol=1e-4)
