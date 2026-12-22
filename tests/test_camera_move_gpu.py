"""A moving camera's exposure in one render (path_nocaustics camera_move) against the average of renders at its poses (GPU)."""
import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")
if not any(v == "cuda_rgbn_polarized" for v in mi.variants()):
    pytest.skip("needs the cuda_rgbn_polarized variant", allow_module_level=True)

from opticalnav_sim import frames  # noqa: E402
from opticalnav_sim.hw import motion  # noqa: E402
from opticalnav_sim.server import camera_move  # noqa: E402


def pose(yaw, at):
    c, s = np.cos(yaw), np.sin(yaw)
    m = np.eye(4)
    m[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    m[:3, 3] = at
    return m


OPEN, CLOSE = pose(0.0, [0, 1.2, 2.0]), pose(0.06, [0.05, 1.2, 1.97])


@pytest.fixture(scope="module")
def scene():
    mi.set_variant("cuda_rgbn_polarized")
    T = mi.ScalarTransform4f
    lamp = lambda x, z, v: {"type": "rectangle", "to_world": T().translate([x, 1.2, z]).scale([.05, .5, 1]),
                            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": v}}}
    return mi.load_dict({"type": "scene", "near": lamp(-.2, .8, [5, 1, 1]), "far": lamp(.5, -3, [1, 5, 1]),
                         "wall": {"type": "rectangle", "to_world": T().translate([0, 1, -4]).scale(6),
                                  "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [.6, .6, .6]}}},
                         "sensor": {"type": "perspective", "fov": 60, "film": {"type": "hdrfilm", "width": 128, "height": 32, "rfilter": {"type": "box"}}}})


def shot(scene, c2w, spp, seed=0, move=None, built=True):
    o, t, u = frames.lookat(c2w)
    ps = mi.traverse(scene.sensors()[0])
    ps["to_world"] = mi.ScalarTransform4f().look_at(origin=o, target=t, up=u)
    ps.update()
    it = mi.load_dict({"type": "path_nocaustics", "runtime_settings": True, "max_depth": 3, "unpolarized": True, "camera_move": built})
    if move is not None:
        p = mi.traverse(it)
        p["rt_move"] = mi.Float(np.array(move, np.float32))
        p.update()
    return np.array(mi.render(scene, integrator=it, spp=spp, seed=seed))[..., :3]


def test_one_render_has_the_blur_of_many_poses(scene):
    middles = [motion.between(OPEN, CLOSE, (i + .5) / 64) for i in range(64)]
    many = np.mean([shot(scene, m, 256, seed=k) for k, m in enumerate(middles)], axis=0)
    given = [motion.between(OPEN, CLOSE, a) for a in (.25, .75)]          # what a view brings: two poses
    one = shot(scene, CLOSE, 16384, move=camera_move(CLOSE, given))
    still = shot(scene, CLOSE, 4096)
    err, moved = np.abs(one - many).mean(), np.abs(still - many).mean()
    assert err < .03 * moved, (err, moved)
    assert abs(one.mean() / many.mean() - 1) < .005


def test_no_motion_is_the_same_picture_to_the_bit(scene):
    assert np.array_equal(shot(scene, CLOSE, 64), shot(scene, CLOSE, 64, built=False))


def test_a_path_that_is_no_even_motion_is_left_to_the_poses():
    a = [pose(0, [0, 0, 0]), pose(.02, [0, 0, 0]), pose(.01, [0, 0, 0]), pose(.03, [0, 0, 0])]
    assert camera_move(a[0], a) is None
    assert camera_move(OPEN, [pose(0, [0, 0, 0]), pose(.5, [0, 0, 0])]) is None
    m = camera_move(CLOSE, [motion.between(OPEN, CLOSE, x) for x in (.25, .75)])
    assert np.allclose(np.array(m[3:6]) + m[6:9], 0, atol=1e-9) and np.allclose(np.array(m[9:12]) + m[12:15], 0, atol=1e-6)   # closes at CLOSE
