"""A moving camera's shutter path (hw.sim.SimWorld.shutter_path)."""
import math
from types import SimpleNamespace

import numpy as np

from opticalnav_sim.hw import sim


class Cam:
    def __init__(self):
        self.name, self.m = "cam", np.eye(4)
        self.state = SimpleNamespace(exposure=SimpleNamespace(exposure_s=0.02))

    def link_matrix(self, link):
        return self.m


def world():
    w = sim.SimWorld.__new__(sim.SimWorld)
    w.motion_blur, w._tracks, w.time = True, {}, 0.0
    return w


VIEW = {"width": 640, "hfov_deg": 90.0, "spp": 64}


def yaw(deg):
    m = np.eye(4)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m[:2, :2] = [[c, -s], [s, c]]
    return m


def test_a_still_or_first_frame_has_no_path():
    w, cam = world(), Cam()
    assert w.shutter_path(cam, VIEW) is None            # first frame
    w.time = 0.1
    assert w.shutter_path(cam, VIEW) is None            # not moved


def test_a_turn_spreads_the_exposure_over_poses_ending_now():
    w, cam = world(), Cam()
    w.shutter_path(cam, VIEW)
    w.time, cam.m = 0.1, yaw(10.0)                      # 10 degrees in 0.1 s; a 20 ms exposure covers 2 degrees: ~11 px
    path = w.shutter_path(cam, VIEW)
    assert path is not None and len(path) == 8
    from opticalnav_sim.hw.transform import camera_to_world
    first, last = np.array(path[0]), np.array(path[-1])
    now, before = camera_to_world(yaw(10.0)), camera_to_world(yaw(8.0))
    ang = lambda a, b: math.degrees(math.acos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1)))
    assert ang(last, now) < 0.2 and ang(first, before) < 0.2      # from 2 degrees back to now, the middles of 8 slices
    assert 64 % len(path) == 0


def test_short_exposure_or_blur_off_is_a_still_frame():
    w, cam = world(), Cam()
    cam.state.exposure.exposure_s = 0.0001
    w.shutter_path(cam, VIEW)
    w.time, cam.m = 0.1, yaw(10.0)
    assert w.shutter_path(cam, VIEW) is None
    w2, cam2 = world(), Cam()
    w2.motion_blur = False
    w2.shutter_path(cam2, VIEW)
    w2.time, cam2.m = 0.1, yaw(10.0)
    assert w2.shutter_path(cam2, VIEW) is None


def test_only_the_camera_moves_while_the_shutter_is_open():
    """The flash is written once, at the exposure's middle pose (writing it at every pose waited for the GPU each time), and the poses are no
    part of the Look: a new exposure is not a new Look (which walks the whole scene)."""
    import types
    import numpy as np
    from opticalnav_sim import server
    wrote, looks = [], []
    r = object.__new__(server.Resident)

    class Params(dict):
        def update(self, *a):
            pass
    T = types.SimpleNamespace(look_at=staticmethod(lambda **k: k))
    r.mi = types.SimpleNamespace(ScalarTransform4f=T, traverse=lambda o: looks.append(o) or Params(), ScalarVector2u=lambda *a: a)
    r.mode, r.pose, r.fov, r.ks_size, r.sensor, r.scene, r.parked = "polar", "earlier", 60.0, None, "sensor", "scene", False
    r.k_flash, r.k_polarizer, r.band_keys, r.look = "flash.to_world", None, True, server.Look()
    r.flash = {"size_world": (0.1, 0.1), "distance_m": 0.2}
    r.aim_emitter_weights, r._camera_only = lambda eye: None, lambda ps, camera: None
    r._write_assist = lambda p, w: wrote.append(w["flash.to_world"])
    pose = lambda x: np.array([[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    look = server.Look(shutter=tuple(tuple(pose(x).ravel()) for x in (0.0, 1.0, 2.0, 3.0)))
    r._set_camera(pose(3.0), 64, 48, 60.0, True, look)
    assert "scene" not in looks and len(wrote) == 1
    np.testing.assert_allclose(wrote[0], server.flash_matrix(pose(2.0), [0.1, 0.1], 0.2))
    r._shutter_camera(pose(0.0))
    assert len(wrote) == 1
