"""A rolling shutter (hw.rolling, CameraSpec.readout_s): rows read out later see the camera from where it had got to."""
import math

import numpy as np

from opticalnav_sim import hw
from opticalnav_sim.hw import cameras, rolling
from opticalnav_sim.hw.sim import Spec
from opticalnav_sim.hw.transform import Transform


class Stripes:
    """A server whose picture is stripes by the azimuth of each pixel's ray, with the sky's depth (0): a pure turn warps it exactly."""
    last_timing: dict = {}

    def meta(self, scene):
        return {}

    def register_body(self, *a, **k):
        return {}

    def render(self, views, dtype="float32"):
        out = []
        for v in views:
            w, h = v["width"], v["height"]
            c2w = np.asarray(v["camera_to_world"])
            t = math.tan(math.radians(v["hfov_deg"]) / 2)
            u, r = np.meshgrid((2 * (np.arange(w) + 0.5) / w - 1) * t, (1 - 2 * (np.arange(h) + 0.5) / h) * t * h / w)
            d = np.stack([u, r, -np.ones_like(u)], -1) @ c2w[:3, :3].T
            lum = 0.3 * (1.5 + np.sin(12.0 * np.arctan2(d[..., 2], d[..., 0])))
            o = {"s0": np.repeat(lum[..., None], 3, -1).astype(np.float32)}
            if v.get("depth"):
                o["depth"] = np.zeros((h, w), np.float32)
            out.append(o)
        return out


def _turning_camera(readout_s, yaw_step_deg=3.0):
    world = hw.SimWorld(scene="s", client=Stripes(), dt=0.05)
    base = world.spawn(Spec(), at=Transform())
    cam = world.spawn(cameras.LucidTRI032S(readout_s=readout_s, drawn=False), attach_to=base, mount=Transform((0.0, 0.0, 0.5)))
    shots = []
    for i in range(3):
        base.set_pose(Transform((0.0, 0.0, 0.0), (0.0, 0.0, yaw_step_deg * i)))
        request = cam.spec.request(world, cam)
        shots.append((request, world.client.render(request["views"], "float32")[0]))
        world.tick()
    return world, cam, shots


def test_rows_see_the_camera_where_it_was():
    """A camera turning 3 degrees a frame, read out over a whole frame time: the first row is the picture from the previous pose
    and the last row from now, the rows between in step. With no readout every row is the same picture."""
    world, cam, shots = _turning_camera(0.05)
    request, out = shots[-1]
    result = cam.spec.rolling_out(world, cam, request, out)
    img = np.asarray(result["s0"])[..., 0]
    now = np.asarray(out["s0"])[..., 0]
    h = img.shape[0]
    assert not np.allclose(img[:4], now[:4], atol=1e-2)                     # the first rows: from a turn earlier
    # the stripe pattern's shift per row grows steadily: find the shift (px) of each row band against the last by correlation
    f_px = request["view"]["width"] / (2 * math.tan(math.radians(request["view"]["hfov_deg"]) / 2))
    want = f_px * math.radians(3.0)                                         # the whole turn, in pixels
    def shift(row):    # the stripes' shift against the last row's, over the middle of the row (the edge a warp could not fill is left out)
        a, b, m = img[row], now[-1], 60
        return min((np.mean((b[m - s:len(b) - m - s] - a[m:len(a) - m]) ** 2), s) for s in range(-int(want * 1.5), int(want * 1.5) + 1))[1]
    s_top, s_mid, s_end = shift(50), shift(h // 2), shift(h - 1)
    assert abs(abs(s_top) - 0.93 * want) < 0.15 * want and 0.3 * want < abs(s_mid) < 0.7 * want   # the shift grows steadily down the rows
    assert abs(s_end) < 0.15 * want                                                          # the last rows: nearly the frame's own pose
    world0, cam0, shots0 = _turning_camera(0.0)
    r0, o0 = shots0[-1]
    assert cam0.spec.rolling_out(world0, cam0, r0, o0) is o0                # off: the render itself


def test_a_still_camera_is_not_warped_and_bands_scale_with_skew():
    world, cam, shots = _turning_camera(0.05, yaw_step_deg=0.0)
    request, out = shots[-1]
    assert cam.spec.rolling_out(world, cam, request, out) is out
    assert rolling.bands(0.2, 384) == 1 and rolling.bands(3.0, 384) == 2 and rolling.bands(300.0, 384) == 32


def test_warp_to_a_view_that_sees_nothing_of_the_source_is_all_holes():
    """A pose jump (turned right round): no pixel of the source lands in the target; that is an empty picture, not a crash."""
    from opticalnav_sim.hw import events
    img, depth = np.ones((12, 16)), np.zeros((12, 16))                       # the sky: only the turn counts
    back = np.diag([-1.0, 1.0, -1.0, 1.0])                                     # turned 180 degrees about the up axis
    out, inv = events.warp(img, depth, np.eye(4), back, 60.0)
    assert np.isnan(out).all() and np.isnan(inv).all()
