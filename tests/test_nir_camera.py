"""A near-infrared camera (the render's NIR lane through a mono sensor) and an RGB + NIR pair of two independent cameras."""
import numpy as np
import pytest

from opticalnav_sim import hw
from opticalnav_sim.hw import cameras, config
from opticalnav_sim.hw.sim import nir_as_stokes
from opticalnav_sim.server import Renderer


class Server:
    """Answers each view as its bands ask: RGB radiance 0.5, the NIR lane 0.2 (rgb mode)."""
    last_timing: dict = {}

    def __init__(self):
        self.views = []

    def meta(self, scene):
        return {}

    def register_body(self, *a, **k):
        pass

    def render(self, views, dtype="float32"):
        self.views += views
        out = []
        for v in views:
            h, w = v["height"], v["width"]
            if v.get("bands", "rgb") == "nir":
                out.append({"nir": np.full((h, w), 0.2, np.float32)})
            else:
                out.append({"radiance": np.full((h, w, 3), 0.5, np.float32)})
        return out


def test_rig_has_two_independent_cameras_and_the_nir_one_asks_for_the_band():
    server = Server()
    world = hw.SimWorld(scene="s", client=server, dt=0.05)
    robot = config.spawn(world, "turtlebot4", rig="rgb_nir_pair")
    rgb, nir = robot.sensors["rgb"], robot.sensors["nir"]
    assert rgb.spec.sensor.band == "rgb" and nir.spec.sensor.band == "nir" and nir.spec.sensor.cfa == "mono"
    a = world.sense(rgb)
    b = world.sense(nir)
    assert server.views[0].get("bands", "rgb") == "rgb" and server.views[1]["bands"] == "nir"
    assert b.data["frame"].s0.shape[-1] == 3 and np.allclose(b.data["frame"].s0[..., 0], b.data["frame"].s0[..., 2])
    assert a.picture.ndim == 3 and b.picture.ndim == 3
    assert rgb.state.exposure is not nir.state.exposure            # each its own auto exposure


def test_nir_lane_as_stokes():
    got = nir_as_stokes({"nir": np.ones((4, 5), np.float32)})
    assert got["s0"].shape == (4, 5, 3) and not got["s1"].any()
    pol = nir_as_stokes({f"nir_s{k}": np.full((4, 5), k, np.float32) for k in range(4)})
    assert np.allclose(pol["s2"], 2.0)
    with pytest.raises(ValueError, match="bands"):
        nir_as_stokes({"radiance": np.ones((4, 5, 3), np.float32)})


def test_server_camera_view_of_a_nir_camera():
    out = {"radiance": np.full((48, 64, 3), 0.5, np.float32), "nir": np.full((48, 64), 0.05, np.float32)}
    got = Renderer._camera_image({"camera": "lucid_tri032s_nir", "hfov_deg": 70, "seed": 1}, out)
    assert got["rgb"].shape == (48, 64, 3)
    assert np.abs(got["rgb"][..., 0].astype(int) - got["rgb"][..., 2].astype(int)).max() <= 1   # grey: a mono sensor
    with pytest.raises(ValueError, match="bands"):
        Renderer._camera_image({"camera": "lucid_tri032s_nir", "hfov_deg": 70}, {"radiance": out["radiance"]})
