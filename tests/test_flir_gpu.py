"""hw.flir_gpu against the host's camera (Renderer._camera_image of a mosaic): the same polarization camera on the GPU."""
import numpy as np
import pytest

from opticalnav_sim.hw import config, sensor
from opticalnav_sim.hw.optics import Intrinsics
from opticalnav_sim.server import Renderer
from test_jai_gpu import mi  # noqa: F401 - a fixture

H, W = 96, 128


def light(level):
    """What lies behind the polarizers of a ramp with texture, a lamp over saturation and a dark corner."""
    rng = np.random.default_rng(0)
    x = level * np.linspace(0.2, 1.8, W)[None, :, None] * (0.5 + rng.random((H, W, 1))) * np.array([1.0, 0.8, 0.5])
    x[::2, ::2] *= 0.7                     # (one angle darker: polarized)
    x[10:16, 20:30], x[-20:, -20:] = 400 * level, 0.0
    return x


def both(mi, level, seed=0, **cam):        # noqa: F811
    from opticalnav_sim.hw.flir_gpu import FlirGpu
    import types
    view = {"camera": {"model": "flir_bfs_51s5pc", "seed": seed, **cam}, "hfov_deg": 70, "camera_to_world": np.eye(4).tolist(), "polar_paths": "mosaic"}
    mosaic = light(level)
    host = Renderer._camera_image(view, {"mosaic": mosaic})
    r = types.SimpleNamespace(freeze=True, mi=mi, readback=None, camera_spec=Renderer.camera_spec)
    plan = Renderer._flir_behind(r, view)
    assert plan is not None and FlirGpu.supports(plan["spec"], plan["cfg"])
    got, unpack = Renderer._develop_flir(r, plan, mi.Float(mosaic.astype(np.float32).transpose(2, 0, 1).ravel()), H, W, 70.0)
    return unpack(np.array(got, dtype=np.float32)), host


@pytest.mark.parametrize("cam", [{}, {"exposure_s": 0.004, "gain_db": 6.0}, {"exposure_s": 0.004, "auto_gain": True}, {"gain_db": 3.0, "isp_gain": 0.5}])
@pytest.mark.parametrize("level", [0.0005, 0.02, 1.0])
def test_without_noise_the_frame_is_the_hosts(mi, level, cam):       # noqa: F811
    gpu, host = both(mi, level, noise=False, **cam)
    assert set(gpu) == set(host)
    for k in host:
        assert gpu[k].shape == host[k].shape and gpu[k].dtype == host[k].dtype, k
    assert gpu["exposure"][0] == pytest.approx(host["exposure"][0], rel=0.01) and gpu["exposure"][1] == pytest.approx(host["exposure"][1], abs=0.06)
    raw = np.abs(gpu["camera_raw"].astype(int) - host["camera_raw"].astype(int))
    assert raw.mean() < 0.006 * host["camera_raw"].mean() + 0.5 and np.abs(gpu["rgb"].astype(int) - host["rgb"].astype(int)).mean() < 0.6
    for k in ("camera_s0", "camera_s1", "camera_s2"):
        assert np.abs(gpu[k] - host[k]).mean() < 0.008 * np.abs(host["camera_s0"]).mean() + 2e-4


@pytest.mark.parametrize("level", [0.0005, 0.02])
def test_the_noise_has_the_hosts_strength(mi, level):                 # noqa: F811
    pairs = [both(mi, level, seed=s) for s in range(10)]
    for k in ("camera_raw", "camera_s1"):
        a, b = (np.stack([p[i][k].astype(float) for p in pairs]) for i in (0, 1))
        assert a.std(0).mean() == pytest.approx(b.std(0).mean(), rel=0.06)
    assert not np.array_equal(pairs[0][0]["camera_raw"], pairs[1][0]["camera_raw"])


def test_what_it_cannot_do_is_left_to_the_host():
    import types
    r = types.SimpleNamespace(freeze=True, camera_spec=Renderer.camera_spec)
    plan = lambda **v: Renderer._flir_behind(r, {"polar_paths": "mosaic", "camera": "flir_bfs_51s5pc", **v})
    assert plan() is not None and plan(polar_paths="full") is None and plan(camera={"model": "flir_bfs_51s5pc", "isp_exposure": "auto"}) is None
    assert plan(camera="lucid_tri032s") is None and plan(camera=None) is None
