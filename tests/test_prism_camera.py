"""JAI Fusion: two sensors behind one prism and lens, one render, two channels with their own exposure and ISP."""
import numpy as np
import pytest

from opticalnav_sim import hw
from opticalnav_sim.hw import cameras, config
from opticalnav_sim.hw.sim import Spec
from opticalnav_sim.hw.transform import Transform


class Server:
    """RGB radiance bright, the NIR lane dark: the two channels must settle at different exposures."""
    last_timing: dict = {}

    def __init__(self):
        self.views = []

    def meta(self, scene):
        return {}

    def register_body(self, *a, **k):
        pass

    def render(self, views, dtype="float32"):
        self.views += views
        return [{"radiance": np.full((v["height"], v["width"], 3), 0.2, np.float32),
                 "nir": np.full((v["height"], v["width"]), 0.004, np.float32)} for v in views]


def test_one_render_two_channels_with_their_own_exposure():
    server = Server()
    world = hw.SimWorld(scene="s", client=server, dt=0.05)
    base = world.spawn(Spec(), at=Transform())
    cam = world.spawn(config.CAMERAS["jai_fs3200d"](), attach_to=base, mount=Transform((0.0, 0.0, 0.5)))
    r = world.sense(cam)
    assert len(server.views) == 1 and server.views[0]["bands"] == "both"            # one render for both sensors
    raw, raw_nir = r.data["raw"], r.data["raw_nir"]
    assert raw.cfa == "RGGB" and raw_nir.cfa == "mono" and raw.bit_depth == 10
    assert raw_nir.exposure_s * 10 ** (raw_nir.gain_db / 20) > 5 * raw.exposure_s * 10 ** (raw.gain_db / 20)   # dark NIR: more
    assert r.picture.shape[1] == 2 * r.data["picture_nir"].shape[1]                  # the two side by side
    assert cam.state.exposure is not cam.state.exposure_nir


def test_jai_numbers_worked_out_from_the_datasheet():
    s = cameras.IMX252_JAI_COLOUR
    assert abs(10 * np.log10(s.full_well_e) - 39.45) < 0.01                         # SNRmax = sqrt(saturation)
    assert abs((s.read_noise_e + 0.5) / 0.62 - 4.30) < 0.01                        # the sensitivity threshold back
    assert abs((cameras.IMX252_JAI_NIR.read_noise_e + 0.5) / (0.62 * cameras.IMX252_JAI_NIR.sensitivity) - 8.86) < 0.1


class Dark(Server):
    def render(self, views, dtype="float32"):
        return [{"radiance": np.zeros((v["height"], v["width"], 3), np.float32),
                 "nir": np.zeros((v["height"], v["width"]), np.float32)} for v in views]


def test_in_the_dark_the_picture_is_dark_sensor_noise():
    """No light: the raw holds the black level and the read noise around it (not clipped at zero); the picture stays dark
    (the ISP does not stretch the noise to white)."""
    world = hw.SimWorld(scene="s", client=Dark(), dt=0.1)
    base = world.spawn(Spec(), at=Transform())
    cam = world.spawn(config.CAMERAS["jai_fs3200d"](drawn=False), attach_to=base, mount=Transform((0.0, 0.0, 0.5)))
    for _ in range(10):
        r = world.sense(cam)
        world.tick()
    raw = r.data["raw_nir"]
    d = np.asarray(raw.data if hasattr(raw, "data") else raw.image, np.float64)
    assert abs(d.mean() - 16.0) < 1.0 and d.std() > 2.0                              # pedestal, noise both ways
    assert np.asarray(r.data["picture_nir"], np.float64).mean() < 20.0


def test_nir_seeing_cameras_render_at_least_256_spp():
    """The NIR lane's light comes by long indirect paths: a camera that sees it asks for 256 spp unless told otherwise;
    a visible camera takes the world's samples as before."""
    from opticalnav_sim.hw import cameras
    world = hw.SimWorld(scene="s", client=Server(), dt=0.05, spp=64)
    base = world.spawn(Spec(), at=Transform())
    mount = Transform((0.0, 0.0, 0.5))
    for spec, want in ((config.CAMERAS["jai_fs3200d"](), 256), (config.CAMERAS["lucid_tri032s_nir"](), 256),
                       (config.CAMERAS["lucid_tri032s"](), 64), (cameras.LucidTRI032S_NIR(nir_spp=0), 64)):
        cam = world.spawn(spec, attach_to=base, mount=mount)
        assert spec.request(world, cam)["view"]["spp"] == want, spec.model
    cam = world.spawn(config.CAMERAS["jai_fs3200d"](), attach_to=base, mount=mount)
    assert cam.spec.request(world, cam, spp=32)["view"]["spp"] == 32                 # what the caller asks for wins
    big = hw.SimWorld(scene="s", client=Server(), dt=0.05, spp=512)
    b2 = big.spawn(Spec(), at=Transform())
    c2 = big.spawn(config.CAMERAS["jai_fs3200d"](), attach_to=b2, mount=mount)
    assert c2.spec.request(big, c2)["view"]["spp"] == 512                              # never below the world's


def test_nir_seeing_cameras_ask_for_a_path_length_of_10():
    from opticalnav_sim.hw import cameras
    world = hw.SimWorld(scene="s", client=Server(), dt=0.05, spp=64)
    base = world.spawn(Spec(), at=Transform())
    mount = Transform((0.0, 0.0, 0.5))
    got = {}
    for key, spec in (("jai", config.CAMERAS["jai_fs3200d"]()), ("nir", config.CAMERAS["lucid_tri032s_nir"]()),
                      ("rgb", config.CAMERAS["lucid_tri032s"]()), ("off", cameras.LucidTRI032S_NIR(nir_depth=0))):
        cam = world.spawn(spec, attach_to=base, mount=mount)
        got[key] = spec.request(world, cam)["view"].get("max_depth")
    assert got == {"jai": 10, "nir": 10, "rgb": None, "off": None}
    cam = world.spawn(config.CAMERAS["jai_fs3200d"](), attach_to=base, mount=mount)
    assert cam.spec.request(world, cam, max_depth=4)["view"]["max_depth"] == 4        # the call's own wins


def test_emitter_view_fields_and_what_carries_them():
    """An Emitter says the flash once: the ToF's multipath view is the one it always was; a camera with an emitter asks for the
    active variant and the band; a camera without one asks for nothing new; the call's own options win."""
    from opticalnav_sim.hw import cameras, tof
    from opticalnav_sim.hw.emitter import Emitter
    assert Emitter().view_fields() == {"variant": "active_polar", "flash_band": "nir", "mirrors": {"density": 0.0, "glass": 0}}   # the flash, no perturbation mirrors
    assert Emitter("both", (0.0, 0.04, 0.1), 2.0).view_fields() == {"variant": "active_polar", "flash_band": "both", "mirrors": {"density": 0.0, "glass": 0},
                                                                      "flash_offset": [0.0, 0.04, 0.1], "flash_scale": 2.0}
    with pytest.raises(ValueError):
        Emitter(band="uv")
    world = hw.SimWorld(scene="s", client=Server(), dt=0.05, spp=64)
    base = world.spawn(Spec(), at=Transform())
    mount = Transform((0.0, 0.0, 0.5))
    cam = world.spawn(tof.LucidHelios2(drawn=False, multipath=True), attach_to=base, mount=mount)
    v = cam.spec.request(world, cam)["views"][0]
    assert v["variant"] == "active_polar" and v["flash_band"] == "nir" and "flash_offset" not in v and "flash_scale" not in v
    plain = world.spawn(config.CAMERAS["jai_fs3200d"](), attach_to=base, mount=mount)
    v = plain.spec.request(world, plain)["view"]
    assert v["variant"] == "base" and "flash_band" not in v                                  # no emitter: as before
    lit = world.spawn(config.CAMERAS["jai_fs3200d"](emitter=Emitter("nir", (0.0, 0.04, 0.0))), attach_to=base, mount=mount)
    v = lit.spec.request(world, lit)["view"]
    assert v["variant"] == "active_polar" and v["flash_band"] == "nir" and v["flash_offset"] == [0.0, 0.04, 0.0]
    v = lit.spec.request(world, lit, flash_band="rgb")["view"]
    assert v["flash_band"] == "rgb"                                                           # the call wins


def test_rig_with_an_emitter_on_its_camera():
    from opticalnav_sim.hw import config
    robot = config.spawn(hw.World(), "turtlebot4", rig="jai_fusion_night")
    cam = robot.sensors["fusion"]
    e = cam.spec.emitter
    assert e is not None and e.offset_m == (-0.155, -0.265, 0.19) and e.band == "nir" and e.view_fields()["flash_beam"] is True
    deck = robot.base.link_matrix("top_plate")[2, 3]
    assert cam.world_matrix()[2, 3] + e.offset_m[1] > deck + 0.05   # the lamp is above the robot, not inside it


def test_plain_cameras_ask_for_the_unpolarized_render_and_nir_cameras_for_exact_far_surfaces():
    from opticalnav_sim.hw import cameras
    world = hw.SimWorld(scene="s", client=Server(), dt=0.05, spp=64)
    base = world.spawn(Spec(), at=Transform())
    mount = Transform((0.0, 0.0, 0.5))
    seen = {}
    for key, spec in (("rgb", config.CAMERAS["lucid_tri032s"]()), ("polar", config.CAMERAS["flir_bfs_51s5pc"]()),
                      ("nir", config.CAMERAS["lucid_tri032s_nir"]()), ("jai", config.CAMERAS["jai_fs3200d"]())):
        cam = world.spawn(spec, attach_to=base, mount=mount)
        seen[key] = cam.spec.request(world, cam)["view"]
    assert [seen[k]["mode"] for k in ("rgb", "polar", "nir", "jai")] == ["rgb", "polar", "rgb", "rgb"]
    assert "far_albedo" not in seen["rgb"] and seen["nir"]["far_albedo"] is False and seen["jai"]["far_albedo"] is False
    assert "rr_depth" not in seen["rgb"] and seen["nir"]["rr_depth"] == 2 and seen["jai"]["rr_depth"] == 2      # half the time, the same mean
    cam = world.spawn(config.CAMERAS["jai_fs3200d"](), attach_to=base, mount=mount)
    assert cam.spec.request(world, cam, rr_depth=5)["view"]["rr_depth"] == 5                 # the call's own wins
    cam = world.spawn(config.CAMERAS["lucid_tri032s"](), attach_to=base, mount=mount)
    assert cam.spec.request(world, cam, mode="polar")["view"]["mode"] == "polar"             # the call's own wins


def test_machine_vision_cameras_do_not_stretch_the_dark_and_the_server_still_can():
    """LUCID and FLIR develop as the JAI does: dark stays dark; the server's "isp_exposure": "auto" still stretches."""
    for key, factor in (("lucid_tri032s", 1.0), ("flir_bfs_51s5pc", 0.5), ("lucid_tri032s_nir", 1.0), ("jai_fs3200d", 1.0)):
        assert config.CAMERAS[key]().processing().exposure == factor, key      # the polar picture is S0: half of it
    world = hw.SimWorld(scene="s", client=Dark(), dt=0.1)
    base = world.spawn(Spec(), at=Transform())
    cam = world.spawn(config.CAMERAS["lucid_tri032s"](drawn=False), attach_to=base, mount=Transform((0.0, 0.0, 0.5)))
    for _ in range(10):
        r = world.sense(cam)
        world.tick()
    assert np.asarray(r.picture, np.float64).mean() < 25.0                     # it was stretched to a bright noise before
    from opticalnav_sim.server import Renderer
    view = {"hfov_deg": 70, "seed": 1, "exposure_s": 0.01}
    scene = lambda: {"radiance": np.full((48, 64, 3), 2e-3, np.float32)}
    fixed = Renderer._camera_image(dict(view, camera={"exposure_s": 0.001}), scene())
    auto = Renderer._camera_image(dict(view, camera={"exposure_s": 0.001, "isp_exposure": "auto"}), scene())
    assert np.asarray(auto["rgb"], np.float64).mean() > np.asarray(fixed["rgb"], np.float64).mean() + 30.0
