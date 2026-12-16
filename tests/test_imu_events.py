"""The IMU (hw.sensing.Imu) and the event camera (hw.events, hw.sensing.EventCamera), on poses set by hand and on
synthetic images: no render server."""
import dataclasses
import math
import threading

import numpy as np
import pytest
from scipy import ndimage

from opticalnav_sim import hw
from opticalnav_sim.hw import Spec, Transform, events, sensing
from opticalnav_sim.hw.sensing import G


# --- IMU -----------------------------------------------------------------------------------------------------------
class _NoRender:
    """A render server that must not be asked."""
    def render(self, views, dtype="float32"):
        raise AssertionError(f"rendered {len(views)} views")

    def register_body(self, name, links):
        return {}


def _world(dt: float = 0.01):
    world = hw.SimWorld(scene="", client=_NoRender(), dt=dt)
    base = world.spawn(Spec(), at=Transform())   # a body moved by hand: its pose is set before each reading
    return world, base


def _ideal(**kw) -> sensing.Imu:
    return sensing.Imu(**{"rate_hz": 100.0, **kw})


def test_imu_at_rest_reads_gravity_up():
    world, base = _world()
    imu = world.spawn(sensing.BoschBMI270(accel_range=0.0, accel_lsb=0.0), attach_to=base, mount=Transform((0.1, 0.0, 0.3)))
    ideal = world.spawn(_ideal(), attach_to=base, mount=Transform((0.1, 0.0, 0.3)))
    got = []
    for _ in range(400):
        world.tick()
        r = world.sense(imu)
        assert np.allclose(r.data["accel_true"], (0.0, 0.0, G)) and np.allclose(r.data["gyro_true"], 0.0)
        got.append(r.data["accel"] - r.data["bias_accel"])
        assert np.allclose(world.sense(ideal).data["accel"], (0.0, 0.0, G))
    got = np.array(got)
    sigma = imu.spec.accel_noise * math.sqrt(imu.spec.rate_hz)
    assert np.all(np.abs(got.mean(0) - (0.0, 0.0, G)) < 4 * sigma / math.sqrt(len(got)))
    assert r.picture.dtype == np.uint8 and r.picture.ndim == 3 and r.modality == "imu" and r.pose.shape == (4, 4)


def test_imu_turning_reads_its_rate_and_the_centripetal_force():
    world, base = _world()
    imu = world.spawn(_ideal(), attach_to=base)
    w, radius = 0.8, 2.0                           # rad/s about z; the body faces along its circle (x forward)
    for _ in range(50):
        world.tick()
        t = world.time
        base.set_pose(Transform((radius * math.sin(w * t), radius - radius * math.cos(w * t), 0.0), (0.0, 0.0, math.degrees(w * t))))
        r = world.sense(imu)
    assert abs(r.data["gyro"][2] - w) < 1e-9 and np.abs(r.data["gyro"][:2]).max() < 1e-9
    # moving at v = w r on a circle to its left: w^2 r towards the centre, the body's +y
    assert abs(r.data["accel"][1] - w * w * radius) < 0.01 * w * w * radius and abs(r.data["accel"][0]) < 0.02 and abs(r.data["accel"][2] - G) < 1e-9


def test_imu_on_a_driven_robot():
    world = hw.SimWorld(scene="", client=_NoRender(), dt=0.05)
    base = world.spawn(hw.drive.DifferentialDrive(), at=hw.pose2d(1.0, 0.5, 0.0, 30.0))
    imu = world.spawn(_ideal(), attach_to=base, link="base_link", mount=Transform((0.0, 0.0, 0.3)))
    for _ in range(5):
        world.tick()
        r = world.sense(imu)
    assert np.allclose(r.data["accel"], (0.0, 0.0, G)) and np.allclose(r.data["gyro"], 0.0)
    v, w = 0.3, 0.5
    for _ in range(60):                                                  # past its spin-up
        base.spec.apply(base.state, hw.Twist(v, 0.0, w))
        before = base.link_matrix("base_link")
        world.tick()
        r = world.sense(imu)
    after = base.link_matrix("base_link")
    turned = math.atan2(after[1, 0], after[0, 0]) - math.atan2(before[1, 0], before[0, 0])
    assert abs(r.data["gyro"][2] - turned / world.dt) < 1e-9 and abs(turned / world.dt - w) < 0.02 * w
    assert abs(r.data["accel"][1] - v * w) < 0.05 * v * w and abs(r.data["accel"][2] - G) < 1e-6


def test_imu_tilted_reads_gravity_turned():
    world, base = _world()
    pitch, roll = 30.0, -12.0
    imu = world.spawn(_ideal(), attach_to=base, mount=Transform((0.0, 0.0, 0.2), (roll, pitch, 0.0)))
    for _ in range(3):
        world.tick()
        r = world.sense(imu)
    want = hw.transform.rpy_matrix(math.radians(roll), math.radians(pitch), 0.0).T @ np.array([0.0, 0.0, G])
    assert np.allclose(r.data["accel"], want) and r.data["accel"][0] < -0.4 * G   # nose down: gravity along -x of the IMU
    assert abs(np.linalg.norm(r.data["accel"]) - G) < 1e-9


def test_imu_white_noise_is_density_times_root_rate():
    world, base = _world(dt=0.01)
    imu = world.spawn(_ideal(rate_hz=200.0, accel_noise=0.02, gyro_noise=0.003), attach_to=base)
    a, g = [], []
    for _ in range(1500):
        world.tick()
        r = world.sense(imu)
        a.append(r.data["accel"] - r.data["accel_true"])
        g.append(r.data["gyro"] - r.data["gyro_true"])
    assert abs(np.std(a) / (0.02 * math.sqrt(200.0)) - 1.0) < 0.05 and abs(np.std(g) / (0.003 * math.sqrt(200.0)) - 1.0) < 0.05
    again = world.sense(imu)
    assert np.array_equal(again.data["accel"], r.data["accel"])         # one moment, one reading


def test_imu_bias_walks_as_its_density_says_and_starts_per_sensor():
    world, _ = _world(dt=0.5)
    base = world.spawn(Spec(), at=Transform())
    walk, start = 0.01, 0.05
    coarse = [world.spawn(_ideal(gyro_walk=walk, accel_walk=walk, gyro_bias=start), attach_to=base) for _ in range(150)]
    fine = [world.spawn(_ideal(gyro_walk=walk, accel_walk=walk, gyro_bias=start), attach_to=base) for _ in range(150)]
    first = np.array([world.sense(a).data["bias_gyro"] for a in coarse + fine])
    assert abs(first.std() / start - 1.0) < 0.1                         # the turn-on bias: one draw per sensor
    for _ in range(8):                                                  # 4 s: the fine ones read every 0.5 s, the coarse once
        world.tick()
        for a in fine:
            world.sense(a)
    for group, before in ((coarse, first[:150]), (fine, first[150:])):
        moved = np.array([world.sense(a).data["bias_gyro"] for a in group]) - before
        assert abs(moved.std() / (walk * math.sqrt(4.0)) - 1.0) < 0.12 and abs(moved.mean()) < 3 * walk * 2.0 / math.sqrt(moved.size)
    reset = coarse[0].spec.make_state()
    coarse[0].state = reset
    assert np.allclose(world.sense(coarse[0]).data["bias_gyro"], first[0])   # a reset draws the same turn-on bias


def test_imu_range_steps_and_state_snapshot():
    world, base = _world()
    imu = world.spawn(_ideal(accel_range=5.0, accel_lsb=0.25, gyro_noise=0.01, gyro_walk=0.1), attach_to=base)
    world.tick()
    r = world.sense(imu)
    assert r.data["accel"][2] == 5.0 and np.all(np.abs(r.data["accel"] / 0.25 - np.rint(r.data["accel"] / 0.25)) < 1e-9)
    snap = imu.spec.snapshot(imu.state)
    world.tick()
    one = world.sense(imu).data["bias_gyro"]
    imu.spec.restore(imu.state, snap)                                   # the same moment again
    assert np.array_equal(world.sense(imu).data["bias_gyro"], one)
    with pytest.raises(ValueError):
        sensing.Imu(rate_hz=0.0)


def test_imu_in_the_viewer_renders_nothing():
    from opticalnav_sim import robot_view
    world, base = _world()
    imu = world.spawn(sensing.BoschBMI270(), attach_to=base)

    class Session:
        lock = threading.Lock()
        sensors = {"imu": imu}
    Session.world = world
    world.tick()
    actor, request, outs, spp, look = robot_view.RobotSession._render(Session(), "imu", False, 16, None)
    assert outs == [] and spp == 0 and request["views"] == []
    assert robot_view.RobotSession._render(Session(), "imu", True, 16, None, before=lambda lk: lk != look) is None
    reading = actor.spec.read(world, actor, request, outs)
    assert reading.data["accel"].shape == (3,)


def test_imu_and_event_camera_from_a_rig_file():
    from opticalnav_sim.hw import config
    robot = config.spawn(hw.World(), "turtlebot4", rig="event_imu_post")
    assert robot.sensors["imu"].spec.model == "Bosch BMI270" and robot.sensors["events"].spec.model == "Prophesee EVK4 HD"
    cfg = {"name": "t", "base": {"type": "differential", "params": {"track": 0.2}},
           "parts": [{"name": "e", "type": "event", "pixel": {"contrast_on": 0.3}, "params": {"render_scale": 0.1}},
                     {"name": "i", "type": "imu", "model": "ideal", "params": {"rate_hz": 50.0}}]}
    robot = config.spawn(hw.World(), cfg)
    e = robot.sensors["e"].spec
    assert e.pixel.contrast_on == 0.3 and e.pixel.contrast_off == events.IMX636.contrast_off and e.render_scale == 0.1
    assert robot.sensors["i"].spec.rate_hz == 50.0 and robot.sensors["i"].spec.accel_noise == 0.0
    with pytest.raises(ValueError, match="contrast_on"):
        config.spawn(hw.World(), dict(cfg, parts=[{"name": "e", "type": "event", "pixel": {"contrast_onn": 0.3}}]))


# --- event pixels ----------------------------------------------------------------------------------------------------
QUIET = events.EventSpec(contrast_on=0.25, contrast_off=0.25, eps=0.0)


def test_a_step_of_n_thresholds_is_n_events_spread_over_the_interval():
    rng = np.random.default_rng(1)
    image = rng.uniform(0.1, 1.0, (6, 9))
    for n, sign in ((3, 1), (2, -1)):
        state = events.start(image, 0.0, QUIET)
        ev, after = events.emulate([image * math.exp(sign * n * 0.25)], [0.004], state, QUIET)
        assert len(ev) == n * image.size and np.all(ev["p"] == sign)
        counts = np.zeros(image.shape, int)
        np.add.at(counts, (ev["y"], ev["x"]), 1)
        assert np.all(counts == n)
        assert np.allclose(np.sort(np.unique(np.round(ev["t"], 12))), [0.004 * k / n for k in range(1, n + 1)])
        assert np.all(np.diff(ev["t"]) >= 0) and ev.dtype == events.EVENT
        assert state.time == 0.0 and after.time == 0.004              # the state given is not changed


def test_a_moving_edge_makes_events_along_it_at_interpolated_times():
    w, dt, contrast = 40, 1e-3, 4
    bright, dark = 1.0, math.exp(-contrast * 0.25)
    frames = [np.where(np.arange(w)[None, :] < 10 + k, bright, dark) * np.ones((3, 1)) for k in range(20)]
    state = events.start(frames[0], 0.0, QUIET)
    ev, _ = events.emulate(frames[1:], [k * dt for k in range(1, 20)], state, QUIET)
    assert np.all(ev["p"] == 1) and set(np.unique(ev["x"])) == set(range(10, 29))
    for x in (10, 17, 28):                                               # the edge passes x between frames x - 10 and x - 9
        t = np.sort(ev["t"][(ev["x"] == x) & (ev["y"] == 1)])
        assert np.allclose(t, (x - 10) * dt + dt * np.arange(1, contrast + 1) / contrast)


def test_refractory_drops_close_events_and_the_change_is_spent():
    image = np.full((2, 2), 0.5)
    step = image * math.exp(3 * 0.25)
    for refractory, kept in ((0.0, 3), (0.5e-3, 2), (0.8e-3, 1)):
        spec = events.EventSpec(contrast_on=0.25, contrast_off=0.25, eps=0.0, refractory_s=refractory)
        ev, state = events.emulate([step], [1e-3], events.start(image, 0.0, spec), spec)
        assert len(ev) == kept * 4
        more, _ = events.emulate([step, step], [2e-3, 3e-3], state, spec)
        assert len(more) == 0


def test_a_still_scene_without_noise_makes_no_events():
    spec = events.EventSpec(mismatch=0.3, eps=1e-4, refractory_s=1e-3)
    image = np.random.default_rng(2).uniform(0.0, 2.0, (20, 30))
    ev, _ = events.emulate([image] * 10, np.arange(1, 11) * 0.01, events.start(image, 0.0, spec, seed=3), spec)
    assert len(ev) == 0


def test_leak_and_shot_noise_rates():
    image = np.full((50, 50), 0.4)
    leak = events.EventSpec(leak_hz=2.0, mismatch=0.2, eps=1e-4)
    ev, _ = events.emulate([image] * 50, np.arange(1, 51) * 0.1, events.start(image, 0.0, leak, seed=4), leak)
    assert np.all(ev["p"] == 1) and abs(len(ev) / (image.size * 5.0) - 2.0) < 0.02 * 2.0
    shot = events.EventSpec(shot_noise_hz=1.0, white=1.0, eps=1e-4)
    n = {}
    for level in (0.0, 1.0):
        lit = np.full((100, 100), level)
        ev, _ = events.emulate([lit] * 10, np.arange(1, 11) * 1.0, events.start(lit, 0.0, shot), shot, np.random.default_rng(5))
        n[level] = len(ev)
        assert abs(float((ev["p"] == 1).mean()) - 0.5) < 0.02
    assert abs(n[0.0] / (1e4 * 10.0) - 1.0) < 0.02 and abs(n[1.0] / n[0.0] - 0.25) < 0.02


def test_shot_noise_through_two_published_rates():
    spec = events.IMX636                                                  # Sony: 10 Hz at 5 lux, 0.1 Hz at 1 klux (white)
    assert np.allclose(spec.shot_noise([0.0, spec.eps, spec.white]), [10.0, 10.0, 0.1])
    mid = spec.shot_noise(np.sqrt(spec.eps * spec.white))                 # half way in log light: half way in log rate
    assert abs(mid - 1.0) < 1e-9
    image = np.full((100, 100), 0.05)
    ev, _ = events.emulate([image] * 10, np.arange(1, 11) * 1.0, events.start(image, 0.0, spec, 1),
                           dataclasses.replace(spec, leak_hz=0.0), np.random.default_rng(7))
    assert abs(len(ev) / (image.size * 10.0) / float(spec.shot_noise(0.05)) - 1.0) < 0.03


def test_events_are_deterministic_for_a_seed_and_carry_the_latency():
    spec = events.EventSpec(mismatch=0.1, shot_noise_hz=50.0, leak_hz=1.0, refractory_s=1e-4, latency_s=220e-6)
    rng = np.random.default_rng(6)
    frames = [rng.uniform(0.05, 1.0, (16, 16)) for _ in range(4)]

    def run(seed):
        return events.emulate(frames[1:], [0.01, 0.02, 0.03], events.start(frames[0], 0.0, spec, seed=9), spec, np.random.default_rng(seed))[0]
    assert np.array_equal(run(1), run(1)) and not np.array_equal(run(1), run(2))
    assert run(1)["t"].min() >= 220e-6 and run(1)["t"].max() <= 0.03 + 220e-6
    a, b = events.start(frames[0], 0.0, spec, seed=9), events.start(frames[0], 0.0, spec, seed=9)
    assert np.array_equal(a.c_on, b.c_on) and abs(float((a.c_on / spec.contrast_on).std()) - 0.1) < 0.03


# --- the event camera on a render server that draws a pattern on the sky ------------------------------------------------
class _Stripes:
    """A render server whose views see stripes on the sky: luminance by the azimuth of each pixel's ray. Every call is
    kept."""
    def __init__(self):
        self.calls = []

    def register_body(self, name, links):
        return {}

    def render(self, views, dtype="float32"):
        self.calls.append(views)
        out = []
        for v in views:
            c2w = np.asarray(v["camera_to_world"])                   # dataset convention: x right, y up, looks along -z
            w, h = v["width"], v["height"]
            t = math.tan(math.radians(v["hfov_deg"]) / 2)
            u, r = np.meshgrid((2 * (np.arange(w) + 0.5) / w - 1) * t, (1 - 2 * (np.arange(h) + 0.5) / h) * t * h / w)
            d = np.stack([u, r, -np.ones_like(u)], -1) @ c2w[:3, :3].T
            lum = 0.3 * (1.5 + np.sin(24.0 * np.arctan2(d[..., 2], d[..., 0])))
            out.append({"s0": np.repeat(lum[..., None], 3, -1).astype(np.float32)})
            if v.get("depth"):
                out[-1]["depth"] = np.zeros((h, w), np.float32)          # the sky: nothing there, as far as can be
        return out


def test_event_camera_renders_the_way_between_readings_in_one_call():
    server = _Stripes()
    world = hw.SimWorld(scene="", client=server, dt=0.05)
    base = world.spawn(Spec(), at=Transform())
    pixel = events.EventSpec(contrast_on=0.25, contrast_off=0.25, latency_s=220e-6)
    cam = world.spawn(sensing.EventCamera(pixel=pixel, render_scale=0.1, drawn=False, subframes="render"), attach_to=base,
                      mount=Transform((0.0, 0.0, 0.5)))
    first = world.sense(cam)
    assert len(server.calls[-1]) == 1 and len(first.data["events"]) == 0 and first.picture.shape == (72, 128, 3)
    assert np.all(first.picture == 255)
    world.tick()
    base.set_pose(Transform((0.0, 0.0, 0.0), (0.0, 0.0, 4.0)))           # a turn of 4 degrees in a tick
    got = world.sense(cam)
    views = server.calls[-1]
    k = len(views)
    assert k == cam.spec.max_subframes                                   # 12 px at this size: capped
    assert len({(v["width"], v["height"], v["spp"], v["seed"]) for v in views}) == 1
    turns = [math.degrees(math.atan2(-np.asarray(v["camera_to_world"])[0, 2], -np.asarray(v["camera_to_world"])[2, 2])) for v in views]
    assert np.allclose(np.diff(turns), 4.0 / k, atol=1e-6)               # evenly along the way, the last one now
    ev = got.data["events"]
    assert got.data["count_on"] > 0 and got.data["count_off"] > 0 and got.data["t0"] == 0.0 and got.data["t1"] == world.time
    assert ev["t"].min() > 0.0 and ev["t"].max() <= world.time + 220e-6 + 1e-12 and np.all(np.diff(ev["t"]) >= 0)
    assert len(np.unique(np.round(ev["t"], 9))) > k                      # crossings between the views, not at them
    pic = got.picture
    assert (pic[..., 0] > pic[..., 2] + 100).any() and (pic[..., 2] > pic[..., 0] + 100).any()   # red ON, blue OFF
    for turn, k in ((0.5, 1), (1.0, 2), (2.0, 4)):                       # 1.5, 3 and 6 px: a power of two of views
        world.tick()
        base.set_pose(Transform((0.0, 0.0, 0.0), (0.0, 0.0, 4.0 + turn)))
        world.sense(cam)
        assert len(server.calls[-1]) == k
        world.tick()
        base.set_pose(Transform((0.0, 0.0, 0.0), (0.0, 0.0, 4.0)))
        world.sense(cam)
    world.tick()                                                         # standing still: one view, the same image, nothing
    still = world.sense(cam)
    assert len(server.calls[-1]) == 1 and len(still.data["events"]) == 0
    snap = cam.spec.snapshot(cam.state)
    world.tick()
    base.set_pose(Transform((0.0, 0.0, 0.0), (0.0, 0.0, 6.0)))
    once = world.sense(cam).data["events"]
    cam.spec.restore(cam.state, snap)
    assert np.array_equal(world.sense(cam).data["events"], once)         # a frame done twice: the same events


def test_event_camera_reprojects_one_render_a_reading():
    def drive(subframes):
        server = _Stripes()
        world = hw.SimWorld(scene="", client=server, dt=0.05)
        base = world.spawn(Spec(), at=Transform())
        pixel = events.EventSpec(contrast_on=0.25, contrast_off=0.25, latency_s=220e-6)
        cam = world.spawn(sensing.EventCamera(pixel=pixel, render_scale=0.1, drawn=False, subframes=subframes), attach_to=base,
                          mount=Transform((0.0, 0.0, 0.5)))
        world.sense(cam)
        got = []
        for turn in (4.0, 6.0, 7.0):
            world.tick()
            base.set_pose(Transform((0.0, 0.0, 0.0), (0.0, 0.0, turn)))
            got.append(world.sense(cam))
        return server, cam, world, base, got
    server, cam, world, base, got = drive("reproject")
    views = server.calls[-1]
    assert len(views) == 1 and views[0]["depth"] and views[0]["spp"] == 64 and got[0].info["views"] == "1, 8 reprojected"
    ev = got[0].data["events"]
    assert got[0].data["count_on"] > 0 and got[0].data["count_off"] > 0 and len(np.unique(np.round(ev["t"], 9))) > 8
    _, _, _, _, rendered = drive("render")
    for a, b in zip(got, rendered):                                      # a turn under the sky: the same image, moved whole
        assert abs(len(a.data["events"]) / len(b.data["events"]) - 1.0) < 0.15
    still = []
    for _ in range(4):                                                    # standing still: the same render; what the last
        world.tick()                                                      # reading carried over goes, then nothing
        still.append(len(world.sense(cam).data["events"]))
    assert still[0] < 0.02 * len(got[-1].data["events"]) and still[-1] == 0
    snap = cam.spec.snapshot(cam.state)
    world.tick()
    base.set_pose(Transform((0.0, 0.0, 0.0), (0.0, 0.0, 9.0)))
    once = world.sense(cam).data["events"]
    cam.spec.restore(cam.state, snap)
    assert np.array_equal(world.sense(cam).data["events"], once)
    with pytest.raises(ValueError, match="reproject"):
        sensing.EventCamera(subframes="warp")


# --- reprojection ------------------------------------------------------------------------------------------------------
def _room(c2w, w=96, h=64, hfov=50.0):
    """A wall 3 m ahead (render frame: -z) and a square panel 1.5 m ahead, both painted with smooth waves of where they
    are: (luminance, depth along the axis) as a camera at ``c2w`` sees them."""
    c2w = np.asarray(c2w, dtype=np.float64)
    d = events.rays(w, h, hfov) @ c2w[:3, :3].T
    o = c2w[:3, 3]
    t_wall = (-3.0 - o[2]) / d[..., 2]
    hit = o + t_wall[..., None] * d
    lum = 0.5 + 0.3 * np.sin(2 * np.pi * hit[..., 0] / 0.7) * np.cos(2 * np.pi * hit[..., 1] / 0.9)
    t_panel = (-1.5 - o[2]) / d[..., 2]
    p = o + t_panel[..., None] * d
    on = (np.abs(p[..., 0]) < 0.3) & (np.abs(p[..., 1]) < 0.25) & (t_panel > 0)
    lum = np.where(on, 0.15 + 0.05 * np.sin(2 * np.pi * p[..., 1] / 0.3), lum)
    t = np.where(on, t_panel, t_wall)                                     # along the ray, with the axis -z: depth = t
    return lum, t


def _pose(x=0.0, yaw_deg=0.0):
    from scipy.spatial.transform import Rotation
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("y", yaw_deg, degrees=True).as_matrix()
    m[0, 3] = x
    return m


def test_warp_by_a_known_turn_and_move_is_the_image_seen_there():
    a = _pose()
    lum, depth = _room(a)
    for b in (_pose(yaw_deg=1.5), _pose(x=0.04), _pose(x=-0.03, yaw_deg=-1.0)):
        want, want_depth = _room(b)
        got, inv = events.warp(lum, depth, a, b, 50.0)
        edge = np.abs(np.diff(want_depth, axis=1, prepend=want_depth[:, :1])) > 0.1
        edge |= np.abs(np.diff(want_depth, axis=1, append=want_depth[:, -1:])) > 0.1
        away = np.isfinite(got) & ~ndimage.binary_dilation(edge, iterations=2)
        away[:, :3] = away[:, -3:] = False                                # what the first camera did not see
        assert away.mean() > 0.8
        # a pixel's value moves whole: off by at most half a pixel's change of the waves
        assert np.abs(got - want)[away].max() < 0.06 and np.abs(got - want)[away].mean() < 0.01
        assert np.allclose(1.0 / inv[away], want_depth[away], rtol=0.02)
    # the panel hides the wall behind it: the nearer surface is the one seen, and what it uncovers is a hole
    got, inv = events.warp(lum, depth, a, _pose(x=0.1), 50.0)
    want, want_depth = _room(_pose(x=0.1))
    seen = np.isfinite(got)
    panel = want_depth < 2.0
    assert np.allclose(1.0 / inv[seen & panel], want_depth[seen & panel], rtol=0.02)
    assert (~seen).sum() > 20 and seen[ndimage.binary_erosion(panel, iterations=3)].all()
    filled = events.fill(got)
    assert np.all(np.isfinite(filled)) and np.array_equal(filled[seen], got[seen])


def test_a_still_noisy_image_warped_by_no_motion_makes_no_events():
    rng = np.random.default_rng(3)
    lum, depth = _room(_pose())
    noisy = lum * rng.lognormal(0.0, 0.4, lum.shape)                     # a render's noise, far over a threshold
    got, inv = events.warp(noisy, depth, _pose(), _pose(), 50.0)
    assert np.array_equal(got, noisy) and np.allclose(1.0 / inv, depth)
    spec = events.EventSpec(mismatch=0.2, eps=1e-3)
    state = events.start(noisy, 0.0, spec, seed=1)
    before = (noisy, depth, _pose())
    for k in range(1, 4):
        images, kept = events.reproject(before, (noisy, depth, _pose()), [_pose()] * 4, [0.25, 0.5, 0.75, 1.0], 50.0, history=0.5)
        assert all(np.array_equal(i, noisy) for i in images)
        ev, state = events.emulate(images, k * 0.05 + np.array([0.25, 0.5, 0.75, 1.0]) * 0.05 - 0.05, state, spec)
        assert len(ev) == 0
        before = (kept, depth, _pose())


def test_reprojection_carries_the_last_image_and_takes_what_changed():
    rng = np.random.default_rng(4)
    lum, depth = _room(_pose())
    one, two = (lum * rng.lognormal(0.0, 0.1, lum.shape) for _ in range(2))   # two draws of a render's noise
    _, kept = events.reproject((one, depth, _pose()), (two, depth, _pose()), [_pose()], [1.0], 50.0, history=0.75)
    assert np.allclose(kept, 0.75 * one + 0.25 * two)                    # the step from draw to draw: a quarter of it
    lit = two * 3.0                                                       # a light switched on: more than ``change``
    _, kept = events.reproject((one, depth, _pose()), (lit, depth, _pose()), [_pose()], [1.0], 50.0, history=0.75, change=0.5)
    assert np.allclose(kept, lit)
    moved = np.where(depth < 2.0, 1.0, depth)                             # the panel came nearer: its surface is new
    _, kept = events.reproject((one, depth, _pose()), (two, moved, _pose()), [_pose()], [1.0], 50.0, history=0.75)
    assert np.allclose(kept[depth < 2.0], two[depth < 2.0]) and np.allclose(kept[depth > 2.0], (0.75 * one + 0.25 * two)[depth > 2.0])


def test_viewer_keeps_what_a_sensor_asks_of_the_renderer():
    """The viewer's sensor view adds the editor's look and mode but keeps a sensor's own depth, band and renderer (the
    reprojecting event camera needs depth; a NIR camera its band; a LiDAR its renderer)."""
    from types import SimpleNamespace
    from opticalnav_sim import robot_view
    session = SimpleNamespace(scene="s", camera_mode=lambda polarized: "rgb")
    ev, _ = robot_view.RobotSession._sensor_view(session, {"depth": True, "spp": 64}, None)
    assert ev["depth"] is True and ev["renderer"] == "path" and ev["bands"] == "rgb" and ev["mode"] == "rgb"
    nir, _ = robot_view.RobotSession._sensor_view(session, {"bands": "nir"}, {"scan": "s", "lights": 0.5})
    assert nir["bands"] == "nir" and nir["lights"] == 0.5 and nir["depth"] is False
    lidar, _ = robot_view.RobotSession._sensor_view(session, {"renderer": "lidar"}, None)
    assert lidar["renderer"] == "lidar"


def test_what_the_viewer_does_with_each_sensor():
    from opticalnav_sim.hw import cameras
    cam, ev, lidar, imu = cameras.LucidTRI032S(), sensing.PropheseeEVK4(), sensing.Lidar(), sensing.BoschBMI270()
    assert (cam.accumulates, cam.denoisable, cam.pool) == (True, True, "light")
    assert (ev.accumulates, ev.denoisable, ev.pool) == (False, True, "light")     # renders light, never adds up passes
    assert (lidar.accumulates, lidar.denoisable, lidar.pool) == (False, False, "geometry")
    assert (imu.accumulates, imu.denoisable, imu.pool) == (False, False, "geometry")


def test_event_camera_start_moves_only_when_a_reading_is_read():
    """A request the viewer drops (its look changed) must not move where the next interval starts."""
    server = _Stripes()
    world = hw.SimWorld(scene="", client=server, dt=0.05)
    base = world.spawn(Spec(), at=Transform())
    cam = world.spawn(sensing.EventCamera(pixel=events.EventSpec(), render_scale=0.1, drawn=False, subframes="render"),
                      attach_to=base, mount=Transform((0.0, 0.0, 0.5)))
    world.sense(cam)
    start = cam.state.track
    world.tick(); base.set_pose(Transform((0.0, 0.0, 0.0), (0.0, 0.0, 2.0)))
    dropped = cam.spec.request(world, cam)                 # asked for, never rendered nor read
    assert cam.state.track is start
    world.tick(); base.set_pose(Transform((0.0, 0.0, 0.0), (0.0, 0.0, 4.0)))
    req = cam.spec.request(world, cam)
    assert req["times"][0] > start[0] and len(req["views"]) >= len(dropped["views"])   # the interval runs from the last read


# --- an IMU from poses recorded at uneven times (hw.imu_spline), the photoreceptor's low-pass (events.EventSpec.cutoff_hz) ---
def _rot_pose(rot, pos=(0.0, 0.0, 0.0)):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rot, pos
    return m


def test_imu_from_poses_matches_the_analytic_motion():
    from scipy.spatial.transform import Rotation as R
    from opticalnav_sim.hw.imu_spline import imu_from_poses
    t = np.sort(np.random.default_rng(0).uniform(0, 2, 120))   # uneven times
    t[0], t[-1] = 0.0, 2.0
    pose = lambda s: _rot_pose(R.from_euler("ZX", [0.5 * s, 1.5 * s]).as_matrix(), (0.3 * math.sin(3 * s), 0.0, 0.0))
    q = np.array([0.5, 1.0, 1.5])
    f, w = imu_from_poses(t, np.stack([pose(s) for s in t]), q)
    acc = np.stack([-2.7 * np.sin(3 * q), 0 * q, 0 * q], 1) + [0, 0, G]
    want_f = np.stack([R.from_euler("ZX", [0.5 * s, 1.5 * s]).inv().apply(a) for s, a in zip(q, acc)])
    rate = lambda b: np.array([1.5, 0.5 * math.sin(b), 0.5 * math.cos(b)])   # the intrinsic Z then X turn, in the body frame
    assert np.allclose(f, want_f, atol=0.05)
    assert np.allclose(w, [rate(1.5 * s) for s in q], atol=0.01)


def test_imu_from_poses_at_rest_and_bad_input():
    from opticalnav_sim.hw.imu_spline import imu_from_poses
    t = np.linspace(0, 1, 10)
    f, w = imu_from_poses(t, np.stack([np.eye(4)] * 10), np.array([0.2, 0.9]))
    assert np.allclose(f, (0, 0, G)) and np.allclose(w, 0)
    with pytest.raises(ValueError):
        imu_from_poses(t[:2], np.stack([np.eye(4)] * 2), [0.5])
    with pytest.raises(ValueError):
        imu_from_poses(t, np.stack([np.eye(4)] * 10), [1.5])


def test_read_series_rate_noise_and_bias_carry_on():
    world, base = _world()
    imu = world.spawn(sensing.Imu(rate_hz=200.0, accel_noise=0.02, gyro_noise=0.002, accel_walk=0.001, gyro_walk=1e-4,
                                  accel_bias=0.05, gyro_bias=0.005), attach_to=base)
    t = np.linspace(0, 1, 21)
    out = imu.spec.read_series(imu, t, np.stack([np.eye(4)] * 21))
    assert len(out["t"]) == 201 and np.isclose(out["t"][1] - out["t"][0], 0.005)
    assert np.allclose(out["accel_true"], (0, 0, G)) and np.allclose(out["gyro_true"], 0)
    err = out["accel"] - out["accel_true"] - out["bias_accel"]
    assert abs(err.std() - 0.02 * math.sqrt(200.0)) < 0.03          # the white noise per sample: density * sqrt(rate)
    assert np.allclose(imu.state.bias_accel, out["bias_accel"][-1])  # the biases carry on past the series
    again = imu.spec.read_series(imu, t, np.stack([np.eye(4)] * 21))
    assert np.allclose(again["bias_accel"][0], out["bias_accel"][-1] + 0.0, atol=0.01)


def _event_run(spec, seed=9):
    rng = np.random.default_rng(5)
    imgs = [np.exp(rng.normal(-1, 1, (12, 16))) for _ in range(6)]
    ts = [0.01 * i for i in range(6)]
    st = events.start(imgs[0], ts[0], spec, seed=3)
    return events.emulate(imgs[1:], ts[1:], st, spec, np.random.default_rng(seed))


_PC_EVENTS_SHA1, _PC_REF_SHA1 = "4e303cad64683e32830798ec70219fe70d9b3344", "0301e5a27221fdde138bfca0c212693fb4cdcca4"


def test_cutoff_zero_is_the_emulator_as_it_was():
    """Bit for bit: a hash of the events and the final references, made before the low-pass was written."""
    import hashlib
    spec = events.EventSpec(contrast_on=0.2, contrast_off=0.25, mismatch=0.1, refractory_s=1e-3, latency_s=1e-4, leak_hz=0.5,
                            shot_noise_hz=2.0, shot_noise_white_hz=0.5)
    ev, st = _event_run(spec)
    assert len(ev) == 3531
    # the hashes differ with the machine's float arithmetic (numpy/scipy/CPU): the first pair is the 3090 host's, made before
    # the low-pass was written; the second is the 5090 host's, which the code before the low-pass gives too (checked)
    assert hashlib.sha1(ev.tobytes()).hexdigest() in ("47111ccdb323116519062f3cd483716cb8d0cb04", _PC_EVENTS_SHA1)
    assert hashlib.sha1(st.ref.tobytes()).hexdigest() in ("d6ea8be9c0176318252a6baff95eb80b1031c4b1", _PC_REF_SHA1)
    assert st.raw is None   # the filter's state is not touched
    ev2, _ = _event_run(dataclasses.replace(spec, cutoff_hz=0.0, cutoff_dark_hz=3.0, cutoff_steps=2))
    assert ev2.tobytes() == ev.tobytes()


def test_lowpass_step_response_is_the_first_order_one():
    spec = events.EventSpec(cutoff_hz=100.0, white=1.0, eps=1e-4)
    x0, x1 = np.full((1, 1), -1.0), np.full((1, 1), -1.0)          # a constant input (log intensity)
    y0 = np.full((1, 1), -2.0)                                      # the filter starts a unit below it
    tau = 1.0 / (2 * math.pi * 100.0)                               # cutoff_dark_hz None: the same 100 Hz at every light
    ys = events.lowpass_log(x0, x1, y0, dt=tau, spec=spec, n=1)[-1, 0, 0]
    assert ys == pytest.approx(-1.0 - math.exp(-1.0), abs=1e-9)    # one time constant: 63 % of the way


def test_lowpass_dark_is_slower_and_delays_the_events():
    base = events.EventSpec(contrast_on=0.3, contrast_off=0.3, cutoff_hz=2000.0, cutoff_dark_hz=100.0, white=1.0, eps=1e-4)
    dark, bright = np.full((1, 1), 2e-3), np.full((1, 1), 0.8)
    times = {}
    for name, level in (("dark", dark), ("bright", bright)):
        st = events.start(level, 0.0, base, seed=0)
        ev, _ = events.emulate([level * 4.0], [1e-3], st, base)       # the light x4 in 1 ms
        ev0, _ = events.emulate([level * 4.0], [1e-3], events.start(level, 0.0, dataclasses.replace(base, cutoff_hz=0.0), seed=0),
                                dataclasses.replace(base, cutoff_hz=0.0))
        times[name] = (ev["t"].mean() if len(ev) else np.inf, ev0["t"].mean(), len(ev), len(ev0))
    assert times["bright"][0] >= times["bright"][1] - 1e-9            # the filter only delays
    assert times["dark"][0] - times["dark"][1] > times["bright"][0] - times["bright"][1]   # more in the dark
    assert times["dark"][2] <= times["dark"][3]                       # and a change is smaller by the end of the interval


def _circle_world(dynamics):
    from opticalnav_sim.hw import robots
    from opticalnav_sim.hw.drive import Twist
    world = hw.World(dt=0.05)
    robot = world.spawn(robots.RangerMini2(dynamics=dynamics), at=Transform(), name="ranger")
    imu = world.spawn(dataclasses.replace(sensing.BoschBMI270(), accel_noise=0.0, gyro_noise=0.0, accel_walk=0.0, gyro_walk=0.0,
                                          accel_bias=0.0, gyro_bias=0.0, accel_lsb=0.0, gyro_lsb=0.0, accel_range=0.0, gyro_range=0.0),
                      attach_to=robot, link="top_plate", mount=Transform((0.0, 0.0, 0.05)), name="imu")
    robot.spec.apply(robot.state, Twist(0.4, 0.0, 0.5))                       # a circle: v = 0.4 m/s, w = 0.5 rad/s
    return world, robot, imu


@pytest.mark.parametrize("dynamics", [False, True])
def test_read_log_on_a_circle_gives_the_centripetal_acceleration(dynamics):
    """The pose log of a driving robot, read at the IMU's rate: on a circle the specular force is (0, v w, g) in the body frame
    and the rate (0, 0, w), once the drive has settled to its steady speed. Dynamic drives log their substeps."""
    world, robot, imu = _circle_world(dynamics)
    world.log_poses(imu, hz=200.0, keep_s=3.0)
    for _ in range(60):                                                       # 3 s: the drive reaches its twist
        world.tick()
    imu.state.series_end = world.time - 1.0                                   # read the last second only
    out = imu.spec.read_log(world, imu)
    assert out is not None and len(out["t"]) >= 85                         # 100 Hz over the last second
    mid = slice(10, -10)
    v, w = robot.state.twist.vx, robot.state.twist.wz
    assert abs(w - 0.5) < 0.02 and abs(v - 0.4) < 0.02
    assert np.allclose(out["accel_true"][mid, 0], 0.0, atol=0.03)
    assert np.allclose(out["accel_true"][mid, 1], v * w, atol=0.03)
    assert np.allclose(out["accel_true"][mid, 2], G, atol=0.03)
    assert np.allclose(out["gyro_true"][mid, 2], w, atol=0.02)
    assert imu.spec.read_log(world, imu) is None                              # nothing new until the world ticks on
    world.tick()
    more = imu.spec.read_log(world, imu)                                      # a tick later: the next samples, continuing the clock
    assert more is not None and abs(more["t"][0] - out["t"][-1] - 0.01) < 1e-9 and 2 <= len(more["t"]) <= 6


def test_dynamic_drive_logs_its_substeps_between_ticks():
    """Within one tick of a dynamic drive the log has the drive's own motion: the poses are the substeps' (a curve), and the last
    one is the tick's pose."""
    world, robot, imu = _circle_world(True)
    world.log_poses(imu, hz=200.0)
    for _ in range(10):
        world.tick()
    t, m = world.pose_log(imu)
    assert len(t) == 1 + 10 * 10 and abs(t[-1] - world.time) < 1e-9     # 200 Hz
    assert np.allclose(m[-1], imu.world_matrix(), atol=1e-9)
    assert np.all(np.diff(t) > 0)


def test_kinematic_drive_logs_the_tick_poses_only():
    """A kinematic drive says nothing between its ticks: only the tick's end is logged, and the reader's spline starts from rest
    without spikes (an arc through finer samples would have put the velocity steps into the log: 26 m/s^2 for a 1.5 start)."""
    world, robot, imu = _circle_world(False)
    robot.spec.apply(robot.state, hw.drive.Twist(0.5, 0.0, 0.0))
    world.log_poses(imu, hz=200.0, keep_s=5.0)
    for _ in range(30):
        world.tick()
    t, _ = world.pose_log(imu)
    assert len(t) == 31
    out = imu.spec.read_log(world, imu)
    assert out["accel_true"][:, 0].max() < 2.5
