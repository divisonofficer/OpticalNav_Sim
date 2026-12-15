"""The IMU (hw.sensing.Imu) and the event camera (hw.events, hw.sensing.EventCamera), on poses set by hand and on
synthetic images: no render server."""
import math
import threading

import numpy as np
import pytest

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
        return out


def test_event_camera_renders_the_way_between_readings_in_one_call():
    server = _Stripes()
    world = hw.SimWorld(scene="", client=server, dt=0.05)
    base = world.spawn(Spec(), at=Transform())
    pixel = events.EventSpec(contrast_on=0.25, contrast_off=0.25, latency_s=220e-6)
    cam = world.spawn(sensing.EventCamera(pixel=pixel, render_scale=0.1, drawn=False), attach_to=base, mount=Transform((0.0, 0.0, 0.5)))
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
