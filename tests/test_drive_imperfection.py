"""A wheeled base's measured imperfection (hw.drive.Imperfection) and the wheel encoders that see it
(hw.sensing.WheelEncoders), against what the VLN team measured on the real Ranger Mini 2.0 (2026-12-14/15): the steps
in tests/data/ranger_mini_steps_2026_12.csv and the numbers in hw.drive's notes. No render server."""
import csv
import math
from pathlib import Path

import numpy as np
import pytest

from opticalnav_sim import hw
from opticalnav_sim.hw import config, drive, robots, sensing
from opticalnav_sim.hw.drive import Imperfection, Twist
from opticalnav_sim.hw.transform import Transform

STEPS = Path(__file__).with_name("data") / "ranger_mini_steps_2026_12.csv"


def _measured() -> list[dict]:
    with STEPS.open() as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def _robot(imperfection=None, dynamics=False, scene=""):
    world = hw.World()
    world.scene = scene        # the floor field's seed (a SimWorld has its scene's name)
    robot = world.spawn(robots.RangerMini2(dynamics=dynamics, imperfection=imperfection), at=Transform(), name="ranger")
    return world, robot


def _step(world, robot, command: Twist, seconds: float, rest_max: int = 200) -> dict:
    """One motion from rest to rest: the command for ``seconds``, then nothing until every wheel stands."""
    steps = robot.state.steps
    robot.spec.apply(robot.state, command)
    for _ in range(int(round(seconds / world.dt))):
        world.tick()
    robot.spec.apply(robot.state, Twist())
    for _ in range(rest_max):
        world.tick()
        if robot.state.steps > steps:
            break
    assert robot.state.steps == steps + 1
    return robot.spec.encoder_report(robot.state)["last_step"]


def _move(world, robot, v: float, distance: float = 0.25) -> tuple[dict, float]:
    """A straight step of ``distance`` commanded at ``v`` (negative: backward): what the encoders say of it, and the
    true heading change (degrees)."""
    yaw = robot.pose.rpy_deg[2]
    s = _step(world, robot, Twist(v, 0.0, 0.0), distance / abs(v))
    return s, robot.pose.rpy_deg[2] - yaw


# --- the asymmetry's geometry ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("dynamics", [False, True])
def test_a_right_left_ratio_of_1_05_turns_two_degrees_a_step(dynamics):
    """r = 1.05: the right wheels 2r / (1 + r), the left 2 / (1 + r) of the command; over 250 mm on the Ranger's track
    that is (right - left) / track = 0.25 * 2 * 0.05 / 2.05 / 0.364 rad = 1.92 degrees, left forward, right backward;
    the steering encoders read 0 all the while, as on the real robot."""
    world, robot = _robot(Imperfection(ratio_mean=1.05), dynamics)
    track = robot.spec.track
    expected = math.degrees(0.25 * 2.0 * 0.05 / 2.05 / track)
    assert abs(track - 0.364) < 0.002 and 1.9 < expected < 2.0
    for v in (0.1, -0.1, 0.025):
        s, turned = _move(world, robot, v)
        sign = math.copysign(1.0, v)
        assert abs(s["ratio"] - 1.05) < 1e-6 and abs(s["distance_m"] - 0.25 * sign) < 1e-4
        assert abs(turned - sign * expected) < 0.01 and abs(s["yaw_deg"] - turned) < 0.01    # the odometric yaw is the true one
        rep = robot.spec.encoder_report(robot.state)
        assert rep["steer_deg"] == [0.0, 0.0, 0.0, 0.0]
    # the robot's own count agrees (no reporting gain here) and its pose odometry with it
    assert abs(rep["reported_yaw_deg"] - robot.pose.rpy_deg[2]) < 0.02
    assert abs(math.degrees(robot.state.odometry[2]) - robot.pose.rpy_deg[2]) < 0.02


@pytest.mark.parametrize("dynamics", [False, True])
def test_without_an_imperfection_nothing_changes(dynamics):
    """Opt-in: a neutral imperfection drives exactly as none (the same poses, wheels and odometry), and without one the
    encoders still count (ratio 1, no turn)."""
    out = []
    for imp in (None, Imperfection()):
        world, robot = _robot(imp, dynamics)
        for c in (hw.RangerControl("ackermann", 0.4, 15.0), Twist(0.3, 0.0, 0.0), hw.RangerControl("spin", angular=0.8),
                  hw.RangerControl("lateral", 0.3), Twist()):
            robot.spec.apply(robot.state, c)
            for _ in range(15):
                world.tick()
        out.append((robot.pose, robot.state.roll.copy(), robot.state.odometry.copy(), robot.spec.encoder_report(robot.state)))
    (p0, r0, o0, e0), (p1, r1, o1, e1) = out
    assert np.allclose(p0.xyz, p1.xyz, atol=1e-9) and np.allclose(p0.rpy_deg, p1.rpy_deg, atol=1e-7)
    assert np.allclose(r0, r1, atol=1e-9) and np.allclose(o0, o1, atol=1e-9)
    assert e0["travel_m"] == pytest.approx(e1["travel_m"], abs=1e-9) and e0["reported_yaw_deg"] == pytest.approx(e1["reported_yaw_deg"], abs=1e-6)
    world, robot = _robot(None)
    s, turned = _move(world, robot, 0.1)
    assert abs(s["ratio"] - 1.0) < 1e-9 and abs(turned) < 1e-9 and abs(s["distance_m"] - 0.25) < 1e-9


# --- the measured steps -----------------------------------------------------------------------------------------------
def test_the_measured_steps_and_the_preset():
    """The 58 steps as sent (the coordinator's note says 59): the preset's numbers are theirs, and their odometric yaw
    follows yaw = travel (r - 1) / (r + 1) * 2 / track with a track of 0.367 to 0.371 m (the manual's 0.364, the
    meshes' 0.3652: 1 to 2 % narrower)."""
    rows = _measured()
    r = np.array([float(x["ratio_right_left"]) for x in rows])
    travel = np.array([float(x["travel_mm"]) for x in rows]) / 1000.0
    yaw = np.radians([float(x["odo_yaw_deg"]) for x in rows])
    assert len(rows) == 58 and set(x["dir"] for x in rows) == {"F", "B"}
    assert np.all(np.sign(travel) == np.where([x["dir"] == "F" for x in rows], 1, -1))
    preset = drive.IMPERFECTIONS["ranger_mini_2026_12"]
    assert abs(preset.ratio_mean - r.mean()) < 0.0005 and abs(preset.ratio_sd - r.std(ddof=1)) < 0.0005
    assert abs(preset.distance_gain - np.abs(travel).mean() / 0.25) < 0.0005
    assert abs(preset.distance_sd - np.abs(travel).std(ddof=1) / 0.25) < 0.0005
    a = travel * (r - 1.0) / (r + 1.0) * 2.0
    implied = float(a @ a / (a @ yaw))
    assert 0.365 < implied < 0.375


def test_the_constant_preset_reproduces_the_measured_steps():
    """Blocks of five steps forward and five back at 0.025 to 0.1 m/s, as on the real robot: the ratio's mean and
    deviation, the heading change forward and backward, the travel, all as the 58 measured steps have them; and none of
    it depends on the speed."""
    rows = _measured()
    m_r = np.array([float(x["ratio_right_left"]) for x in rows])
    m_yaw = {d: np.mean([float(x["odo_yaw_deg"]) for x in rows if x["dir"] == d]) for d in "FB"}
    m_travel = np.abs([float(x["travel_mm"]) for x in rows])
    world, robot = _robot("ranger_mini_2026_12")
    sim = {"r": [], "yaw": {"F": [], "B": []}, "true": {"F": [], "B": []}, "mm": [], "speed": []}
    speeds = (0.025, 0.05, 0.075, 0.1)
    for block in range(24):
        v = speeds[block % 4]
        for sign, d in ((1.0, "F"), (-1.0, "B")):
            for _ in range(5):
                s, turned = _move(world, robot, sign * v)
                sim["r"].append(s["ratio"])
                sim["yaw"][d].append(s["yaw_deg"])
                sim["true"][d].append(turned)
                sim["mm"].append(abs(s["distance_m"]) * 1000.0)
                sim["speed"].append(v)
    r = np.array(sim["r"])
    assert abs(r.mean() - m_r.mean()) < 0.008 and abs(r.std(ddof=1) - m_r.std(ddof=1)) < 0.008
    for d in "FB":   # the simulated yaw uses the robot's 0.364 m track; theirs implies 0.37 (test above): ~2 % more here
        assert abs(np.mean(sim["yaw"][d]) - m_yaw[d]) < 0.35 and abs(np.mean(sim["true"][d]) - np.mean(sim["yaw"][d])) < 0.02
    assert np.mean(sim["yaw"]["F"]) > 1.7 and np.mean(sim["yaw"]["B"]) < -1.7
    assert abs(np.mean(sim["mm"]) - m_travel.mean()) < 1.5 and abs(np.std(sim["mm"], ddof=1) - m_travel.std(ddof=1)) < 1.2
    speed = np.array(sim["speed"])
    for v in speeds:
        assert abs(r[speed == v].mean() - r.mean()) < 0.015


def test_a_turn_in_place_and_what_the_robot_reports_of_it():
    """A spin turns 15.8 / 15 of what an ideal robot turns under the same command (the camera's 15.8 degrees for 15),
    with no right/left asymmetry; the wheels count that turn, and the robot's own angular velocity integrates to 14.7 of
    15.8 of it."""
    turned = {}
    for imp in (None, "ranger_mini_2026_12"):
        world, robot = _robot(imp)
        _step(world, robot, Twist(0.0, 0.0, math.radians(15.0)), 1.0)
        turned[imp] = (robot.pose.rpy_deg[2], robot.spec.encoder_report(robot.state), math.degrees(robot.state.odometry[2]))
    ideal, (true, rep, odo) = turned[None][0], turned["ranger_mini_2026_12"]
    assert abs(true / ideal - 15.8 / 15.0) < 1e-4 and abs(odo - true) < 1e-6      # (the speed ramp: not quite in proportion)
    assert abs(rep["reported_yaw_deg"] / true - 14.7 / 15.8) < 1e-6
    assert abs(rep["last_step"]["distance_m"]) < 1e-9


def test_the_floor_field_follows_the_place_on_the_floor():
    """floor_field: on the same strip, passes forward and passes backward (from its end, re-indexed onto the same ground)
    give per-place ratios that agree (correlation > 0.8 over many strips, each place averaged over 7 forward and 4
    backward blocks, as measured), while the deviation of one place's steps stays the per-step 0.02."""
    fwd, bwd, spread = [], [], []
    for strip in range(10):
        world, robot = _robot("ranger_mini_2026_12_floor", scene=f"strip_{strip}")
        f, b = np.zeros((7, 5)), np.zeros((4, 5))
        for k in range(7):
            robot.pose = Transform()
            for i in range(5):
                f[k, i] = _move(world, robot, (0.05, 0.1)[k % 2])[0]["ratio"]
        for k in range(4):
            robot.pose = Transform((1.25, 0.0, 0.0))
            for i in range(5):
                b[k, 4 - i] = _move(world, robot, -(0.05, 0.1)[k % 2])[0]["ratio"]
        fwd += list(f.mean(axis=0))
        bwd += list(b.mean(axis=0))
        spread += list(np.r_[f - f.mean(axis=0), b - b.mean(axis=0)].ravel() ** 2 * np.r_[[7 / 6] * 35, [4 / 3] * 20])
    corr = float(np.corrcoef(fwd, bwd)[0, 1])
    sd = math.sqrt(float(np.mean(spread)))
    assert corr > 0.8 and 0.015 < sd < 0.026
    assert 0.02 < float(np.std(fwd)) < 0.05          # the place effect is larger than the step's noise
    # the same floor in another scene is another field
    w1, r1 = _robot("ranger_mini_2026_12_floor", scene="a")
    w2, r2 = _robot("ranger_mini_2026_12_floor", scene="b")
    imp = r1.spec.imperfection
    assert imp.field(r1.state.scene_seed, 0.3, 0.0) != imp.field(r2.state.scene_seed, 0.3, 0.0)
    assert imp.field(r1.state.scene_seed, 0.3, 0.0) == imp.field(r1.state.scene_seed, 0.3, 0.0)


# --- files, sensors, the viewer ---------------------------------------------------------------------------------------
def _config(imperfection) -> dict:
    return {"name": "ranger_measured", "extends": "ranger_mini", "base": {"params": {"imperfection": imperfection}},
            "parts": [{"name": "odometer", "type": "wheel_encoders", "label": "Wheel odometry"}]}


def test_a_robot_file_turns_it_on_and_names_wrong_keys():
    cfg = config.load(_config("ranger_mini_2026_12"), rig="none")
    assert [s["name"] for s in cfg.sensors()] == ["odometer"]
    world = hw.World()
    built = config.spawn(world, cfg, at=Transform(), name="robot")
    assert built.base.spec.imperfection == drive.IMPERFECTIONS["ranger_mini_2026_12"]
    imp = config.base_spec(_config({"preset": "ranger_mini_2026_12", "ratio_sd": 0.0})).imperfection
    assert imp.ratio_sd == 0.0 and imp.ratio_mean == 1.0525
    with pytest.raises(ValueError, match="ratio_mean"):
        config.base_spec(_config({"ratio_men": 1.05}))
    with pytest.raises(ValueError, match="ranger_mini_2026_12"):
        config.base_spec(_config("ranger_mini_2026_1"))
    with pytest.raises(ValueError, match="floor_field"):
        config.base_spec(_config({"asymmetry": "floor"}))
    assert config.base_spec("ranger_mini").imperfection is None       # the shipped robot is ideal


def test_the_wheel_encoders_read_a_step_as_the_real_robot_logged_it():
    """A straight 250 mm step on the measured robot, read by the encoders: steering 0.0, ratio ~1.05, odometric yaw
    ~+2 degrees, ~253 mm; per wheel travel, rpm; nothing rendered."""
    world = hw.World()
    built = config.spawn(world, config.load(_config("ranger_mini_2026_12"), rig="none"), at=Transform(), name="robot")
    robot, enc = built.base, built.sensors["odometer"]
    reads = []
    for _ in range(40):
        _move(world, robot, 0.1)
        req = enc.spec.request(world, enc)
        assert req["views"] == []
        reads.append(enc.spec.read(world, enc, req, []))
    r = reads[-1]
    assert r.modality == "odometry" and r.picture.dtype == np.uint8 and r.picture.ndim == 3
    assert list(r.data["steer_deg"]) == [0.0, 0.0, 0.0, 0.0] and r.data["wheels"] == ["fl", "fr", "rl", "rr"]
    steps = [x.data["last_step"] for x in reads]
    ratios = np.array([s["ratio"] for s in steps])
    assert abs(ratios.mean() - 1.05) < 0.015 and 0.02 < ratios.std() < 0.045
    yaw = np.array([s["yaw_deg"] for s in steps])
    dist = np.array([s["distance_m"] for s in steps])
    assert 1.3 < yaw.mean() < 2.7 and abs(dist.mean() - 0.2528) < 0.0015        # 40 steps: within three deviations of the mean
    assert np.allclose(yaw, np.degrees(2 * (ratios - 1) / (ratios + 1) * dist / robot.spec.track), atol=1e-6)
    travel = r.data["travel_m"]
    assert travel[1] > travel[0] and travel[3] > travel[2] and abs(travel.mean() - sum(s["distance_m"] for s in steps)) < 1e-9
    robot.spec.apply(robot.state, Twist(0.1, 0.0, 0.0))
    world.tick()
    world.tick()
    moving = enc.spec.read(world, enc, enc.spec.request(world, enc), [])
    assert np.allclose(moving.data["rpm"], moving.data["speed"] / (2 * math.pi * robot.spec.wheel_radius) * 60.0)
    assert moving.data["step_now"] is not None and abs(np.mean(moving.data["rpm"]) - 0.1 * 1.011 / (2 * math.pi * 0.1) * 60) < 1.5
    # on something that does not roll it says so
    world2 = hw.World()
    pole = world2.spawn(hw.Spec(), at=Transform())
    lone = world2.spawn(sensing.WheelEncoders(), attach_to=pole)
    with pytest.raises(ValueError, match="no wheel encoders"):
        lone.spec.read(world2, lone, lone.spec.request(world2, lone), [])


def test_the_viewer_reports_it_and_puts_it_back():
    """The viewer's robot state has the encoders' numbers (added keys); a logged entry put back draws again what it drew."""
    from opticalnav_sim import robot_view
    session = robot_view.RobotSession("http://127.0.0.1:1", calibration="")
    session.config = config.load(_config("ranger_mini_2026_12"), rig="none")
    world = hw.World()
    built = config.spawn(world, session.config, at=Transform(), name="robot")
    session.world, session.robot, session.sensors, session.start_pose = world, built.base, dict(built.sensors), built.base.pose
    robot = built.base
    for _ in range(2):
        _move(world, robot, 0.1)
    entry = session._entry()
    after = [_move(world, robot, 0.1)[0]["ratio"] for _ in range(3)] + [robot.pose]
    session.restore(entry)
    again = [_move(world, robot, 0.1)[0]["ratio"] for _ in range(3)] + [robot.pose]
    assert after[:3] == again[:3] and np.allclose(after[3].xyz, again[3].xyz) and np.allclose(after[3].rpy_deg, again[3].rpy_deg)
    st = session.state()["robot"]
    assert len(st["wheels_travel_m"]) == 4 and st["steps"] == 5 and st["last_step"]["ratio"] == pytest.approx(again[2], abs=1e-4)
    assert st["reported_yaw_deg"] == pytest.approx(robot.pose.rpy_deg[2] * 14.7 / 15.8, abs=0.01)
    assert "odometry" in st and "wheels" in st          # what was there is still there
