"""The robot is the render server's: routes of /v1/robot (robot_host.py) and the viewer's client of it (robot_remote.py).
No GPU: the server runs its real handler with a renderer that has no scenes."""
from __future__ import annotations

import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opticalnav_sim import robot_host, server  # noqa: E402
from opticalnav_sim.robot_remote import RemoteRobot  # noqa: E402


class _Renderer:
    meta = {"scene_a": {}}

    def served(self):
        return []

    def refresh_physics(self, scan):
        return {"changed": 0}


@pytest.fixture()
def host_server():
    r = _Renderer()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(r, None, None))
    port = srv.server_address[1]
    host = robot_host.RobotHost(f"http://127.0.0.1:{port}", None, None, None, modes=["polar", "rgb"])
    srv.RequestHandlerClass = server.make_handler(r, None, host)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}", host
    srv.shutdown()


def _call(base, path, body=None):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _json(base, path, body=None):
    code, data = _call(base, path, body)
    return code, json.loads(data)


def test_state_and_pose_before_any_spawn(host_server):
    base, _ = host_server
    code, st = _json(base, "/v1/robot/state")
    assert code == 200 and st["spawned"] is False and st["sensors"] == [] and st["config"]["name"]
    code, pose = _json(base, "/v1/robot/pose")
    assert code == 200 and pose["spawned"] is False and pose["pose2d"] is None and pose["config"]["name"] == st["config"]["name"]


def test_pose_long_poll_waits_for_a_change(host_server):
    base, host = host_server
    seq = _json(base, "/v1/robot/pose")[1]["pose_seq"]
    t0 = time.monotonic()
    assert _json(base, f"/v1/robot/pose?since={seq}&wait=0.3")[0] == 200
    assert time.monotonic() - t0 >= 0.25                      # nothing changed: it waited
    threading.Timer(0.1, lambda: setattr(host.robot, "pose_seq", seq + 1)).start()
    t0 = time.monotonic()
    assert _json(base, f"/v1/robot/pose?since={seq}&wait=5")[1]["pose_seq"] == seq + 1
    assert time.monotonic() - t0 < 2.0


def test_spawn_needs_a_known_scene_and_follow_is_a_viewers(host_server):
    base, _ = host_server
    code, out = _json(base, "/v1/robot/spawn", {"scene": "nope", "x": 0, "y": 0})
    assert code == 400 and "unknown scene" in out["error"]
    code, out = _json(base, "/v1/robot/spawn", {"scene": "scene_a"})           # neither a place nor a camera
    assert code == 400
    code, out = _json(base, "/v1/robot/follow", {"on": True})
    assert code == 404 and "viewer" in out["error"]
    assert _json(base, "/v1/robot/nothing", {})[0] in (400, 404)


def test_control_and_sensors_are_validated(host_server):
    base, host = host_server
    assert _json(base, "/v1/robot/control", {"mode": "twist", "vx": 0.2})[1] == {"ok": True}
    assert host.robot.control is not None
    code, out = _json(base, "/v1/robot/control", {"mode": "no-such"})
    assert code == 400
    code, out = _json(base, "/v1/robot/sensors", {"no_such_sensor": True})
    assert code == 400 and "no sensor" in out["error"]


def test_viewer_look_and_shown_sensors_expire(host_server, monkeypatch):
    base, host = host_server
    assert _json(base, "/v1/robot/viewer", {"look": {"scan": "scene_a", "lights": 1.0}, "sensors": ["hdr"], "polar_policy": "off"})[0] == 200
    assert host.look == {"scan": "scene_a", "lights": 1.0} and host.robot.view_source() == host.look
    assert host.robot.rendering() == {"hdr"} and host.robot.polar_policy == "off"
    monkeypatch.setattr(robot_host, "VIEWING_TTL_S", 0.0)       # a viewer that went away: its sensors stop rendering
    time.sleep(0.01)
    assert host.robot.rendering() == set()


def test_view_of_a_scene_without_the_robot_is_parked(host_server):
    base, _ = host_server
    code, out = _json(base, "/v1/robot/view?scene=scene_a")      # (no scene files: nothing to park, still a clean answer)
    assert code == 200 and out["parked"] is True and out["bodies"] == [] and out["objects"] == {}


def test_remote_robot_follows_the_servers_robot(host_server):
    base, host = host_server
    remote = RemoteRobot(base)
    remote.start()
    deadline = time.time() + 5
    while not remote.reachable and time.time() < deadline:
        time.sleep(0.02)
    assert remote.reachable and remote.spawned is False and remote.pose2d() is None
    seq = remote.pose_seq
    host.robot.pose_seq += 1                                      # the server's robot changed: the viewer's sequence grows
    deadline = time.time() + 5
    while remote.pose_seq == seq and time.time() < deadline:
        time.sleep(0.02)
    assert remote.pose_seq > seq
    assert remote.config is not None and remote.config.name == host.robot.config.name
    assert remote.bodies("scene_a") == [] and remote.objects("scene_a") == {}
    status, ctype, data = remote.forward("GET", ["state"])
    assert status == 200 and json.loads(data)["spawned"] is False
    # what the viewer shows reaches the server
    remote.modes, remote.polar_policy = ["polar", "rgb"], "split"
    remote.view_source = lambda: {"scan": "scene_a", "lights": 2.0, "unrelated": 1}
    remote.viewers = lambda: {"hdr"}
    deadline = time.time() + 5
    while host.look is None and time.time() < deadline:
        time.sleep(0.02)
    assert host.look == {"scan": "scene_a", "lights": 2.0} and host.policy == "split"


def test_remote_robot_has_what_the_viewer_uses():
    """Every attribute gui.py asks of ``self.robot`` exists on the remote one too."""
    source = (Path(__file__).resolve().parents[1] / "opticalnav_sim" / "gui.py").read_text(encoding="utf-8")
    used = set(re.findall(r"\bself\.robot\.(\w+)", source)) | {"remote", "lock", "pose_seq", "pose2d", "state", "start"}
    remote = RemoteRobot("http://127.0.0.1:1")
    missing = sorted(name for name in used if not hasattr(remote, name))
    assert not missing, f"RemoteRobot lacks {missing}"


def test_cameras_before_a_spawn_are_empty(host_server):
    base, _ = host_server
    code, out = _json(base, "/v1/robot/cameras")
    assert code == 200 and out["spawned"] is False and out["cameras"] == []


def test_cameras_give_render_views_of_the_cameras():
    """A robot built offline (no server): each camera's ready view is its render-plan pinhole at its pose, with the lens model."""
    from opticalnav_sim.hw import config as robot_config
    from opticalnav_sim.hw.sim import World
    from opticalnav_sim.hw.transform import pose2d
    host = robot_host.RobotHost("http://127.0.0.1:1", None, None, "ranger_mini", modes=["polar", "rgb"])
    robot = host.robot
    robot.use("ranger_mini", "hdr_12bit_mast_ouster")
    built = robot_config.spawn(World(dt=0.05), robot.config, at=pose2d(1.0, 2.0, 0.0, 30.0), name="robot")
    robot.scene, robot.robot, robot.sensors = "scene_a", built.base, dict(built.sensors)
    out = host.cameras()
    assert out["spawned"] is True and {c["name"] for c in out["cameras"]} == {"hdr", "12bit"}   # (the LiDAR is not a camera)
    hdr = next(c for c in out["cameras"] if c["name"] == "hdr")
    v = hdr["view"]
    assert v["scan"] == "scene_a" and len(v["camera_to_world"]) == 4 and v["camera_to_world"][3] == [0.0, 0.0, 0.0, 1.0]
    assert v["width"] > hdr["picture"][0] and v["height"] > hdr["picture"][1]          # the pinhole holds the distortion
    assert 20.0 < v["hfov_deg"] < 140.0 and len(hdr["distortion"]) >= 4 and hdr["intrinsics"]["fx"] > 100
    json.dumps(out)                                                                     # and is plain JSON


def test_cameras_carry_the_camera_motion():
    """A driving, turning robot: each camera's ``motion`` is its velocity in the scene's frame (Y up): the turn about Y,
    the forward speed plus the turn's sweep of the camera's lever arm."""
    import math
    from opticalnav_sim.hw import config as robot_config
    from opticalnav_sim.hw.sim import World
    from opticalnav_sim.hw.transform import pose2d
    host = robot_host.RobotHost("http://127.0.0.1:1", None, None, "ranger_mini", modes=["polar", "rgb"])
    robot = host.robot
    robot.use("ranger_mini", "hdr_12bit_mast_ouster")
    built = robot_config.spawn(World(dt=0.05), robot.config, at=pose2d(1.0, 2.0, 0.0, 90.0), name="robot")
    robot.scene, robot.robot, robot.sensors = "scene_a", built.base, dict(built.sensors)
    still = host.cameras()["cameras"][0]["motion"]
    assert still == {"velocity": [0.0, 0.0, 0.0], "angular_velocity": [0.0, 0.0, 0.0]}
    built.base.state.twist.vx, built.base.state.twist.wz = 0.5, 0.3
    m = host.cameras()["cameras"][0]["motion"]
    assert m["angular_velocity"] == [0.0, 0.3, 0.0]          # world z up is the scene's Y
    # facing +y (yaw 90): forward is world +y, the scene's -Z; the lever arm's sweep adds to it
    assert m["velocity"][2] < -0.4 and m["velocity"][1] == 0.0
    json.dumps(m)
