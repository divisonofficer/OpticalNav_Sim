"""The robot, owned by the render server: one robot, whoever asks (a viewer, a script, a VLN agent).

The render server (the Model) holds the robot: its scene, pose, sensors and their pictures. A viewer is a client of it
(``robot_remote.RemoteRobot``), as a script is; nothing here depends on a viewer's camera. The routes are ``/v1/robot/*``
(server.py hands them to ``RobotHost.get`` / ``RobotHost.post``):

    GET  state | configs | preview.png | tree | rig | map.png | frame/<sensor>.jpg | points/<lidar>.bin | overlay/<camera>.bin
         pose?since=<pose_seq>&wait=<s>     long poll: the robot's pose sequence, scene, place and message
         cameras                            each camera: size, intrinsics, distortion, pose now, and a ready ``/v1/render`` view
         view?scene=<scene>                 the robot's links and pushed objects as the ``bodies`` / ``objects`` of a view
         models                             the drawn models' descriptors (a viewer's own Solid drawing)
    POST spawn  {scene, x, y, yaw_deg[, z | eye_z]} | {scene, eye: [x, y, h], heading, elevation}   (+ config, rig)
         place  {scene, x, y, z, yaw_deg}   despawn  control  sensors  sensor_settings  config  rig
         viewer {look, sensors, polar_policy}   what a viewer shows (the editor's look for the sensors, the sensors in view)
         loaded {}                          a viewer has drawn the scene with the robot in it

The robot is built on the first request (it asks this server for scenes and renders over HTTP, as a script would).
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np

VIEWING_TTL_S = 6.0   # a viewer's list of shown sensors holds this long without being sent again (a viewer that went away)


def _json_links(bodies: list) -> list:
    """Bodies as JSON: each link's 4x4 as lists."""
    return [dict(b, links={k: np.asarray(m, dtype=np.float64).reshape(4, 4).tolist() for k, m in b["links"].items()}) for b in bodies]


class RobotHost:
    def __init__(self, url: str, token: str | None = None, calibration: str | None = None, config: str | None = None,
                 modes=("polar",), polar_policy: str = "unified"):
        self.url, self.token, self.calibration, self.config = url, token, calibration, config
        self.modes = list(modes)
        self.policy = polar_policy
        self._lock = threading.Lock()
        self._robot = None
        self.look: dict | None = None        # a viewer's look (the keys robot_view.LOOK of its view, and its scan)
        self._viewing: set = set()
        self._viewing_at = 0.0

    @property
    def robot(self):
        with self._lock:
            if self._robot is None:
                from .robot_view import RobotSession
                robot = RobotSession(self.url, self.calibration, config=self.config, remember=True, token=self.token)
                robot.modes = list(self.modes)
                robot.polar_policy = self.policy
                robot.view_source = lambda: self.look
                robot.viewers = self._shown
                self._robot = robot
            return self._robot

    def _shown(self) -> set:
        return set(self._viewing) if time.monotonic() - self._viewing_at <= VIEWING_TTL_S else set()

    # --- reads ------------------------------------------------------------------------------------------------------
    def pose(self, since: int | None, wait: float) -> dict:
        robot = self.robot
        end = time.monotonic() + max(0.0, min(wait, 25.0))
        while since is not None and robot.pose_seq <= since and time.monotonic() < end:
            time.sleep(0.02)
        at = robot.pose2d()
        with robot.lock:
            cfg = robot.config
            return {"pose_seq": robot.pose_seq, "scene": robot.scene, "running": robot.running, "spawned": robot.robot is not None,
                    "pose2d": list(at) if at is not None else None, "message": robot.message, "error": robot.error,
                    "run_id": robot.run_id, "config": {"name": cfg.name, "path": str(cfg.path or ""), "rig": cfg.rig}}

    def view(self, scene: str) -> dict:
        """What a view of ``scene`` carries of the robot: its links (parked under the scene when it stands elsewhere, so
        the scene loads with them from its first view), and the objects it has pushed."""
        robot = self.robot
        bodies = robot.bodies(scene)
        parked = False
        if not bodies:
            bodies, parked = robot.parked_bodies(scene), True
        return {"pose_seq": robot.pose_seq, "parked": parked, "bodies": _json_links(bodies), "objects": robot.objects(scene)}

    def cameras(self) -> dict:
        """Each camera of the robot as a ``/v1/render`` request would see it now. ``view``: a view of the camera's pinhole image
        (``width`` x ``height``, ``hfov_deg``: larger than the picture, which holds the lens's distortion: hw.optics.render_plan),
        at its pose in the converted scene's frame, with the robot's links; set ``spp``, ``seed``, ``denoise`` and send it.
        ``picture``/``intrinsics``/``distortion``: the camera's own picture (OpenCV model) that the sensor resamples the pinhole
        image into. Only the cameras (depth sensors and LiDARs are rendered by their own models).
        ``motion``: the camera's velocity now in the scene's frame ({"velocity" m/s, "angular_velocity" rad/s}, from the
        robot's twist); a view with ``"camera": {"motion": <it>}`` is rendered with the blur its exposure gives."""
        from .hw import optics
        from .hw.drive import Drive
        from .hw.sim import camera_to_world
        from .hw.transform import WORLD_TO_MITSUBA
        robot = self.robot
        with robot.lock:
            scene, sensors, spawned = robot.scene, dict(robot.sensors), robot.robot is not None
            body = robot.robot
            twist = body.state.twist if spawned and isinstance(body.spec, Drive) else None
            out = []
            for name, actor in sensors.items():
                spec = actor.spec
                if not (hasattr(spec, "intrinsics") and hasattr(spec, "image_size")) or getattr(spec, "kind", None) != "camera":
                    continue
                k = spec.intrinsics()
                plan = optics.render_plan(k, canvas=getattr(robot.world, "canvas", None))
                polarized = bool(getattr(spec, "polarized", False))
                view = {"scan": scene, "variant": "base", "mode": robot.camera_mode(polarized),
                        "camera_to_world": np.asarray(camera_to_world(actor.link_matrix("camera"))).round(6).tolist(),
                        "width": int(plan.width), "height": int(plan.height), "hfov_deg": round(float(plan.hfov_deg), 4), "spp": 128, "seed": 0}
                bodies = _json_links(robot.bodies(scene))
                if bodies:
                    view["bodies"] = bodies
                motion = {"velocity": [0.0, 0.0, 0.0], "angular_velocity": [0.0, 0.0, 0.0]}
                if twist is not None:   # the base's twist (planar: forward, left, turn) carried to the camera's centre
                    yaw = math.radians(body.pose.rpy_deg[2])
                    w = np.array([0.0, 0.0, twist.wz])
                    v = np.array([twist.vx * math.cos(yaw) - twist.vy * math.sin(yaw),
                                  twist.vx * math.sin(yaw) + twist.vy * math.cos(yaw), 0.0])
                    lever = np.asarray(actor.link_matrix("camera"), dtype=np.float64)[:3, 3] - np.asarray(body.pose.xyz, dtype=np.float64)
                    to_scene = WORLD_TO_MITSUBA[:3, :3]
                    motion = {"velocity": (to_scene @ (v + np.cross(w, lever))).round(4).tolist(),
                              "angular_velocity": (to_scene @ w).round(4).tolist()}
                out.append({"name": name, "label": robot.labels().get(name, name), "polarized": polarized,
                            "picture": [int(v) for v in spec.image_size()],
                            "intrinsics": {"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "width": k.width, "height": k.height},
                            "distortion": list(k.dist), "view": view, "motion": motion})
        return {"scene": scene, "spawned": spawned, "cameras": out}

    def models(self) -> dict:
        """The drawn models as the render server registered them: name -> {link: [visual dicts]} (for a viewer's Solid)."""
        robot = self.robot
        with robot.lock:
            world = robot.world
            out = {}
            for name, links in (getattr(world, "_models", {}) or {}).values():
                if links:
                    out[name] = {link: [self._plain(v) for v in vs] for link, vs in links.items()}
            return {"run_id": robot.run_id, "models": out}

    @staticmethod
    def _plain(v: dict) -> dict:
        return {k: (np.asarray(x).tolist() if k == "origin" else list(x) if isinstance(x, tuple) else x) for k, x in v.items()}

    # --- the routes ---------------------------------------------------------------------------------------------------
    def get(self, handler, tail: list, query: dict) -> None:
        if tail == ["pose"]:
            return handler._json(200, self.pose(int(query["since"]) if "since" in query else None, float(query.get("wait", 0.0))))
        if tail == ["view"]:
            return handler._json(200, self.view(str(query["scene"])))
        if tail == ["cameras"]:
            return handler._json(200, self.cameras())
        if tail == ["models"]:
            return handler._json(200, self.models())
        from . import robot_view
        return robot_view.get(handler, self.robot, ["api", "robot", *tail], query)

    def post(self, handler, tail: list, body: dict, scenes) -> None:
        robot = self.robot
        if tail == ["spawn"] or tail == ["place"]:
            if body.get("config") or body.get("rig") is not None:
                robot.use(body.get("config"), body.get("rig"))
            scene = str(body.get("scene") or "")
            if scene not in scenes:
                raise ValueError(f"unknown scene {scene!r}")
            if body.get("eye") is not None:     # in front of a camera: its place, heading and elevation (radians, MatterSim's)
                robot.spawn(scene, [float(v) for v in body["eye"]], float(body.get("heading", 0.0)), float(body.get("elevation", 0.0)))
            else:                                # at a place on the floor: x, y, the way it faces, and the floor's height if known
                z = body.get("z")
                eye = body.get("eye_z")
                robot.place_free(scene, float(body["x"]), float(body["y"]), float(body.get("yaw_deg", 0.0)),
                                 None if z is None else float(z), None if eye is None else float(eye))
            return handler._json(200, robot.state())
        if tail == ["despawn"]:
            robot.despawn()
            return handler._json(200, robot.state())
        if tail == ["viewer"]:
            if isinstance(body.get("look"), dict):
                self.look = dict(body["look"])
            if "sensors" in body:
                self._viewing, self._viewing_at = {str(s) for s in body["sensors"]}, time.monotonic()
            if body.get("polar_policy") in ("off", "split", "unified"):
                self.policy = robot.polar_policy = body["polar_policy"]
            return handler._json(200, {"ok": True})
        if tail == ["loaded"]:
            robot.loaded()
            return handler._json(200, {"ok": True})
        if tail in (["follow"], ["record"]):
            return handler._json(404, {"error": f"{tail[0]} belongs to a viewer (its camera), not to the render server"})
        from . import robot_view
        return robot_view.post(handler, robot, ["api", "robot", *tail], body)

    def rebuild_physics(self, scene: str) -> None:
        """A scene's physics decisions changed (POST /v1/physics/refresh): the robot standing in it builds its push world again."""
        robot = self._robot
        if robot is None or robot.scene != scene or robot.world is None:
            return
        with robot.lock:
            robot.pushed, robot.push = {}, None
        threading.Thread(target=robot._physics, args=(robot.run_id, robot.world), name="robot-physics-build", daemon=True).start()
