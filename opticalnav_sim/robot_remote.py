"""The viewer's side of the robot: a client of the render server's one robot (robot_host.py, ``/v1/robot/*``).

``RemoteRobot`` has the parts of ``robot_view.RobotSession`` the viewer (gui.py) uses, and answers them from the server:
the pose sequence (a long poll, so the viewer renders its own view again when the robot moves), the robot's links and
pushed objects for the editor's view, its place for the camera that follows it. The sensors, their pictures, the drive
and the settings are the server's: the viewer's ``/api/robot/*`` hands those requests on (``forward``), so the page is
the same as with a robot in the viewer's own process. What stays with the viewer is what needs its camera: spawning in
front of it, placing by a click, following, and the recording of a drive (not available while the robot is the server's).
"""
from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.parse
from types import SimpleNamespace

from .robot_view import LOOK


class RemoteRobotError(RuntimeError):
    """The server's robot refused or could not be reached (its message is the page's)."""


class RemoteRobot:
    remote = True   # the viewer's code asks, where a robot in its own process needs more (physics rebuilds, recordings)
    PUSH_EVERY_S = 0.25
    REFRESH_S = 2.0   # what the viewer shows is sent again at least this often (the server forgets a viewer that goes quiet)

    def __init__(self, url: str, token: str | None = None):
        parts = urllib.parse.urlsplit(url)
        self.host, self.port, self.https = parts.hostname, parts.port or (443 if parts.scheme == "https" else 80), parts.scheme == "https"
        self.token = token
        self.lock = threading.RLock()
        self.scene, self.running, self.spawned, self.message, self.error = "", False, False, "", ""
        self.pose_seq, self.run_id = 0, 0
        self._pose2d = None
        self._config_info: dict = {"name": "", "path": "", "rig": None}
        self._config = None
        self.reachable = False
        # what the viewer sets (Session.attach_robot): the render server's modes, the cameras' polarization, and where this
        # viewer's look and shown sensors come from
        self.modes: list = ["polar"]
        self.polar_policy = "unified"
        self.view_source = None
        self.viewers = None
        self.editor_pose = None
        # recordings need the robot and the viewer's session in one process: not while the robot is the server's
        self.recording = {"phase": "idle"}
        self.replaying = False
        self._view_cache: tuple | None = None   # (scene, pose_seq, answer)
        self._models_cache: tuple | None = None  # (run_id, models)
        self._sent: dict | None = None
        self._sent_at = 0.0
        self._started = False
        self._last_key = None

    # --- the server -------------------------------------------------------------------------------------------------
    def _request(self, method: str, path: str, body: dict | None = None, timeout: float = 5.0) -> tuple[int, str, bytes]:
        cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        conn = cls(self.host, self.port, timeout=timeout)
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        data = None
        if body is not None:
            data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
        try:
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
            return resp.status, resp.getheader("Content-Type") or "application/json", resp.read()
        finally:
            conn.close()

    def _json(self, method: str, path: str, body: dict | None = None, timeout: float = 5.0) -> dict:
        status, _, data = self._request(method, path, body, timeout)
        try:
            out = json.loads(data)
        except ValueError:
            out = {"error": data[:200].decode("utf-8", "replace")}
        if status != 200:
            raise RemoteRobotError(out.get("error", f"render server {status} on {path}") if isinstance(out, dict) else str(out))
        return out

    def forward(self, method: str, tail: list, query: dict | None = None, body: dict | None = None) -> tuple[int, str, bytes]:
        """One ``/api/robot/<tail>`` request as the server's ``/v1/robot/<tail>``: its status, content type and bytes."""
        path = "/v1/robot/" + "/".join(urllib.parse.quote(t) for t in tail)
        if query:
            path += "?" + urllib.parse.urlencode(query)
        return self._request(method, path, body if method == "POST" else None, timeout=30.0)

    # --- keeping up with the server's robot ---------------------------------------------------------------------------
    def start(self) -> None:
        if self._started:
            return
        self._started = True
        threading.Thread(target=self._watch_pose, name="robot-pose-watch", daemon=True).start()
        threading.Thread(target=self._push_viewer, name="robot-viewer-push", daemon=True).start()

    def _watch_pose(self) -> None:
        since = None
        while True:
            try:
                path = "/v1/robot/pose" + (f"?since={since}&wait=20" if since is not None else "")
                rec = self._json("GET", path, timeout=30.0)
            except Exception:  # noqa: BLE001 - down or restarting: the robot is gone with it; ask again
                since = None
                with self.lock:
                    if self.reachable:
                        self.reachable, self.spawned, self.running, self._pose2d = False, False, False, None
                        self.pose_seq += 1
                time.sleep(1.0)
                continue
            since = rec["pose_seq"]
            with self.lock:
                key = (rec["pose_seq"], rec["scene"], rec["spawned"], rec["running"], rec.get("run_id"))
                self.reachable = True
                self.scene, self.running, self.spawned = rec["scene"], rec["running"], rec["spawned"]
                self.message, self.error, self.run_id = rec["message"], rec["error"], rec.get("run_id", 0)
                self._pose2d = tuple(rec["pose2d"]) if rec["pose2d"] else None
                self._config_info = rec["config"]
                if key != self._last_key:
                    self._last_key = key
                    self.pose_seq += 1   # grows whenever the server's robot changed (the viewer renders its own view again)

    def _push_viewer(self) -> None:
        """Tell the server what this viewer shows: the editor's look (the sensors are lit and toned like it), and the
        sensors some page has open. Sent when it changes, and now and then."""
        while True:
            time.sleep(self.PUSH_EVERY_S)
            try:
                view = self.view_source() if self.view_source is not None else None
                look = None if view is None else {k: view[k] for k in ("scan", *LOOK) if k in view}
                shown = sorted(self.viewers()) if self.viewers is not None else []
                payload = {"look": look, "sensors": shown, "polar_policy": self.polar_policy}
                if look is None:
                    payload.pop("look")
                now = time.monotonic()
                if payload == self._sent and now - self._sent_at < self.REFRESH_S:
                    continue
                self._json("POST", "/v1/robot/viewer", payload)
                self._sent, self._sent_at = payload, now
            except Exception:  # noqa: BLE001 - the server is away; the next tick sends again
                self._sent = None

    # --- what the viewer's session asks (RobotSession's names) ---------------------------------------------------------
    def pose2d(self):
        with self.lock:
            return self._pose2d

    @property
    def config(self):
        """The robot's configuration, loaded here from the name or file the server's robot has (a footprint, a height)."""
        with self.lock:
            info = dict(self._config_info)
            key = (info.get("path") or info.get("name"), info.get("rig"))
            if self._config is None or self._config[0] != key:
                from .hw import config as robot_config
                try:
                    self._config = (key, robot_config.load(key[0], key[1]))
                except Exception:  # noqa: BLE001 - a configuration this machine does not have
                    return self._config[1] if self._config else None
            return self._config[1]

    @property
    def robot(self):
        """Its base, for the footprint (``robot.spec``), when the robot stands in a scene."""
        if not self.spawned or self.config is None:
            return None
        from .hw import config as robot_config
        return SimpleNamespace(spec=robot_config.base_spec(self.config))

    @property
    def world(self):
        """The models as the server drew them (the viewer's Solid view draws the robot from their files): ``_models``."""
        if not self.spawned:
            return None
        try:
            with self.lock:
                cached = self._models_cache
            if cached is None or cached[0] != self.run_id:
                cached = (self.run_id, self._json("GET", "/v1/robot/models")["models"])
                with self.lock:
                    self._models_cache = cached
            return SimpleNamespace(_models={i: (name, links) for i, (name, links) in enumerate(cached[1].items())})
        except Exception:  # noqa: BLE001 - the scene without the robot in the Solid view
            return None

    def _view(self, scene: str) -> dict:
        with self.lock:
            cached, seq = self._view_cache, self.pose_seq
        if cached is not None and cached[0] == scene and cached[1] == seq:
            return cached[2]
        try:
            out = self._json("GET", "/v1/robot/view?scene=" + urllib.parse.quote(scene), timeout=4.0)
        except Exception:  # noqa: BLE001 - busy or away: the last answer for this scene, else none
            return cached[2] if cached is not None and cached[0] == scene else {"bodies": [], "objects": {}, "parked": True}
        with self.lock:
            self._view_cache = (scene, seq, out)
        return out

    def bodies(self, scene: str) -> list:
        out = self._view(scene)
        return [] if out.get("parked") else list(out.get("bodies") or [])

    def parked_bodies(self, scene: str) -> list:
        out = self._view(scene)
        return list(out.get("bodies") or []) if out.get("parked") else []

    def objects(self, scene: str) -> dict:
        return dict(self._view(scene).get("objects") or {})

    def loaded(self) -> None:
        if self.message.startswith("로봇이 든 씬"):
            threading.Thread(target=lambda: self._try("POST", "/v1/robot/loaded", {}), daemon=True).start()

    def _try(self, method: str, path: str, body: dict | None = None) -> None:
        try:
            self._json(method, path, body)
        except Exception:  # noqa: BLE001 - a note that did not arrive
            pass

    def reregister(self) -> None:
        """(A restarted server has no robot at all: nothing to register again.)"""

    def spawn(self, scene: str, eye, heading: float = 0.0, elevation: float = 0.0) -> dict:
        return self._json("POST", "/v1/robot/spawn", {"scene": scene, "eye": [float(v) for v in eye],
                                                      "heading": float(heading), "elevation": float(elevation)})

    def place(self, scene: str, x: float, y: float, floor_z: float, yaw_deg: float) -> dict:
        return self._json("POST", "/v1/robot/place", {"scene": scene, "x": float(x), "y": float(y), "z": float(floor_z),
                                                      "yaw_deg": float(yaw_deg)})

    def despawn(self) -> None:
        self._json("POST", "/v1/robot/despawn", {})

    def state(self) -> dict:
        return self._json("GET", "/v1/robot/state")

    def log_start(self):
        raise RemoteRobotError(self.NO_RECORDING)

    def log_stop(self):
        return []

    NO_RECORDING = ("주행 녹화는 로봇이 렌더 서버에 있는 동안은 아직 지원하지 않습니다 (뷰어 카메라와 로봇이 한 프로세스에 있어야 합니다)")
