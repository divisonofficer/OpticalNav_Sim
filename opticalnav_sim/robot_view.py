"""The viewer's robot: a robot with its camera rig put into the scene the viewer shows, driven from the page.

The viewer (gui.py) stays the editor: its camera renders the scene with the robot in it (``bodies`` gives its view the
robot's links as they stand), and each of the robot's cameras is a sensor a sub viewer of the page shows. What the
robot is comes from its configuration (hw/config.py: a structure file naming the base, its lights, masts and cameras);
one ``RobotSession`` spawns it into a hw.SimWorld, steps it in real time, and renders the sensors that are switched
on through the render server, with the editor's lighting:

    GET  /api/robot/state                  pose, velocity, odometry, slip and friction per wheel, sensors, messages
    GET  /api/robot/frame/<sensor>.jpg     that sensor's latest image (through its sensor model and ISP)
    GET  /api/robot/points/<sensor>.bin    a LiDAR's latest scan as points (the page's 3D view: _cloud_bytes)
    GET  /api/robot/overlay/<camera>.bin?lidar=<sensor>   that LiDAR's points in that camera's picture (overlay)
    GET  /api/robot/map.png                the ground map around the robot: friction (red slippery .. green grippy), obstacles
    GET  /api/robot/configs                the registered robots and rigs (hw.config), and the ones in use
    GET  /api/robot/preview.png?config=&rig=   a configuration's picture (hw.preview; made once, cached)
    GET  /api/robot/tree?config=&rig=      a configuration's parts as a tree (hw.tree); a spawned robot's is in the state
    POST /api/robot/config   {"config", "rig"}   another robot, or another rig on it ("none": no rig); a robot that stands
                                           in the scene is exchanged where it stands
    GET  /api/robot/rig?name=              a rig's file, as text
    POST /api/robot/rig      {"name", "text"}    check a rig written by hand, keep it (packs/hardware/rigs) and use it
    POST /api/robot/spawn    {"config", "rig"}   put the robot on the floor in front of the editor camera
    POST /api/robot/place    {"frame", "x", "y", "yaw_deg"?}   put it (spawned or moved) on the floor a click on the editor
                                           view shows (gui.Session.place_robot)
    POST /api/robot/despawn
    POST /api/robot/sensors  {"hdr": true, "12bit": false}       sensors rendered whoever watches (a script's; a page's
                                                                 sub viewers name theirs in its socket subscription:
                                                                 a sensor no page shows and no call switched on is
                                                                 not rendered)
    POST /api/robot/follow   {"on": true, "mode": "ride"|"track"}   the editor camera rides behind the robot, or stays
                                                                 where it is and turns to keep it in view
    POST /api/robot/record   {"action": "start"}                 log the drive from now on
                             {"action": "stop", "fps", "spp", "sensor_spp", "sensors", "name"}   render what was logged
                             (robot_record.py: every frame at full quality) and write an MP4; "cancel" drops it
    GET  /api/robot/recording/<name>.mp4   a finished recording (state["recording"]["file"] names it)
    POST /api/robot/control  {"mode", "linear", "steering_deg", "angular"}    held for 0.5 s (the chassis's own timeout)
    POST /api/robot/drive    {"forward_m"} | {"back_m"} | {"turn_deg"}   one move, computed at once instead of in real time;
                                                                 answered when it is over (a script's; RobotSession.drive)
    POST /api/robot/sensor_settings {"name", "pass_spp", "target_spp", "accumulate", "scale"}   one sensor's render settings
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import re
import threading
import time
from pathlib import Path

import numpy as np

CONTROL_TIMEOUT_S = 0.5      # the Ranger's CAN command timeout: no command for this long stops it
PUSH_LAG_M = 0.05            # the robot's body in the physics this far behind its drive: it is stuck pushing (stop there)
# sensors measured at once (_measure): their renders side by side on the server, their readings beside
# A robot camera's render is denoised from this many samples when its switch is on. The editor's view waits for 64
# (gui.DENOISE_MIN_SPP: under that the denoiser leaves blotches), but a camera's Monte Carlo noise is no sensor's: its
# sensor model adds the real noise afterwards, and a moving robot's 16 spp frames were shown as raw path-tracing noise.
SENSOR_DENOISE_MIN_SPP = int(os.environ.get("OPTICALNAV_SENSOR_DENOISE_MIN_SPP", "16"))
# A moving camera's frame on the page: every surface after the first one seen reflects by its albedo alone. GYEONGGI14_03, 64 spp denoised: 332 ->
# 165 ms, error against 2048 spp the same (RGB 16.3 against 15.9 of 255, NIR 11.0 both; four views), NIR 3 % darker (12 % in one of the four). At
# rest, in recordings and through the render API the materials stay exact. OPTICALNAV_ROBOT_MOVING_EXACT=1: exact here too.
# light_cache 1: from the first rough bounce on a path takes the lamps' light from a table (lightcache.py, 0.5 m cells) in place of tracing
# on. Against 2 (after two bounces, until 2026-12-23) on GYEONGGI14_03 at 16 spp: glass views 46-49 -> 36-40 ms, indoors 27 -> 21, the
# white pattern on the steel tanks nearly gone; dark metal brighter and smoother than the reference, NIR indoors 6 % darker
# (docs/render_speed_512.md).
# rough_mean: procedural roughness by its mean over the surface, where the scene has them (server.roughness_means_text).
MOVING_LOOK = {} if os.environ.get("OPTICALNAV_ROBOT_MOVING_EXACT", "0") != "0" else {"far_albedo": True, "far_albedo_m": [0.0, 0.001], "light_cache": 1, "rough_mean": True}
MEASURE_WORKERS = max(1, int(os.environ.get("OPTICALNAV_ROBOT_MEASURE_WORKERS", "6")))
# renders of one sensor under way at once while the robot moves (the reading of the frame before runs beside them, see _measure). A whole turn
# on GYEONGGI14_03, 16 spp, 1 / 2 / 3: 15.4 / 22.5 / 18.7 frames a second, 62 / 91 / 156 ms old (2026-12-22; 3: 24.8 in another run)
SENSOR_PIPELINE = max(1, int(os.environ.get("OPTICALNAV_SENSOR_PIPELINE", "2")))
DEFAULT_CONFIG = "ranger_mini"
# what a sensor's view takes from the editor's: the scene as it is lit and dressed there (and so the same resident
# scene on the render server: another variant or lighting would not load a second one, but these keep one picture)
FREEZE_SPP = 16   # the render server's --freeze-spp: an spp it replays without a recording of its own
LOOK = ("variant", "lights", "env", "flash_band", "nir", "lighting", "lamps", "flash_scale", "flash_offset", "flash_beam", "max_depth",
        "rr_depth", "caustics", "nir_range", "active_split", "mirrors", "light_scale",
        "nir_materials", "nir_nm")


def clean_render(client, view: dict, passes: int = 8, abort=None, denoise: bool = True, progress=None) -> dict | None:
    """A view rendered as ``passes`` passes of ``view["spp"]`` samples, their mean with fireflies held back
    (gui.robust_mean: a pass's pixel far above the others' median is scaled down), then denoised: the server's
    answer as one render would give it (``s0``.. or ``radiance``). The denoiser alone leaves a firefly as a white
    speck; the mean alone leaves the grain. For a camera standing still, and for recordings. ``abort()`` true between
    passes: given up, None (the robot moved off: 64 passes of 16 spp are seconds the camera would show nothing new).
    ``progress(out, spp)``: called at every doubling of the passes (2, 4, 8, ...) with the answer so far, as the editor's
    view grows its picture (16 spp, then 32, 64, ...), instead of one jump from the moving frame to the last."""
    spp0 = int(view.get("spp", FREEZE_SPP))
    if spp0 % FREEZE_SPP and passes > 1:
        # the same samples in passes of the server's recorded spp (a multiple of it replays that recording): 8 passes
        # of 8 recorded every camera size again at 8 spp (two recordings, ~35 s a camera, for nothing)
        total = spp0 * passes
        spp0 = max(FREEZE_SPP, spp0 - spp0 % FREEZE_SPP)
        passes = max(2, round(total / spp0))
        view = dict(view, spp=spp0)
    outs = []
    for i in range(passes):
        if abort is not None and abort():
            return None
        outs.append(client.render([dict(view, seed=int(view.get("seed", 0)) * 1000 + i, denoise=False)], "float32")[0])
        n = len(outs)
        if progress is not None and 2 <= n < passes and n & (n - 1) == 0:
            progress(_mean_of(client, outs, float(view["spp"]), denoise), int(float(view["spp"]) * n))
    return _mean_of(client, outs, float(view["spp"]), denoise)


def _mean_of(client, outs: list, spp: float, denoise: bool) -> dict:
    """clean_render's answer of the passes ``outs``: their mean, fireflies held back, denoised when asked."""
    from .gui import FIREFLY_BUCKETS, robust_mean
    passes = len(outs)
    # the passes dealt into a few sums, as the editor's: every pass a bucket of its own, the median of 64 passes of 16
    # samples was 0 wherever dim light is found by under half of them, and half the near-infrared light was cut as fireflies
    buckets = [outs[i::FIREFLY_BUCKETS] for i in range(min(passes, FIREFLY_BUCKETS))]
    # both lights of the view: the near-infrared lane (``nir``, ``nir_s*``) adds up like the RGB one. robust_mean knows
    # a light's total by its S0's name, so an unpolarized render's two go in as ``s0`` and ``nir_s0``
    names = {"radiance": "s0", "nir": "nir_s0"}
    keys = [k for k in ("s0", "s1", "s2", "s3", "radiance", "nir", "nir_s0", "nir_s1", "nir_s2", "nir_s3") if k in outs[0]]
    acc = {names.get(k, k): np.stack([sum(np.asarray(o[k], dtype=np.float32) for o in b) for b in buckets]) * spp for k in keys}
    mean = robust_mean(acc, [spp * len(b) for b in buckets])
    if denoise and spp * passes >= SENSOR_DENOISE_MIN_SPP:   # (see SENSOR_DENOISE_MIN_SPP)
        try:
            # an unpolarized render (``radiance``, the server's rgb mode) goes to the denoiser as ``radiance`` (and ``nir``): sent
            # as ``s0`` alone the server wants s1 and s2 too, refused it (a 400), and the frame stayed as noisy as the mean
            if "radiance" in outs[0]:
                den = client.denoise({k: mean[names[k]] for k in ("radiance", "nir") if k in keys})
                mean.update({names[k]: den[k] for k in den})
            else:   # (S3 is left as the mean: the denoiser takes S0, S1, S2 of each light)
                den = client.denoise({k: mean[k] for k in ("s0", "s1", "s2", "nir_s0", "nir_s1", "nir_s2") if k in mean})
                mean.update({k: den[k] for k in den if k in mean})
        except (ConnectionError, OSError, RuntimeError) as exc:
            if not getattr(_mean_of, "said", False):   # the mean as it is rather than nothing, but said once
                _mean_of.said = True
                print(f"[robot] denoise failed, frames stay as the mean: {type(exc).__name__}: {exc}", flush=True)
    out = dict(outs[-1])
    for k in keys:
        out[k] = mean[names.get(k, k)]
    return out


def _jpeg(image: np.ndarray, quality: int = 82) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


_PHYSICS_BUILD = threading.Lock()   # RobotSession._physics: one push-world build at a time


class RobotSession:
    def __init__(self, server_url: str | None = None, calibration: str | None = None, client=None, config: str | None = None,
                 remember: bool = False, token: str | None = None):
        from .hw import config as robot_config
        self.server_url, self.client, self.token = server_url, client, token
        self.remember = bool(remember)   # PREFS read and written (the viewer's robot; not a script's or a test's)
        self.calibration = calibration or os.environ.get("OPTICALNAV_RIG_CALIBRATION")
        # the robot as the viewer last had it (PREFS: its configuration, rig and sensors' settings), unless one is named
        prefs = {} if (config or os.environ.get("OPTICALNAV_ROBOT")) else self._read_prefs()
        self.source = config or os.environ.get("OPTICALNAV_ROBOT") or prefs.get("source") or DEFAULT_CONFIG   # its name or file
        try:
            self.config = robot_config.load(self.source, prefs.get("rig"))     # what it is, with its rig
        except Exception:  # noqa: BLE001 - a saved rig gone since: the robot's own
            self.source, prefs = config or os.environ.get("OPTICALNAV_ROBOT") or DEFAULT_CONFIG, {}
            self.config = robot_config.load(self.source)
        self.calibrated = False
        self.lock = threading.RLock()
        self.view_source = None          # () -> the editor's current view (dict) or None: the viewer sets it
        self.viewers = None              # () -> the sensors some page shows now (the viewer sets it): rendered while shown
        self.world = None
        self.robot = None
        self.tree: dict | None = None     # the spawned robot as a tree (hw.tree.robot_tree)
        self.sensors: dict = {}          # sensor name -> actor (its spec a hw.sensing.Sensor)
        self.enabled: set = set()        # the sensors switched on by a call (POST /api/robot/sensors): rendered whoever watches
        self.modes: list = ["polar"]     # the render server's modes (the viewer sets them): "rgb" is unpolarized RGB+NIR
        self.polar_policy = "split"      # the viewer's: "off" all unpolarized, "split" by each camera's model, "unified" all polarized
        self.settings: dict = dict(prefs.get("settings") or {})   # sensor name -> its own render settings (sensor_settings)
        self.frames: dict = {}           # name -> {"jpeg", "seq", "spp", "exposure_ms", "gain_db", "size", "seconds"}
        self._tones: dict = {}           # camera name -> its display tone with the ISP off (exposure, white), followed slowly
        self.message, self.error = "", ""
        self.build_step, self.build_since = None, 0.0   # placing a robot: _build_progress
        self.scene = ""
        self.run_id = 0                  # a spawn's threads stop when it moves on
        self.running = False
        self.control = None              # (hw control, time it arrived)
        self.trail: list = []            # [x, y] of the robot
        self.odo_trail: list = []        # [x, y] as its wheels count it
        self.start_pose = None           # the pose odometry starts from
        self.floor_note = ""             # a script's spawn z moved down to the floor under it (place_free)
        self.map_png, self.map_info = None, None
        self.sim_rate = 0.0
        self.moved_at = 0.0              # when the robot last moved (a camera standing still gets more samples)
        self.pose_seq = 0                # grows whenever a link has moved: the viewer redraws its own view
        self.editor_pose = None          # () -> the editor camera's (pose, follow) now (the viewer sets it): logged with a drive
        self.log: list | None = None     # a drive being logged for a recording: one entry a tick (log_start)
        self.driving = False             # drive() moves the robot: its real time holds
        self._drawn = None               # the pose the links were last drawn at
        self.replaying = False           # a recording renders: the robot's real time and its live sensors hold
        self.recording: dict = {"phase": "idle"}   # logging / rendering / encoding / done / error, with its numbers
        self._bodies: list = []          # the robot's links as the render server's view field, as of pose_seq
        self.push = None                 # hw.physics.PushWorld of the robot's scene: what the robot pushes (built at spawn)
        self.blockers: list = []         # until it is built: the pushed objects' boxes, as walls (_blocked)
        self._read_gates: dict = {}      # sensor name -> lock: its readings one at a time (_measure_one)
        self.pushed: dict = {}           # physics object id -> its pose change (4x4 list), the render server's "objects" field

    # --- lifecycle ------------------------------------------------------------------------------------------------
    PREFS = Path(os.environ.get("OPTICALNAV_SIM_CACHE", Path.home() / ".cache" / "opticalnav_sim")) / "viewer_robot.json"

    def _read_prefs(self) -> dict:
        if not self.remember:
            return {}
        try:
            return json.loads(self.PREFS.read_text())
        except (OSError, ValueError):
            return {}

    def _save_prefs(self) -> None:
        """The robot as chosen (configuration, rig) and its sensors' settings, for the next start of the viewer: a rig
        lost on a restart made the scene load again when the robot was put back with it (other bodies)."""
        if not getattr(self, "remember", False):
            return
        try:
            self.PREFS.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.PREFS.with_suffix(".tmp")
            tmp.write_text(json.dumps({"source": str(self.source), "rig": self.config.rig, "settings": self.settings},
                                      default=str))
            tmp.replace(self.PREFS)
        except OSError:
            pass

    def use(self, config=None, rig=None) -> None:
        """Another robot (a registered name, or the path of a structure file; None: the one in use) and another rig on it
        (None: the robot's own; "none": no rig). A wrong one fails here and changes nothing. A robot that stands in the
        scene is exchanged where it stands."""
        from .hw import config as robot_config
        cfg = robot_config.load(config if config else self.source, rig)
        with self.lock:
            changed = (cfg.name, cfg.rig, cfg.data) != (self.config.name, self.config.rig, self.config.data)
            self.source = config if config else self.source
            self.config = cfg
            self.enabled &= {s["name"] for s in cfg.sensors()}
            there = (self.scene, self.robot.pose) if self.robot is not None and changed else None
            self._save_prefs()
        if there is not None:
            self._start(there[0], lambda *a: self._build_at(*a, pose=there[1]))

    def save_rig(self, name: str, text: str) -> None:
        """A rig written by hand: checked on the robot in use (it must build), kept beside the other hardware, and put on."""
        import yaml

        from . import hw
        from .hw import config as robot_config, robots
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name):
            raise ValueError("a rig's name is 1..40 letters, digits, '_' or '-'")
        if any(f.stem == name for f in (robot_config.BUILTIN / "rigs").glob("*")):
            raise ValueError(f"{name!r} is a shipped rig: save it under another name")
        data = yaml.safe_load(text)
        robot_config.plain_keys(data, "the rig")
        if not isinstance(data, dict):
            raise ValueError("the rig's file is a mapping (kind: rig, parts: [...])")
        robot_config.spawn(hw.World(), self.source, rig=data)
        folder = Path(robots.MODELS) / "rigs"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.yaml").write_text(text, encoding="utf-8")
        self.use(rig=name)

    def labels(self) -> dict:
        return {s["name"]: s["label"] for s in self.config.sensors()}

    def spawn(self, scene: str, eye, heading: float = 0.0, elevation: float = 0.0) -> dict:
        """Put the robot into ``scene`` on the floor in front of a camera: ``eye`` its (x, y, height), ``heading`` and
        ``elevation`` in radians as MatterSim counts them (heading 0 looks along +y, positive turns right)."""
        eye = tuple(float(v) for v in eye)
        return self._start(scene, lambda run, sc: self._build(run, sc, eye, float(heading), float(elevation)))

    def place_free(self, scene: str, x: float, y: float, yaw_deg: float, floor_z: float | None = None,
                   eye_z: float | None = None) -> dict:
        """``place`` where the floor height is not known (a script's request: x, y and a yaw). The floor under (x, y) is found
        on the robot's own thread from the scene's files, seen from a camera's height: ``eye_z`` (a camera standing there), else
        the scene's first start pose's height and then higher in steps of half a metre (a floor above that start pose's);
        failing that, by a ray down through the render server."""
        from .hw.transform import pose2d
        if floor_z is not None:
            def given(run: int, sc: str) -> None:
                # a script's z can be a camera's height (a REF scene's meta.spawn z): the floor under it, when the scene's
                # files show one more than FLOOR_TRUST_M below, is where the robot stands (PH64: 4.72 given, floor 3.24;
                # every spawn collided, and the ground map was made for the wrong floor)
                from . import groundmap
                z = float(floor_z)
                self._say("바닥 높이 확인하는 중 (씬 파일에서)", 1)
                folder = Path(str(self._world(sc).meta.get("scene_dir") or ""))
                if (folder / "base.xml").is_file():
                    gm = groundmap.floor_probe(folder, (float(x), float(y), z + 0.1), (0.0, 0.0), progress=self._share)
                    found = None if gm is None else groundmap.floor_under(gm, float(x), float(y))
                    if found is not None and found < z - self.FLOOR_TRUST_M:
                        print(f"[robot] spawn z {z:.2f} is {z - found:.2f} m above the floor under ({x:.2f}, {y:.2f}): "
                              f"standing on {found:.2f}", flush=True)
                        with self.lock:
                            self.floor_note = f"z {z:.2f} was {z - found:.2f} m above the floor; placed on {found:.2f}"
                        z = found
                self._build_at(run, sc, pose2d(float(x), float(y), z, float(yaw_deg)), self.PLACE_SHIFT_M)
            with self.lock:
                self.floor_note = ""
            return self._start(scene, given)
        with self.lock:
            self.floor_note = ""

        def build(run: int, sc: str) -> None:
            from . import groundmap
            self._say("바닥 높이 찾는 중 (씬 파일에서)", 1)
            world = self._world(sc)
            folder = Path(str(world.meta.get("scene_dir") or ""))
            spawn = (world.meta.get("spawn") or [{"position": [0.0, 0.0, 1.5]}])[0]["position"][2]
            z = None
            if (folder / "base.xml").is_file():
                for h in ([float(eye_z)] if eye_z is not None else [float(spawn) + 0.5 * k for k in range(9)]):
                    gm = groundmap.floor_probe(folder, (float(x), float(y), h), (0.0, 0.0), progress=self._share)
                    z = None if gm is None else groundmap.floor_under(gm, float(x), float(y))
                    if z is not None:
                        break
            if z is None:
                z = float(world.on_floor(float(x), float(y), float(yaw_deg)).xyz[2])
            self._build_at(run, sc, pose2d(float(x), float(y), float(z), float(yaw_deg)), self.PLACE_SHIFT_M)
        return self._start(scene, build)

    PLACE_SHIFT_M = 0.75   # a placed robot is nudged at most this far to a clear spot (a spawn in front of the camera: 6 m)
    FLOOR_TRUST_M = 0.5    # a script's spawn z this far above the scene's floor under it is taken for a camera height

    def place(self, scene: str, x: float, y: float, floor_z: float, yaw_deg: float) -> dict:
        """Put the robot at (x, y) on the floor at ``floor_z`` facing ``yaw_deg`` (simulator frame): where a click on
        the editor view says (gui.Session.place_robot). Built there anew (a robot standing elsewhere is taken away);
        nudged at most PLACE_SHIFT_M to where its footprint is clear."""
        from .hw.transform import pose2d
        pose = pose2d(float(x), float(y), float(floor_z), float(yaw_deg))
        return self._start(scene, lambda run, sc: self._build_at(run, sc, pose, self.PLACE_SHIFT_M))

    def _start(self, scene: str, build) -> dict:
        self.despawn()
        with self.lock:
            self.run_id += 1
            self.scene, self.message, self.error = scene, "로봇을 준비하는 중", ""
            self.build_step, self.build_since = None, time.monotonic()
            self.frames, self.trail, self.odo_trail, self.map_png, self.map_info = {}, [], [], None, None
            self.running = True
            run = self.run_id
        threading.Thread(target=self._run, args=(run, scene, build), name="robot", daemon=True).start()
        return self.state()

    def despawn(self) -> None:
        with self.lock:
            had = self.robot is not None
            self.run_id += 1
            self.running = False
            self.world = self.robot = None
            self.sensors, self.frames, self._bodies, self.control = {}, {}, [], None
            self.push, self.pushed, self.blockers = None, {}, []   # the objects back where the scene has them (the next view names none)
            self.message = ""
            if had:
                self.pose_seq += 1

    # --- recordings: a drive logged tick by tick, rendered again by robot_record.render ----------------------------
    LOG_LIMIT = 6000   # ticks: five minutes

    def log_start(self) -> None:
        with self.lock:
            if self.robot is None:
                raise ValueError("no robot to record: spawn one first")
            if self.replaying:
                raise ValueError("a recording is being rendered")
            self.log = []
            self.recording = {"phase": "logging", "ticks": 0, "seconds": 0.0}

    def log_stop(self) -> list:
        with self.lock:
            log, self.log = self.log or [], None
            return log

    def _entry(self) -> dict:
        """The robot as it stands now, to put it back there: its pose, its base's state, where its odometry says it
        is, and the editor camera."""
        robot = self.robot
        st = robot.state
        snap = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in vars(st).items() if k != "ground"} if st is not None else {}
        for k in ("command", "twist"):
            if k in snap:
                snap[k] = type(snap[k])(**vars(snap[k]))
        o = snap.get("odometry")
        o = np.zeros(3) if o is None else o
        c, s = math.cos(math.radians(self.start_pose.rpy_deg[2])), math.sin(math.radians(self.start_pose.rpy_deg[2]))
        cam, follow = self.editor_pose() if self.editor_pose is not None else ((0.0, 0.0, 1.5, 0.0, 0.0), None)
        return {"t": self.world.time, "pose": robot.pose, "state": snap, "cam": cam, "follow": follow,
                "odometry_xy": (self.start_pose.xyz[0] + c * o[0] - s * o[1], self.start_pose.xyz[1] + s * o[0] + c * o[1]),
                "pushed": {k: [list(r) for r in v] for k, v in self.pushed.items()}}   # what it had pushed (hw.physics)

    def restore(self, entry: dict) -> None:
        """Put the robot back as an entry of a log has it (its pose and its base's state: the wheels' angles too)."""
        robot = self.robot
        robot.pose = entry["pose"]
        for k, v in entry["state"].items():
            setattr(robot.state, k, v.copy() if isinstance(v, np.ndarray) else v)
        if "pushed" in entry:   # the objects as they stood at that moment, in every view rendered now
            self.pushed = dict(entry["pushed"])
            self.world.objects_view = dict(self.pushed)

    def _alive(self, run: int) -> bool:
        return self.running and self.run_id == run

    BUILD_STEPS = 4   # of placing a robot, as the page counts them: the floor, the ground map, the models, the first picture

    def _say(self, text: str, step: int | None = None) -> None:
        with self.lock:
            self.message = text
            if step is not None and (self.build_step or {}).get("step") != step:
                self.build_step = {"step": step, "since": time.monotonic(), "share": None}

    def _share(self, share: float) -> None:
        """How far the step under way is (0..1)."""
        step = self.build_step
        if step is not None:
            step["share"] = float(share)

    def _build_progress(self) -> dict | None:
        """What a page shows while a robot is put down: which of BUILD_STEPS, its percent when it has one, seconds of it and of all."""
        now, step = time.monotonic(), self.build_step
        if not self.running or step is None:
            return None
        return {"step": step["step"], "steps": self.BUILD_STEPS, "percent": None if step["share"] is None else int(100 * step["share"]),
                "step_s": round(now - step["since"], 1), "total_s": round(now - self.build_since, 1)}

    def _headroom(self) -> float:
        from .hw import config as robot_config
        return max(0.3, robot_config.height(self.config) + 0.03)

    def _world(self, scene: str):
        from . import hw
        if self.client is not None:
            return hw.SimWorld(scene=scene, spp=16, client=self.client)
        from .client import RenderClient
        return hw.SimWorld(scene=scene, spp=16, client=RenderClient(self.server_url, token=self.token))

    def _build_at(self, run: int, scene: str, pose, shift: float = 6.0) -> None:
        """The robot at a pose another stood at (or a click put it)."""
        world = self._world(scene)
        self._still(run)
        self._say("바닥 지도 준비하는 중 (높이·장애물·마찰, 저장된 지도가 없으면 씬 파일에서 만듦)", 2)
        gm = world.load_ground(floor_z=pose.xyz[2], center=pose.xyz[:2], top=self._headroom(), progress=self._share)
        self._map(gm)
        self._put(run, world, pose.xyz[0], pose.xyz[1], pose.rpy_deg[2], shift)

    def _build(self, run: int, scene: str, eye, heading: float, elevation: float) -> None:
        from . import groundmap, hw
        world = self._world(scene)
        # the floor under the camera: the scene's own surfaces below it, around where it stands
        self._say("카메라 앞 바닥 찾는 중 (씬 파일에서)", 1)
        folder = Path(str(world.meta.get("scene_dir") or ""))
        if not (folder / "base.xml").is_file():
            raise FileNotFoundError(f"이 씬의 파일이 뷰어가 도는 기계에 없습니다 ({folder}): 지면 지도를 만들 수 없습니다")
        ahead_x, ahead_y = math.sin(heading), math.cos(heading)
        probe = groundmap.floor_probe(folder, eye, (8.0 * ahead_x, 8.0 * ahead_y), progress=self._share)
        floor_z = groundmap.floor_under(probe, eye[0], eye[1]) if probe is not None else None
        if floor_z is None:
            raise ValueError("카메라 아래에 바닥이 없습니다: 바닥 위로 옮긴 뒤 다시 스폰하세요")
        # where the camera looks at the floor, between 1.5 and 8 m ahead (2.5 m when it looks level or up)
        ahead = (eye[2] - floor_z) / math.tan(-elevation) if elevation < -0.05 else 2.5
        ahead = min(max(ahead, 1.5), 8.0)
        x, y = eye[0] + ahead * ahead_x, eye[1] + ahead * ahead_y
        there = groundmap.floor_under(probe, x, y, near=floor_z)   # (sloping ground)
        floor_z = floor_z if there is None else there
        yaw_deg = math.degrees(hw.transform.yaw_from_heading(heading))
        self._still(run)
        self._say("바닥 지도 준비하는 중 (높이·장애물·마찰, 저장된 지도가 없으면 씬 파일에서 만듦)", 2)
        gm = world.load_ground(floor_z=floor_z, center=(x, y), top=self._headroom(), progress=self._share)
        self._still(run)
        self._map(gm)
        self._put(run, world, x, y, yaw_deg)

    def _put(self, run: int, world, x: float, y: float, yaw_deg: float, shift: float = 6.0) -> None:
        from .hw import config as robot_config
        from .hw.tree import robot_tree
        cfg = self.config
        self._still(run)
        x, y = self._free_spot(world, robot_config.base_spec(cfg), x, y, yaw_deg, shift)
        start = world.on_floor(x, y, yaw_deg)
        # the robot as its configuration lists it: the base, then its lights, masts and cameras on their links
        built = robot_config.spawn(world, cfg, at=start, name="robot",
                                   calibration=self.calibration if self.calibration and Path(self.calibration).is_file() else None)
        robot = built.base
        self._say("로봇 모델을 렌더 서버에 올리는 중", 3)
        bodies = world.bodies()   # registers the models
        with self.lock:
            if self.run_id != run:
                return
            world.canvas = self._common_canvas(built.sensors)
            self.world, self.robot, self.sensors, self.start_pose = world, robot, dict(built.sensors), start
            for n, a in self.sensors.items():   # what was set on the robot's LiDARs before it was built again
                self._apply_lidar_mode(n, a)
            self.tree = robot_tree(built)
            self.calibrated = built.calibrated
            self._bodies = bodies
            self.pose_seq += 1
            self.message = "로봇이 든 씬에서 첫 그림을 만드는 중"
            self.build_step = {"step": 4, "since": time.monotonic(), "share": None}

    @staticmethod
    def _free_spot(world, spec, x: float, y: float, yaw_deg: float, shift: float = 6.0) -> tuple[float, float]:
        """(x, y) or the nearest place around it, ``shift`` m at most, where the robot's footprint is clear (in front of
        a camera may be a table)."""
        from .hw.drive import Drive
        ground = world.ground
        if ground.heights is None or not isinstance(spec, Drive):
            return x, y
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        foot = spec.footprint()

        def clear(px, py):
            corners = np.c_[px + c * foot[:, 0] - s * foot[:, 1], py + s * foot[:, 0] + c * foot[:, 1]]
            floor = ground.height(px, py, near=ground.z)
            return abs(floor - ground.z) <= 0.5 and not ground.blocked(corners, floor)
        for radius in np.arange(0.0, shift + 0.01, 0.25):
            for angle in np.arange(0.0, 2.0 * math.pi, math.pi / 8.0) if radius else (0.0,):
                px, py = x + radius * math.cos(angle), y + radius * math.sin(angle)
                if clear(px, py):
                    return float(px), float(py)
        return x, y

    def _map(self, gm) -> None:
        """The ground map as a picture (north up) and where it lies in the world."""
        mu = gm.mu()
        t = np.clip((mu - 0.1) / 0.8, 0.0, 1.0)
        img = np.stack([0.85 - 0.6 * t, 0.25 + 0.55 * t, 0.2 + 0.0 * t], -1)
        img[np.isnan(mu)] = (0.12, 0.14, 0.16)
        img[(gm.heights - gm.floor_z > 0.5) & ~np.isnan(gm.heights)] = (0.03, 0.03, 0.04)
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray((img[::-1] * 255).astype(np.uint8)).save(buf, "PNG")
        rows, cols = gm.heights.shape
        with self.lock:
            self.map_png = buf.getvalue()
            self.map_info = {"x0": gm.origin[0] - gm.cell / 2, "y0": gm.origin[1] - gm.cell / 2, "x1": gm.origin[0] + (cols - 0.5) * gm.cell,
                             "y1": gm.origin[1] + (rows - 0.5) * gm.cell, "cell": gm.cell, "floor_z": round(float(gm.floor_z), 3),
                             "materials": {m: v for m, v in sorted(gm.friction.items(), key=lambda kv: kv[1]["mu"])}}

    # --- the loops ------------------------------------------------------------------------------------------------
    def _physics(self, run: int, world) -> None:
        """Build the scene's push world (hw.physics: the movable objects of physics.json as free bodies, the robot as the
        pusher; ~3 s on CS02) beside the drive, which runs meanwhile; from then on each tick of _simulate steps it."""
        try:
            from .hw.physics import PushWorld
            folder = Path(str(world.meta.get("scene_dir") or ""))
            if not (folder / "physics.json").is_file():
                return   # no movable objects decided for this scene (tools/physics_tag.py runs when it is opened)
            with self.lock:
                spec = self.robot.spec if self.robot is not None else None
            if spec is None or not hasattr(spec, "footprint"):
                return
            height = float(getattr(spec, "size", (0.0, 0.0, 0.3))[2]) + 0.1   # the body over its wheels
            # the build takes a while (89 s for PH40's 24 objects): meanwhile they are walls, not left out of the ground
            # map and passed through (a robot drove through a bin)
            blockers = _object_boxes(folder)
            with self.lock:
                if self.run_id == run:
                    self.blockers = blockers
            # One build at a time, and none for a robot already taken away (its build is ended): spawns a few seconds apart (a script
            # checking start points) started one each, when a build could not be stopped. GYEONGGI14_02: 110-130 s and 2.8 GB a build, six
            # spawns in 3 minutes put the server at 12.7 GB and the memory guard ended it (2026-12-18).
            with _PHYSICS_BUILD:
                if not self._alive(run):
                    return
                push = PushWorld.from_scene_apart(folder, np.asarray(spec.footprint())[:, :2], height, lambda: self._alive(run))
            if push is None:   # the robot was taken away meanwhile
                return
        except Exception as exc:  # noqa: BLE001 - the robot drives without it
            print(f"[physics] {type(exc).__name__}: {exc}", flush=True)
            return
        with self.lock:
            if self.run_id == run:
                self.push, self.pushed, self.blockers = push, {}, []
                self.push_rest = {oid: np.asarray(m) for oid, m in push.world_poses().items()}

    def _pushed_report(self) -> dict:   # (under the lock)
        """What the robot has pushed (hw.physics): each moved object's distance from where the scene has it and its
        turn, and the objects it touches now."""
        if self.push is None:
            return {"ready": False, "touching": [], "objects": {}}
        rest, now, out = self.push_rest, self.push.world_poses(), {}
        for oid, m in now.items():
            m = np.asarray(m)
            moved = float(np.hypot(*(m[:2, 3] - rest[oid][:2, 3])))
            turned = math.degrees(math.atan2(m[1, 0], m[0, 0]) - math.atan2(rest[oid][1, 0], rest[oid][0, 0]))
            turned = (turned + 180.0) % 360.0 - 180.0
            if moved > 0.01 or abs(turned) > 1.0:
                out[oid] = {"moved_m": round(moved, 3), "turned_deg": round(turned, 1)}
        return {"ready": True, "touching": sorted(self.push.contacts()), "objects": out}

    def objects(self, scene: str) -> dict:
        """The pushed objects of ``scene`` as the render server's view field: object id -> pose change (4x4)."""
        with self.lock:
            return dict(self.pushed) if self.robot is not None and scene == self.scene else {}

    def _advance(self, run: int, steps: int, control, now: float) -> int:
        """``steps`` ticks of the world under one command (None: stop), what the robot pushes, the trail. 0: the robot is gone."""
        from . import hw
        from .hw.drive import Drive
        world, robot = self.world, self.robot
        drives = isinstance(robot.spec, Drive)
        with self.lock:
            if self.run_id != run:
                return 0
            before = robot.pose   # where it stood: back to it when what it pushes will not give way
            if drives:
                robot.spec.apply(robot.state, hw.Twist() if control is None else control)
            for _ in range(steps):
                world.tick()
                if self.log is not None:   # a recording logs: every tick, to be rendered again
                    self.log.append(self._entry())
                    self.recording.update(ticks=len(self.log), seconds=round(len(self.log) * world.dt, 2))
                    if len(self.log) >= self.LOG_LIMIT:
                        self.recording["full"] = True
                        break
            if self.push is None and self.blockers and drives and _blocked(robot, self.blockers):
                robot.pose = before   # a pushed object while its physics is still being built: a wall
                robot.spec.stop(robot.state)
                robot.state.collided = True
            if self.push is not None:   # what the robot pushes (hw.physics), drawn by the render server
                moved = self.push.step(robot.pose, steps * world.dt)
                if drives and self.push.lag > PUSH_LAG_M:
                    # pushing something that does not give way (a cart jammed against a rack): the drive model
                    # knows nothing of it and drove on, the robot's body in the physics stayed; it stays too,
                    # as against a wall (Drive.settle), instead of driving through the object
                    robot.pose = before
                    robot.spec.stop(robot.state)
                    robot.state.collided = True
                if moved:
                    self.pushed.update({oid: np.asarray(m, dtype=np.float64).tolist() for oid, m in moved.items()})
                    world.objects_view = dict(self.pushed)
                    self.pose_seq += 1
            p, t = robot.pose, robot.state.twist if drives else hw.Twist()
            if abs(t.vx) + abs(t.vy) + abs(t.wz) > 1e-3:
                self.moved_at = now
            # the links as they stand now, for the viewer's own camera: a new sequence number when one moved
            stand = np.r_[p.xyz, p.rpy_deg, robot.spec.posture(robot.state) if drives else np.zeros(0)]
            if self._drawn is None or np.abs(stand[:3] - self._drawn[:3]).max() > 5e-4 or np.abs(stand[3:] - self._drawn[3:]).max() > 0.05:
                self._drawn = stand
                self._bodies = world.bodies()
                self.pose_seq += 1
            if not self.trail or math.hypot(p.xyz[0] - self.trail[-1][0], p.xyz[1] - self.trail[-1][1]) > 0.02:
                self.trail.append([round(p.xyz[0], 3), round(p.xyz[1], 3)])
                o = robot.state.odometry if drives else np.zeros(3)
                c, s = math.cos(math.radians(self.start_pose.rpy_deg[2])), math.sin(math.radians(self.start_pose.rpy_deg[2]))
                self.odo_trail.append([round(self.start_pose.xyz[0] + c * o[0] - s * o[1], 3),
                                       round(self.start_pose.xyz[1] + s * o[0] + c * o[1], 3)])
                del self.trail[:-4000], self.odo_trail[:-4000]
        return steps

    def drive(self, body: dict) -> dict:
        """One discrete move, closed loop on the pose, as fast as the computer can: {"forward_m": .25}, {"back_m": .15} or {"turn_deg": 15}
        (left positive). The same ticks and push physics as in real time; only the waiting is gone. Ends at the goal, after 5 s (simulated)
        without progress ("blocked") or after 25 s ("timeout"), then lets the robot and what it pushed settle for 0.8 s."""
        from .hw.drive import Drive
        (kind, amount), = ((k, float(v)) for k, v in body.items() if k in ("forward_m", "back_m", "turn_deg"))
        if not (0 < abs(amount) <= (180 if kind == "turn_deg" else 5)) or (kind != "turn_deg" and amount < 0):
            raise ValueError(f"{kind}: {amount}")
        with self.lock:
            run, robot, world = self.run_id, self.robot, self.world
            if robot is None or not isinstance(robot.spec, Drive):
                raise ValueError("no robot that drives")
            if self.driving:
                raise ValueError("another drive is under way")
            self.driving, self.control = True, None
        turn = math.copysign(1, amount) if kind == "turn_deg" else 0
        target, tol = abs(amount), 0.8 if turn else 0.012
        t0, x0, y0, last, best, t_best, t, turned, why, hit, dt = time.monotonic(), *robot.pose.xyz[:2], robot.pose.rpy_deg[2], 0.0, 0.0, 0.0, 0.0, "", False, world.dt
        try:
            while True:
                p = robot.pose
                a = p.rpy_deg[2]
                turned, last = turned + (a - last + 180.0) % 360.0 - 180.0, a
                hit |= bool(robot.state.collided)
                done = turn * turned if turn else math.hypot(p.xyz[0] - x0, p.xyz[1] - y0)
                left = target - done
                if left <= tol:
                    break
                if done > best + (0.5 if turn else 0.005):
                    best, t_best = done, t
                if t - t_best > 5.0 or t > 25.0:
                    why = "blocked" if t - t_best > 5.0 else "timeout"
                    break
                if turn:
                    move = {"wz": turn * min(0.4, max(0.1, math.radians(left) * 1.5)), "vx": 0.0}
                else:
                    move = {"vx": min(0.2, max(0.05, left)) if kind == "forward_m" else -0.1, "wz": 0.0}
                if not self._advance(run, 1, robot.spec.control({"mode": "twist", **move}), time.monotonic()):
                    raise ValueError("the robot was taken away")
                t += dt
            for _ in range(round(0.8 / dt)):
                self._advance(run, 1, None, time.monotonic())
            p = robot.pose
            turned += (p.rpy_deg[2] - last + 180.0) % 360.0 - 180.0
            return {"moved_m": round(math.hypot(p.xyz[0] - x0, p.xyz[1] - y0), 3), "turned_deg": round(turned, 2), "collided": hit,
                    "problem": why, "sim_s": round(t + 0.8, 2), "seconds": round(time.monotonic() - t0, 3)}
        finally:
            self.driving = False

    def _simulate(self, run: int) -> None:
        """The robot's own time: the command (or none: the chassis stops 0.5 s after the last one), a tick of the
        world every ``dt`` of real time, the trail. Never waits for an image."""
        from . import hw
        from .hw.drive import Drive
        world, robot = self.world, self.robot
        if robot is None:
            return
        drives = isinstance(robot.spec, Drive)
        last, ticks, t_rate = time.monotonic(), 0, time.monotonic()
        self._drawn = None
        while self._alive(run):
            now = time.monotonic()
            if self.replaying or self.driving:   # a recording renders: the robot stands where the recording puts it; drive() moves it
                last = now
                time.sleep(0.05)
                continue
            steps = min(int((now - last) / world.dt), 20)   # real time, at most a second behind
            if steps:
                with self.lock:
                    control = self.control
                    control = None if control is None or now - control[1] > CONTROL_TIMEOUT_S else control[0]
                if not self._advance(run, steps, control, now):
                    return
                last += steps * world.dt if steps < 20 else (now - last)
                ticks += steps
            if now - t_rate > 1.0:
                self.sim_rate, ticks, t_rate = ticks / (now - t_rate), 0, now
            time.sleep(max(0.0, world.dt * 0.5 - (time.monotonic() - now)))

    def _sensor_view(self, view: dict, template: dict | None, polarized: bool = False, emitter=None,
                     lit: bool = True) -> tuple[dict, str]:
        """A sensor's view with the editor's look, and that look as a key (a still image is of one look). Its mode: see
        camera_mode. ``emitter``: the camera's own light, on (``lit``) or off by its own switch: the editor's variant and
        flash do not decide it."""
        if template is not None and template.get("scan") == self.scene:
            for k in LOOK:
                # an editor that set neither sends 0 ("the scene's own"): the sensor's own stands (a NIR camera's max_depth 10, rr_depth 2)
                if k in template and not (k in ("max_depth", "rr_depth") and not template[k]):
                    view[k] = template[k]
        if emitter is not None:
            for k in ("flash_band", "flash_offset", "flash_scale", "flash_beam"):
                view.pop(k, None)
            if lit:
                view.update(emitter.view_fields())
            elif view.get("variant") == "active_polar":   # nor is the editor's flash this camera's
                view["variant"] = "base"
                view.pop("mirrors", None)
        view["mode"] = self.camera_mode(polarized)
        # what the sensor asked for stays (an event camera's depth, a NIR camera's band, a LiDAR's renderer); the rest
        # gets the defaults (the editor's look never carries these)
        view.setdefault("bands", "rgb")
        view.setdefault("renderer", "path")
        view.setdefault("depth", False)
        return view, json.dumps({k: view.get(k) for k in (*LOOK, "mode")}, sort_keys=True, default=str)

    def camera_mode(self, polarized: bool) -> str:
        """The render server mode of a camera (``polarized``: its model measures polarization), as the viewer's global
        setting says: "off" every camera unpolarized (the server's rgb mode, RGB+NIR without Mueller matrices), "unified"
        every one polarized (one scene on the GPU), "split" each by its model (two scenes, written the same look). A
        server without the unpolarized mode renders all polarized."""
        if "rgb" not in self.modes:
            return "polar"
        return "rgb" if self.polar_policy == "off" else "polar" if self.polar_policy == "unified" or polarized else "rgb"

    SETTING_KEYS = ("pass_spp", "target_spp", "accumulate", "scale", "isp", "denoise", "view", "auto_exposure", "ev",
                    "exposure_ms", "gain_db", "lidar_mode", "illuminator")
    AE_TARGET = 0.27   # hw.sensor.ExposureControl's target at 0 EV (LUCID's default brightness)
    # a two-sensor JAI's: the meter reads light before the camera's gamma, where 0.27 is a picture at half grey; indoors 12 % of the RGB and
    # 15 % of the NIR picture were clipped white (GYEONGGI14_03, a lamp-lit floor, a chair in the flash), at 0.135 it is 1 % and 6 %
    AE_TARGET_PRISM = 0.135

    def sensor_settings(self, name: str, mode: str | None = None) -> dict:
        """A sensor's render settings: ``pass_spp`` (a frame while moving: one pass, denoised from 64 spp), ``target_spp`` (at rest:
        passes of ``pass_spp`` up to this, fireflies held back, denoised), ``accumulate`` (False: at rest as while moving),
        ``scale`` (a camera's share of its sensor's resolution, its model's ``render_scale`` by default). Unpolarized, a
        pass costs a fifth: four times the samples at rest by default."""
        with self.lock:
            actor = self.sensors.get(name)
            if actor is None:
                raise ValueError(f"no sensor {name!r} on this robot")
            return self._settings_of(name, actor, mode)

    def _render_size(self, name: str) -> list | None:   # (under the lock)
        """The size the render server records a freeze for: the pinhole image that holds the camera's lens (hw.optics.render_plan),
        larger than the picture the camera makes (a 720 x 464 picture of the HDR camera renders at 844 x 530)."""
        actor = self.sensors.get(name)
        spec = getattr(actor, "spec", None)
        size = getattr(spec, "image_size", None)
        try:
            if not callable(size):
                return None
            picture = tuple(int(v) for v in size())
            if not hasattr(spec, "intrinsics"):
                return list(picture)
            plans = self.__dict__.setdefault("_plan_sizes", {})
            plans = plans.setdefault(getattr(self.world, "canvas", None), {})
            if (name, picture) not in plans:
                from .hw import optics
                plan = optics.render_plan(spec.intrinsics(), canvas=getattr(self.world, "canvas", None))
                plans[(name, picture)] = [int(plan.width), int(plan.height)]
            return plans[(name, picture)]
        except Exception:  # noqa: BLE001 - a sensor without a camera's picture size
            return None

    def _settings_of(self, name: str, actor, mode: str | None) -> dict:   # (under the lock)
        spec = actor.spec
        default = {"pass_spp": 16, "target_spp": (1024 if mode == "rgb" and not spec.polarized else 256), "accumulate": True,
                   "scale": float(spec.render_scale) if hasattr(spec, "render_scale") else None,
                   # a camera's sensor model and ISP (False: the render itself, lens distortion and a tone alone)
                   "isp": True if getattr(spec, "kind", None) == "camera" else None,
                   # the denoiser on this camera's renders (from SENSOR_DENOISE_MIN_SPP samples on); geometry sensors have none
                   "denoise": True if spec.denoisable else None,
                   # a camera's own light (hw.emitter, a night rig's LED): on or off, whatever the editor's flash is
                   "illuminator": True if getattr(spec, "kind", None) == "camera" and getattr(spec, "emitter", None) is not None else None,
                   # what its picture shows, of the model's VIEWS (a LiDAR: 3D points, depth, intensity, all): the sub viewer's buttons
                   "view": getattr(spec, "display", None) if getattr(spec, "VIEWS", None) else None,
                   "views": [list(v) for v in getattr(spec, "VIEWS", ())] or None}
        if getattr(spec, "LIDAR_MODES", None):   # a LiDAR: its own modes (columns x Hz) instead of samples
            default.update(lidar_mode=spec.lidar_mode, lidar_modes=list(spec.LIDAR_MODES), beams=len(spec.elevations_deg))
        ctl = getattr(getattr(actor, "state", None), "exposure", None)
        if ctl is not None:   # a camera's exposure (hw.sensor.ExposureControl): auto or set, and where it stands now
            default.update(auto_exposure=bool(ctl.auto), ev=0.0,
                           exposure_ms=round(1000.0 * (ctl.exposure_s or 0.005), 4), gain_db=round(float(ctl.gain_db), 2),
                           exposure_limits_ms=[1000.0 * v for v in ctl.exposure_limits], gain_limits_db=list(ctl.gain_limits))
        own = dict(self.settings.get(name, {}))
        if ctl is not None:   # what the camera holds now, not what was last set (auto exposure moves it)
            own.pop("exposure_ms", None)
            own.pop("gain_db", None)
        return {**default, **own}

    def _apply_lidar_mode(self, name: str, actor) -> None:
        """A LiDAR's own lidar_mode setting onto its spec (columns and rotation rate; a robot built again keeps it). Its
        picture is made again at the new resolution."""
        mode = self.settings.get(name, {}).get("lidar_mode")
        spec = actor.spec
        if not mode or not getattr(spec, "LIDAR_MODES", None) or spec.lidar_mode == mode:
            return
        import dataclasses
        columns, hz = (int(v) for v in mode.split("x"))
        actor.spec = dataclasses.replace(spec, columns=columns, rate_hz=float(hz))
        self.frames.pop(name, None)

    def _apply_exposure(self, name: str, actor) -> None:
        """A camera's own exposure settings onto its ExposureControl (each frame: a robot built again keeps them)."""
        ctl = getattr(getattr(actor, "state", None), "exposure", None)
        own, nir = self.settings.get(name, {}), getattr(getattr(actor, "state", None), "exposure_nir", None)
        if nir is not None:   # both channels of a JAI Fusion follow the EV; a time or gain set by hand is the colour channel's
            ctl.target = nir.target = self.AE_TARGET_PRISM * 2.0 ** float(own.get("ev", 0.0))
        if ctl is None or not own:
            return
        if "auto_exposure" in own:
            ctl.auto = bool(own["auto_exposure"])
        if nir is None:
            ctl.target = self.AE_TARGET * 2.0 ** float(own.get("ev", 0.0))
        if not ctl.auto and own.get("exposure_ms") is not None:
            ctl.exposure_s = float(np.clip(own["exposure_ms"] / 1000.0, *ctl.exposure_limits))
        if not ctl.auto and own.get("gain_db") is not None:
            ctl.gain_db = float(np.clip(own["gain_db"], *ctl.gain_limits))

    def set_sensor_settings(self, name: str, changes: dict) -> dict:
        """Change some of a sensor's render settings (sensor_settings); the rest stay."""
        unknown = set(changes) - set(self.SETTING_KEYS)
        if unknown:
            raise ValueError(f"unknown sensor settings {sorted(unknown)} (known: {', '.join(self.SETTING_KEYS)})")
        with self.lock:
            actor = self.sensors.get(name)
            if actor is None:
                raise ValueError(f"no sensor {name!r} on this robot")
            own = self.settings.setdefault(name, {})
            if "pass_spp" in changes:
                own["pass_spp"] = int(changes["pass_spp"])
                if not 1 <= own["pass_spp"] <= 256:
                    raise ValueError("pass_spp: 1 to 256")
            if "target_spp" in changes:
                own["target_spp"] = int(changes["target_spp"])
                if not 1 <= own["target_spp"] <= 8192:
                    raise ValueError("target_spp: 1 to 8192")
            if "accumulate" in changes:
                own["accumulate"] = bool(changes["accumulate"])
            if "denoise" in changes:
                if not actor.spec.denoisable:
                    raise ValueError(f"{name} measures geometry: nothing to denoise")
                own["denoise"] = bool(changes["denoise"])
            if "lidar_mode" in changes:   # columns x rotation rate, as the sensor's lidar_mode setting
                modes = getattr(actor.spec, "LIDAR_MODES", None)
                if not modes:
                    raise ValueError(f"{name} is not a LiDAR: it has no lidar_mode")
                if str(changes["lidar_mode"]) not in modes:
                    raise ValueError(f"lidar_mode: one of {', '.join(modes)}")
                own["lidar_mode"] = str(changes["lidar_mode"])
                self._apply_lidar_mode(name, actor)
            if "illuminator" in changes:
                if getattr(actor.spec, "kind", None) != "camera" or getattr(actor.spec, "emitter", None) is None:
                    raise ValueError(f"{name} has no light of its own")
                own["illuminator"] = bool(changes["illuminator"])
            if "isp" in changes:
                if getattr(actor.spec, "kind", None) != "camera":
                    raise ValueError(f"{name} is not a camera: it has no ISP")
                own["isp"] = bool(changes["isp"])
            ctl = getattr(getattr(actor, "state", None), "exposure", None)
            exposure_keys = {"auto_exposure", "ev", "exposure_ms", "gain_db"} & set(changes)
            if exposure_keys and getattr(actor.spec, "kind", None) != "camera":
                raise ValueError(f"{name} is not a camera: it has no exposure")
            if "auto_exposure" in changes:
                own["auto_exposure"] = bool(changes["auto_exposure"])
                if not own["auto_exposure"] and ctl is not None:   # off: held where the auto exposure stands now
                    own.setdefault("exposure_ms", 1000.0 * (ctl.exposure_s or 0.005))
                    own.setdefault("gain_db", float(ctl.gain_db))
                elif own["auto_exposure"]:
                    own.pop("exposure_ms", None)
                    own.pop("gain_db", None)
            if "ev" in changes:
                own["ev"] = float(changes["ev"])
                if not -4.0 <= own["ev"] <= 4.0:
                    raise ValueError("ev: -4 to 4")
            for key in ("exposure_ms", "gain_db"):
                if key in changes:
                    own[key] = float(changes[key])
                    own["auto_exposure"] = False   # an exposure set by hand: the auto exposure off
            if exposure_keys and ctl is not None:
                self._apply_exposure(name, actor)
            if "view" in changes:
                views = [v for v, _ in getattr(actor.spec, "VIEWS", ())]
                if str(changes["view"]) not in views:
                    raise ValueError(f"{name}: view is one of {views}" if views else f"{name} has one picture")
                own["view"] = actor.spec.display = str(changes["view"])
            if "scale" in changes:
                if not hasattr(actor.spec, "render_scale"):
                    raise ValueError(f"{name} has no render scale (its resolution is its model's)")
                scale = float(changes["scale"])
                if not 0.0 < scale <= 1.0:
                    raise ValueError("scale: a share of the sensor's resolution, 0 < scale <= 1")
                own["scale"] = actor.spec.render_scale = scale
            self.pose_seq += 1   # rendered again as asked
            self._save_prefs()
            return self._settings_of(name, actor, None)

    def sense(self, name: str, settled: bool, spp: int, template: dict | None, before=None, client=None, passes: int = 8,
              isp: bool = True):
        """A measurement of a sensor now, with the editor's look: ``(Reading, spp, look)``, or None when ``before(look)``
        says it is not needed. ``settled``: a clean one (eight passes of ``spp``, fireflies held back, denoised), else
        one pass (denoised from 64 spp). A sensor of geometry alone is one exact render either way. ``client``: the calling thread's own.
        ``passes``: of ``spp`` each, at rest. ``isp`` False: a camera's render as it is (see picture_without_isp)."""
        got = self._render(name, settled, spp, template, before, client, passes)
        if got is None:
            return None
        actor, request, outs, shown, look = got
        return self._read(name, actor, request, outs, isp), shown, look

    def _render(self, name: str, settled: bool, spp: int, template: dict | None, before=None, client=None, passes: int = 8,
                abort=None, denoise: bool = True, progress=None, behind: bool = False,
                quick: bool = False):
        """sense's first half: the render server's answer, ``(actor, request, outs, spp shown, look)`` or None (also when
        ``abort()`` stopped a clean render). ``denoise`` False: never denoised (the camera's own switch). ``behind``: a moving JAI
        Fusion's picture comes with its render (_gpu_camera), for _read_gpu. ``quick``: a moving lit camera's frame with MOVING_LOOK."""
        with self.lock:   # the poses of this moment
            world, actor = self.world, self.sensors[name]
            spec = actor.spec
            # moving: one pass, denoised when the camera's switch is on (SENSOR_DENOISE_MIN_SPP)
            request = spec.request(world, actor, spp=spp,
                                   denoise=bool(denoise and spec.denoisable and not settled and spp >= SENSOR_DENOISE_MIN_SPP),
                                   preview=False)
            emitter = getattr(spec, "emitter", None) if getattr(spec, "kind", None) == "camera" else None
            lit = emitter is not None and bool(self.settings.get(name, {}).get("illuminator", True))
            looks = [self._sensor_view(v, template, spec.polarized, emitter, lit) for v in request["views"]]
        if not looks:   # a sensor that renders nothing (an IMU): its reading is of the poses alone, one a moment of world time
            look = f"t={float(request.get('time', 0.0)):.4f}"
            return None if before is not None and not before(look) else (actor, request, [], 0, look)
        views, look = [v for v, _ in looks], looks[0][1]
        if getattr(world, "motion_blur", False) and getattr(spec, "kind", None) == "camera":
            # a camera that blurs when the robot moves: the server records the blurred frame's samples with the still ones'
            views = [dict(v, motion_blur=True) for v in views]
        if before is not None and not before(look):
            return None
        client = client or world.client
        if quick and not settled and spec.denoisable:
            views = [dict(v, **MOVING_LOOK) if v["mode"] == "rgb" else v for v in views]
        camera = self._gpu_camera(name, actor, request) if behind and not (spec.accumulates and settled) and views[0]["mode"] == "rgb" else None
        if camera is not None:   # its picture made on the GPU, behind the render
            views = [dict(v, camera=camera) for v in views]
        if spec.accumulates and settled:
            # a one-view camera shows its picture growing (progress: actor, request, outs, spp, look)
            grow = (lambda out, n: progress(actor, request, [out], n, look)) if progress is not None and len(views) == 1 else None
            outs = [clean_render(client, v, passes, abort, denoise, grow) for v in views]
            if any(o is None for o in outs):
                return None
        else:
            outs = client.render(views, "float32")
        return actor, request, outs, (spp * (passes if settled and spec.accumulates else 1) if spec.denoisable else 0), look

    def _read(self, name: str, actor, request: dict, outs: list, isp: bool = True):
        """sense's second half: the sensor's reading of the render (its model, a camera's ISP), or with ``isp`` off a
        camera's render as it is."""
        from .hw import offload
        from .hw.cameras import CameraSpec
        spec = actor.spec
        self._apply_exposure(name, actor)
        want = self.settings.get(name, {}).get("view")   # the picture asked for (a robot built again keeps it)
        if want and getattr(spec, "display", want) != want:
            spec.display = want
        if not isp and getattr(spec, "kind", None) == "camera":
            return self.picture_without_isp(name, actor, request, outs[0])
        pool = offload.shared() if isinstance(spec, CameraSpec) else None
        if pool is not None:   # the sensor's noise and the ISP in a worker process, off the viewer's GIL (hw.offload)
            return spec.read(self.world, actor, request, outs, develop=pool.develop)
        return spec.read(self.world, actor, request, outs)

    def _gpu_camera(self, name: str, actor, request: dict) -> dict | None:
        """The view's "camera" with which the render server makes this sensor's picture on the GPU (a JAI Fusion as its model has it): the
        lens, the noise, the ISP, at the setting the camera's auto exposure holds now. None: _read makes it, on the host (200 ms)."""
        from .hw import config
        spec = actor.spec
        for model in ("jai_fs1600d", "jai_fs3200d"):
            stock = config.CAMERAS[model]()
            if all(repr(getattr(spec, f, None)) == repr(getattr(stock, f)) for f in ("model", "sensor", "nir_sensor", "lens", "isp", "nir_isp")):   # (an Isp holds arrays: no ==)
                break
        else:
            return None
        self._apply_exposure(name, actor)
        k, controls = request["intrinsics"], (actor.state.exposure, actor.state.exposure_nir)
        out = {"model": model, "seed": int(request["view"].get("seed", 0)), "target": [float(c.target) for c in controls],
               "max_exposure_s": float(controls[0].exposure_limits[1]), "max_gain_db": float(controls[0].gain_limits[1]),
               "optics": {"width": k.width, "height": k.height, "fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy,
                          "dist": [float(v) for v in k.dist], "falloff": float(spec.lens.falloff)}}
        for field, c in zip(("exposure", "nir_exposure"), controls):
            if not c.auto and c.exposure_s is None:
                c.exposure_s = 0.005
            if c.exposure_s is not None:   # (None: the first frame, taken settled)
                out[field] = [float(c.exposure_s), float(c.gain_db)]
        return out

    @staticmethod
    def _read_gpu(actor, request: dict, out: dict):
        """The Reading of a picture the render server made (_gpu_camera); the auto exposure moves on by what its meters read."""
        from .hw.sensing import Reading
        spec, told = actor.spec, []
        for c, field, level in zip((actor.state.exposure, actor.state.exposure_nir), ("exposure", "nir_exposure"), out["meter"]):
            t, g = (float(v) for v in out[field])
            c.follow((t, g), float(level))
            told.append(f"{t * 1e3:.2f} ms +{g:.1f} dB")
        colour, grey = np.asarray(out["rgb"]), np.asarray(out["nir_camera"])
        picture = np.concatenate([colour, np.repeat(grey[..., None], 3, axis=2)], axis=1)
        return Reading(actor.name, spec.modality, request["time"], request["pose"], {"picture_nir": grey}, picture,
                       {"model": spec.model, "size": f"{colour.shape[1]}x{colour.shape[0]} x2", "exposure": f"RGB {told[0]}, NIR {told[1]}"})

    def picture_without_isp(self, name: str, actor, request: dict, out: dict):
        """A camera's render with its lens's distortion and a display tone alone: no exposure, noise, mosaic or ISP (a
        few ms, against tens for the sensor model and ISP). The tone follows the image slowly, so a turn does not flicker."""
        from . import tonemap
        from .hw.sensing import Reading
        frame = self.world.frame(request, out, ("s0",))
        s0 = np.asarray(frame.s0, dtype=np.float32)
        # the scene's log-average luminance at middle grey, as the ISP's auto exposure does (a percentile at white, as
        # the editor's scene tone does, made a camera facing a plain wall a white sheet)
        lum = np.maximum(s0[::4, ::4] @ tonemap.LUMA, 1e-6)
        exposure = 0.18 / max(float(np.exp(np.mean(np.log(lum)))), 1e-9)
        now = {"exposure": exposure, "white": max(1.0, float(np.percentile(lum, 99.9)) * exposure)}
        own = self.settings.get(name, {})
        with self.lock:
            last = self._tones.get(name)
            if last is not None and own.get("auto_exposure") is False:
                tone = last                     # auto exposure off: the tone held where it was
            else:
                tone = now if last is None else {k: math.exp(0.7 * math.log(last[k]) + 0.3 * math.log(now[k])) for k in now}
            self._tones[name] = tone
        picture = tonemap.fast("filmic", s0, tone["exposure"] * 2.0 ** float(own.get("ev", 0.0)), tone["white"])
        return Reading(actor.name, actor.spec.modality, frame.time, frame.pose, {"frame": frame}, picture,
                       {"model": actor.spec.model, "format": "센서·ISP 꺼짐 (렌더 그대로)",
                        "size": f"{picture.shape[1]}x{picture.shape[0]}"})

    class Superseded(Exception):
        """A newer spawn (or a despawn) took this build's place: it stops where it is (no error to show)."""

    @staticmethod
    def _common_canvas(sensors: dict) -> tuple | None:
        """The render size every camera of this robot shares: the largest pinhole any lens needs (hw.optics.render_plan).
        One size is one freeze recording on the render server (minutes of kernel compile each) instead of one per camera;
        a camera whose lens needs less renders the extra pixels."""
        from .hw import optics
        sizes = []
        for actor in sensors.values():
            spec = getattr(actor, "spec", None)
            if getattr(spec, "kind", None) == "camera" and hasattr(spec, "intrinsics"):
                with contextlib.suppress(Exception):
                    plan = optics.render_plan(spec.intrinsics())
                    sizes.append((int(plan.width), int(plan.height)))
        if len(sizes) < 2:
            return None
        return max(w for w, _ in sizes), max(h for _, h in sizes)

    def _still(self, run: int) -> None:
        """Stop a build that was taken over: every spawn builds a ground map from the scene's files (gigabytes on a big scene)
        and loads the robot onto the render server, and a spawn sent while the server was stuck (a GPU the OS had blocked)
        left its predecessors holding that memory until their calls returned."""
        with self.lock:
            if self.run_id != run:
                raise self.Superseded()

    def _run(self, run: int, scene: str, build) -> None:
        try:
            build(run, scene)
        except self.Superseded:
            return
        except Exception as exc:  # noqa: BLE001 - shown on the page
            with self.lock:
                if self.run_id == run:
                    self.error, self.running, self.message = f"{type(exc).__name__}: {exc}", False, ""
            return
        world = self.world
        if world is None:
            return
        from .hw import offload
        pool = offload.shared()
        if pool is not None:   # its workers start while the scene with the robot loads (the readings go here till then)
            pool.start()
        self.moved_at = time.monotonic()
        threading.Thread(target=self._physics, args=(run, world), name="robot-physics-build", daemon=True).start()
        threading.Thread(target=self._simulate, args=(run,), name="robot-sim", daemon=True).start()
        # two loops: a depth camera or a LiDAR does not wait for the cameras' light
        threading.Thread(target=self._measure, args=(run, False), name="robot-geometry", daemon=True).start()
        self._measure(run, True)

    def _measure(self, run: int, lit: bool) -> None:
        """Measure the sensors that are shown: the cameras (``lit``) or those of geometry alone.

        Each sensor's measurement (its render, then its reading: the sensor model and ISP, 25 to 90 ms a camera at
        preview sizes) runs on a worker of its own, so the sensors' renders are on the render server side by side (it
        overlaps one's readback and the other's tracing) and a reading never holds up another sensor's render. A moving
        sensor's next render starts when this one's is back, beside its reading: one render and one reading of a sensor
        at a time, so its frames stay in order and its auto exposure sees them one by one.
        Done one after another on this thread, two cameras made ~4 frames a second each while turning; see README."""
        from concurrent.futures import ThreadPoolExecutor
        wake = threading.Event()   # a render came back or a measurement ended
        pool = ThreadPoolExecutor(MEASURE_WORKERS, thread_name_prefix="robot-measure" if lit else "robot-measure-geometry")
        local = threading.local()
        under_way: dict = {}   # sensor name -> the futures of its measurements (SENSOR_PIPELINE while moving)
        turn = 0

        def client():   # one connection per worker: requests travel side by side
            from .client import RenderClient
            if self.client is not None:
                return None   # the world's own (in-process) client
            if getattr(local, "client", None) is None:
                local.client = RenderClient(self.server_url, token=self.token)
            return local.client
        try:
            while self._alive(run):
                if self.replaying:          # the recording renders the sensors itself
                    time.sleep(0.05)
                    continue
                wanted = self.rendering()   # a sensor nobody shows is not rendered
                with self.lock:
                    order = [n for n, a in self.sensors.items() if n in wanted and (a.spec.pool == "light") == lit]
                for n in list(under_way):
                    under_way[n] = [f for f in under_way[n] if not f.done()]
                    if not under_way[n]:
                        under_way.pop(n)
                # standing still a camera makes one clean picture at a time (its passes); moving, frames overlap
                moving = time.monotonic() - self.moved_at < 0.6
                free = [n for n in order if len(under_way.get(n, ())) < (SENSOR_PIPELINE + 1 if moving else 1)
                        and sum(not f.rendered.is_set() for f in under_way.get(n, ())) < SENSOR_PIPELINE]
                busy = sum(len(v) for v in under_way.values())
                if not free or busy >= MEASURE_WORKERS:
                    wake.wait(0.1 if under_way else 0.05)
                    wake.clear()
                    continue
                name = free[turn % len(free)]
                turn += 1
                with self.lock:
                    if self.run_id != run:
                        return
                    spec, have = self.sensors[name].spec, self.frames.get(name, {})
                started = max([have.get("at", 0.0)] + [getattr(f, "started", 0.0) for f in under_way.get(name, ())])
                if spec.rate_hz and time.monotonic() - started < 1.0 / spec.rate_hz:   # not due yet
                    time.sleep(0.01 / len(free))
                    continue
                back, at = threading.Event(), time.monotonic()
                fut = pool.submit(lambda n=name, b=back: self._measure_one(run, n, client(), lambda: (b.set(), wake.set())))
                fut.started, fut.rendered = at, back
                fut.add_done_callback(lambda _, b=back: (b.set(), wake.set()))
                under_way.setdefault(name, []).append(fut)
        finally:
            pool.shutdown(wait=False)

    def _measure_one(self, run: int, name: str, client, rendered=None) -> None:
        """A worker of _measure: one measurement of a sensor, then it is the sensor's frame."""
        template = self.view_source() if self.view_source is not None else None
        # standing still for a while: more samples, once per camera (a clean image to look at); moving: few
        # samples, denoised on the server
        settled = time.monotonic() - self.moved_at > 0.6
        try:
            t0 = time.monotonic()
            with self.lock:
                if self.run_id != run or name not in self.sensors:
                    return
                spec, seq_at, have = self.sensors[name].spec, self.pose_seq, self.frames.get(name, {})
            mode = self.camera_mode(bool(spec.polarized))
            # this sensor's own settings (sensor_settings): moving, one pass of pass_spp (denoised from 64 spp); at rest, passes of
            # pass_spp up to target_spp, fireflies held back, then the denoiser (clean_render)
            own = self.sensor_settings(name, mode)
            settled = settled and own["accumulate"]
            spp = int(own["pass_spp"])
            passes = max(1, min(64, int(own["target_spp"]) // spp))
            used = client or (self.world.client if self.world is not None else None)

            def show(actor, request, outs, shown_spp, look, still=False):
                """The sensor's reading of ``outs`` as its frame (``still``: the last of a camera standing still). One
                reading of a sensor at a time, in order (its auto exposure follows them one by one); a render that
                came back after a newer one is dropped."""
                with self.lock:
                    gate = self._read_gates.setdefault(name, threading.Lock())
                with gate:
                    with self.lock:
                        if self.frames.get(name, {}).get("at", 0.0) > t0:
                            return
                    _show(actor, request, outs, shown_spp, look, still)

            def _show(actor, request, outs, shown_spp, look, still=False):
                t1 = time.monotonic()
                server = dict(getattr(used, "last_timing", {}) or {})
                reading, out = None, outs[0] if outs and own.get("isp") is not False else {}
                light, grey = out.get("radiance", out.get("s0")), out.get("nir", out.get("nir_s0"))   # (nir_s0: rendered polarized)
                if "meter" not in out and light is not None and grey is not None and hasattr(used, "develop"):
                    camera = self._gpu_camera(name, actor, request)   # a mean of passes: through the same camera, once
                    out = out if camera is None else used.develop(camera, light, grey)
                if "meter" in out:
                    reading = self._read_gpu(actor, request, out)
                else:
                    reading = self._read(name, actor, request, outs, own.get("isp") is not False)
                jpeg = _jpeg(reading.picture)
                lidar = isinstance(reading.data, dict) and "points" in reading.data
                cloud = _cloud_bytes(reading.data) if lidar else None
                xyz = np.asarray(reading.data["points"], np.float32).reshape(-1, 3) if lidar else None
                # where the frame's time went (ms): the render's round trip and the server's part of it, the reading
                timing = {"trip_ms": round(1000 * (t1 - t0), 1), "read_ms": round(1000 * (time.monotonic() - t1), 1),
                          "server_ms": round(1000 * float(getattr(used, "last_render_seconds", 0.0) or 0.0), 1),
                          **{k[:-2] + "_ms": round(1000 * float(v), 1) for k, v in server.items()
                             if k.endswith("_s") and isinstance(v, (int, float)) and v}}
                with self.lock:
                    if self.run_id != run or name not in self.sensors:
                        return
                    self.frames[name] = {"jpeg": jpeg, "seq": self.frames.get(name, {}).get("seq", 0) + 1,
                                         "spp": shown_spp, "still": still, "look": look, "pose_seq": seq_at, "at": t0,
                                         "modality": reading.modality, "info": reading.info,
                                         "seconds": round(time.monotonic() - t0, 3), "timing": timing, "cloud": cloud,
                                         # for overlays: where it was (world pose: a camera's optical frame, a LiDAR's
                                         # own), its picture's size, a LiDAR's points (its frame)
                                         "pose": np.asarray(reading.pose, np.float64), "xyz": xyz,
                                         "size": tuple(int(v) for v in np.asarray(reading.picture).shape[1::-1])}
                    self.error = ""
                    if self.message.startswith("로봇이 든 씬"):
                        self.message, self.build_step = "", None

            got = self._render(name, settled, spp, template, lambda look: not (
                settled and have.get("still") and have.get("look") == look and have.get("pose_seq") == seq_at), client, passes,
                abort=lambda: self.pose_seq != seq_at,   # moved on: a moving frame now, not the rest of this clean one
                denoise=own.get("denoise") is not False, progress=show, behind=own.get("isp") is not False, quick=True)
            if rendered is not None:
                rendered()   # the next frame's render may start: this one's reading is this thread's alone
            if got is None:
                time.sleep(0.03)
                return
            actor, request, outs, shown_spp, look = got
            show(actor, request, outs, shown_spp, look, still=settled)
        except Exception as exc:  # noqa: BLE001 - the render server went away (a restart): say so, try again
            self._failed(run, exc)
            return

    def _failed(self, run: int, exc: Exception) -> None:
        with self.lock:
            if self.run_id == run:
                self.error = f"{type(exc).__name__}: {str(exc)[:200]}"
        self.reregister()
        time.sleep(2.0)

    # --- the viewer's calls ---------------------------------------------------------------------------------------
    def rendering(self) -> set:
        """The sensors that render: those a connected page shows in a sub viewer, and those switched on by a call."""
        shown = set()
        if self.viewers is not None:
            with contextlib.suppress(Exception):
                shown = set(self.viewers())
        with self.lock:
            return shown | self.enabled

    def bodies(self, scene: str) -> list:
        """The robot's links for a view of ``scene`` (the render server's ``bodies`` field): none elsewhere."""
        with self.lock:
            return list(self._bodies) if self.robot is not None and scene == self.scene else []

    def parked_bodies(self, scene: str) -> list:
        """The configured robot's bodies 1000 m under ``scene`` (the ``bodies`` field of a view without the robot): the
        scene then loads with them from its first view, as it does with the robot placed. Without them a robot placed
        later was another resident scene: the place loaded again and every freeze recording made again (~150 s on
        PH33). The same models and ids as a placed robot's, so placing it finds that scene. [] if it cannot be built."""
        key = (scene, self.config.name, self.config.rig, self.calibration)
        cached = getattr(self, "_parked", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        # built on a thread of its own, waited for 3 s at most: it asks the render server (the scene's meta, the
        # models), and the viewer calls this holding its lock; a server busy recording would hold the whole viewer
        job = getattr(self, "_parking", None)
        if job is None or job[0] != key:
            done = threading.Event()
            job = self._parking = (key, done)
            threading.Thread(target=self._build_parked, args=(key, scene, done), name="parked-bodies", daemon=True).start()
        job[1].wait(3.0)
        cached = getattr(self, "_parked", None)
        return cached[1] if cached is not None and cached[0] == key else []

    def _build_parked(self, key: tuple, scene: str, done) -> None:
        from .hw import config as robot_config
        from .hw.transform import Transform
        try:
            world = self._world(scene)
            robot_config.spawn(world, self.config, at=Transform((0.0, 0.0, -1000.0)), name="robot",
                               calibration=self.calibration if self.calibration and Path(self.calibration).is_file() else None)
            away = np.eye(4)
            away[1, 3] = -1000.0   # Mitsuba's y is up
            out = [dict(b, links={k: (away @ np.asarray(m, np.float64).reshape(4, 4)).tolist() for k, m in b["links"].items()})
                   for b in world.bodies()]
        except Exception as exc:  # noqa: BLE001 - a view without them still renders
            print(f"[robot] parked bodies for {scene}: {type(exc).__name__}: {exc}", flush=True)
            out = []
        self._parked = (key, out)
        done.set()

    def loaded(self) -> None:
        """The viewer's own camera has drawn the scene with the robot in it."""
        with self.lock:
            if self.robot is not None and self.message.startswith("로봇이 든 씬"):
                self.message, self.build_step = "", None

    def reregister(self) -> None:
        """A restarted render server knows no body models: send them again with the next view."""
        with self.lock:
            world = self.world
            if world is None:
                return
            world._registered.clear()
            try:
                self._bodies = world.bodies()
                self.pose_seq += 1
            except Exception:  # noqa: BLE001 - still away: the next failure tries again
                pass

    def pose2d(self):
        """(x, y, z, yaw in radians) of the robot's base, or None."""
        with self.lock:
            if self.robot is None:
                return None
            p = self.robot.pose
            return float(p.xyz[0]), float(p.xyz[1]), float(p.xyz[2]), math.radians(float(p.rpy_deg[2]))

    def set_sensors(self, wanted: dict) -> None:
        with self.lock:
            for name, on in wanted.items():
                if name not in self.labels():
                    raise ValueError(f"{self.config.name} has no sensor {name!r} (has: {', '.join(self.labels())})")
                (self.enabled.add if on else self.enabled.discard)(name)
                if not on:
                    self.frames.pop(name, None)

    def command(self, body: dict) -> dict:
        from .hw import config as robot_config
        from .hw.drive import Drive
        with self.lock:
            spec = self.robot.spec if self.robot is not None else None
        spec = spec or robot_config.base_spec(self.config)
        if not isinstance(spec, Drive):
            raise ValueError(f"{self.config.name} does not drive")
        control = spec.control(body)   # an unknown mode fails here, as a 400
        with self.lock:
            self.control = (control, time.monotonic())
        return {"ok": True}

    def state(self) -> dict:
        from .hw.drive import Drive
        rendering = self.rendering()
        with self.lock:
            out = {"scene": self.scene, "running": self.running, "spawned": self.robot is not None, "message": self.message,
                   "error": self.error, "progress": self._build_progress(), "map": self.map_info, "sim_rate": round(self.sim_rate, 1),
                   "calibrated": self.calibrated, "config": self.config.summary(),
                   "recording": {k: v for k, v in self.recording.items() if k != "cancel"},
                   # a robot's sensors exist once it stands in the scene (the viewer's camera list shows them then)
                   "sensors": [{**listed, "enabled": listed["name"] in rendering,
                                "polarized": bool(getattr(self.sensors[listed["name"]].spec, "polarized", False)) if listed["name"] in self.sensors else False, "settings": self._settings_of(listed["name"], self.sensors[listed["name"]],   # its render's mode: the defaults it renders with
                                              self.camera_mode(bool(getattr(self.sensors[listed["name"]].spec, "polarized", False))))
                                if listed["name"] in self.sensors else {},
                                **{k: v for k, v in self.frames.get(listed["name"], {}).items() if k not in ("jpeg", "look", "at", "cloud", "pose", "xyz", "size")},
                                "points": bool(self.frames.get(listed["name"], {}).get("cloud")),
                                # the picture's size the sensor asks the server for: which freeze recording is its own
                                "render_size": self._render_size(listed["name"])}
                               for listed in self.config.sensors()] if self.robot is not None else []}
            robot = self.robot
            if robot is None:
                return out
            out["tree"] = self.tree   # base, wheels, mounts, parts, cameras (hw.tree)
            st, p, spec = robot.state, robot.pose, robot.spec
            drives = isinstance(spec, Drive)
            twist = lambda t: [round(t.vx, 3), round(t.vy, 3), round(t.wz, 3)]  # noqa: E731
            c, s = math.cos(math.radians(p.rpy_deg[2])), math.sin(math.radians(p.rpy_deg[2]))
            foot = spec.footprint() if drives else np.array([[-.2, -.2], [.2, -.2], [.2, .2], [-.2, .2]])
            v = twist(st.twist) if drives else [0.0, 0.0, 0.0]
            out["robot"] = {
                "x": round(p.xyz[0], 3), "y": round(p.xyz[1], 3), "z": round(p.xyz[2], 3), "yaw_deg": round(p.rpy_deg[2], 2),
                "roll_deg": round(p.rpy_deg[0], 2), "pitch_deg": round(p.rpy_deg[1], 2), "vx": v[0], "vy": v[1], "wz": v[2],
                "command": twist(st.command) if drives else [0.0, 0.0, 0.0], "collided": bool(st.collided) if drives else False,
                "drive": spec.capabilities() if drives else None, "wheels": spec.wheel_report(st) if drives else [],
                "footprint": [[round(p.xyz[0] + c * fx - s * fy, 3), round(p.xyz[1] + s * fx + c * fy, 3)] for fx, fy in foot],
                "material": self.world.ground.material_at(p.xyz[0], p.xyz[1]) if self.world is not None else None,
                "floor_note": getattr(self, "floor_note", "")}
            if drives and self.start_pose is not None:
                # where the wheels say the robot is (their odometry from the spawn, in the scene's frame) and how far that is
                # from where it is: slip on rough or loose ground, a pushed robot
                o = np.asarray(st.odometry, dtype=np.float64)
                c0, s0 = math.cos(math.radians(self.start_pose.rpy_deg[2])), math.sin(math.radians(self.start_pose.rpy_deg[2]))
                ox, oy = self.start_pose.xyz[0] + c0 * o[0] - s0 * o[1], self.start_pose.xyz[1] + s0 * o[0] + c0 * o[1]
                out["robot"]["odometry"] = {"x": round(ox, 3), "y": round(oy, 3),
                                            "yaw_deg": round(self.start_pose.rpy_deg[2] + math.degrees(float(o[2])), 2)}
                out["robot"]["odometry_error_m"] = round(math.hypot(ox - p.xyz[0], oy - p.xyz[1]), 4)
            enc = spec.encoder_report(st) if drives else {}
            if enc:   # what its own encoders say (hw.drive.WheeledDrive.encoder_report): its imperfection shows here
                step = lambda s: None if s is None else {"distance_m": round(s["distance_m"], 4), "yaw_deg": round(s["yaw_deg"], 3),  # noqa: E731
                                                         "ratio": None if s["ratio"] is None else round(s["ratio"], 4),
                                                         "travel_m": [round(v, 4) for v in s["travel_m"]]}
                out["robot"].update({"wheels_travel_m": [round(v, 4) for v in enc["travel_m"]], "wheels_rpm": [round(v, 2) for v in enc["rpm"]],
                                     "reported_wz": round(enc["reported_wz"], 4), "reported_yaw_deg": round(enc["reported_yaw_deg"], 3),
                                     "steps": enc["steps"], "last_step": step(enc["last_step"])})
            out["trail"], out["odometry_trail"] = self.trail[-1500:], self.odo_trail[-1500:]
            # what the robot has pushed (hw.physics): each object's move since the scene file, and what it touches now
            out["pushed"] = self._pushed_report()
            return out

    def frame(self, name: str) -> bytes | None:
        with self.lock:
            f = self.frames.get(name)
            return None if f is None else f["jpeg"]

    def overlay(self, camera: str, lidar: str) -> bytes | None:
        """A LiDAR's latest points in a camera's latest picture: little-endian uint32 width, height, count, then float32
        (u, v, depth m) per point in view. Each sensor at its own pose of its own moment (the scene stands still), the
        camera's own lens (its intrinsics and distortion, at its picture's size)."""
        import struct
        with self.lock:
            fc, fl, actor = self.frames.get(camera), self.frames.get(lidar), self.sensors.get(camera)
            if not fc or not fl or actor is None or fl.get("xyz") is None or fc.get("pose") is None:
                return None
            spec, cam_pose, lid_pose, pts, (w, h) = actor.spec, fc["pose"], fl["pose"], fl["xyz"], fc["size"]
        if not hasattr(spec, "full_intrinsics") or not len(pts):
            return None
        m = np.linalg.inv(cam_pose) @ lid_pose                          # optical <- LiDAR
        p = pts.astype(np.float64) @ m[:3, :3].T + m[:3, 3]
        p = p[p[:, 2] > 0.1]
        k = spec.full_intrinsics().scaled(w, h)
        # only what the lens can take: within a margin of the view before the distortion is applied (the rational model
        # folds back far outside it)
        x, y = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
        near = (np.abs(x) < 1.3 * max(abs(k.cx), abs(w - k.cx)) / k.fx) & (np.abs(y) < 1.3 * max(abs(k.cy), abs(h - k.cy)) / k.fy)
        p = p[near]
        uv = k.project(p) if len(p) else np.zeros((0, 2))
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        out = np.c_[uv[inside], np.linalg.norm(p[inside], axis=1)].astype("<f4")
        return struct.pack("<III", w, h, len(out)) + out.tobytes()

    def cloud(self, name: str) -> bytes | None:
        """A LiDAR's latest scan as points (_cloud_bytes), for the page's own 3D view (orbit, pan, zoom)."""
        with self.lock:
            f = self.frames.get(name)
            return None if f is None else f.get("cloud")


def _object_boxes(folder) -> list:
    """The pushed objects of a scene (groundmap.pushed_parts: kept out of the ground map) as boxes, (x0, y0, x1, y1, z0)
    in the simulator's frame, from physics.json."""
    path = Path(folder) / "physics.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text())
    kept = {k for k, v in ((data.get("merge") or {}).get("objects") or {}).items() if v.get("kept")}
    out = []
    for o in data.get("objects") or []:
        if o.get("id") in kept and o.get("bbox"):
            (x0, y0, z0), (x1, y1, _) = o["bbox"]
            out.append((float(x0), float(y0), float(x1), float(y1), float(z0)))
    return out


def _blocked(robot, boxes: list) -> bool:
    """Whether the robot's footprint (its spec's, at its pose) overlaps one of ``boxes`` (separating axes: the box's two,
    the footprint's edges)."""
    fp = getattr(robot.spec, "footprint", None)
    if fp is None:
        return False
    p = robot.pose
    yaw = math.radians(p.rpy_deg[2])
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.asarray(fp(), dtype=np.float64)[:, :2]
    poly = local @ np.array([[c, s], [-s, c]]) + np.asarray(p.xyz[:2], dtype=np.float64)
    lo, hi = poly.min(0), poly.max(0)
    edges = np.roll(poly, -1, 0) - poly
    axes = np.stack([-edges[:, 1], edges[:, 0]], 1)
    for x0, y0, x1, y1, z0 in boxes:
        if hi[0] < x0 or lo[0] > x1 or hi[1] < y0 or lo[1] > y1 or z0 > p.xyz[2] + 1.5:
            continue
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        if all((poly @ a).min() <= (corners @ a).max() and (corners @ a).min() <= (poly @ a).max() for a in axes):
            return True
    return False


def _cloud_bytes(data: dict) -> bytes:
    """A scan's returns for the page: little-endian uint32 counts (first returns, second returns), then float32 x, y, z
    of each (the sensor's frame: x forward, y left, z up; metres), first returns then second."""
    import struct

    p = np.asarray(data["points"], np.float32).reshape(-1, 3)
    q = np.asarray(data.get("points2", np.zeros((0, 3))), np.float32).reshape(-1, 3)
    return struct.pack("<II", len(p), len(q)) + np.ascontiguousarray(np.concatenate([p, q])).astype("<f4").tobytes()


def get(handler, robot: RobotSession, parts: list, query: dict) -> None:
    """GET of /api/robot/*, answered through the viewer's handler."""
    tail = parts[2:]
    if tail == ["state"]:
        return handler._json(200, robot_state(handler, robot))
    if tail == ["configs"]:
        from .hw import config as robot_config
        return handler._json(200, {"configs": robot_config.available(), "rigs": robot_config.available_rigs(),
                                   "current": robot.config.name, "current_rig": robot.config.rig})
    if tail == ["preview.png"]:   # ?config=&rig=: the robot list's picture of a configuration with a rig (hw.preview)
        from .hw import preview
        rig = query.get("rig") or None
        png = preview.robot_png(query.get("config") or robot.config.name, "none" if rig == "none" else rig)
        return handler._send(200, png, "image/png", {"Cache-Control": "max-age=300"})
    if tail == ["tree"]:          # ?config=&rig=: a configuration's tree before it is spawned (hw.tree)
        from .hw.tree import config_tree
        rig = query.get("rig") or None
        return handler._json(200, config_tree(query.get("config") or robot.config.name, rig))
    if tail == ["rig"]:
        from .hw import config as robot_config
        file = robot_config.rig_files().get(str(query.get("name") or ""))
        if file is None:
            return handler._json(404, {"error": "no such rig"})
        return handler._json(200, {"name": file.stem, "text": file.read_text(encoding="utf-8"),
                                   "shipped": file.parent == robot_config.BUILTIN / "rigs"})
    if len(tail) == 2 and tail[0] == "recording" and tail[1].endswith(".mp4"):
        from .robot_record import FOLDER
        file = FOLDER / Path(tail[1]).name
        if not file.is_file():
            return handler._json(404, {"error": "no such recording"})
        return handler._send(200, file.read_bytes(), "video/mp4")
    if tail == ["map.png"]:
        with robot.lock:
            png = robot.map_png
        return handler._send(200, png, "image/png") if png else handler._json(404, {"error": "no map yet"})
    if len(tail) == 2 and tail[0] == "overlay" and tail[1].endswith(".bin"):   # ?lidar=: its points in this camera (overlay)
        body = robot.overlay(tail[1][:-4], str(query.get("lidar") or ""))
        return handler._send(200, body, "application/octet-stream", {"Cache-Control": "no-store"}) if body \
            else handler._json(404, {"error": "no camera frame or LiDAR scan yet"})
    if len(tail) == 2 and tail[0] == "points" and tail[1].endswith(".bin"):   # a LiDAR's latest scan (_cloud_bytes)
        body = robot.cloud(tail[1][:-4])
        return handler._send(200, body, "application/octet-stream", {"Cache-Control": "no-store"}) if body \
            else handler._json(404, {"error": "no scan yet"})
    if len(tail) == 2 and tail[0] == "frame" and tail[1].endswith(".jpg"):
        body = robot.frame(tail[1][:-4])
        return handler._send(200, body, "image/jpeg") if body else handler._json(404, {"error": "no frame yet"})
    handler._json(404, {"error": "no such robot route"})


def robot_state(handler, robot: RobotSession) -> dict:
    out = robot.state()
    session = getattr(handler, "viewer_session", None)
    if session is not None:
        out["follow"] = session.follow is not None
        out["follow_mode"] = None if session.follow is None else "track" if session.follow == "track" else "ride"
    return out


def post(handler, robot: RobotSession, parts: list, body: dict) -> None:
    """POST of /api/robot/*. Spawning and following need the viewer's own camera: its session does them."""
    tail = parts[2:]
    session = getattr(handler, "viewer_session", None)
    if tail == ["drive"]:   # {"forward_m" | "back_m" | "turn_deg"}: one move at the computer's speed, answered when it is over
        return handler._json(200, robot.drive(body))
    if tail == ["control"]:
        return handler._json(200, robot.command(body))
    if tail == ["sensor_settings"]:   # {"name", "pass_spp"?, "target_spp"?, "accumulate"?, "scale"?}: one sensor's render settings
        changes = {k: v for k, v in body.items() if k != "name"}
        return handler._json(200, {"name": body.get("name"), "settings": robot.set_sensor_settings(str(body.get("name") or ""), changes)})
    if tail == ["sensors"]:
        robot.set_sensors({str(k): bool(v) for k, v in body.items()})
    elif tail == ["spawn"] and session is not None:
        if body.get("config") or body.get("rig") is not None:
            robot.use(body.get("config"), body.get("rig"))   # an unknown one fails here, as a 400
        session.run("robot", session.spawn_robot)
    elif tail == ["config"]:
        robot.use(body.get("config"), body.get("rig"))
    elif tail == ["rig"]:
        robot.save_rig(str(body.get("name") or ""), str(body.get("text") or ""))
    elif tail == ["place"] and session is not None:   # {"frame", "x", "y", "yaw_deg"?}: the robot on the floor a click shows
        if body.get("config") or body.get("rig") is not None:
            robot.use(body.get("config"), body.get("rig"))
        yaw = body.get("yaw_deg")
        session.run("robot", session.place_robot, body.get("frame"), int(body["x"]), int(body["y"]), None if yaw is None else float(yaw))
    elif tail == ["despawn"] and session is not None:
        session.run("robot", session.despawn_robot)
    elif tail == ["follow"] and session is not None:
        session.run("robot", session.set_follow, bool(body.get("on")), str(body.get("mode") or "ride"))
    elif tail == ["record"] and session is not None:
        session.record(str(body.get("action") or "start"), body)
    else:
        return handler._json(404, {"error": "no such robot route"})
    handler._json(200, robot_state(handler, robot))


def handles(parts: list) -> bool:
    return parts[:2] == ["api", "robot"]
