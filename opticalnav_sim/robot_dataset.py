"""A logged drive of the viewer's robot as one dataset file (``.npz``): ground truth, wheel odometry, an IMU, and each
sensor's own data, all on one clock.

The drive is logged as for a video (robot_view.RobotSession.log_start: one entry per simulation tick, 20 Hz). ``collect``
then holds the robot's real time and puts the robot back at each moment it needs:

* ``base/*`` (every tick): the ground-truth pose in the world (x, y, z, roll, pitch, yaw), the body's velocity, the
  command, the wheel odometry (what the encoders add up to: it drifts with slip), each wheel's steer, rim speed, slip and
  friction.
* ``imu/*`` (``imu_hz``, default 100 Hz): an IMU on the LiDAR (Ouster's internal one: ``IMU_IN_LIDAR`` from its sensor
  frame), its angular velocity (rad/s) and specific force (m/s^2, gravity included: 9.81 up at rest), in the IMU's frame.
  The truth comes from splines through the IMU's poses at the ticks (the body on its springs included); noise, a bias
  per run and its slow walk are added as ``IMU_NOISE`` says.
* ``<sensor>/*`` at the sensor's rate (a camera ``camera_hz``, a LiDAR its own ``rate_hz``): a camera's raw counts (the
  sensor's mosaic, ``bit_depth``) and, with ``images``, its ISP picture; a LiDAR's ranges (mm, uint32, 0: no return),
  reflectivity (Ouster's 0-255 code), signal (photons), second returns, and the beams' angles to make points of them.
  Each with its time and the sensor's world pose then.
* ``meta``: one JSON string (``json.loads(str(z["meta"]))``): frames, units, rates, each sensor's model, intrinsics and
  mount, the IMU model, the scene and robot.

All times are the simulation's (s); poses are 4x4 world matrices of the hardware frame (x forward, y left, z up).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

FOLDER = Path.home() / ".cache" / "opticalnav_sim" / "datasets"

# Ouster OS1's IMU in its sensor frame (the firmware's imu_to_sensor_transform: no rotation, mm offset)
IMU_IN_LIDAR = np.array([[1.0, 0, 0, 0.006253], [0, 1.0, 0, -0.011775], [0, 0, 1.0, 0.007645], [0, 0, 0, 1.0]])
# An ICM-20948-class MEMS IMU (assumed for the OS1; datasheet noise densities, a residual bias after calibration):
# gyro 0.015 deg/s/sqrt(Hz), accelerometer 230 ug/sqrt(Hz); bias sigma per run; bias random walk per sqrt(s)
IMU_NOISE = {"gyro_noise_density": math.radians(0.015), "accel_noise_density": 230e-6 * 9.80665,
             "gyro_bias_sigma": math.radians(0.1), "accel_bias_sigma": 0.03,
             "gyro_bias_walk": math.radians(0.001), "accel_bias_walk": 0.0005}
GRAVITY = 9.80665


def imu_truth(times: np.ndarray, poses: np.ndarray, rate_hz: float) -> tuple:
    """The IMU's true angular velocity and specific force at ``rate_hz`` between the first and last of ``times``, from its
    world poses there (N x 4 x 4): a cubic spline through the positions (twice differentiated) and a rotation spline.
    Returns (t, gyro N x 3 rad/s, accel N x 3 m/s^2), both in the IMU's frame."""
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation, RotationSpline
    keep = np.concatenate([[True], np.diff(times) > 1e-9])   # a repeated tick (the log holds while rendering) out
    times, poses = times[keep], poses[keep]
    t = np.arange(times[0], times[-1] + 1e-9, 1.0 / rate_hz)
    rot = RotationSpline(times, Rotation.from_matrix(poses[:, :3, :3]))
    pos = CubicSpline(times, poses[:, :3, 3], axis=0)
    R = rot(t).as_matrix()                                  # IMU -> world
    w_world = rot(t, 1)                                     # angular rate, world frame
    a_world = pos(t, 2) + np.array([0.0, 0.0, GRAVITY])     # specific force: what an accelerometer reads (up at rest)
    gyro = np.einsum("nji,nj->ni", R, w_world)              # R^T w
    accel = np.einsum("nji,nj->ni", R, a_world)
    return t, gyro, accel


def imu_noise(t: np.ndarray, gyro: np.ndarray, accel: np.ndarray, seed: int = 0, noise: dict = IMU_NOISE) -> tuple:
    """White noise at the rate's bandwidth, a bias per run and its random walk."""
    rng = np.random.default_rng(seed)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
    n = len(t)

    def bias(sigma, walk):
        return rng.normal(0, sigma, 3)[None] + np.cumsum(rng.normal(0, walk * math.sqrt(dt), (n, 3)), axis=0)
    g = gyro + bias(noise["gyro_bias_sigma"], noise["gyro_bias_walk"]) + \
        rng.normal(0, noise["gyro_noise_density"] / math.sqrt(dt), (n, 3))
    a = accel + bias(noise["accel_bias_sigma"], noise["accel_bias_walk"]) + \
        rng.normal(0, noise["accel_noise_density"] / math.sqrt(dt), (n, 3))
    return g, a


def _rpy(m: np.ndarray) -> tuple:
    from scipy.spatial.transform import Rotation
    roll, pitch, yaw = Rotation.from_matrix(m[:3, :3]).as_euler("xyz")
    return roll, pitch, yaw


def _picks(times: np.ndarray, rate_hz: float) -> list:
    """Indices of the log ticks nearest to a clock at ``rate_hz`` (each at most once)."""
    want = np.arange(times[0], times[-1] + 1e-9, 1.0 / rate_hz)
    out = []
    for w in want:
        i = int(np.argmin(np.abs(times - w)))
        if not out or i != out[-1]:
            out.append(i)
    return out


def collect(session, robot, log: list, name: str | None = None, camera_hz: float = 10.0, spp: int = 64,
            imu_hz: float = 100.0, images: bool = True, sensors=None, seed: int = 0) -> Path:
    """A logged drive (robot.log_stop()) as ``<FOLDER>/<name>.npz``; returns its path. ``session``: the viewer's
    (gui.Session, for the editor's look the cameras render with), ``robot``: its RobotSession. ``spp``: a camera's
    samples a frame (eight passes, denoised, as a recording's). ``robot.recording`` tells the progress."""
    if len(log) < 2:
        raise ValueError("nothing was logged: start the recording, drive, then stop it")
    world, base = robot.world, robot.robot
    if world is None or base is None:
        raise ValueError("the robot is gone")
    names = [n for n in (sensors if sensors is not None else list(robot.sensors)) if n in robot.sensors]
    times = np.array([e["t"] for e in log], np.float64)
    out_path = FOLDER / f"{name or time.strftime('drive_%Y%m%d_%H%M%S')}.npz"
    FOLDER.mkdir(parents=True, exist_ok=True)
    lidars = [n for n in names if robot.sensors[n].spec.modality == "lidar"]
    imu_on = lidars[0] if lidars else None
    rates = {n: (float(robot.sensors[n].spec.rate_hz) or 10.0) if robot.sensors[n].spec.modality == "lidar" else camera_hz
             for n in names}
    picks = {n: _picks(times, rates[n]) for n in names}
    total = len(log) + sum(len(p) for p in picks.values())
    started, done = time.monotonic(), 0
    kept = {n: robot.sensors[n].state for n in names}
    robot.replaying = session.rec_busy = True
    arrays: dict = {}
    meta: dict = {"format": "opticalnav_sim robot drive, version 1", "scene": robot.scene, "robot": robot.config.label,
                  "robot_config": robot.config.name, "frames": {
                      "world": "the scene's hardware world frame: x, y on the floor plan, z up (m)",
                      "pose": "4x4: a frame's axes and origin in the world (x forward, y left, z up)",
                      "base": "the robot's base on the floor; odometry starts at its pose at the first tick"},
                  "units": {"t": "s (simulation clock)", "xyz": "m", "angles": "rad", "twist": "m/s, m/s, rad/s",
                            "imu/gyro": "rad/s", "imu/accel": "m/s^2 (specific force: +9.81 z at rest)",
                            "lidar range": "mm (uint32, 0 = no return)", "camera raw": "sensor counts"},
                  "sensors": {}}
    try:
        for n in names:   # each sensor starts fresh, as in a recording
            robot.sensors[n].state = robot.sensors[n].spec.make_state()
        # ---- every tick: ground truth, odometry, wheels; the IMU's pose
        cols = {k: [] for k in ("pose", "twist", "command", "odometry", "odometry_world_xy", "collided")}
        wheels = {k: [] for k in ("steer", "speed", "slip", "mu")}
        imu_poses, sensor_mounts = [], {}
        for i, e in enumerate(log):
            with robot.lock:
                robot.restore(e)
                m = base.world_matrix()
                cols["pose"].append(m)
                st = robot.robot.state
                tw, cm = st.twist, st.command
                cols["twist"].append([tw.vx, tw.vy, tw.wz])
                cols["command"].append([cm.vx, cm.vy, cm.wz])
                cols["odometry"].append(np.asarray(st.odometry, np.float64)[:3])
                cols["odometry_world_xy"].append(e.get("odometry_xy", (np.nan, np.nan)))
                cols["collided"].append(bool(getattr(st, "collided", False)))
                for k in wheels:
                    v = getattr(st, k, None)
                    wheels[k].append(np.asarray(v, np.float64) if v is not None else np.zeros(0))
                if imu_on is not None:
                    imu_poses.append(robot.sensors[imu_on].world_matrix() @ IMU_IN_LIDAR)
                if i == 0:
                    inv = np.linalg.inv(m)
                    sensor_mounts = {n: inv @ robot.sensors[n].world_matrix() for n in names}
            done += 1
        arrays["base/t"] = times
        arrays["base/pose"] = np.array(cols["pose"], np.float64)
        arrays["base/xyz_rpy"] = np.array([[*p[:3, 3], *_rpy(p)] for p in cols["pose"]], np.float64)
        arrays["base/twist"] = np.array(cols["twist"], np.float64)
        arrays["base/command"] = np.array(cols["command"], np.float64)
        arrays["base/odometry"] = np.array(cols["odometry"], np.float64)
        arrays["base/odometry_world_xy"] = np.array(cols["odometry_world_xy"], np.float64)
        arrays["base/collided"] = np.array(cols["collided"], bool)
        for k, v in wheels.items():
            if v and all(len(x) == len(v[0]) for x in v) and len(v[0]):
                arrays[f"base/wheel_{k}"] = np.array(v, np.float64)
        meta["base"] = {"rate_hz": round(1.0 / float(np.median(np.diff(times))), 3),
                        "xyz_rpy": "x, y, z, roll, pitch, yaw of the base (world)",
                        "odometry": "x, y, yaw the wheels count from the base's first pose (its own frame)",
                        "odometry_world_xy": "that odometry's x, y in the world", "wheels": list(
                            robot.state()["robot"].get("wheels") and [w.get("name") for w in robot.state()["robot"]["wheels"]] or [])}
        # ---- the IMU
        if imu_on is not None:
            t_imu, g_true, a_true = imu_truth(times, np.array(imu_poses), imu_hz)
            g, a = imu_noise(t_imu, g_true, a_true, seed)
            arrays.update({"imu/t": t_imu, "imu/gyro": g.astype(np.float32), "imu/accel": a.astype(np.float32),
                           "imu/gyro_true": g_true.astype(np.float32), "imu/accel_true": a_true.astype(np.float32)})
            meta["imu"] = {"on": imu_on, "rate_hz": imu_hz, "in_lidar_frame": IMU_IN_LIDAR.tolist(), "noise": IMU_NOISE,
                           "model": "assumed ICM-20948-class MEMS (the OS1's internal IMU); truth from splines through the "
                                    "20 Hz poses (fast vibration under 10 Hz not resolved)",
                           "seed": seed}
        # ---- each sensor at its rate
        view = session._view_now()
        for n in names:
            spec = robot.sensors[n].spec
            info = {"modality": spec.modality, "rate_hz": rates[n], "model": getattr(spec, "model_label", type(spec).__name__),
                    "mount_in_base": sensor_mounts.get(n, np.eye(4)).tolist()}
            ts, poses, bufs = [], [], {}
            for i in picks[n]:
                if robot.recording.get("cancel"):
                    raise RuntimeError("cancelled")
                with robot.lock:
                    robot.restore(log[i])
                    robot._bodies = world.bodies()
                    robot.pose_seq += 1
                got = robot.sense(n, True, max(1, int(spp) // 8), view)
                reading = got[0] if got else None
                if reading is None:
                    continue
                ts.append(times[i])
                poses.append(np.asarray(reading.pose, np.float64))
                d = reading.data
                if spec.modality == "lidar":
                    one = {"range_mm": np.rint(np.asarray(d["ranges"]) * 1000.0).astype(np.uint32),
                           "reflectivity": np.clip(np.asarray(d["reflectivity"]), 0, 255).astype(np.uint8),
                           "signal": np.clip(np.asarray(d["signal"]), 0, 65535).astype(np.uint16),
                           "range2_mm": np.rint(np.asarray(d["ranges2"]) * 1000.0).astype(np.uint32),
                           "reflectivity2": np.clip(np.asarray(d["reflectivity2"]), 0, 255).astype(np.uint8)}
                    if f"{n}/beam_azimuth_deg" not in arrays:   # the geometry points are made with (``points``)
                        arrays[f"{n}/beam_azimuth_deg"] = np.asarray(spec.beam_azimuths(), np.float32)
                        arrays[f"{n}/elevation_deg"] = np.asarray(spec.elevations_deg, np.float32)
                        info["lidar"] = {"beams": int(len(spec.elevations_deg)), "columns": int(spec.samples),
                                         "origin_mm": float(spec.spec["origin_mm"]), "range_m": list(spec.range_m),
                                         "noise": bool(spec.noise)}
                else:
                    raw = d.get("raw")
                    one = {}
                    if raw is not None:
                        one["raw"] = np.asarray(raw.data).astype(np.uint16 if raw.bit_depth <= 16 else np.uint32)
                        one["exposure_s"] = np.float32(raw.exposure_s)
                        one["gain_db"] = np.float32(raw.gain_db)
                        if "camera" not in info:
                            info["camera"] = {"cfa": raw.cfa, "bit_depth": raw.bit_depth, "black": raw.black, "white": raw.white,
                                              "polarizer_deg": list(raw.polarizer_deg),
                                              "intrinsics": vars(raw.intrinsics) if raw.intrinsics is not None else None}
                    if images and reading.picture is not None:
                        one["image"] = np.asarray(reading.picture, np.uint8)
                for k, v in one.items():
                    bufs.setdefault(k, []).append(v)
                done += 1
                robot.recording.update(done=done, frames=total, seconds=round(time.monotonic() - started, 1),
                                       eta_s=round((time.monotonic() - started) / done * (total - done), 1))
            arrays[f"{n}/t"] = np.array(ts, np.float64)
            arrays[f"{n}/pose"] = np.array(poses, np.float64)
            for k, v in bufs.items():
                arrays[f"{n}/{k}"] = np.stack(v)
            info["frames"] = len(ts)
            meta["sensors"][n] = info
        meta["arrays"] = {k: [list(v.shape), str(v.dtype)] for k, v in arrays.items()}
        robot.recording.update(phase="writing")
        tmp = out_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, meta=np.array(json.dumps(meta, default=float)), **arrays)
        tmp.replace(out_path)
        return out_path
    finally:
        for n, state in kept.items():
            if n in robot.sensors:
                robot.sensors[n].state = state
        with robot.lock:
            robot.restore(log[-1])
            if robot.world is not None:
                robot._bodies = robot.world.bodies()
            robot.pose_seq += 1
        robot.replaying = session.rec_busy = False


def load(path) -> tuple[dict, dict]:
    """(meta, arrays) of a dataset file."""
    z = np.load(path, allow_pickle=False)
    return json.loads(str(z["meta"])), {k: z[k] for k in z.files if k != "meta"}


def points(arrays: dict, meta: dict, lidar: str, k: int, second: bool = False) -> np.ndarray:
    """Scan ``k`` of a LiDAR as points in its own frame (M x 3, m), as the sensor model makes them (hw.ouster.points: each
    beam at its own azimuth, from its origin on the optics' circle). ``second``: the second returns."""
    r = arrays[f"{lidar}/{'range2_mm' if second else 'range_mm'}"][k].astype(np.float64) / 1000.0
    az = np.radians(arrays[f"{lidar}/beam_azimuth_deg"].astype(np.float64))
    el = np.radians(arrays[f"{lidar}/elevation_deg"].astype(np.float64))[:, None]
    li = meta["sensors"][lidar]["lidar"]
    col = np.radians(np.arange(li["columns"]) * (360.0 / li["columns"]))[None, :]
    o = li["origin_mm"] / 1000.0
    ok = r > 0
    rr = np.where(ok, r - o, 0.0)
    x = rr * np.cos(el) * np.cos(az) + o * np.cos(col)
    y = rr * np.cos(el) * np.sin(az) + o * np.sin(col)
    z = rr * np.sin(el) * np.ones_like(az)
    return np.stack([x[ok], y[ok], z[ok]], -1)
