"""Sensors: what turns the scene into a measurement. Every sensor answers the same two questions, so the world, the
viewer and recordings need not know its kind:

    request = spec.request(world, actor, **quality)      # what to render: {"views": [...], "time", "pose", ...}
    outs = world.client.render(request["views"], "float32")
    reading = spec.read(world, actor, request, outs)     # Reading: its data, a picture of it, a line about it

``world.sense(actor)`` is the three in a row. Cameras (hw.cameras.CameraSpec) are sensors whose picture needs light
(``lit``: many samples, the denoiser); ``DepthCamera`` and ``Lidar`` measure geometry: one exact ray a pixel, their
noise added after. ``Imu`` renders nothing (its ``views`` are empty): it measures the motion of the link it is on.
``EventCamera`` renders the moment now, sees the moments since its last reading by reprojecting it (or renders
them too) and turns them into events (hw.events).
``WheelEncoders`` renders nothing either: it reads the robot's own wheel odometry from its drive.
A new sensor subclasses ``Sensor`` and is named in configurations with hw.config.register_sensor.
"""
from __future__ import annotations

import copy
import math
import zlib
from dataclasses import dataclass, field

import numpy as np

from . import events as event_pixels
from .actor import Actor, Spec
from .transform import Transform, camera_to_world, optical_pose


@dataclass
class Reading:
    """One measurement. ``data``: arrays by name (a camera: ``raw`` (hw.sensor.Raw), ``frame``; a depth camera:
    ``depth``; a LiDAR: ``ranges``, ``points``, ...). ``picture``: H x W x 3 uint8, to look at. ``info``: what a
    display says about it, in order."""
    sensor: str
    modality: str
    time: float
    pose: np.ndarray
    data: dict
    picture: np.ndarray
    info: dict = field(default_factory=dict)


@dataclass
class Sensor(Spec):
    """``rate_hz``: measurements a second at most (0: as often as asked). ``lit``: the measurement depends on light, else
    on geometry alone; what a viewer does with a sensor follows from it unless the sensor says otherwise:
    ``accumulates`` (passes add up while the robot stands still: a camera's picture gets clean), ``denoisable`` (its
    renders may go through the denoiser), ``pool`` (which of the viewer's measuring loops reads it: "light" or
    "geometry"). ``polarized``: it needs polarized light."""
    kind = "sensor"
    modality = "sensor"
    lit = True
    rate_hz: float = 0.0

    @property
    def accumulates(self) -> bool:
        return self.lit

    @property
    def denoisable(self) -> bool:
        return self.lit

    @property
    def pool(self) -> str:
        return "light" if self.lit else "geometry"

    @property
    def polarized(self) -> bool:
        return False

    def request(self, world, actor: Actor, spp: int | None = None, **options) -> dict:
        raise NotImplementedError

    def read(self, world, actor: Actor, request: dict, outs: list) -> Reading:
        raise NotImplementedError

    def snapshot(self, state):
        """The state a measurement changes (a camera's auto exposure), to take one again as if it had not been."""
        return None

    def restore(self, state, snap) -> None:
        pass


def _ramp(x: np.ndarray) -> np.ndarray:
    """0..1 to colour, near to far (dark red, orange, yellow, green, blue); uint8."""
    stops = np.array([[0.45, 0.02, 0.03], [0.95, 0.45, 0.10], [0.98, 0.90, 0.25], [0.15, 0.80, 0.55], [0.15, 0.35, 0.85]])
    t = np.clip(x, 0.0, 1.0) * (len(stops) - 1)
    i = np.minimum(t.astype(int), len(stops) - 2)
    f = (t - i)[..., None]
    return np.clip(np.rint((stops[i] * (1 - f) + stops[i + 1] * f) * 255), 0, 255).astype(np.uint8)


def _rng(actor, request) -> np.random.Generator:
    """Noise of one measurement: the same for the same sensor at the same time."""
    return np.random.default_rng(zlib.crc32(f"{actor.name}/{request['time']:.4f}".encode()))


def _depth_view(world, pose: np.ndarray, width: int, height: int, hfov_deg: float) -> dict:
    """A depth view from a body frame (x along the axis): no light, no samples."""
    return world.scene_view(pose, width, height, hfov_deg, seed=0, spp=1, renderer="depth", depth=True, preview=False)


@dataclass
class DepthCamera(Sensor):
    """A depth camera: distance along its axis per pixel. ``baseline_m`` and ``disparity_noise_px`` give a stereo
    pair's error, growing with the distance squared (sigma = z^2 * noise / (focal length in pixels * baseline)); 0
    leaves the true depth. Out of ``range_m`` (and where nothing is): 0. Links: ``depth`` (x along the axis),
    ``optical``. Glass and mirrors are surfaces to it (a real one often sees through or into them)."""
    modality = "depth"
    lit = False
    width: int = 640
    height: int = 400
    hfov_deg: float = 80.0
    range_m: tuple = (0.3, 12.0)
    baseline_m: float = 0.0
    disparity_noise_px: float = 0.0
    render_scale: float = 0.5
    body_mm: tuple = (97.0, 30.0, 23.0)     # width, height, depth of the housing
    drawn: bool = True
    model: str = "depth camera"

    def link_frames(self, state) -> dict:
        from .transform import BODY_TO_OPTICAL
        return {"depth": np.eye(4), "optical": BODY_TO_OPTICAL.copy()}

    def image_size(self) -> tuple[int, int]:
        w = max(16, 2 * round(self.width * self.render_scale / 2))
        return w, max(16, 2 * round(w * self.height / self.width / 2))

    def focal_px(self, width: int) -> float:
        return width / 2.0 / math.tan(math.radians(self.hfov_deg) / 2.0)

    def visuals(self) -> dict:
        from .robots import Visual
        if not self.drawn:
            return {}
        w, h, d = (v / 1000.0 for v in self.body_mm)
        dark = ("plastic", (0.03, 0.03, 0.035), 0.35)
        eyes = [Visual("cylinder", (0.006, 0.004), Transform((-0.003, y, 0.0), (0.0, 0.0, 90.0)), ("plastic", (0.01, 0.01, 0.015), 0.1))
                for y in (-0.375 * w, 0.0, 0.375 * w)]
        return {"depth": [Visual("box", (d, w, h), Transform((-d / 2.0 - 0.006, 0.0, 0.0)), dark), *eyes]}

    def request(self, world, actor, spp=None, **options) -> dict:
        pose = actor.link_matrix("depth")
        w, h = self.image_size()
        return {"views": [_depth_view(world, pose, w, h, self.hfov_deg)], "time": world.time, "pose": optical_pose(pose)}

    def read(self, world, actor, request, outs) -> Reading:
        z = np.array(outs[0]["depth"], dtype=np.float64)
        w = z.shape[1]
        if self.baseline_m > 0.0 and self.disparity_noise_px > 0.0:
            # the noise of the sensor's own pixels: a rendered pixel stands for one of them
            sigma = z ** 2 * self.disparity_noise_px / (self.focal_px(self.width) * self.baseline_m)
            z = z + _rng(actor, request).normal(0.0, 1.0, z.shape) * sigma
        ok = (z >= self.range_m[0]) & (z <= self.range_m[1]) & (np.array(outs[0]["depth"]) > 0.0)
        z = np.where(ok, z, 0.0).astype(np.float32)
        lo, hi = math.log(max(self.range_m[0], 0.05)), math.log(self.range_m[1])
        picture = _ramp((np.log(np.maximum(z, 1e-3)) - lo) / (hi - lo))
        picture[~ok] = 0
        f = self.focal_px(w)
        return Reading(actor.name, self.modality, request["time"], request["pose"],
                       {"depth": z, "focal_px": f, "valid": ok}, picture,
                       {"model": self.model, "size": f"{w}x{z.shape[0]}", "range": f"{self.range_m[0]:g}-{self.range_m[1]:g} m",
                        "valid": f"{100 * float(ok.mean()):.0f}%"})


@dataclass
class Lidar(Sensor):
    """A spinning LiDAR: ``samples`` directions a turn at each of ``elevations_deg`` (one, 0: a 2D scanner). ``noise_m``
    and ``noise_share`` (of the distance) are its range error's standard deviation. Links: ``lidar`` (x forward,
    z up: the scan plane). ``data``: ``ranges`` (elevations x samples, 0: no return), ``azimuth_deg`` (counter-clockwise
    from x), ``points`` (N x 3, the lidar's frame). A whole turn is taken at one moment: a moving robot's scan is not
    sheared."""
    modality = "lidar"
    lit = False
    samples: int = 360
    elevations_deg: tuple = (0.0,)
    range_m: tuple = (0.15, 12.0)
    noise_m: float = 0.0
    noise_share: float = 0.0
    resolution_px: int = 512                 # of each of the four quadrants it is rendered as
    body_mm: tuple = (70.0, 41.0)            # diameter, height
    drawn: bool = True
    model: str = "LiDAR"

    def link_frames(self, state) -> dict:
        return {"lidar": np.eye(4)}

    def visuals(self) -> dict:
        from .robots import Visual
        if not self.drawn:
            return {}
        d, h = (v / 1000.0 for v in self.body_mm)
        # under the scan plane, so that it does not stand in its own light
        return {"lidar": [Visual("cylinder", (d / 2.0, h), Transform((0.0, 0.0, -h / 2.0 - 0.006), (90.0, 0.0, 0.0)), ("plastic", (0.03, 0.03, 0.035), 0.3))]}

    def _rows(self) -> tuple[int, float]:
        """(image rows, tan of the largest elevation the image must hold at a quadrant's edge)."""
        top = max(abs(float(e)) for e in self.elevations_deg)
        t = math.tan(math.radians(min(top, 80.0)))               # at the quadrant's axis; its edge needs no more height
        rows = 2 * max(8, math.ceil(t * math.sqrt(2.0) * self.resolution_px / 2.0) + 2)
        return min(rows, 2 * self.resolution_px), t

    def request(self, world, actor, spp=None, **options) -> dict:
        pose = actor.link_matrix("lidar")
        rows, _ = self._rows()
        views = []
        for q in range(4):
            turn = Transform((0.0, 0.0, 0.0), (0.0, 0.0, 90.0 * q)).matrix()
            views.append(_depth_view(world, pose @ turn, self.resolution_px, rows, 90.0))
        return {"views": views, "time": world.time, "pose": pose}

    def read(self, world, actor, request, outs) -> Reading:
        az = np.arange(self.samples) * (360.0 / self.samples)
        n_px = self.resolution_px
        ranges = np.zeros((len(self.elevations_deg), self.samples))
        for i, e in enumerate(self.elevations_deg):
            te = math.tan(math.radians(float(e)))
            for q in range(4):
                rel = (az - 90.0 * q + 180.0) % 360.0 - 180.0
                sel = np.nonzero((rel >= -45.0) & (rel < 45.0))[0]
                z = np.asarray(outs[q]["depth"], dtype=np.float64)
                r = np.radians(rel[sel])
                # a direction's place in the quadrant's image: left is +y, up is +z
                u = (1.0 - np.tan(r)) * 0.5 * n_px - 0.5
                v = z.shape[0] / 2.0 - te / np.cos(r) * 0.5 * n_px - 0.5
                col = np.clip(np.rint(u).astype(int), 0, n_px - 1)
                row = np.clip(np.rint(v).astype(int), 0, z.shape[0] - 1)
                d = z[row, col]
                # depth along the quadrant's axis to distance along the ray the pixel stands for
                ray = np.sqrt(1.0 + ((2 * (col + 0.5) / n_px - 1.0)) ** 2 + ((z.shape[0] - 2 * (row + 0.5)) / n_px) ** 2)
                ranges[i, sel] = d * ray
        hit = ranges > 0.0
        if self.noise_m > 0.0 or self.noise_share > 0.0:
            rng = _rng(actor, request)
            ranges = ranges + rng.normal(0.0, 1.0, ranges.shape) * np.hypot(self.noise_m, self.noise_share * ranges)
        ok = hit & (ranges >= self.range_m[0]) & (ranges <= self.range_m[1])
        ranges = np.where(ok, ranges, 0.0)
        a, el = np.radians(az)[None], np.radians(np.asarray(self.elevations_deg, dtype=np.float64))[:, None]
        xyz = np.stack([ranges * np.cos(el) * np.cos(a), ranges * np.cos(el) * np.sin(a), ranges * np.sin(el) * np.ones_like(a)], -1)
        points = xyz[ok]
        return Reading(actor.name, self.modality, request["time"], request["pose"],
                       {"ranges": ranges.astype(np.float32), "azimuth_deg": az, "points": points.astype(np.float32)}, self._picture(points),
                       {"model": self.model, "samples": f"{self.samples} x {len(self.elevations_deg)}",
                        "range": f"{self.range_m[0]:g}-{self.range_m[1]:g} m", "returns": f"{100 * float(ok.mean()):.0f}%"})

    def _picture(self, points: np.ndarray, side: int = 480) -> np.ndarray:
        """The scan from above, forward up, the farthest return near the edge; a ring every metre."""
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (side, side), (8, 11, 13))
        d = ImageDraw.Draw(img)
        far = max(1.0, float(np.hypot(points[:, 0], points[:, 1]).max()) if len(points) else 1.0)
        k = (side / 2 - 12) / far
        for r in range(1, int(far) + 1):
            d.ellipse((side / 2 - r * k, side / 2 - r * k, side / 2 + r * k, side / 2 + r * k), outline=(32, 41, 46))
        for x, y, _ in points:
            px, py = side / 2 - y * k, side / 2 - x * k
            c = tuple(int(v) for v in _ramp(np.array([math.hypot(x, y) / far]))[0])
            d.rectangle((px - 1.5, py - 1.5, px + 1.5, py + 1.5), fill=c)
        d.polygon([(side / 2, side / 2 - 9), (side / 2 - 6, side / 2 + 6), (side / 2 + 6, side / 2 + 6)], fill=(63, 201, 212))
        return np.asarray(img)


# --- motion and change: an IMU, an event camera ---------------------------------------------------------------------
G = 9.80665   # standard gravity, m/s^2, along the world's -z


def _seed(actor, what: str) -> int:
    """A sensor's own draw (a turn-on bias, a threshold pattern): the same for the same actor, after a reset too."""
    return zlib.crc32(f"{actor.name}/{what}".encode())


from .motion import between as _between   # the pose a share of the way between two (hw.motion)


@dataclass
class ImuState:
    """An IMU's state between readings: ``track`` (its link's last poses, ``(time, 4x4)`` at distinct times),
    ``bias_accel`` / ``bias_gyro`` (the biases now: the turn-on bias and the random walk since; None before the first
    reading) at ``bias_time``, ``history`` (the recent readings ``(t, accel, gyro)``, for the picture)."""
    track: list = field(default_factory=list)
    bias_accel: np.ndarray | None = None
    bias_gyro: np.ndarray | None = None
    bias_time: float = 0.0
    history: list = field(default_factory=list)
    series_end: float | None = None       # the time of the last sample read_log gave (the next starts one sample later)


@dataclass
class Imu(Sensor):
    """An inertial measurement unit: the specific force (acceleration less gravity, m/s^2) and the angular rate (rad/s)
    of the link it is on, both in its own frame (link ``imu``: x forward, y left, z up as mounted), one sample of its
    output at ``rate_hz`` a reading. A level IMU at rest reads (0, 0, +9.81).

    The motion is the link's world pose over world time (finite differences of its last three poses at distinct
    times: the drive's tilt on rough ground, slip and turns are in it); before there are three, the link is taken as at
    rest. The world moves its robots at its tick (20 Hz in the viewer): what shakes faster is not in the poses, so
    not in the readings either; a drive played again with the world's time held (robot_record, robot_dataset) reads
    gravity and no turn. The noise is the continuous model of IEEE 952 and Kalibr: white noise of density
    ``*_noise`` (a sample's standard deviation is density * sqrt(rate_hz)), a bias that walks (``*_walk``: its standard
    deviation grows as sqrt of the world time between readings), a turn-on bias drawn once per sensor (``*_bias``:
    the standard deviation of each axis), then the range (``*_range``, 0: none) and the converter's step (``*_lsb``,
    0: none). The biases are the actor's state (``state.bias_accel``, ``state.bias_gyro``): they drift across readings.
    Not modelled: scale factors, misalignment, g-sensitivity of the gyroscope, temperature, the filter's delay."""
    modality = "imu"
    lit = False
    rate_hz: float = 100.0
    accel_noise: float = 0.0     # m/s^2/sqrt(Hz)
    gyro_noise: float = 0.0      # rad/s/sqrt(Hz)
    accel_walk: float = 0.0      # m/s^3/sqrt(Hz)
    gyro_walk: float = 0.0       # rad/s^2/sqrt(Hz)
    accel_bias: float = 0.0      # m/s^2
    gyro_bias: float = 0.0       # rad/s
    accel_range: float = 0.0     # m/s^2
    gyro_range: float = 0.0      # rad/s
    accel_lsb: float = 0.0       # m/s^2
    gyro_lsb: float = 0.0        # rad/s
    max_gap_s: float = 0.25      # poses farther apart make no derivative: an IMU not read for a while starts at rest
    body_mm: tuple = (25.0, 20.0, 3.0)   # a breakout board (drawn only when ``drawn``: an IMU is usually inside something)
    drawn: bool = False
    model: str = "IMU"
    note: str = ""

    HISTORY_S = 5.0   # seconds of readings the picture shows

    def __post_init__(self):
        if not self.rate_hz > 0.0:
            raise ValueError("an IMU's rate_hz is its output data rate (its noise per sample follows from it): > 0")

    def make_state(self):
        return ImuState()

    def link_frames(self, state) -> dict:
        return {"imu": np.eye(4)}

    def visuals(self) -> dict:
        from .robots import Visual
        if not self.drawn:
            return {}
        w, d, h = (v / 1000.0 for v in self.body_mm)
        return {"imu": [Visual("box", (w, d, h), Transform((0.0, 0.0, -h / 2.0)), ("plastic", (0.05, 0.25, 0.12), 0.4))]}

    def request(self, world, actor, spp=None, **options) -> dict:
        """Nothing to render: the link's pose now joins its track."""
        t, m = float(world.time), np.array(actor.link_matrix("imu"), dtype=np.float64)
        track = actor.state.track
        if track and t < track[-1][0] - 1e-9:   # time went back (a drive played again): from here on
            track.clear()
        if track and t <= track[-1][0] + 1e-9:
            track[-1] = (t, m)
        else:
            track.append((t, m))
        cut = len(track) - 1
        while cut > 0 and track[cut][0] - track[cut - 1][0] <= self.max_gap_s:
            cut -= 1
        del track[:max(cut, len(track) - 3)]
        return {"views": [], "time": t, "pose": m, "track": [(a, b.copy()) for a, b in track]}

    @staticmethod
    def motion(track: list) -> tuple[np.ndarray, np.ndarray]:
        """(specific force, angular rate) in the frame of the last pose of ``track``: the acceleration is the second
        difference of the last three positions (at uneven times), the rate the turn between the last two."""
        t2, m2 = track[-1]
        r2 = m2[:3, :3]
        accel, gyro = np.zeros(3), np.zeros(3)
        if len(track) >= 2:
            from scipy.spatial.transform import Rotation
            t1, m1 = track[-2]
            gyro = Rotation.from_matrix(m1[:3, :3].T @ r2).as_rotvec() / (t2 - t1)
            if len(track) >= 3:
                t0, m0 = track[-3]
                p0, p1, p2 = m0[:3, 3], m1[:3, 3], m2[:3, 3]
                accel = 2.0 * ((p2 - p1) / (t2 - t1) - (p1 - p0) / (t1 - t0)) / (t2 - t0)
        return r2.T @ (accel + np.array([0.0, 0.0, G])), gyro

    @staticmethod
    def _digital(x: np.ndarray, full: float, lsb: float) -> np.ndarray:
        if full > 0.0:
            x = np.clip(x, -full, full)
        if lsb > 0.0:
            x = np.rint(x / lsb) * lsb
        return x

    def read(self, world, actor, request, outs) -> Reading:
        st, t = actor.state, float(request["time"])
        f_true, w_true = self.motion(request["track"])
        if st.bias_accel is None:   # the turn-on bias: once per sensor
            first = np.random.default_rng(_seed(actor, "bias"))
            # the datasheet's offsets as one standard deviation, cut at two: an offset far beyond the maker's figure is a
            # part that would have been rejected (the default name drew 3.6 sd on one axis)
            st.bias_accel = np.clip(first.normal(0.0, 1.0, 3), -2.0, 2.0) * self.accel_bias
            st.bias_gyro, st.bias_time = np.clip(first.normal(0.0, 1.0, 3), -2.0, 2.0) * self.gyro_bias, t
        step = t - st.bias_time
        if step > 0.0:              # the random walk since the last reading
            walk = np.random.default_rng(_seed(actor, f"walk/{t:.4f}"))
            st.bias_accel = st.bias_accel + self.accel_walk * math.sqrt(step) * walk.standard_normal(3)
            st.bias_gyro = st.bias_gyro + self.gyro_walk * math.sqrt(step) * walk.standard_normal(3)
        st.bias_time = t
        rng, root = _rng(actor, request), math.sqrt(self.rate_hz)
        accel = self._digital(f_true + st.bias_accel + self.accel_noise * root * rng.standard_normal(3), self.accel_range, self.accel_lsb)
        gyro = self._digital(w_true + st.bias_gyro + self.gyro_noise * root * rng.standard_normal(3), self.gyro_range, self.gyro_lsb)
        st.history = [h for h in st.history if t - self.HISTORY_S <= h[0] < t] + [(t, accel.copy(), gyro.copy())]
        return Reading(actor.name, self.modality, t, request["pose"],
                       {"accel": accel, "gyro": gyro, "t": t, "bias_accel": st.bias_accel.copy(), "bias_gyro": st.bias_gyro.copy(),
                        "accel_true": f_true, "gyro_true": w_true}, self._picture(st.history),
                       {"model": self.model, "rate": f"{self.rate_hz:g} Hz",
                        "accel": " ".join(f"{v:+.2f}" for v in accel) + " m/s²",
                        "gyro": " ".join(f"{v:+.1f}" for v in np.degrees(gyro)) + " °/s"})

    def read_series(self, actor, times, poses, t0: float | None = None, t1: float | None = None) -> dict:
        """The readings a recording's poses hold, one every 1 / ``rate_hz`` s from ``t0`` to ``t1`` (default: the poses' span):
        ``poses`` (K x 4x4, this IMU's frame in the world) at ``times`` through hw.imu_spline (a spline, not the last three
        poses: what ``read`` does, which stays as it is). The same noise model per sample (white, a bias that walks, the
        turn-on bias, range, step) and the actor's biases carry on from, and are left at, the last sample. Returns ``t``,
        ``accel``, ``gyro`` (N x 3), ``accel_true``, ``gyro_true`` and the biases then."""
        from .imu_spline import imu_from_poses
        times = np.asarray(times, np.float64)
        t0, t1 = float(times[0] if t0 is None else t0), float(times[-1] if t1 is None else t1)
        t = t0 + np.arange(int(math.floor((t1 - t0) * self.rate_hz + 1e-9)) + 1) / self.rate_hz
        f_true, w_true = imu_from_poses(times, poses, t)
        st, dt, n = actor.state, 1.0 / self.rate_hz, len(t)
        if st.bias_accel is None:   # the turn-on bias: once per sensor (as read)
            first = np.random.default_rng(_seed(actor, "bias"))
            st.bias_accel = np.clip(first.normal(0.0, 1.0, 3), -2.0, 2.0) * self.accel_bias
            st.bias_gyro, st.bias_time = np.clip(first.normal(0.0, 1.0, 3), -2.0, 2.0) * self.gyro_bias, float(t[0])
        rng = np.random.default_rng(_seed(actor, f"series/{t0:.4f}/{t1:.4f}"))
        walk_a = self.accel_walk * math.sqrt(dt) * rng.standard_normal((n, 3))
        walk_g = self.gyro_walk * math.sqrt(dt) * rng.standard_normal((n, 3))
        walk_a[0] = walk_g[0] = 0.0   # the first sample is at the biases as they are
        ba, bg = st.bias_accel + np.cumsum(walk_a, 0), st.bias_gyro + np.cumsum(walk_g, 0)
        root = math.sqrt(self.rate_hz)
        accel = self._digital(f_true + ba + self.accel_noise * root * rng.standard_normal((n, 3)), self.accel_range, self.accel_lsb)
        gyro = self._digital(w_true + bg + self.gyro_noise * root * rng.standard_normal((n, 3)), self.gyro_range, self.gyro_lsb)
        st.bias_accel, st.bias_gyro, st.bias_time = ba[-1].copy(), bg[-1].copy(), float(t[-1])
        return {"t": t, "accel": accel, "gyro": gyro, "accel_true": f_true, "gyro_true": w_true,
                "bias_accel": ba, "bias_gyro": bg}

    def read_log(self, world, actor) -> dict | None:
        """The readings since the last call, from the world's pose log of this IMU (``world.log_poses(actor)``: the drive's own
        substeps when it gives them): ``read_series`` at ``rate_hz`` over the logged span, leaving the last two logged samples
        for the next call (a spline's end is the least sure part). None until a sample's worth of new log is there."""
        times, poses = world.pose_log(actor)
        if len(times) < 4:
            return None
        st, step = actor.state, 1.0 / self.rate_hz
        t0 = float(times[0]) if st.series_end is None else st.series_end + step
        t1 = float(times[-3])
        if t1 - t0 < step:
            return None
        out = self.read_series(actor, times, poses, t0, t1)
        st.series_end = float(out["t"][-1])
        return out

    def snapshot(self, state):
        return copy.deepcopy(state)

    def restore(self, state, snap) -> None:
        state.__dict__.update(copy.deepcopy(snap).__dict__)

    def _picture(self, history: list, width: int = 480, height: int = 270) -> np.ndarray:
        """The last HISTORY_S seconds as two strips: specific force (m/s^2) above, angular rate (degrees/s) below; x
        red, y green, z blue; each strip's scale is its largest value."""
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (width, height), (8, 11, 13))
        d = ImageDraw.Draw(img)
        now = history[-1][0] if history else 0.0
        ts = np.array([h[0] for h in history])
        x = (width - 1) - (now - ts) / self.HISTORY_S * (width - 1)
        for k, (name, unit, values) in enumerate((("accel", "m/s^2", np.array([h[1] for h in history]).reshape(-1, 3)),     # PIL's own font:
                                                  ("gyro", "deg/s", np.degrees(np.array([h[2] for h in history]).reshape(-1, 3))))):   # ASCII
            top, bottom = k * height / 2 + 16, (k + 1) * height / 2 - 4
            mid, span = (top + bottom) / 2.0, max(1.0, float(np.abs(values).max()) if len(values) else 1.0) * 1.1
            d.line([(0, mid), (width, mid)], fill=(32, 41, 46))
            for axis, color in enumerate(((230, 85, 70), (95, 200, 110), (85, 145, 240))):
                y = mid - values[:, axis] / span * (bottom - top) / 2.0
                if len(y) >= 2:
                    d.line(list(zip(x.tolist(), y.tolist())), fill=color, width=1)
            d.text((4, top - 14), f"{name}  ±{span:.3g} {unit}", fill=(160, 170, 175))
        return np.asarray(img)


def BoschBMI270(**kw) -> Imu:
    """Bosch BMI270: the IMU of the OAK-D Pro on the TurtleBot 4. Luxonis' product page names a BNO086, its spec sheet
    a BNO085, and says most of the cameras made from Q2 2021 to Q2 2023 carry a BMI270 instead (supply)
    (https://docs.luxonis.com/hardware/products/OAK-D%20Pro,
    https://cdn.shopify.com/s/files/1/0630/8950/8583/files/OAK-D-PRO_Spec_Sheet.pdf); the BNO08x's datasheets publish
    no raw noise densities, the BMI270's does.

    From its datasheet (BST-BMI270-DS000-08, rev 1.6,
    https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bmi270-ds000.pdf): accelerometer
    noise 0.16 mg/sqrt(Hz) (normal mode, +-8 g), gyroscope 0.007 dps/sqrt(Hz) (performance mode; 0.010 in normal
    mode), zero-g offset +-20 mg and zero-rate offset +-0.5 dps (soldered, over its life), 16 bits. Assumptions: the
    gyroscope in performance mode (the mode DepthAI sets is not published); the offsets' typical values taken as one
    standard deviation; the ranges (+-8 g, +-2000 dps: the datasheet's noise conditions; DepthAI's setting is not
    published) and so the steps; 100 Hz (DepthAI offers 25 to 250 Hz,
    https://docs.luxonis.com/hardware/platform/sensors/imu/bmi270); the bias random walks, which Bosch does not publish:
    a stand-in, VINS-Mono's values for the EuRoC dataset's IMU (an ADIS16448; acc_w 4e-5, gyr_w 2e-6,
    https://github.com/HKUST-Aerial-Robotics/VINS-Mono/blob/master/config/euroc/euroc_config.yaml)."""
    dps = math.radians(1.0)
    numbers = dict(rate_hz=100.0, accel_noise=160e-6 * G, gyro_noise=0.007 * dps, accel_walk=4e-5, gyro_walk=2e-6,
                   accel_bias=20e-3 * G, gyro_bias=0.5 * dps, accel_range=8.0 * G, gyro_range=2000.0 * dps,
                   accel_lsb=8.0 * G / 32768.0, gyro_lsb=2000.0 * dps / 32768.0, model="Bosch BMI270",
                   note="noise densities and offsets from the datasheet; ranges, rate and bias random walks are assumptions")
    return Imu(**{**numbers, **kw})


@dataclass
class WheelEncoders(Sensor):
    """The robot's own wheel odometry, as its chassis reports it (hw.drive.WheeledDrive.encoder_report), on any link of
    the robot (part type ``wheel_encoders``); it renders nothing. A reading's data, per wheel in the drive's order
    (``wheels``): ``travel_m`` (what its turning adds up to since spawn: its true rotation times its radius, slip or
    not), ``steer_deg`` (the steering encoders), ``rpm``, ``speed``; ``reported_wz`` (rad/s: the robot's own angular
    velocity, its Imperfection's reporting gain in it) and ``reported_yaw_deg`` (its integral); and per step, from rest
    to rest, what the VLN team computed from the real robot's logs (``last_step``, ``step_now``): each wheel's travel,
    ``distance_m``, ``ratio`` (right over left) and ``yaw_deg`` (odometric: (right - left) / track). The counts are
    ideal: no encoder resolution, no dropped messages."""
    modality = "odometry"
    lit = False
    rate_hz: float = 20.0
    model: str = "wheel encoders"

    def link_frames(self, state) -> dict:
        return {"encoders": np.eye(4)}

    @staticmethod
    def base(actor: Actor) -> Actor:
        """The robot it reports: the root of what it is attached to."""
        while actor.parent is not None:
            actor = actor.parent
        return actor

    def request(self, world, actor, spp=None, **options) -> dict:
        return {"views": [], "time": float(world.time), "pose": np.array(actor.link_matrix("encoders"), dtype=np.float64)}

    def read(self, world, actor, request, outs) -> Reading:
        base = self.base(actor)
        report = base.spec.encoder_report(base.state) if hasattr(base.spec, "encoder_report") else {}
        if not report:
            raise ValueError(f"{actor.name}: {base.name} has no wheel encoders (its base is not a wheeled drive)")
        data = {k: (np.asarray(v, dtype=np.float64) if k in ("travel_m", "steer_deg", "rpm", "speed") else v) for k, v in report.items()}
        last = report["last_step"]
        info = {"model": self.model, "steps": str(report["steps"]),
                "travel": " ".join(f"{v * 1000:+.0f}" for v in report["travel_m"]) + " mm",
                "steer": " ".join(f"{v:+.1f}" for v in report["steer_deg"]) + " °",
                "reported yaw": f"{report['reported_yaw_deg']:+.2f} °"}
        if last is not None:
            info["last step"] = (f"{last['distance_m'] * 1000:+.0f} mm, ratio {last['ratio']:.3f}, yaw {last['yaw_deg']:+.2f} °"
                                 if last["ratio"] is not None else f"{last['distance_m'] * 1000:+.0f} mm")
        return Reading(actor.name, self.modality, request["time"], request["pose"], data, self._picture(info), info)

    @staticmethod
    def _picture(info: dict, width: int = 480, height: int = 160) -> np.ndarray:
        """The reading's lines as text (PIL's own font: ASCII)."""
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (width, height), (8, 11, 13))
        d = ImageDraw.Draw(img)
        for i, (k, v) in enumerate(info.items()):
            d.text((8, 8 + 20 * i), f"{k}: {v}".replace("°", "deg"), fill=(190, 200, 205))
        return np.asarray(img)


@dataclass
class EventCameraState:
    """An event camera's state between readings: ``track`` (``(time, 4x4)`` of its last request: where the next one's
    views start from), ``pixels`` (hw.events.EventState: the reference levels, the last events, the thresholds) and
    ``kept`` (reprojecting: the last reading's image, its depth and its pose, ``(H x W, H x W, 4x4 camera_to_world)``;
    the next interval starts from it)."""
    track: tuple | None = None
    pixels: object = None
    kept: tuple | None = None


@dataclass
class EventCamera(Sensor):
    """An event camera (DVS): each pixel reports when the log of its light has changed by a threshold since its last
    report (hw.events). Between its last reading and this one it sees the camera at K poses along the way (the turn
    by slerp, the position straight; K as many as the apparent motion is long in pixels over ``subframe_px``, at a
    surface 2 m away, a power of two up to ``max_subframes``) and runs the pixels over them from the last reading's
    image. A pinhole of ``hfov_deg`` (no distortion), ``render_scale`` of the sensor's pixels. Link ``camera`` (x along
    the axis), ``optical``.

    ``subframes``: how the K images are made. ``"reproject"`` (default): one view is rendered, at the pose now, with its
    depth; the images along the way are it and the last reading's image moved pixel by pixel to their poses
    (hw.events.reproject), so the render's noise stays on the surfaces and makes no events of its own. The last
    reading's image is carried into this one's (``history`` of it, where both see the same surface and differ by less
    than ``change`` in log): a new render is a new draw of the noise, and the step from one draw to the next would be
    events. The cost: a change of light under ``change`` is followed over a few readings, and what the warp does not
    know moves with the surfaces within an interval (reflections, the robot's bodies: drawn where they are at its end).
    ``"render"``: the K views are rendered, one request of consecutive views of one size and samples (the server
    renders them in one call); each is a new draw of the noise where the image moved, and the noise makes events
    (PH64, a still camera whose noise is drawn anew 8 times a 0.05 s reading, as a turning one's is: 44 Hz a pixel at
    16 spp; drawn anew once a reading and reprojected, at 64 spp: 1.1 Hz).

    ``spp`` (None: 64 reprojecting, 16 rendering K views), ``denoise`` and the seed are the sensor's own (a viewer's
    samples do not apply): every view of it renders with one seed, so a still scene renders the same and makes no
    event (if the server's render, denoiser included, is the same for the same seed: checked on the render server
    with PH64). The world's time must move between readings: a drive played again with the time held (robot_record,
    robot_dataset) makes none. ``lit`` is False on purpose: it is never accumulated at rest (passes of other seeds, as
    a camera's clean picture is made, would be changes, and events). A reading's data: ``events`` (a structured array:
    t float64 s, x, y uint16, p int8 +-1; time sorted, from ``t0`` to ``t1`` plus the pixel's latency), ``count_on``,
    ``count_off``; its picture the interval's events on white, ON red, OFF blue. The first reading (and one after more
    than ``max_gap_s``) only sets the reference. Not modelled: the lens's distortion and blur, flicker."""
    modality = "events"
    lit = False             # (compatibility: what follows says what the viewer does with it)
    accumulates = False     # passes of other seeds at rest would be changes, and events
    denoisable = True       # its own renders are denoised (its ``denoise``), never a viewer's passes
    pool = "light"
    width: int = 1280
    height: int = 720
    hfov_deg: float = 41.4
    render_scale: float = 0.25
    pixel: event_pixels.EventSpec = event_pixels.IMX636
    subframes: str = "reproject"
    spp: int | None = None
    denoise: bool = True
    history: float = 0.5
    change: float = 0.5
    max_subframes: int = 8
    subframe_px: float = 1.5
    max_gap_s: float = 2.0                   # readings farther apart: the reference starts again (a viewer's frames come at 1 to 5 a second)
    body_mm: tuple = (30.0, 30.0, 36.0)      # width, height, length of the housing (drawn behind the lens)
    lens_mm: tuple = (30.0, 30.0)            # diameter, length of the lens (an estimate)
    drawn: bool = True
    model: str = "event camera"

    def make_state(self):
        return EventCameraState()

    def link_frames(self, state) -> dict:
        from .transform import BODY_TO_OPTICAL
        return {"camera": np.eye(4), "optical": BODY_TO_OPTICAL.copy()}

    def image_size(self) -> tuple[int, int]:
        w = max(16, 2 * round(self.width * self.render_scale / 2))
        return w, max(16, 2 * round(w * self.height / self.width / 2))

    def focal_px(self, width: int) -> float:
        return width / 2.0 / math.tan(math.radians(self.hfov_deg) / 2.0)

    def visuals(self) -> dict:
        from .robots import Visual
        if not self.drawn:
            return {}
        d, length = (v / 1000.0 for v in self.lens_mm)
        w, h, body = (v / 1000.0 for v in self.body_mm)
        black, grey = ("plastic", (0.02, 0.02, 0.02), 0.3), ("metal", (0.25, 0.25, 0.27), 0.35)
        return {"camera": [
            Visual("cylinder", (d / 2.0, length), Transform((-0.002 - length / 2.0, 0.0, 0.0), (0.0, 0.0, 90.0)), black),
            Visual("box", (body, w, h), Transform((-0.002 - length - body / 2.0, 0.0, 0.0)), grey)]}

    def __post_init__(self):
        if self.subframes not in ("reproject", "render"):
            raise ValueError(f'an event camera\'s subframes are "reproject" or "render", not {self.subframes!r}')

    def steps(self, m0: np.ndarray, m1: np.ndarray, width: int) -> int:
        """How many images from ``m0`` to ``m1``: the apparent motion in pixels (the turn, and the move at a surface 2 m
        away) over ``subframe_px``, rounded up to a power of two (1, 2, 4, 8 ...), at most ``max_subframes``."""
        from . import motion
        turn, move = motion.turn_and_move(m0, m1)
        return motion.steps(motion.blur_px(self.focal_px(width), turn, move), self.subframe_px, self.max_subframes)

    @property
    def samples(self) -> int:
        """Samples a pixel of each rendered view: ``spp``, or 64 reprojecting (one view a reading), 16 rendering K."""
        return int(self.spp) if self.spp else (64 if self.subframes == "reproject" else 16)

    def request(self, world, actor, spp=None, **options) -> dict:
        st = actor.state
        m1, t1 = np.array(actor.link_matrix("camera"), dtype=np.float64), float(world.time)
        w, h = self.image_size()
        poses, times, k = [m1], [t1], 1
        if st.track is not None and 0.0 < t1 - st.track[0] <= self.max_gap_s:
            t0, m0 = st.track
            k = self.steps(m0, m1, w)
            poses = [_between(m0, m1, (j + 1) / k) for j in range(k)]
            times = [t0 + (t1 - t0) * (j + 1) / k for j in range(k)]
        # the pose this reading ends at becomes the next one's start when the reading is read (read), not here: a request
        # a viewer then drops (its look changed) must not move the start to a pose nothing was rendered at
        view = world.scene_view(m1, w, h, self.hfov_deg, **{**options, "seed": _seed(actor, "render") % 1000003,
                                                            "spp": self.samples, "denoise": bool(self.denoise), "preview": False})
        request = {"times": times, "time": t1, "pose": optical_pose(m1), "track": (t1, m1)}
        if self.subframes == "render":
            return {"views": [dict(view, camera_to_world=camera_to_world(m)) for m in poses], **request}
        # one view now, with its depth; the images along the way are warped from it (read)
        return {"views": [dict(view, camera_to_world=camera_to_world(m1), depth=True)],
                "warp": [camera_to_world(m) for m in poses], "shares": [(j + 1) / k for j in range(k)], **request}

    @staticmethod
    def luminance(out: dict) -> np.ndarray:
        """A render's linear luminance (H x W): of ``s0`` (polarized) or ``radiance``."""
        from ..stokes import LUMA
        image = np.asarray(out["s0"] if "s0" in out else out["radiance"], dtype=np.float64)
        return np.maximum(image[..., :3] @ LUMA.astype(np.float64), 0.0)

    def read(self, world, actor, request, outs) -> Reading:
        st, t1 = actor.state, float(request["time"])
        if "track" in request:
            st.track = request["track"]
        light = [self.luminance(o) for o in outs]
        px = st.pixels
        fresh = px is None or px.shape != light[-1].shape or t1 - px.time > self.max_gap_s or t1 < px.time - 1e-9
        if "warp" in request:   # one render: the images along the way by reprojection
            depth, pose = np.asarray(outs[-1]["depth"], dtype=np.float64), request["warp"][-1]
            before = None if fresh or st.kept is None or st.kept[0].shape != light[-1].shape else st.kept
            light, kept = event_pixels.reproject(before, (light[-1], depth, pose), request["warp"], request["shares"], self.hfov_deg,
                                                 self.history, change=self.change, eps=self.pixel.eps)
            st.kept = (kept, depth, pose)
        if fresh:
            st.pixels = event_pixels.start(light[-1], request["times"][-1], self.pixel, _seed(actor, "pixels"))
            ev, t0 = np.zeros(0, event_pixels.EVENT), t1
        else:
            t0 = min(px.time, t1)
            ev, st.pixels = event_pixels.emulate(light, request["times"], px, self.pixel, _rng(actor, request))
        h, w = light[-1].shape
        on = int((ev["p"] > 0).sum())
        rate = f"{len(ev) / (t1 - t0) / 1e6:.3f} Mev/s" if t1 > t0 else "-"
        return Reading(actor.name, self.modality, t1, request["pose"],
                       {"events": ev, "t0": t0, "t1": t1, "count_on": on, "count_off": len(ev) - on, "width": w, "height": h},
                       event_pixels.picture(ev, w, h),
                       {"model": self.model, "size": f"{w}x{h}", "events": f"{len(ev)} (ON {on}, OFF {len(ev) - on})", "rate": rate,
                        "views": f"{len(outs)}, {len(light)} reprojected" if "warp" in request else str(len(outs))})

    def snapshot(self, state):
        return copy.deepcopy(state)

    def restore(self, state, snap) -> None:
        state.__dict__.update(copy.deepcopy(snap).__dict__)


def PropheseeEVK4(**kw) -> EventCamera:
    """Prophesee EVK4 HD (Sony IMX636: 1280 x 720, 4.86 um pixels) with its 8 mm lens (H-FOV 41.4 degrees), housing 30 x
    30 x 36 mm: its camera manual (rev 1.1,
    https://prophesee.ai/wp-content/uploads/2023/01/EVK4-HD-Prophesee-Evaluation-Kit-Camera-Manual-1.1.pdf). The pixel:
    hw.events.IMX636 (its published and assumed numbers there)."""
    return EventCamera(**{**dict(width=1280, height=720, hfov_deg=41.4, pixel=event_pixels.IMX636, body_mm=(30.0, 30.0, 36.0),
                                 model="Prophesee EVK4 HD"), **kw})
