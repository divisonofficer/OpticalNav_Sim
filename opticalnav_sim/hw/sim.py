"""A World drawn by the render server: every actor with shapes is a body in the scene, every camera renders through its
lens.

    world = SimWorld(scene="blend_REF_CS02")
    robot = world.spawn(robots.RangerMini2(), at=world.on_floor(17.6, -11.4, yaw_deg=120.0))
    cam = world.spawn(cameras.LucidTDR054S(), attach_to=robot, link="top_plate", mount=Transform((0.2, 0.0, 0.15)))
    robot.spec.apply(robot.state, RangerControl("ackermann", 0.5, 10.0))
    world.tick()
    frame = world.render(cam)        # frame.s0 (H x W x 3), frame.image (uint8), frame.intrinsics, frame.pose
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..bodies import model_key, safe
from ..client import RenderClient
from . import motion, optics, sensor as sensor_model
from .actor import Actor, Spec, World
from .transform import Transform, camera_to_world, optical_pose, pose2d, to_mitsuba, yaw_from_heading


@dataclass
class Frame:
    """One camera image. ``s0``..``s3``: Stokes components, linear radiance, H x W x 3 (RGB), as the lens images them
    (distortion applied). ``image``: the server's 8-bit preview, resampled the same way. ``pose``: world pose of the
    optical frame. ``intrinsics``: of this image (its size, not the sensor's)."""
    time: float
    intrinsics: optics.Intrinsics
    pose: np.ndarray
    image: np.ndarray
    s0: np.ndarray
    s1: np.ndarray | None = None
    s2: np.ndarray | None = None
    s3: np.ndarray | None = None
    depth: np.ndarray | None = None
    timing: dict = field(default_factory=dict)


def _visual_dict(v) -> dict:
    origin = v.origin.matrix()
    if tuple(getattr(v, "scale", (1.0, 1.0, 1.0))) != (1.0, 1.0, 1.0):   # a mesh in other units than metres
        origin = origin @ np.diag([*v.scale, 1.0])
    return {"shape": v.shape, "size": list(v.size), "origin": origin.tolist(),
            "material": [v.material[0], list(v.material[1]), float(v.material[2])], **({"mesh": v.mesh} if v.mesh else {})}


def suppress_fireflies(images: list, size: int = 5, z: float = 3.0, floor: float = 0.2) -> tuple:
    """Single-pixel path-tracing outliers out of a render: a pixel of ``images[0]`` (the intensity) above its ``size`` x ``size``
    neighbourhood's median by more than ``z`` robust standard deviations (1.4826 x the median absolute deviation) and ``floor``
    (the lane's own units), none of its 8 neighbours above that level too, is taken for a firefly, and every image gets its
    neighbourhood's median there (the Stokes components of one pixel are replaced together). A bright feature two pixels wide
    or more, or a thin line, has bright neighbours and stays. The near-infrared lane's light comes by long indirect paths: at
    256 spp a few pixels in a thousand carry a sample 10-100 x the surface's level, 1 % of the lane's energy, white dots on a
    flat wall. Measured on BUNDANG r092 at night (256 spp, against 4 x 1024 spp) with the isolation test left out: 0.5 % of the
    pixels changed, the 9 x 9 block error 0.19 -> 0.025, the mean 1.5 % under the reference.
    Returns ``(filtered images, share of pixels replaced)``."""
    from numpy.lib.stride_tricks import sliding_window_view

    r = size // 2
    a0 = np.asarray(images[0], np.float32)
    padded = [np.pad(np.asarray(im, np.float32), r, mode="edge") for im in images]
    out = [np.array(im, np.float32) for im in images]
    changed = 0
    for y0 in range(0, a0.shape[0], 64):   # in bands of rows: the windows of a full-size frame would be 25 x the frame
        y1 = min(y0 + 64, a0.shape[0])
        win = sliding_window_view(padded[0][y0:y1 + 2 * r], (size, size)).reshape(y1 - y0, a0.shape[1], size * size)
        med = np.median(win, -1)
        mad = np.median(np.abs(win - med[..., None]), -1) * 1.4826
        thr = med + z * mad + floor
        hot = a0[y0:y1] > thr
        if hot.any():   # alone: no neighbour of the 3 x 3 is over the same level
            near = win.reshape(y1 - y0, a0.shape[1], size, size)[:, :, r - 1:r + 2, r - 1:r + 2].reshape(y1 - y0, a0.shape[1], 9)
            hot &= np.delete(near, 4, axis=-1).max(-1) <= thr
        if not hot.any():
            continue
        changed += int(hot.sum())
        for k, im in enumerate(padded):
            w = win if k == 0 else sliding_window_view(im[y0:y1 + 2 * r], (size, size)).reshape(y1 - y0, a0.shape[1], size * size)
            m = med if k == 0 else np.median(w, -1)
            out[k][y0:y1][hot] = m[hot]
    return out, changed / max(a0.size, 1)


def nir_as_stokes(out: dict, fireflies: bool = False) -> dict:
    """A render server answer's near-infrared lane as the Stokes images a camera reads (H x W x 3, the same in each
    channel): ``nir_s0`` .. ``nir_s3`` (polarized), or ``nir`` (S1 = S2 = S3 = 0). Raises when the view had no NIR.
    ``fireflies``: the lane's single-pixel outliers replaced first (suppress_fireflies)."""
    if "nir_s0" in out:
        keys = [f"nir_s{k}" for k in range(4) if f"nir_s{k}" in out]
        comps = [np.asarray(out[k], np.float32) for k in keys]
        if fireflies:
            comps, _ = suppress_fireflies(comps)
        return dict(out, **{f"s{k[-1]}": np.repeat(c[..., None], 3, axis=2) for k, c in zip(keys, comps)})
    if "nir" in out:
        nir = np.asarray(out["nir"], np.float32)
        if fireflies:
            nir = suppress_fireflies([nir])[0][0]
        s0 = np.repeat(nir[..., None], 3, axis=2)
        return dict(out, s0=s0, **{n: np.zeros_like(s0) for n in ("s1", "s2", "s3")})
    raise ValueError('a near-infrared camera needs its view rendered with "bands": "nir"')


class SimWorld(World):
    def __init__(self, url: str | None = None, scene: str = "", variant: str = "base", dt: float = 0.05, spp: int = 64,
                 client: RenderClient | None = None):
        super().__init__(dt=dt)
        self.client = client or RenderClient(url)
        self.scene, self.variant, self.spp = scene, variant, int(spp)
        self.seed = 0
        self._models: dict[int, tuple[str, dict]] = {}   # id(spec) -> (model name, descriptor)
        self._registered: set[int] = set()               # id(spec) of the models the server has
        self._plans: dict[tuple, optics.RenderPlan] = {}
        self.meta = self.client.meta(scene) if scene else {}
        # motion blur: a moving camera's frame is rendered at its poses while the shutter is open (shutter_path), its
        # exposure time the one its auto exposure set for this frame. Off: every frame a still instant, as before.
        self.motion_blur = True
        # a near-infrared camera's render without the lane's single-pixel path-tracing outliers (suppress_fireflies). False: as rendered.
        self.firefly_filter = True
        self._tracks: dict[str, list] = {}   # camera name -> its last two (time, camera matrix) at distinct times

    # --- the scene ------------------------------------------------------------------------------------------------
    def spawn_points(self) -> list[Transform]:
        """The scene's start poses, as camera poses (their height is a camera's, not the floor's: see on_floor)."""
        return [Transform(tuple(float(v) for v in s["position"]),
                          (0.0, 0.0, math.degrees(yaw_from_heading(math.radians(float(s.get("heading_deg", 0.0)))))))
                for s in self.meta.get("spawn") or []]

    def floor_height(self, x: float, y: float, from_z: float) -> float:
        """Height of the first surface under (x, y, from_z): one ray down, through the server's depth render."""
        down = Transform((float(x), float(y), float(from_z)), (0.0, 90.0, 0.0)).matrix()
        view = {"scan": self.scene, "variant": self.variant, "camera_to_world": camera_to_world(down), "width": 16,
                "height": 16, "hfov_deg": 2.0, "spp": 1, "seed": 0, "mode": "polar", "depth": True, "preview": False}
        bodies = self.bodies()
        if bodies:  # the same resident scene as the cameras' views (another would load), its bodies out of the ray's way
            away = np.eye(4)
            away[1, 3] = -1000.0
            view["bodies"] = [dict(b, links={k: away @ m for k, m in b["links"].items()}) for b in bodies]
        z = np.asarray(self.client.render([view])[0]["depth"], dtype=np.float64)
        hit = float(np.median(z[6:10, 6:10]))
        if hit <= 0.0:
            raise ValueError(f"nothing under ({x:.2f}, {y:.2f}, {from_z:.2f}) in {self.scene}")
        return float(from_z) - hit

    def load_ground(self, floor_z: float | None = None, top: float = 1.4, cell: float = 0.05, rebuild: bool = False,
                    around: float = 20.0, center=None, progress=None):
        """The scene's ground map as this world's ground (heights, obstacles, each surface's friction from the scene's
        own materials: opticalnav_sim.groundmap). Read from ``<scene>/map/ground.npz`` when it fits, else built from the
        scene's files (seconds; needs them on this machine) and saved there. ``floor_z``: the floor to stand on
        (default: the one under the first start pose); ``top``: how high an obstacle matters, the robot's height (a low
        robot passes under a table); ``around``: metres mapped around the scene's start poses, or
        around ``center`` (x, y) when one is given (a robot put down elsewhere: a scene's own map can span a campus).
        ``progress``: called with the share done while a map is built.
        Robots then follow the floor, stop at obstacles, and, with ``dynamics``, grip as the surface under each wheel
        allows."""
        from pathlib import Path

        from .. import groundmap
        folder = Path(str(self.meta.get("scene_dir") or ""))
        if not (folder / "base.xml").is_file():
            raise FileNotFoundError(f"the files of {self.scene} are not on this machine ({folder}): build the map where they are "
                                    "(tools/build_ground_map.py) and load it with groundmap.GroundMap.load(...).ground()")
        spawn = (self.meta.get("spawn") or [{"position": [0.0, 0.0, 1.5]}])[0]["position"]
        if floor_z is None:
            probe = groundmap.floor_probe(folder, spawn)
            floor_z = groundmap.floor_under(probe, spawn[0], spawn[1]) if probe is not None else None
            if floor_z is None:
                raise ValueError(f"no floor under the first start pose of {self.scene} ({spawn})")
        whole = (self.meta.get("map") or {}).get("bounds")
        bounds = None
        if center is not None:
            bounds = [center[0] - around, center[1] - around, center[0] + around, center[1] + around]
        elif self.meta.get("spawn"):
            p = np.array([s["position"][:2] for s in self.meta["spawn"]])
            bounds = [p[:, 0].min() - around, p[:, 1].min() - around, p[:, 0].max() + around, p[:, 1].max() + around]
        if bounds is not None and whole:
            bounds = [max(bounds[0], whole[0]), max(bounds[1], whole[1]), min(bounds[2], whole[2]), min(bounds[3], whole[3])]
        top = math.ceil(top * 10.0 - 1e-6) / 10.0      # one map per 10 cm of robot
        saved = folder / "map" / ("ground.npz" if top == 1.4 else f"ground_{top:.1f}m.npz")
        gm = None
        if saved.is_file() and not rebuild:
            gm = groundmap.GroundMap.load(saved)
            fits = gm.cell == cell and abs(gm.top - top) < 1e-6 and gm.meta.get("reader") == groundmap.READER \
                and gm.meta.get("pushed") == groundmap.pushed_key(folder)   # what the physics step moves is left out
            if center is None:
                fits = fits and abs(gm.floor_z - floor_z) <= 0.02 and gm.meta.get("around") == around and not gm.meta.get("center")
            else:   # a map made for another place does while it holds this one with room to drive (or to the scene's edge)
                rows, cols = gm.heights.shape
                have = [gm.origin[0], gm.origin[1], gm.origin[0] + (cols - 1) * gm.cell, gm.origin[1] + (rows - 1) * gm.cell]
                room = min(8.0, 0.5 * around)
                edge = [max(center[0] - room, bounds[0]), max(center[1] - room, bounds[1]),
                        min(center[0] + room, bounds[2]), min(center[1] + room, bounds[3])]
                fits = fits and abs(gm.floor_z - floor_z) <= 0.25 and have[0] <= edge[0] + cell and have[1] <= edge[1] + cell \
                    and have[2] >= edge[2] - cell and have[3] >= edge[3] - cell
            if not fits:
                gm = None
        if gm is None:
            gm = groundmap.build(folder, floor_z, top, cell, bounds, progress=progress)
            gm.meta["around"] = around
            if center is not None:
                gm.meta["center"] = [float(center[0]), float(center[1])]
            (folder / "map").mkdir(exist_ok=True)
            gm.save(saved)
        self.set_ground(gm.ground(self.ground.step))
        return gm

    def on_floor(self, x: float, y: float, yaw_deg: float = 0.0, from_z: float | None = None) -> Transform:
        """A pose standing on the floor at (x, y): by the ground map when one is loaded (``load_ground``), else by a ray
        down through the render server. ``from_z``: where to look down from (default: the scene's first start pose's
        height)."""
        if self.ground.heights is not None and from_z is None:
            z = self.ground.height(x, y, near=self.ground.z)
            return pose2d(x, y, z, yaw_deg)
        if from_z is None:
            from_z = float((self.meta.get("spawn") or [{"position": [0.0, 0.0, 1.5]}])[0]["position"][2])
        return pose2d(x, y, self.floor_height(x, y, from_z), yaw_deg)

    # --- bodies ---------------------------------------------------------------------------------------------------
    def _model(self, spec: Spec) -> tuple[str, dict] | None:
        if id(spec) not in self._models:
            links = {link: [_visual_dict(v) for v in vs] for link, vs in spec.visuals().items()}
            # named by what is drawn too: two lamps of one model with other colours are two models
            name = f"{safe(getattr(spec, 'model', None) or type(spec).__name__)}_{model_key({'links': links})[:8]}"
            self._models[id(spec)] = (name, links)
        return self._models[id(spec)] if self._models[id(spec)][1] else None   # nothing drawn: not a body

    def bodies(self) -> list[dict]:
        """Every drawn actor as the render server's view field: registers a model the first time it is used."""
        out = []
        for actor in self.actors:
            model = self._model(actor.spec)
            if model is None:
                continue
            name, links = model
            if id(actor.spec) not in self._registered:
                self.client.register_body(name, links)
                self._registered.add(id(actor.spec))
            frames = actor.link_matrices()
            out.append({"id": actor.name, "model": name, "links": {link: to_mitsuba(frames[link]) for link in links}})
        return out

    # --- views ----------------------------------------------------------------------------------------------------
    def scene_view(self, pose, width: int, height: int, hfov_deg: float, **fields) -> dict:
        """A render server view of this world from ``pose`` (4 x 4, body axes): the scene, its variant, the polarized
        mode unless ``fields`` say otherwise, the drawn bodies and the pushed objects where they are now. Every sensor's
        view starts here; ``fields`` add what that sensor asks for (samples, seed, renderer, depth, bands ...)."""
        view = {"scan": self.scene, "variant": self.variant, "mode": "polar", "camera_to_world": camera_to_world(pose),
                "width": int(width), "height": int(height), "hfov_deg": float(hfov_deg), **fields}
        bodies = self.bodies()
        if bodies:
            view["bodies"] = bodies
        objects = getattr(self, "objects_view", None)   # pushed or held objects (hw.physics), as the editor sees them
        if objects:
            view["objects"] = objects
        return view

    # --- cameras --------------------------------------------------------------------------------------------------
    def view(self, camera: Actor, spp: int | None = None, scale: float | None = None, oversample: float = 1.0,
             **options) -> tuple[dict, optics.RenderPlan, optics.Intrinsics]:
        """The render server view of a camera actor: the pinhole that holds its lens's rays, and the bodies."""
        k = camera.spec.intrinsics(scale)
        canvas = getattr(self, "canvas", None)   # the robot's common render size (robot_view), or None: each camera its own
        key = (k, float(oversample), canvas)
        if key not in self._plans:
            self._plans[key] = optics.render_plan(k, oversample, canvas=canvas)
        plan = self._plans[key]
        band = getattr(getattr(camera.spec, "sensor", None), "band", "rgb")
        if band != "rgb":   # a near-infrared camera: the render's NIR lane
            options = dict(options, bands=band)
        # a sensor that does not see polarization reads S0 only: the unpolarized render gives it (4x faster: PH64, 512 x 384, 512 spp:
        # 5.4 s polarized, 1.3 s not), and its S1..S3 are zero, as a plain sensor's frame has them. A call's own "mode" wins.
        if "mode" not in options and not str(getattr(getattr(camera.spec, "sensor", None), "cfa", "")).startswith("polar_"):
            options = dict(options, mode="rgb")
        view = self.scene_view(camera.link_matrix("camera"), plan.width, plan.height, plan.hfov_deg, seed=self.seed,
                               spp=int(spp or self.spp), **options)
        path = self.shutter_path(camera, view)
        if path:
            view["shutter_path"] = path
        return view, plan, k

    def shutter_path(self, camera: Actor, view: dict, exposure_s: float | None = None) -> list | None:
        """The camera's poses while its shutter is open for this frame (camera_to_world each, in time order), or None for a
        still frame. The exposure ends now and lasts the camera's exposure time (its auto exposure's setting for this
        frame, or ``exposure_s``); the camera moves as it did between its last two frames (its pose interpolated, the
        turn by slerp), never further back than the frame before. As many poses as the blur is long in pixels over 1.5,
        a power of two up to 8 that leaves each at least 8 samples; None when the blur is under 0.75 px."""
        M = np.asarray(camera.link_matrix("camera"), dtype=np.float64)
        track = self._tracks.setdefault(camera.name, [])
        if not track or self.time > track[-1][0] + 1e-9:
            track.append((float(self.time), M))
            del track[:-2]
        else:
            track[-1] = (float(self.time), M)
        if not self.motion_blur or len(track) < 2:
            return None
        state = getattr(camera, "state", None)
        if exposure_s is None:
            exposure_s = getattr(getattr(state, "exposure", None), "exposure_s", None)
        (t0, M0), (t1, M1) = track
        dt = t1 - t0
        if not exposure_s or exposure_s <= 0 or dt <= 0:
            return None
        from scipy.spatial.transform import Rotation, Slerp
        reach = min(float(exposure_s) / dt, 1.0)   # the share of the last move the exposure spans
        rots = Rotation.from_matrix(np.stack([M0[:3, :3], M1[:3, :3]]))
        turn = float(np.linalg.norm((rots[1] * rots[0].inv()).as_rotvec())) * reach
        from . import motion
        f_px = view["width"] / (2.0 * math.tan(math.radians(view["hfov_deg"]) / 2.0))
        blur = motion.blur_px(f_px, turn, float(np.linalg.norm(M1[:3, 3] - M0[:3, 3])) * reach)   # a surface 2 m away
        if blur < 0.75:
            return None
        k = motion.steps(blur, spp=int(view["spp"]))
        if k == 1:
            return None
        slerp = Slerp([0.0, 1.0], rots)
        out = []
        for j in range(k):
            a = 1.0 - reach * (1.0 - (j + 0.5) / k)   # 1: now; earlier poses towards the frame before
            m = np.eye(4)
            m[:3, :3] = slerp([a]).as_matrix()[0]
            m[:3, 3] = M0[:3, 3] + a * (M1[:3, 3] - M0[:3, 3])
            out.append(camera_to_world(m).tolist())
        return out

    def poses_before(self, camera: Actor, offsets_s) -> list | None:
        """The camera's poses (camera_to_world, the render server's convention) ``offsets_s`` seconds before now (each 0 or less),
        as it moved between its last two frames (the turn by slerp, the position straight), never further back than the frame before:
        what a rolling shutter's rows saw. None when there is no frame before (the track is made by ``shutter_path``)."""
        track = self._tracks.get(camera.name, [])
        if len(track) < 2:
            return None
        (t0, M0), (t1, M1) = track[-2], track[-1]
        dt = t1 - t0
        if dt <= 0:
            return None
        return [camera_to_world(motion.between(M0, M1, float(min(max(1.0 + o / dt, 0.0), 1.0)))) for o in offsets_s]

    def request(self, camera: Actor, spp: int | None = None, scale: float | None = None, oversample: float = 1.0,
                **options) -> dict:
        """What ``render`` asks the server for, with the world as it is now: ``{"view", "plan", "intrinsics", "pose",
        "time"}``. Split from the rendering so a caller that steps the world on another thread reads the poses in one
        short moment (under its own lock) and waits for the image outside it."""
        if camera.spec.kind != "camera":
            raise ValueError(f"{camera.name} is a {camera.spec.kind}, not a camera")
        view, plan, k = self.view(camera, spp, scale, oversample, **options)
        self.seed += 1
        return {"view": view, "plan": plan, "intrinsics": k, "pose": optical_pose(camera.link_matrix("camera")), "time": self.time,
                "band": view.get("bands", "rgb")}

    def frame(self, request: dict, out: dict, components=("s0", "s1", "s2", "s3")) -> Frame:
        """The server's answer to a ``request`` as the camera's Frame (the lens's distortion applied). ``components``:
        the Stokes images to keep (a plain sensor needs S0 only: the others are not resampled)."""
        plan = request["plan"]

        def lens(a):
            return None if a is None else optics.remap(np.asarray(a, dtype=np.float32), plan.map_x, plan.map_y)

        image = np.clip(np.rint(lens(out["rgb"])), 0, 255).astype(np.uint8) if "rgb" in out else None
        if request.get("band") == "nir":   # a near-infrared camera's light: the NIR lane, grey in the three channels
            out = nir_as_stokes(out, self.firefly_filter)
        if "s0" not in out and "radiance" in out:   # rendered without polarization (the view's mode "rgb"): S1 = S2 = S3 = 0
            rad = np.asarray(out["radiance"], dtype=np.float32)
            out = dict(out, s0=rad, **{n: np.zeros_like(rad) for n in ("s1", "s2", "s3") if n in components})
        s = [lens(out.get(n)) if n in components else None for n in ("s0", "s1", "s2", "s3")]
        return Frame(request["time"], request["intrinsics"], request["pose"], image, s[0], s[1], s[2], s[3],
                     lens(out.get("depth")), dict(self.client.last_timing))

    def render(self, camera: Actor, spp: int | None = None, scale: float | None = None, oversample: float = 1.0,
               stokes_dtype: str = "float32", **options) -> Frame:
        """Render a camera now. ``scale``: share of the sensor's resolution (default: the spec's render_scale).
        ``options``: other view fields of the render server (bands, lights, env, depth, denoise...)."""
        request = self.request(camera, spp, scale, oversample, **options)
        return self.frame(request, self.client.render([request["view"]], stokes_dtype)[0])

    def capture(self, camera: Actor, exposure_s: float | None = None, gain_db: float | None = None, noise: bool = True,
                spp: int | None = None, scale: float | None = None, binning: bool = False, **options) -> tuple:
        """Render a camera and expose its sensor: ``(raw, frame)``. ``raw`` (hw.sensor.Raw) is what the camera delivers:
        its mosaic, noise, saturation and bit depth; ``hw.isp.process(raw)`` is the image.

        The exposure is the camera's own (``camera.state.exposure``: auto exposure, on by default, which follows the
        scene over the frames captured); ``exposure_s`` / ``gain_db`` given here take this one frame with those
        instead and leave the camera's setting alone. ``binning``: the rendered pixel is the mean of the sensor pixels
        it covers (their noise averaged), instead of one pixel of a smaller sensor. ``frame`` keeps the Stokes images
        the raw was made from (the ground truth)."""
        request = self.request(camera, spp, scale, **options)
        return self.expose(camera, request, self.client.render([request["view"]], "float32")[0], exposure_s, gain_db, noise, binning)

    def sense(self, actor: Actor, **quality):
        """A measurement of any sensor now (hw.sensing.Reading): its request, the render, its reading. A sensor with no
        views (an IMU) renders nothing."""
        request = actor.spec.request(self, actor, **quality)
        return actor.spec.read(self, actor, request, self.client.render(request["views"], "float32") if request["views"] else [])

    def expose(self, camera: Actor, request: dict, out: dict, exposure_s: float | None = None, gain_db: float | None = None,
               noise: bool = True, binning: bool = False) -> tuple:
        """``capture``'s second half: the server's answer to ``request`` through the camera's sensor."""
        frame, light, exposure_s, gain_db, covered = self.meter(camera, request, out, exposure_s, gain_db, binning)
        return sensor_model.expose(frame, camera.spec, exposure_s, gain_db, noise, seed=self.seed,
                                   pixels_per_sample=covered, light=light), frame

    def meter(self, camera: Actor, request: dict, out: dict, exposure_s: float | None = None, gain_db: float | None = None,
              binning: bool = False) -> tuple:
        """``expose``'s first half, the one with state: the lens's image of the render, the light on each well, and the
        setting this frame is taken with (the auto exposure moves on, so frames come here one by one, in order).
        ``(frame, light, exposure_s, gain_db, pixels_per_sample)``: what ``hw.sensor.expose`` takes, a pure function
        of them and a seed (hw.offload runs it in another process)."""
        polar = camera.spec.sensor.cfa.startswith("polar_")
        frame = self.frame(request, out, ("s0", "s1", "s2") if polar else ("s0",))
        light = sensor_model.irradiance(frame, camera.spec)   # once: the meter and the sensor both read it
        if exposure_s is None:
            exposure_s, auto_gain = camera.state.exposure.next(frame, camera.spec, light)
            gain_db = auto_gain if gain_db is None else gain_db
        covered = (camera.spec.sensor.width / frame.intrinsics.width) ** 2 if binning else 1.0
        return frame, light, exposure_s, gain_db or 0.0, covered
