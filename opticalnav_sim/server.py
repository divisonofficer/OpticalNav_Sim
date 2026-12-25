"""OpticalNav render server: resident Mitsuba scenes, polar or RGB renders on request.

    python -m opticalnav_sim.server --pack <pack_dir> [--port 18770] [--preload SCAN[:VARIANT[:MODE]]]

Mitsuba must be importable (PYTHONPATH of a build with an ``*_rgb_polarized``
variant; an ``*_rgb`` variant enables the faster RGB mode). Endpoints (JSON unless noted):

    GET  /v1/info                       server, renderers, variants, resident scenes
    GET  /v1/scans                      scan ids
    GET  /v1/scans/<scan>/meta          rig, intrinsics, variants, conventions
    GET  /v1/scans/<scan>/connectivity  Matterport3D connectivity JSON
    POST /v1/render                     {"views": [...]} -> NPZ (application/octet-stream)
    POST /v1/denoise                    NPZ (s0, s1, s2 or radiance) -> the same, OptiX-denoised

All Mitsuba calls run on the main thread; HTTP requests queue render jobs for it.

A view is ``{"scan", "variant", "camera_to_world" (4x4, dataset convention),
"width", "height", "hfov_deg", "spp", "seed", "mode" ("polar" | "rgb"),
"denoise" (bool)}``. The NPZ holds ``rgb_<i>`` (uint8 HxWx3 preview) plus
``s0_<i>..s3_<i>`` (polar mode) or ``radiance_<i>`` (rgb mode), float16 or
float32 HxWx3. The ``X-Render-Timing`` header gives render / denoise / post seconds.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hmac
import hashlib
import io
import json
import collections
import math
import os
import queue
import re
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections import Counter, OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass, replace as dc_replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import bodies as body_models, frames, nir_materials, progress, solid_filters, stokes
from .session_state import SessionError, SessionRecord

MAX_PIXELS = 2048 * 2048


class Activity:
    """What the render loop is doing now, readable from HTTP threads while it works (GET /v1/status)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.what, self.since = "", None

    @contextlib.contextmanager
    def doing(self, what: str):
        with self.lock:
            prev = (self.what, self.since)
            self.what, self.since = what, time.monotonic()
        try:
            yield
        finally:
            with self.lock:
                self.what, self.since = prev

    def rename(self, what: str) -> None:
        """The same wait, now at another step (its elapsed time starts again)."""
        with self.lock:
            self.what, self.since = what, time.monotonic()

    def snapshot(self) -> dict:
        with self.lock:
            out = {"what": self.what, "elapsed_s": round(time.monotonic() - self.since, 1) if self.since else 0.0}
        # how far a scene load or a freeze recording has got (see progress.py)
        found = progress.FREEZE.snapshot() or progress.LOAD.snapshot()
        if found:
            out["progress"] = found
        return out


ACTIVITY = Activity()

# --- memory guard: a scene too large for this machine must not take WSL down with it ---------------------------------
# Loading a large scene (or two at once, an evicted one not yet freed) filled the 23 GB of RAM and the kernel's OOM killer,
# or WSL itself, went down with everything. Above MEM_LIMIT of the machine's memory the server records what it was
# loading and exits at once (the loop script starts it again); for ABORT_HOLD_S after that the same scene is refused
# with a message instead of being loaded into the same crash again.
MEM_LIMIT = float(os.environ.get("OPTICALNAV_MEM_LIMIT", "0.95"))
ABORT_HOLD_S = float(os.environ.get("OPTICALNAV_MEM_ABORT_HOLD_S", "600"))
# exit only when this server and its children hold at least this share of the machine: another process filling the memory
# (a test conversion at 10 GB, a viewer) made an idle 0.2 GB server exit twice, to no use
MEM_SHARE = float(os.environ.get("OPTICALNAV_MEM_SHARE", "0.4"))
# switching between the Cycles backend and the Mitsuba scenes (a .blend in Blender and a resident scene of the same place can
# each take over 10 GB): the other one is let go first when what is in use now plus what the one being loaded needs would
# pass this share of the machine. The need is the peak this server saw the last time that scene was loaded with that backend
# (SwitchNeed), or, never seen yet, SWITCH_UNKNOWN_NEED of the machine (PH56: Blender 14.8 GB, Mitsuba 11-12 GB of 23)
SWITCH_FREE_SHARE = float(os.environ.get("OPTICALNAV_SWITCH_FREE_SHARE", "0.85"))
SWITCH_UNKNOWN_NEED = float(os.environ.get("OPTICALNAV_SWITCH_UNKNOWN_NEED", "0.5"))
PEAK_USED = {"gb": 0.0}   # the machine's memory in use, highest seen by the memory guard (SwitchNeed resets it)


class SwitchNeed:
    """How much memory loading a scene with one backend took, remembered per (backend, scene) for this server's life."""

    def __init__(self):
        self.need: dict[tuple, float] = {}
        self.start: dict[tuple, float] = {}

    def must_free_other(self, backend: str, scan: str) -> bool:
        used, total = machine_memory()
        need = self.need.get((backend, scan), SWITCH_UNKNOWN_NEED * total)
        return used * total + need > SWITCH_FREE_SHARE * total

    def begin(self, backend: str, scan: str) -> None:
        used, total = machine_memory()
        PEAK_USED["gb"] = used * total
        self.start[(backend, scan)] = used * total

    def done(self, backend: str, scan: str) -> None:
        """After the load (and, for Mitsuba, its first recordings): the peak above where it began."""
        start = self.start.pop((backend, scan), None)
        if start is not None:
            used, total = machine_memory()
            self.need[(backend, scan)] = max(PEAK_USED["gb"], used * total) - start


SWITCH_NEED = SwitchNeed()
ABORT_FILE = Path(os.environ.get("OPTICALNAV_SIM_CACHE", Path.home() / ".cache" / "opticalnav_sim")) / "server_abort.json"
# scan -> its own procedural program budget (program_budget_text), halved each time the memory guard stops the server on
# that scan: floorM2's 289 programs, 200 kept, peaked at 22 GB of 23 (albedo table, then the recording); 100 kept: 17 GB
PROGRAM_BUDGETS = ABORT_FILE.parent / "program_budget.json"
PROGRAM_BUDGET_MIN = 25


def mesh_self_rays(mi, scene, per_mesh: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``per_mesh`` rays for each top-level mesh: from area-weighted points on it, 5 cm off along the face normal, back
    along the normal (each hits its own mesh unless something lies within those 5 cm)."""
    rng = np.random.default_rng(seed + 1)
    p = mi.traverse(scene)
    os_, ds_ = [], []
    for k in p.keys():
        if not k.endswith(".vertex_positions"):
            continue
        fk = k[: -len("vertex_positions")] + "faces"
        if fk not in p.keys():
            continue
        v = np.array(p[k], np.float32).reshape(-1, 3)
        f = np.array(p[fk], np.int64).reshape(-1, 3)
        if not len(f):
            continue
        t = v[f]
        e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        nrm = np.cross(e1, e2)
        area = 0.5 * np.linalg.norm(nrm, axis=1)
        if area.sum() <= 0:
            continue
        pick = rng.choice(len(t), size=per_mesh, p=area / area.sum())
        u, w = rng.random(per_mesh), rng.random(per_mesh)
        flip = u + w > 1
        u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
        pts = t[pick, 0] + u[:, None] * e1[pick] + w[:, None] * e2[pick]
        nn = nrm[pick] / np.maximum(2 * area[pick], 1e-12)[:, None]
        side = np.where(rng.random(per_mesh) < 0.5, 1.0, -1.0)[:, None]
        os_.append(pts + nn * side * 0.05)
        ds_.append(-nn * side)
    if not os_:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    return np.concatenate(os_).astype(np.float32), np.concatenate(ds_).astype(np.float32)


ALBEDO_WEIGHT_CAP = 30.0   # one sample's weight, against a lone outlier (a lobe picked one time in 30 still counts whole)


# A view's "polar_paths": how the polarized path tracer carries a path (path_nocaustics). "full": 4 x 4 Mueller matrices. "first": those up to
# the first rough surface, then the light's intensity (what is lost: the polarization of light that other surfaces send to that one). "linear":
# the three rows S0, S1 and S2 need, exact, S3 left 0. "linear_first": both.
POLAR_PATHS = {"full": {}, "first": {"polar_first": True}, "linear": {"stokes_rows": 3}, "linear_first": {"stokes_rows": 3, "polar_first": True}}


def polar_options(name: str, film: tuple | None = None) -> dict:
    """path_nocaustics's properties for a view's "polar_paths": one of POLAR_PATHS, "analyzer:<degrees>" ("analyzer_first:..."): the
    light behind a linear polarizer at that angle alone, as S0; or "mosaic" ("mosaic_first"): behind the polarizer each pixel of the
    colour polarization sensor has (hw.cameras.IMX250MYR). ``film``: (width, samples a pixel of one pass), which a mosaic needs."""
    if name in POLAR_PATHS:
        return dict(POLAR_PATHS[name])
    if name in ("mosaic", "mosaic_first"):
        from .hw.cameras import IMX250MYR as chip
        width, spp = film or (2, 1)
        return {"analyzer_mosaic": " ".join(f"{a:g}" for a in chip.polarizer_deg), "analyzer_width": int(width), "analyzer_spp": int(spp),
                "analyzer_contrast": (chip.extinction_ratio - 1.0) / (chip.extinction_ratio + 1.0),
                **({"polar_first": True} if name == "mosaic_first" else {})}
    kind, _, degrees = name.partition(":")
    try:
        if kind in ("analyzer", "analyzer_first"):
            return {"analyzer_deg": float(degrees), **({"polar_first": True} if kind == "analyzer_first" else {})}
    except ValueError:
        pass
    raise ValueError(f'"polar_paths" is one of {", ".join(POLAR_PATHS)} "mosaic", "mosaic_first" or "analyzer:<degrees>"')


def mean_reflectance(ids: np.ndarray, lanes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """((registry ids x 4) float32, rays per id) of single BSDF samples' weights ``lanes`` (rays x channels) by the shape they met: each
    shape's mean, limited to 1 after the mean. A sample's weight is no reflectance: pplastic picks its diffuse lobe about one time in four and
    weighs it by four, so a near-infrared 0.6 came as 0 and 2.5. Each sample limited to 1 (until 2026-12-20) gave 0.3 for it and left RGB,
    dark enough to stay under 1, about right: the far-surface shortcut lost a fifth of the near-infrared."""
    lanes = np.clip(lanes, 0.0, ALBEDO_WEIGHT_CAP)
    top = int(ids.max()) + 1 if len(ids) else 1
    count = np.bincount(ids, minlength=top).astype(np.float64)
    table = np.full((top, 4), 0.5, np.float32)
    have = count >= 4
    for c in range(4):
        if have.any():
            col = lanes[:, min(c, lanes.shape[1] - 1)].astype(np.float64)
            table[have, c] = np.minimum(np.bincount(ids, weights=col, minlength=top)[have] / count[have], 1.0)
            table[~have, c] = min(float(col.mean()), 1.0)   # a shape too few rays met: the scene's mean reflectance, not a fixed grey
    return table, count


def albedo_table(mi, scene, rays: int = 400_000, seed: int = 11) -> np.ndarray:
    """(registry ids x 4) float32: each shape's reflectance (R, G, B, N) as its BSDF samples it at the surfaces random
    rays from the scene's surfaces meet (instanced shapes included), unpolarized, at most 1; 0.5 where too few rays
    met a shape. For path_nocaustics far_albedo."""
    import drjit as dr

    t = time.monotonic()
    rng = np.random.default_rng(seed)
    o = surface_points(mi, scene, rays, seed)
    d = rng.normal(size=(len(o), 3)).astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    # and every mesh met by rays of its own: points on it, 5 cm off along the normal, cast back at it (a random ray from
    # area-weighted points met 69 of PH56's ~740 shapes: the small ones, a stair, a sign, took the 0.5 grey)
    own_o, own_d = mesh_self_rays(mi, scene, per_mesh=24, seed=seed)
    o, d = np.concatenate([o, own_o]), np.concatenate([d, own_d])
    ray = mi.Ray3f(mi.Point3f(*[mi.Float(o[:, k]) for k in range(3)]), mi.Vector3f(*[mi.Float(d[:, k]) for k in range(3)]))
    si = scene.ray_intersect(ray)
    valid = si.is_valid()
    bsdf = si.bsdf(mi.RayDifferential3f(ray))
    s1 = mi.Float(rng.random(len(o)).astype(np.float32))
    s2 = mi.Point2f(mi.Float(rng.random(len(o)).astype(np.float32)), mi.Float(rng.random(len(o)).astype(np.float32)))
    bs, w = bsdf.sample(mi.BSDFContext(), si, s1, s2, valid)
    w = mi.unpolarized_spectrum(w) if mi.is_polarized else w
    lanes = np.array(w, np.float32).reshape(-1, len(o)).T          # (rays, channels)
    ids = np.array(dr.reinterpret_array(mi.UInt32, si.shape), np.int64)
    ok = np.array(valid, bool) & np.isfinite(lanes).all(1) & (ids > 0)
    table, count = mean_reflectance(ids[ok], lanes[ok])
    print(f"[resident] albedo table: {int((count >= 4).sum())} shapes met by {int(ok.sum())} of {len(o)} rays in "
          f"{time.monotonic() - t:.1f} s (mean {float(table[count >= 4].mean()) if (count >= 4).any() else 0:.2f})",
          flush=True)
    return table


def merge_stamp(scene_dir: Path) -> list | None:
    """What the movable-object and merge tools read of a scene (base.xml, physics.json, scene.json): sizes and change
    times, or None (no base.xml)."""
    out = []
    for name in ("base.xml", "physics.json", "scene.json"):
        try:
            st = (scene_dir / name).stat()
        except OSError:
            if name == "base.xml":
                return None
            out.append([name, None, None])
            continue
        out.append([name, st.st_size, st.st_mtime_ns])
    return out


class _MergeStamps:
    """Scenes whose merge check found nothing to do, by their merge_stamp, kept across server runs (merge_if_needed)."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}

    def get(self, scan: str):
        with self.lock:
            return self._read().get(scan)

    def put(self, scan: str, stamp: list) -> None:
        with self.lock:
            data = self._read()
            data[scan] = stamp
            with contextlib.suppress(OSError):
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(data))
                tmp.replace(self.path)


MERGE_STAMPS = _MergeStamps(ABORT_FILE.parent / "merge_checked.json")
LOADING: dict = {"scan": None}   # the scene being loaded or last asked for (_resident)


def machine_memory() -> tuple[float, float]:
    """(used share, total GB) of the machine's memory, from /proc/meminfo (MemAvailable)."""
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            info[k] = float(v.split()[0])
    total = info.get("MemTotal", 1.0)
    return 1.0 - info.get("MemAvailable", total) / total, total / 1048576.0


def program_budget_for(scan: str | None) -> int:
    """How many distinct procedural programs ``scan`` keeps: PROGRAM_MAX, or less where the memory guard stopped it
    (PROGRAM_BUDGETS)."""
    try:
        return int(json.loads(PROGRAM_BUDGETS.read_text()).get(scan, PROGRAM_MAX)) if scan else PROGRAM_MAX
    except (OSError, ValueError):
        return PROGRAM_MAX


def start_memory_guard() -> None:
    """The watchdog thread (MEM_LIMIT)."""
    warned = [0.0]

    def watch():
        while True:
            time.sleep(0.5)
            try:
                used, total = machine_memory()
            except (OSError, ValueError):
                continue
            PEAK_USED["gb"] = max(PEAK_USED["gb"], used * total)
            if used < MEM_LIMIT:
                continue
            tree = _tree_rss_gb()
            if tree < MEM_SHARE * total:   # another process is filling the memory (a conversion of someone else's, a
                if time.monotonic() - warned[0] > 60:   # viewer): exiting would not help; said once a minute
                    warned[0] = time.monotonic()
                    print(f"[memory] {100 * used:.0f}% of {total:.0f} GB in use, this server and its children {tree:.1f} GB: "
                          f"not ours to free, running on", flush=True)
                continue
            what = ACTIVITY.snapshot().get("what", "")
            note = {"time": time.time(), "scan": LOADING.get("scan"), "activity": what, "used": round(used, 3),
                    "total_gb": round(total, 1), "rss_gb": round(host_rss_gb(), 1)}
            with contextlib.suppress(OSError):
                ABORT_FILE.parent.mkdir(parents=True, exist_ok=True)
                ABORT_FILE.write_text(json.dumps(note))
            if note["scan"]:   # its next load keeps half as many procedural programs
                with contextlib.suppress(OSError, ValueError):
                    budgets = json.loads(PROGRAM_BUDGETS.read_text()) if PROGRAM_BUDGETS.exists() else {}
                    budgets[note["scan"]] = max(PROGRAM_BUDGET_MIN, program_budget_for(note["scan"]) // 2)
                    PROGRAM_BUDGETS.write_text(json.dumps(budgets, indent=1))
            print(f"[memory] {100 * used:.0f}% of {total:.0f} GB in use ({note['rss_gb']} GB this server) while "
                  f"{what or 'idle'} ({note['scan']}): exiting before the machine runs out", flush=True)
            _kill_children()   # a .blend conversion's Blender, a merge: they would go on filling memory without us
            os._exit(75)
    threading.Thread(target=watch, name="memory-guard", daemon=True).start()


TRIM_EVERY_S = float(os.environ.get("OPTICALNAV_TRIM_EVERY_S", "15"))   # 0: never


def start_host_trimmer() -> None:
    """Hand the C library's freed arena memory back to the system every TRIM_EVERY_S seconds. A server that answers
    requests (one thread each, one malloc arena each: 74 arenas of 64 MB held 2.7 GB of a 6.7 GB server on liquorS_wine,
    13.7 GB on convS_corner after a day of robot drives) kept what it had freed until the next recording, and the memory
    guard then exited it while it idled. The trim is a few ms per arena and takes no GPU time."""
    with contextlib.suppress(OSError, AttributeError):   # M_ARENA_MAX: a few arenas, not one per request thread
        import ctypes
        ctypes.CDLL("libc.so.6").mallopt(-8, int(os.environ.get("OPTICALNAV_MALLOC_ARENAS", "4")))
    if TRIM_EVERY_S <= 0:
        return

    def run():
        while True:
            time.sleep(TRIM_EVERY_S)
            before = host_rss_gb()
            trim_host_memory()
            freed = before - host_rss_gb()
            if freed > 0.5:
                print(f"[memory] trimmed {freed:.1f} GB of freed host memory, server {before:.1f} -> {before - freed:.1f} GB", flush=True)
    threading.Thread(target=run, name="host-trimmer", daemon=True).start()


def _descendants() -> set:
    """This process's descendants' pids (from /proc's parent links)."""
    parent: dict[int, int] = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            with contextlib.suppress(OSError, ValueError, IndexError):
                with open(f"/proc/{d}/stat") as f:
                    parent[int(d)] = int(f.read().rsplit(")", 1)[1].split()[1])
    mine, grew = {os.getpid()}, True
    while grew:
        more = {p for p, pp in parent.items() if pp in mine and p not in mine}
        grew = bool(more)
        mine |= more
    return mine - {os.getpid()}


def _tree_rss_gb() -> float:
    """Resident memory (GB) of this server and its children (a .blend conversion's Blender, a merge)."""
    total = host_rss_gb()
    for p in _descendants():
        with contextlib.suppress(OSError, ValueError, IndexError):
            with open(f"/proc/{p}/statm") as f:
                total += int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
    return total


def _kill_children() -> None:
    """SIGKILL every process descended from this one."""
    import signal
    for p in _descendants():
        with contextlib.suppress(OSError):
            os.kill(p, signal.SIGKILL)


def last_abort() -> dict | None:
    """The memory guard's last exit, while it holds (ABORT_HOLD_S), else None."""
    try:
        note = json.loads(ABORT_FILE.read_text())
    except (OSError, ValueError):
        return None
    return note if time.time() - float(note.get("time", 0.0)) < ABORT_HOLD_S else None
MAX_SPP = 8192
MAX_VIEWS = 64
MAX_BODY = 1 << 20
MAX_DENOISE_BODY = 256 << 20  # a few 2048x2048 float32 Stokes images
# POST /v1/render with "format": "raw" answers with this: 8 bytes little-endian header length, a JSON header
# [[name, numpy dtype str, shape, offset, nbytes], ...], then the arrays' bytes at those offsets
# path_nocaustics' specular_pdf_threshold (sr^-1) for the flash pass: a bounce whose BSDF pdf exceeds it counts as
# near-specular, and light reaching the flash through one after a rough bounce is left out (no caustics). 20 (its
# default, GGX alpha below ~0.06) is the dataset's; lower values also leave out glossy surfaces (alpha up to ~0.2
# at 2), whose diffuse -> glossy -> small flash paths were the bright outliers left with the flash on.
FLASH_PDF = 20.0
RAW_ARRAYS_TYPE = "application/x-opticalnav-arrays"
# polar: cuda_rgbn_polarized first (R, G, B and near-infrared lanes in one path, each with its own Mueller
# matrix: both bands in one render); --variant cuda_rgb_polarized keeps the dual-sensor render instead
MODE_VARIANTS = {"polar": ("cuda_rgbn_polarized", "cuda_rgb_polarized", "cuda_ad_rgb_polarized"),
                 "rgb": ("cuda_rgbn", "cuda_rgb", "cuda_ad_rgb")}
# rgb: cuda_rgbn first (R, G, B and near-infrared lanes, no Mueller matrices: the stokes integrator writes S0 per lane and
# zero S1-S3, the polarized RGBN layout), else cuda_rgb, which renders RGB only


def mode_bands(variant: str, nir_plugin: bool) -> list:
    """The bands a mode's variant renders: an RGBN variant both lanes in one path, a polarized RGB one the near-infrared
    band through its second sensor; plain cuda_rgb RGB only (its band switch failed in the frozen recording)."""
    return ["rgb", "nir"] if nir_plugin and ("_rgbn" in variant or "polarized" in variant) else ["rgb"]
# Without dr.freeze, high spp is rendered in passes of at most this many samples (wavefront memory);
# a polarized path carries Mueller matrices, so its passes are smaller.
# What a frozen render takes as input. "scene": the whole scene, so Dr.Jit walks every texture and mesh
# on each replay (~23 ms on Device 1). "sensor": only the camera, with the static scene captured when the
# function is recorded; a replay then walks the sensor alone. Flash scenes always use "scene" (the flash
# moves with the camera).
FREEZE_INPUT = os.environ.get("OPTICALNAV_SIM_FREEZE_INPUT", "scene")
# Dr.Jit's static cache (build b10: FrozenFunction.static_cache): a replay walks the inputs only for the variables that
# changed since the last call instead of laying out all of them (PH56: ~120k variables, ~70 of a frame's ~90 ms of CPU).
# It needs the function's written inputs (the film) on a small argument: the sensor is passed explicitly then.
STATIC_CACHE = os.environ.get("OPTICALNAV_STATIC_CACHE", "1") != "0"


def trim_jit_tables(what: str) -> None:
    """Dr.Jit's variable tables back to their live size after a trace (build b10: dr.detail.trim_tables): a PH56 recording
    left its LVN map at 6 GiB and its variable table at 2.3 GB resident, about 8 GB of host memory per recording."""
    import drjit as dr

    trim = getattr(dr.detail, "trim_tables", None)
    if trim is None:
        return
    before = host_rss_gb()
    freed = trim()
    trim_host_memory()
    print(f"[memory] Dr.Jit tables trimmed after {what}: {freed / 2**30:.2f} GB returned, server "
          f"{before:.2f} -> {host_rss_gb():.2f} GB", flush=True)


def static_cache(frozen):
    """Turn Dr.Jit's static cache on for ``frozen`` when this build has it (STATIC_CACHE); the function back."""
    if STATIC_CACHE and hasattr(getattr(frozen, "frozen", None), "static_cache"):
        frozen.frozen.static_cache = True
    return frozen
SPP_CHUNK = {"polar": max(1, int(os.environ.get("OPTICALNAV_SIM_SPP_CHUNK", "64"))),
             "rgb": max(1, int(os.environ.get("OPTICALNAV_SIM_SPP_CHUNK_RGB", "256")))}


# what a recording of each pass is, for the progress the viewer shows ("step k of n: ...")
PASS_PHASE = {"active": "lights + flash", "passive": "lights only", "own": "render", "flash": "flash only", "split": "lights + flash"}


def despeckle(img: np.ndarray, ratio: float = 4.0) -> np.ndarray:
    """A pixel ``ratio`` times brighter than the brightest of its eight neighbours (a firefly: one path that found a
    small bright light through a glossy bounce) scaled down to that neighbour. A single pass has them on every wall;
    the OptiX denoiser keeps them as detail. Edges and highlights are left alone: a neighbour is about as bright."""
    lum = img.mean(axis=-1) if img.ndim == 3 else img
    pad = np.pad(lum, 1, mode="edge")
    h, w = lum.shape
    near = np.zeros_like(lum)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy == 1 and dx == 1:
                continue
            np.maximum(near, pad[dy:dy + h, dx:dx + w], out=near)
    hot = lum > ratio * near + 1e-6
    if not hot.any():
        return img
    out = img.copy()
    scale = np.where(hot, near / np.maximum(lum, 1e-12), 1.0)
    return out * (scale[..., None] if img.ndim == 3 else scale)


# What despeckle takes from a denoised picture's dots goes back as one gain over the whole picture, as fireflies.PassCap does with its own: thrown
# away it left GYEONGGI14_02 at 0.91 of its light at 16 spp and 0.95 at 64 (visible band, 4 views x 3 lightings), now 0.96 and 0.98. A dot gives back
# at most this share of the picture's light, so that one path that met a lamp does not lift a whole frame (frame-to-frame swing at 16 spp: 1.21 %
# thrown away, 1.28 % with 0.001, 1.98 % with all of it).
# 0: thrown away
DOT_SHARE = float(os.environ.get("OPTICALNAV_DOT_SHARE", "0.001"))


def dot_gain(pairs: list, looks: int = 1) -> float:
    """The one gain that gives (picture, the same after despeckle) ``pairs`` their dots' light back (DOT_SHARE). ``looks``: how many of the
    pictures show the same pixels (a polarized view's four angles: one gain for all, or it would pass for polarization)."""
    if not DOT_SHARE:
        return 1.0
    grey = lambda x: (x.mean(axis=-1) if x.ndim == 3 else x).astype(np.float64)
    lums = [(grey(a), grey(b)) for a, b in pairs]
    kept = sum(float(b.sum()) for _, b in lums)
    back = sum(float(np.minimum(np.maximum(a - b, 0.0), DOT_SHARE * kept / looks).sum()) for a, b in lums)
    return min(1.0 + back / kept, 2.0) if kept > 0.0 and math.isfinite(kept) else 1.0


def dot_gain_gpu(mi, seen: list, looks: int = 1):
    """dot_gain on the GPU: ``seen`` the (luminance, despeckle's scale) of each picture."""
    import drjit as dr
    if not DOT_SHARE:
        return mi.Float(1.0)
    kept = sum((dr.sum(lum * scale) for lum, scale in seen[1:]), dr.sum(seen[0][0] * seen[0][1]))
    most = kept * (DOT_SHARE / looks)
    back = [dr.sum(dr.minimum(lum * (1.0 - scale), most)) for lum, scale in seen]
    return dr.select((kept > 0.0) & dr.isfinite(kept), dr.minimum(1.0 + sum(back[1:], back[0]) / dr.maximum(kept, 1e-20), 2.0), 1.0)


# Lamps seen directly: the guided denoiser takes their light away (GYEONGGI14_03, 64 spp: the pixels showing a lamp kept under 60 % of a 4096 spp
# render, a view's mean 0.81-0.87; the other pixels 0.98-0.99). Two kinds of pixel keep the denoiser's input: those showing an emitter (whatever
# its brightness), and those brighter than KEEP_LEVEL (linear radiance; a shade's trim next to its bulb is no emitter and lost as much). A
# polarized view decides by S0, once for its four angles. OPTICALNAV_DENOISE_KEEP_LAMPS=0: neither. KEEP_LEVEL 0: emitters alone.
KEEP_LAMPS = os.environ.get("OPTICALNAV_DENOISE_KEEP_LAMPS", "1") != "0"
KEEP_LEVEL = float(os.environ.get("OPTICALNAV_DENOISE_KEEP_LEVEL", "10"))


class Guides(tuple):
    """Resident.guide_images' (albedo, normals[, near-infrared albedo]), and ``lamps``: flat H*W, 1 where the pixel shows an emitter."""
    def __new__(cls, maps, lamps=None):
        self = super().__new__(cls, maps)
        self.lamps = lamps
        return self


def keep_mask(light: np.ndarray, lamps: np.ndarray | None) -> np.ndarray:
    """The pixels (HxW) that keep the denoiser's input: ``lamps``, and those of ``light`` (HxWx3, that input) over KEEP_LEVEL."""
    bright = light.mean(axis=-1) > KEEP_LEVEL if KEEP_LEVEL else np.zeros(light.shape[:2], bool)
    return bright if lamps is None else bright | lamps


def keep_mask_gpu(mi, light, lamps):
    """keep_mask on the GPU: ``light`` flat H W 3, ``lamps`` flat H W (1 where a lamp) or None; returns flat H W bool."""
    import drjit as dr
    n = dr.width(light) // 3
    hot = dr.zeros(mi.Bool, n) if lamps is None else lamps > 0.5
    if KEEP_LEVEL:
        i = dr.arange(mi.UInt32, n) * 3
        hot |= (dr.gather(mi.Float, light, i) + dr.gather(mi.Float, light, i + 1) + dr.gather(mi.Float, light, i + 2)) / 3 > KEEP_LEVEL
    return hot


def keep_lamps_gpu(mi, flats: list, outs: list, lamps, light=None) -> list:
    """The denoiser's H x W x 3 tensors ``outs`` with their inputs ``flats`` (H W 3) on keep_mask_gpu's pixels of ``light`` (flat
    H W 3; None: the one input itself)."""
    import drjit as dr
    if not KEEP_LAMPS:
        return outs
    hot = dr.repeat(keep_mask_gpu(mi, flats[0] if light is None else light, lamps), 3)
    return [mi.TensorXf(dr.select(hot, flat, out.array), out.shape) for flat, out in zip(flats, outs)]


def trim_host_memory() -> None:
    """Hand freed host memory back to the system. Compiling a render's kernels leaves gigabytes in the C library's
    arenas (a 75-mesh outdoor scene: 16.4 GB resident after its first frame, 3.3 GB after a trim), and the next scene's
    compilation came on top: the kernel killed the server at 20.7 GB on a 24 GB machine."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):   # not glibc
        pass


def rgb_scene_text(text: str) -> str:
    """Production Stokes scene -> plain radiance scene: its nested integrator replaces the stokes wrapper."""
    root = ET.fromstring(text)
    integrator = root.find("./integrator")
    if integrator is not None and integrator.get("type") == "stokes":
        nested = integrator.find("./integrator")
        index = list(root).index(integrator)
        root.remove(integrator)
        root.insert(index, nested)
    return ET.tostring(root, encoding="unicode")


ASSIST_PREFIX = "camera_assist"  # the flash rectangle (and the old protocol's polarizer) in front of the camera
# The room softboxes robomituba's importer adds for even fill (light_groups: "fill"): path_nocaustics's ``hidden``
# lets camera rays through them, so they light the room without white squares under every ceiling (Blender's
# camera visibility off, as the dataset meant them).
FILL_PREFIX = "light_softbox_"
# The lights of a scene converted from its .blend (tools/blend_to_pack.py) whose Blender Ray Visibility > Camera is off (all of
# PH19's and PH33's): the same camera-transparent lights, under their own prefix, so they stay "fixtures", not "fill".
HIDDEN_LIGHT_PREFIX = "light_hidden_"
# a Blender light that is off for the camera and also for glossy and transmission rays (path_nocaustics's
# ``hidden_specular``): only diffuse bounces see it, a window pane or a mirror does not show it
HIDDEN_SPEC_PREFIX = "light_hidden_spec_"
# Shadow rays as Cycles traces them (path_nocaustics shadow_loop, Mitsuba build b10 after 2026-12-05): shapes whose material
# lets shadow rays through (Blender: Mix by Light Path "Is Shadow Ray" with Transparent; Infinigen's window panes and the
# street card outside them, which kept the sun out of every GEN room), hidden shapes that still cast shadows (camera
# visibility off, shadow on: the leaf card outside the window), and alpha cutouts' partial shadows.
# OPTICALNAV_SHADOW_LOOP=0: shadow rays as before.
SHADOW_PASS_PREFIX = "shadowpass_"
HIDDEN_SHADOW_PREFIX = "light_hidden_gobo_"
SHADOW_LOOP = os.environ.get("OPTICALNAV_SHADOW_LOOP", "1") != "0"
ASSIST_SHAPE = re.compile(r'\s*<shape type="rectangle" id="camera_assist_[a-z]+">.*?</shape>', re.S)
SENSOR_BLOCK = re.compile(r"\s*<sensor\b.*?</sensor>", re.S)
COMMENT = re.compile(r"\s*<!--.*?-->", re.S)
# The film's reconstruction filter. The scenes' hdrfilm names none: Mitsuba's default Gaussian spreads each sample over
# its neighbours, and noise came out correlated pixel to pixel (0.37 at one pixel's distance). The OptiX denoiser takes
# that for texture once the noise is small: 16 spp denoised well, 64 spp hardly, 256 spp not at all. A box filter keeps
# each sample in its pixel. OPTICALNAV_SIM_RFILTER=gaussian renders as the dataset's exports did.
RFILTER = os.environ.get("OPTICALNAV_SIM_RFILTER", "box")
# The sensor's sampler. Mitsuba's "independent" draws each sample's place in its pixel at random: at 128 spp an edge pixel's
# coverage is off by up to 4 % of the edge's contrast from frame to frame, the denoiser keeps edges as they come, and wire chairs
# and tile joints shimmer in a moving view. "stratified" / "multijitter" spread the places over the pixel. OPTICALNAV_SIM_SAMPLER.
SAMPLER = os.environ.get("OPTICALNAV_SIM_SAMPLER", "independent")
FILM_OPEN = re.compile(r'(<film type="hdrfilm"[^>]*>)(.*?)(</film>)', re.S)


SUN_PREFIX = "sun_"   # the scene's directional emitters, named at load (name_suns): the Look's ``sun`` scales them


def name_suns(text: str) -> str:
    """Every directional emitter (a Blender sun lamp) without an id gets one, ``sun_<k>``, so its irradiance is a
    parameter of the loaded scene: a lighting scenario's night turns it off with the sky (Look.sun)."""
    k = iter(range(10_000))
    return re.sub(r'<emitter type="directional"\s*>', lambda m: f'<emitter type="directional" id="{SUN_PREFIX}{next(k)}">', text)


# The meshes' acceleration structures copied into buffers of their true size once built (Mitsuba's compact_acceleration_structures):
# GYEONGGI14_02 held 12.2 GB of GPU memory, 11.0 with it, same speed and picture. 0: off
COMPACT_ACCEL = os.environ.get("OPTICALNAV_COMPACT_ACCEL", "1") != "0"
# A request that loaded a scene or made a recording gives back what Dr.Jit's allocation cache kept of it: a load leaves its
# scratch buffers there (GYEONGGI14_02: 20.2 GB in use after its first picture, 16.1 after this, and frames did not grow it). 0: off
GIVE_BACK = os.environ.get("OPTICALNAV_GIVE_BACK", "1") != "0"


def compact_accel(text: str) -> str:
    """The scene text with COMPACT_ACCEL as its scene's own property."""
    if not COMPACT_ACCEL or "compact_acceleration_structures" in text:
        return text
    return re.sub(r"(<scene\b[^>]*>)", r'\1<boolean name="compact_acceleration_structures" value="true"/>', text, count=1)


def film_filter(text: str) -> str:
    """The scene text with RFILTER as every hdrfilm's reconstruction filter (a film naming its own keeps it)."""
    if SAMPLER != "independent":   # (the sensor's sampler goes with its film: one place rewrites both)
        text = text.replace('<sampler type="independent">', f'<sampler type="{SAMPLER}">')
    if RFILTER == "gaussian":
        return text
    return FILM_OPEN.sub(lambda m: m.group(0) if "<rfilter" in m.group(2)
                         else f'{m.group(1)}{m.group(2)}<rfilter type="{RFILTER}" />{m.group(3)}', text)
TOP_ELEMENT = re.compile(r'\n  <(shape|bsdf|texture)\b([^>]*?)(?:/>|>.*?\n  </\1>)', re.S)


def extra_shapes(host: str, variant: str) -> tuple[str, ...] | None:
    """Ids of the shapes a host scene file adds to a variant's, when that is all that differs (perturbed is
    base plus mirror and glass cubes; the sensor, comments and camera-assist shapes aside). None when
    the files differ in anything else."""
    def norm(text: str) -> str:
        return SENSOR_BLOCK.sub("", ASSIST_SHAPE.sub("", COMMENT.sub("", text)))

    h, v = norm(host), norm(variant)
    have = {m.group(0) for m in TOP_ELEMENT.finditer(v)}
    added = [m for m in TOP_ELEMENT.finditer(h) if m.group(0) not in have]
    for m in added:
        h = h.replace(m.group(0), "", 1)
    if h.split() != v.split():
        return None
    ids = []
    for m in added:
        if m.group(1) == "shape":
            found = re.search(r'id="([^"]+)"', m.group(2))
            if found is None:  # an unnamed shape cannot be looked up to hide
                return None
            ids.append(found.group(1))
    return tuple(ids)


def upgrade_flash_text(text: str, polarizer_angle_deg: float) -> tuple[str, bool]:
    """An old one-pass active scene (rgb_stokes_12_active_polar_compact_flash_v2) with the flash of the current
    protocol (active_polar_flash_nocaustics_v1): the flash rectangle's ``area`` emitter becomes ``polarized_area``
    (linearly polarized at ``polarizer_angle_deg``, radiance = S0), and the ``polarizer`` rectangle goes. That
    rectangle sat 1 cm behind the light, on the side it never emits, so the old flash was unpolarized (DoLP of
    its reflection in a mirror ~0, PC_OPTICALNAV_RENDER). Rendered as two passes (a flash pass without caustics),
    the light's fireflies drop as in the current protocol (4236 -> 29 on its worst view). Returns (text, changed)."""
    light = re.search(rf'\n  <shape type="[a-z_]+" id="{ASSIST_PREFIX}_light">.*?\n  </shape>', text, re.S)
    if light is None or '<emitter type="area">' not in light.group(0):
        return text, False
    shape = light.group(0).replace('<emitter type="area">', f'<emitter type="polarized_area">\n      '
                                   f'<float name="theta" value="{float(polarizer_angle_deg):.4f}" />', 1)
    text = text[:light.start()] + shape + text[light.end():]
    text = re.sub(rf'\n  <shape type="[a-z_]+" id="{ASSIST_PREFIX}_polarizer">.*?\n  </shape>', "", text, flags=re.S)
    return text, True


# the dataset's camera flash (active_polar_flash_nocaustics_v1): what a scene packed without an active variant gets
SYNTHETIC_FLASH = {"distance_m": 0.2, "size_world": [0.12, 0.08], "radiance": 2500.0, "emitter": "polarized_area",
                   "polarizer_angle_deg": 0.0, "synthetic": True}
SYNTHETIC_POOL_SHARE = (1.0, 0, False)  # a synthetic perturbed variant's mirrors: robomituba's density 1, no glass


OWN_PROTOCOLS = ("staged_without_render_v1", "blend_direct_v1")  # the simulator's own scenes (Renderer.own_scene)


def synthesize_variants(meta: dict, has_pool: bool, has_nocaustics: bool) -> list[str]:
    """Give a scene packed with its base variant alone the variants the viewer switches among, on the same scene
    file (so on the same resident scene): "perturbed" shows its perturbation pool's share at density 1
    (needs tools/build_perturbation_pool.py), "active_polar" adds the dataset's camera flash (SYNTHETIC_FLASH,
    two passes: needs path_nocaustics) on top of that. Marked ``"synthetic"``; returns the names added."""
    variants = meta.get("variants") or {}
    base = variants.get("base")
    if base is None:
        return []
    added = []
    if "perturbed" not in variants and has_pool:
        variants["perturbed"] = {"xml": base["xml"], "synthetic": "perturbation pool",
                                 "pool_share": list(SYNTHETIC_POOL_SHARE)}
        added.append("perturbed")
    if not any(v.get("flash") for v in variants.values()) and has_nocaustics and "active_polar" not in variants:
        lit = variants.get("perturbed", base)  # the active variant is the perturbed one plus the flash
        variants["active_polar"] = {"xml": lit["xml"], "synthetic": "camera flash", "flash": dict(SYNTHETIC_FLASH),
                                    "protocol": "active_polar_flash_nocaustics_v1", "passes": 2,
                                    "pool_share": lit.get("pool_share")}
        added.append("active_polar")
    if added:
        meta["variants_synthetic"] = added
    return added


def flash_scene_text(text: str, flash: dict) -> str:
    """``text`` with the camera flash rectangle (as an active_polar_flash.xml carries it, placed by every frame)
    before ``</scene>``; the passive pass's emitter sampling barely picks it, as in lit_scene_text."""
    half = [float(v) * 0.5 for v in flash["size_world"]]
    r = float(flash["radiance"])
    shape = (f'\n  <shape type="rectangle" id="{ASSIST_PREFIX}_light">\n    <transform name="to_world">\n      <matrix value="'
             f'{half[0]} 0 0 0 0 {half[1]} 0 0 0 0 -1 {float(flash["distance_m"])} 0 0 0 1" />\n    </transform>\n'
             f'    <bsdf type="null" />\n    <emitter type="{flash.get("emitter") or "polarized_area"}">'
             f'<float name="sampling_weight" value="0.001" />\n      <rgb name="radiance" value="{r},{r},{r}" />\n'
             f'      <float name="theta" value="{float(flash.get("polarizer_angle_deg") or 0.0):.4f}" />\n    </emitter>\n  </shape>')
    end = text.rindex("</scene>")
    return text[:end] + shape + "\n" + text[end:]


def lit_scene_text(xml: Path, flash_xml: Path) -> str:
    """Passive scene plus the camera-assist flash of its flash-only scene, so one resident scene renders
    both passes of a two-pass active variant. The flash is sampled directly by the flash pass, so the
    passive pass's emitter selection barely picks it (sampling_weight)."""
    flash = "".join(m.group(0) for m in ASSIST_SHAPE.finditer(flash_xml.read_text()))
    if not flash:
        raise RuntimeError(f"{flash_xml}: no {ASSIST_PREFIX}_* shape")
    flash = re.sub(r'(<emitter type="[a-z_]+">)', r'\1<float name="sampling_weight" value="0.001" />', flash)
    text = xml.read_text()
    end = text.rindex("</scene>")
    return text[:end] + flash + "\n" + text[end:]


NIR_MATERIALS = os.environ.get("OPTICALNAV_NIR_MATERIALS", "0") == "1"   # rgb2nir wrappers take a material class's value (nir_materials.py)
NIR_BAND_ID = "nir_band"
NIR_SLOTS = ("diffuse_reflectance", "specular_reflectance")  # base colours (pplastic, roughconductor)
# robomituba's NIR_PASSIVE_SCALE_POLICY (tools/infinigen/adapt_stage2_for_hssd_renderer.py): near-infrared
# radiance of a light class relative to its visible radiance (a light's colour collapses to its luminance)
NIR_DEFAULTS = {"led": 0.0, "incandescent": 0.45, "daylight": 0.75}
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


PROCEDURAL = os.environ.get("OPTICALNAV_PROCEDURAL", "1") != "0"
# path_nocaustics with runtime_settings (Mitsuba build b10 on): max_depth, rr_depth, caustics and the sky's near-infrared
# share are inputs of one integrator per pass (and polarization on or off; that one stays two recordings), written before each render, not part of the integrator
# or the recording: a viewer's camera, a robot's cameras and API views of one size share one recording (each other
# setting was a recording of its own: about 8 GB of host memory each on PH56)
RUNTIME_SETTINGS = os.environ.get("OPTICALNAV_RUNTIME_SETTINGS", "0") != "0"
# a view smaller than a size already recorded (with the same pass and settings) is rendered at that size, its field of view
# widened so the pixels keep their pitch, and its centre cut out: no recording of its own (about 8 GB of host memory and
# 80 s on PH56). Only when both margins are even, so the pixel centres fall on the recorded ones.
CROP_TO_RECORDED = os.environ.get("OPTICALNAV_CROP_TO_RECORDED", "1") != "0"
# light samples by resampled importance (path_nocaustics ris, with RUNTIME_SETTINGS): this many candidates from the light
# grid, one kept by the light it would bring, one shadow ray. Unbiased; PH56's 16 spp noise is nine tenths direct light.
# A view's "ris" overrides it (1: the plain grid sample, the same statistics as before). 0: the code left out.
# light samples through thin glass (path_nocaustics glass_nee, with RUNTIME_SETTINGS): lamps, hidden lamps and the sun light
# what is behind a pane, in every channel alike, weighed by MIS against the refraction paths (tests/test_glass_nee.py). Thin-pane
# approximation (the pane's shift ignored). On since 2026-12-23: without it hidden lamps and the sun gave no light through glass
# (GYEONGGI14_03: behind glass 1.3 to 1.9 times too dark). It costs 9-10 ms a frame where panes are in view; on PH56 an earlier version
# had 4-8x the noise at 16 spp (not measured again). A view's "glass_nee": false leaves it out, OPTICALNAV_GLASS_NEE=0 the code.
GLASS_NEE = os.environ.get("OPTICALNAV_GLASS_NEE", "1") != "0"
# window portals (path_nocaustics portal): a view's "portal": 0..0.9 aims that share of a diffuse bounce's next directions at the
# scene's glass panes (a quad each, build_portal_tab), mixed with the BSDF's by one-sample MIS. OPTICALNAV_PORTAL=1 compiles it in
# (a frozen recording then holds the pane loops); a view's "portal" 0 (the default) leaves the picture as it was.
PORTAL = os.environ.get("OPTICALNAV_PORTAL", "0") != "0"
PORTAL_MAX_PANES = int(os.environ.get("OPTICALNAV_PORTAL_PANES", "64"))
PORTAL_MIN_AREA_M2 = 0.3
# A view's "quality": "reference" (opt-in, for demos and ground truth): the defaults below for every key the view leaves
# out (what it gives wins), and at least REFERENCE_MIN_SPP samples. All are runtime settings (rt_ inputs): switching is
# no new kernel. glass_nee: not on a server started with OPTICALNAV_GLASS_NEE=0.
QUALITY_REFERENCE = {"caustics": True, "glass_nee": True, "far_albedo": False, "secondary_lod": False,
                     "max_depth": 12, "rr_depth": 10, "cap_passes": False}
REFERENCE_MIN_SPP = 1024
# a view's "temporal": {"stream": id}: OptiX's temporal denoiser, fed the stream's last output moved along the camera's
# motion (render_views, Renderer._temporal). Streams kept (least recently used dropped): each holds its last output
# and depth, a few MB at 512 x 384.
TEMPORAL_STREAMS = 8
# Fewer noise octaves after a path's first vertex (path_nocaustics secondary_lod + cyclestex): the vertices after the first
# were three quarters of PH56's GPU time (16 spp at 640 x 480: depth 2 37 ms, full 143 ms) for a sixth of its light. Biased
# (the indirect light's procedural detail): a view's "secondary_lod": false renders it exact (dataset renders).
# Far surfaces' indirect light by albedo (path_nocaustics far_albedo, with RUNTIME_SETTINGS): a pixel whose first surface
# is past FAR_ALBEDO_M[0] metres from the camera has its later vertices' BSDFs (and their procedural textures) replaced
# by a diffuse bounce with the hit shape's albedo (albedo_table), all of them past FAR_ALBEDO_M[1], at random in between.
# A view's "far_albedo": false renders it exact (dataset renders); "far_albedo_m": [near, far] moves the band.
# Off by default: the albedo table compiles every BSDF of the scene once more, on the first load (liquorS, cold kernel
# cache: first view 480 s with it, 211 s without; a 640 x 480 view then 2.3 s against 2.6 s). OPTICALNAV_FAR_ALBEDO=1.
FAR_ALBEDO = os.environ.get("OPTICALNAV_FAR_ALBEDO", "0") != "0"
# Paths that end at a table of the lights' light (path_nocaustics light_cache, lightcache.py; needs FAR_ALBEDO): a view's
# "light_cache": N ends each path at the first rough surface after N rough bounces. Approximate, for a camera that drives: off unless a
# view asks. Built into the unpolarized (mode rgb) integrators alone.
LIGHT_CACHE = FAR_ALBEDO and os.environ.get("OPTICALNAV_LIGHT_CACHE", "1") != "0"
# A moving camera's exposure in one render, each ray at a moment of its own (path_nocaustics camera_move), where it took one render per pose:
# a robot's frame of 2 x 8 spp cost 7 ms of the CPU and 7 of the GPU more than 1 x 16 (GYEONGGI14_03). Unpolarized frames without the pass cap
# (a denoised picture has none); the others keep their poses. 0: poses everywhere.
CAMERA_MOVE = os.environ.get("OPTICALNAV_CAMERA_MOVE", "1") != "0"
NO_MOVE = (0.0,) * 15
FAR_ALBEDO_M = tuple(float(v) for v in os.environ.get("OPTICALNAV_FAR_ALBEDO_M", "1,10").split(","))
# a scene of more triangles than this records passes of 16 samples whatever --freeze-spp says (Renderer.scene_freeze_spp)
# (a coarse guard: triangles say little about memory, GYEONGGI14_02's 27.8 M took 10 GB less than PH66's 30.5 M); what decides
# is the GPU memory free once the scene is loaded (Resident: under FREEZE_SPP_MIN_FREE_GB, passes of 16)
FREEZE_SPP_HEAVY_TRIS = float(os.environ.get("OPTICALNAV_FREEZE_SPP_HEAVY_TRIS", "40e6"))
# (2 GB: GYEONGGI14_02 has 10.2 GB free after its load and ends at 19.9 GB in use with passes of 16 and of 64 alike, PH66
# rendered at 64 with 2.8 GB left: the wavefront reuses what the load freed, so only a scene at the brink is held back)
FREEZE_SPP_MIN_FREE_GB = float(os.environ.get("OPTICALNAV_FREEZE_SPP_MIN_FREE_GB", "2"))
SECONDARY_LOD = os.environ.get("OPTICALNAV_SECONDARY_LOD", "0") != "0"   # off: its cyclestex side took recordings past 20 GB
# Denoiser guides: a denoised view also gets its first surfaces' diffuse albedo and normals (one ray a pixel, noiseless;
# Resident.guide_images) for the OptiX denoiser, which then tells texture and edges from noise the same way in every
# frame (without them a 16 spp frame's texture came out smeared differently from frame to frame).
DENOISE_GUIDES = os.environ.get("OPTICALNAV_DENOISE_GUIDES", "1") != "0"
# the guides show what is behind smooth glass, not the pane (guide_images through; the "aov" outputs keep the first surface)
GUIDES_THROUGH_GLASS = os.environ.get("OPTICALNAV_GUIDES_THROUGH_GLASS", "1") != "0"
# A single unpolarized RGBN view denoised without leaving the GPU (Renderer._denoise_gpu): the film, its fireflies and the guides went to the
# host and back for each band, 12.8 of a 4 spp frame's 46 ms at 512 x 384 against 3.9 on the GPU, the same pictures. 0: as before.
DENOISE_GPU = os.environ.get("OPTICALNAV_DENOISE_GPU", "1") != "0"
PRISM_LENSES: dict = {}   # Renderer._prism_lens: a robot camera's lens tables, by intrinsics and render size
JAI_GPU = os.environ.get("OPTICALNAV_JAI_GPU", "1") != "0"   # a view's JAI Fusion "camera" developed on the GPU (hw.jai_gpu); 0: hw.jai_picture on the host, 300 ms
FLIR_GPU = os.environ.get("OPTICALNAV_FLIR_GPU", "1") != "0"   # a mosaic view's polarization camera developed on the GPU (hw.flir_gpu); 0: on the host, 40 ms
# 4 since 2026-12-21 (16 from 12-19): error times render time, GYEONGGI14_02 under four lightings and BUNDANG11_08's day and night. 16 was
# never the best and takes a quarter to a third longer than 4. By day fewer still is better (BUNDANG11_08: 1, or 0); lamps in the evening want the 4.
# MIS keeps the single draw's pmf: weighing with the candidates' (about 16 x) made BUNDANG11_08's day 9 % brighter (probably
# its window panes: shadow rays pass them, other rays do not, so the two weights need not add up to one there). 0: compiled out
RIS_CANDIDATES = int(os.environ.get("OPTICALNAV_RIS", "4"))
# a frame's replays compared before they are averaged, fireflies capped (fireflies.PassCap); a view's "cap_passes": false: plain mean
CAP_PASSES = os.environ.get("OPTICALNAV_CAP_PASSES", "1") != "0"
# At the first two surfaces of a camera path, where they are smooth glass, the reflection is taken with this chance in place of Fresnel's 4 %
# (path_nocaustics glass_split): unbiased, the mirrored room in a pane comes in a quarter of the samples. A view's "glass_split"; 0: off.
GLASS_SPLIT = float(os.environ.get("OPTICALNAV_GLASS_SPLIT", "0.25"))
CAP_POSE_PASSES = 4   # replays a pose of a moving exposure needs to be compared on its own
FREEZE_DEBUG = os.environ.get("OPTICALNAV_FREEZE_DEBUG", "0") != "0"   # name what changed when a replay records
# Settling (Resident._absorb) leaves the sky map alone: its first change after a recording records the render again
# (Dr.Jit: 12 more opaque inputs, inside the envmap; 64 s on PH56, every load) while a robot or a dataset never changes
# it. The first sky-map switch in a scene records instead. OPTICALNAV_SETTLE_SKYMAP=1: settled up front, as before.
SETTLE_SKYMAP = os.environ.get("OPTICALNAV_SETTLE_SKYMAP", "0") != "0"
FREEZE_WARN_AFTER = 1 if FREEZE_DEBUG else 2   # past this many recordings Dr.Jit names the input that changed (Info)
RECORD_BOTH_PASSES = os.environ.get("OPTICALNAV_RECORD_BOTH", "0") != "0"   # light on and off recorded together
LOAD_PARALLEL = os.environ.get("OPTICALNAV_LOAD_PARALLEL", "0") != "0"   # see Resident: a cached render kernel
SCENEPACK = os.environ.get("OPTICALNAV_SCENEPACK", "1") != "0"   # see Resident: a scene's files read ahead from one pack (on by default since 12-22)
_CYCLESTEX = re.compile(r'<texture name="([a-z_]+)" type="cyclestex">(.*?)</texture>', re.S)


def _program_preview(m) -> str:
    """A ``cyclestex`` texture (a _CYCLESTEX match) as its preview: the image it reads (a reference) or its mean colour; a
    roughness slot (``alpha``) by its preview's level squared, at least 0.01 (the converter's alpha)."""
    name, body = m.group(1), m.group(2)
    ref = re.search(r'<ref name="preview" id="([^"]+)"\s*/>', body)
    col = re.search(r'<rgb name="preview" value="([^"]+)"', body)
    level = float(np.mean([float(v) for v in col.group(1).split()])) if col else 0.5
    if name == "alpha":
        return f'<float name="alpha" value="{max(level * level, 0.01):.5f}" />'
    if name == "height":   # a bumpmap's: flat (it takes one texture child with a gradient: bitmap or cyclestex, not an rgb)
        return '<texture name="height" type="cyclestex"><string name="program" value="const 0" /></texture>'
    if ref:
        return f'<ref name="{name}" id="{ref.group(1)}" />'
    return f'<rgb name="{name}" value="{col.group(1) if col else "0.5 0.5 0.5"}" />'


def roughness_key(program: str, ramps: str = "") -> str:
    """A procedural program's name in roughness_means.json: its text's hash."""
    return hashlib.sha1(f"{program}|{ramps}".encode()).hexdigest()[:16]


def roughness_means_text(text: str, folder: Path) -> tuple[str, int]:
    """Every roughness (``alpha``) program whose mean over its surfaces is in the scene's roughness_means.json
    (tools/roughness_means.py; a few KB beside base.xml, which stays as it is) gets that value: a
    view's "rough_mean" renders with a recording of its own that holds the means and none of those programs (Resident._traced).
    Returns (text, programs)."""
    try:
        means = json.loads((folder / "roughness_means.json").read_text())["means"]
    except (OSError, ValueError, KeyError):
        return text, 0
    n = 0

    def one(m):
        nonlocal n
        if m.group(1) != "alpha":
            return m.group(0)
        program, ramps = _PROGRAM_VALUE.search(m.group(2)), re.search(r'name="ramps" value="([^"]*)"', m.group(2))
        mean = means.get(roughness_key(program.group(1), ramps.group(1) if ramps else "")) if program else None
        if mean is None:
            return m.group(0)
        n += 1
        return (f'<texture name="alpha" type="cyclestex">{m.group(2)}'
                f'<float name="flat_value" value="{max(float(mean), 0.01):.5f}" /></texture>')
    return _CYCLESTEX.sub(one, text), n


def procedural_off_text(text: str) -> str:
    """Every ``cyclestex`` texture (tools/blend_to_pack.py's procedural nodes) replaced by its preview (_program_preview).
    The look before cyclestex, for speed comparisons and builds without the plugin."""
    return _CYCLESTEX.sub(_program_preview, text)


# At most this many octaves in a cyclestex noise op (0: as authored). Noise was most of the shading time: BUNDANG at
# night, 256 spp on a 3090, 13.2 -> 10.7 s a frame; its finest detail shows only up close.
NOISE_OCTAVES = float(os.environ.get("OPTICALNAV_NOISE_OCTAVES", "4"))
_NOISE_DETAIL = re.compile(r'(?<=[";])(noise \S+ \S+ )([0-9.]+)(?= )')
_BSDF_TAG = re.compile(r'<bsdf\b[^>]*?(/?)>|</bsdf>')


def load_scene(mi, text: str, parallel: bool = False):
    """mi.load_string, but a scene with shadow_pass shapes keeps its meshes apart: Mitsuba's loader merges meshes of one
    material and the merged mesh has no id, so no pane was left with the SHADOW_PASS_PREFIX shadow rays go by (the sun
    stopped at every window)."""
    if f'id="{SHADOW_PASS_PREFIX}' not in text:
        return mi.load_string(text, parallel=parallel)
    config = mi.parser.ParserConfig(mi.variant())
    config.merge_meshes, config.parallel = False, parallel
    state = mi.parser.parse_string(config, text)
    mi.parser.transform_all(config, state)
    return mi.parser.instantiate(config, state)


def noise_octaves_text(text: str, cap: float = NOISE_OCTAVES) -> str:
    """Every cyclestex ``noise`` op (x dims detail ...) with a constant detail above ``cap`` cut to it."""
    if cap <= 0:
        return text
    return _PROGRAM_VALUE.sub(lambda p: _NOISE_DETAIL.sub(
        lambda m: m.group(1) + (f"{cap:g}" if float(m.group(2)) > cap else m.group(2)), p.group(0)), text)


def _flattened_blend(block: str) -> str | None:
    """blend(blend(A, B, w1), A, w2) as blend(A, B, w1 (1 - w2)), the same BSDF with A evaluated once; None: not that."""
    def parts(e):
        kids = [c for c in e if c.tag in ("bsdf", "ref") and c.get("name") != "weight"]
        w = [c for c in e if c.get("name") == "weight"]
        return kids, (w[0] if len(w) == 1 and w[0].tag == "float" else None)

    def canon(e):
        return e.tag, sorted((k, v) for k, v in e.attrib.items() if k != "id"), [canon(c) for c in e]

    outer = ET.fromstring(block)
    kids, w2 = parts(outer)
    if w2 is None or len(kids) != 2 or kids[0].get("type") != "blendbsdf":
        return None
    inner, w1 = parts(kids[0])
    if w1 is None or len(inner) != 2 or canon(inner[0]) != canon(kids[1]):
        return None
    w2.set("value", repr(float(w1.get("value")) * (1.0 - float(w2.get("value")))))
    for c in kids:
        outer.remove(c)
    outer.extend(inner)
    outer.tail = None
    return ET.tostring(outer, encoding="unicode")


FLATTEN_BLENDS = os.environ.get("OPTICALNAV_FLATTEN_BLENDS", "1") != "0"


def flatten_blends_text(text: str) -> str:
    """Every nested blendbsdf that evaluates one material twice flattened (_flattened_blend); the rest stays as it is."""
    opened, spans = [], []
    for m in _BSDF_TAG.finditer(text):
        if m.group(0) == "</bsdf>":
            start, blend = opened.pop()
            if blend:
                spans.append((start, m.end()))
        elif not m.group(1):
            opened.append((m.start(), 'type="blendbsdf"' in m.group(0)))
    out, done = [], 0
    for start, end in sorted(spans):
        if start >= done and (flat := _flattened_blend(text[start:end])) is not None:
            out += [text[done:start], flat]
            done = end
    return "".join(out) + text[done:]


# Distinct procedural programs a scene keeps (the most used; the rest as their previews). Each distinct program is code of its
# own in the render kernel: floorM2 (289) died of host memory in its first recording, shopL (135) spent 24 min in OptiX
# codegen on one kernel of 5.7 M ops. 0: no limit.
PROGRAM_MAX = int(os.environ.get("OPTICALNAV_PROGRAM_MAX", "200"))
_PROGRAM_VALUE = re.compile(r'<string name="program" value="([^"]*)"')


_IMAGE_RADIANCE = re.compile(r'<texture name="radiance" type="bitmap">(.*?)</texture>', re.S)


def uniform_image_emitters_text(text: str) -> tuple[str, int]:
    """Every emitter with an image radiance (blend_to_pack's textured emission: a street card, a screen) behind a bandscale
    that reports it as not spatially varying (``sample_uniform``; factors 1 in both bands: the same values). The area light
    then samples its shape by area and reads the image where a sample lands. Sampled by the image instead, it maps each
    sample to the surface through Mesh::eval_parameterization, a UV-space scene built lazily and dropped whenever the
    mesh's vertices change (settling lifts every light): rebuilt inside a recording it failed ("memcpy_async ... source
    pointer unknown"), rebuilt before a replay the replay crashed (segfault, the old scene's handle). Returns the count."""
    out, n = _IMAGE_RADIANCE.subn(
        lambda m: '<texture name="radiance" type="bandscale"><boolean name="sample_uniform" value="true" />'
                  '<float name="nir" value="1" /><texture name="nested" type="bitmap">' + m.group(1) + '</texture></texture>',
        text)
    return out, n


def program_budget_text(text: str, keep: int = PROGRAM_MAX) -> tuple[str, int]:
    """``text`` with at most ``keep`` distinct cyclestex programs: those used by the most textures stay, the others become
    their previews (_program_preview). Returns (text, programs demoted)."""
    if keep <= 0:
        return text, 0
    uses = Counter(p.group(1) for m in _CYCLESTEX.finditer(text) for p in [_PROGRAM_VALUE.search(m.group(2))] if p)
    if len(uses) <= keep:
        return text, 0
    kept = {p for p, _ in sorted(uses.items(), key=lambda pu: (-pu[1], len(pu[0])))[:keep]}

    def one(m):
        p = _PROGRAM_VALUE.search(m.group(2))
        return m.group(0) if p is None or p.group(1) in kept else _program_preview(m)
    return _CYCLESTEX.sub(one, text), len(uses) - keep


def nir_scene_text(text: str) -> str:
    """Wrap every base-colour slot in an ``rgb2nir`` texture switched by one shared ``nir_band`` value, so
    the loaded scene renders the visible or the pseudo near-infrared band (robomituba's pseudo_nir_albedo,
    computed per lookup: no second set of textures). A shape whose material falls into a class of
    nir_materials (black plastic, wood, ...) also gets a reference to that class's shared uniform (``override``): -1 there
    (the default, view field ``nir_materials`` off) leaves the pseudo value, the class's value replaces it."""
    slots = "|".join(NIR_SLOTS)
    # the shared switch, and the shared range the pseudo near-infrared reflectance is mapped onto (Look.nir_range)
    band = f'<ref name="band" id="{NIR_BAND_ID}" /><ref name="low" id="nir_low" /><ref name="high" id="nir_high" />'

    def wrap(block: str, refs: str, extra: str = "") -> str:
        """``refs`` on every slot; ``extra`` (a material class's override or line) on the diffuse colour's only."""
        def refs_of(slot: str) -> str:
            return refs + (extra if slot == "diffuse_reflectance" else "")
        block = re.sub(rf'<texture name="({slots})" type="([a-z_]+)">(.*?)</texture>',
                       lambda m: (f'<texture name="{m.group(1)}" type="rgb2nir"><texture name="nested" type="{m.group(2)}">'
                                  f'{m.group(3)}</texture>{refs_of(m.group(1))}</texture>'), block, flags=re.S)
        return re.sub(rf'<rgb name="({slots})" value="([^"]*)"\s*/>',
                      lambda m: (f'<texture name="{m.group(1)}" type="rgb2nir"><rgb name="nested" value="{m.group(2)}" />'
                                 f'{refs_of(m.group(1))}</texture>'), block)

    by_shape, by_def = nir_materials.assign(text) if NIR_MATERIALS else ({}, {})
    classes = collections.Counter(by_shape.values())

    def definition(m):   # a BSDF defined once and referenced by shapes: its first user's class
        return m.group(1) + wrap(m.group(3), band, nir_materials.refs(by_def.get(m.group(2)))) + m.group(4)

    def shape(m):   # a shape's own BSDFs
        return m.group(1) + wrap(m.group(3), band, nir_materials.refs(by_shape.get(m.group(2)) if "pplastic" in m.group(3) else None)) + m.group(4)
    text = nir_materials._BSDF_DEF.sub(definition, text)
    text = nir_materials._SHAPE.sub(shape, text)
    text = wrap(text, band)   # the slots left (materials outside shapes): no class
    if NIR_MATERIALS:
        print("[nir] material classes (shapes): " + ", ".join(f"{k} {n}" for k, n in classes.most_common() if k)
              + f"; pseudo (no pplastic) {classes.get(None, 0)}", flush=True)
    opening = re.search(r"<scene\b[^>]*>", text)
    declare = (f'\n  <texture type="uniform" id="{NIR_BAND_ID}"><float name="value" value="{uniform_tag(NIR_BAND_ID)}" />'
               f'</texture>')
    return text[:opening.end()] + declare + text[opening.end():]


LIGHTING = {"none": (), "fixtures": ("fixture",), "all": ("fixture", "fill")}  # light groups kept per mode
LIGHT_GROUPS = ("fixture", "fill", "lamp")  # lamp: lights added to lamps the scene left dark (lamp_lights_text)


BAND_UNIFORMS = ("light_rgb_fixture", "light_rgb_fill", "light_nir_fixture_led", "light_nir_fixture_incandescent",
                 "light_nir_fill_led", "light_nir_fill_incandescent", "flash_rgb", "flash_nir", "nir_band",
                 "light_rgb_lamp", "light_nir_lamp_led", "light_nir_lamp_incandescent", "nir_low", "nir_high") + (nir_materials.UNIFORMS if NIR_MATERIALS else ())


def uniform_tag(name: str) -> float:
    """A distinct value to declare a shared uniform with. The loader merges objects with equal properties
    (merge_equivalent): uniforms declared alike (0, 1) became one object that every switch wrote at once.
    Each is found after loading by its tag (Resident) and then given its real value."""
    return round(0.731019 + 0.001317 * BAND_UNIFORMS.index(name), 6)  # odd values: no scene uniform holds one


def band_lights_text(text: str, classes: dict[str, str], groups: dict[str, str]) -> str:
    """Every area emitter's radiance behind a ``bandscale`` texture, scaled per band by shared uniforms: an
    indoor light by ``light_rgb_<group>`` and ``light_nir_<group>_<class>`` (group: fixture or fill, class:
    led or incandescent), the camera flash by ``flash_rgb`` and ``flash_nir``. One render then lights each
    band right (a batch sensor's second slot, or ``nir_band``), and a level or lighting mode is a few
    values written, never a light's own radiance."""
    band = f'<ref name="band" id="{NIR_BAND_ID}" />'
    seen: dict[str, int] = {}

    def own(value: str) -> str:
        """The value, a hair apart from every earlier light's same value: Mitsuba's loader merges equal objects, and
        equal bandscale textures became one, written through one light's key (GYEONGGI14_02: 152 lights, 14 radiance
        parameters; turning one light off turned off every light of its colour). The k-th repeat times 1 + k 2^-20."""
        k = seen.get(value, 0)
        seen[value] = k + 1
        if k == 0:
            return value
        try:
            f = 1.0 + k * 2.0 ** -20
            return " ".join(f"{float(v) * f:.9g}" for v in value.replace(",", " ").split())
        except ValueError:
            return value

    def shape(m):
        sid, body = m.group(2), m.group(3)
        flash = sid.startswith(ASSIST_PREFIX)
        group = groups.get(sid, "fixture")
        rgb_id, nir_id = (("flash_rgb", "flash_nir") if flash else
                          (f"light_rgb_{group}", f"light_nir_{group}_{classes.get(sid, 'led')}"))
        body = re.sub(r'<rgb name="radiance" value="([^"]*)"\s*/>',
                      lambda r: (f'<texture name="radiance" type="bandscale"><rgb name="nested" value="{own(r.group(1))}" />'
                                 f'<ref name="rgb" id="{rgb_id}" /><ref name="nir" id="{nir_id}" />{band}</texture>'), body)
        return f'\n  <shape type="{m.group(1)}" id="{sid}">{body}\n  </shape>'

    text = re.sub(r'\n  <shape type="([a-z_]+)" id="([^"]+)">(.*?)\n  </shape>',
                  lambda m: shape(m) if '<emitter type="' in m.group(3) else m.group(0), text, flags=re.S)

    def delta(m):   # a point or spot light (point_light_xml): its intensity, as a shape's radiance
        sid, body = m.group(2), m.group(3)
        group = groups.get(sid, "fixture")
        body = re.sub(r'<rgb name="intensity" value="([^"]*)"\s*/>',
                      lambda r: (f'<texture name="intensity" type="bandscale"><rgb name="nested" value="{own(r.group(1))}" />'
                                 f'<ref name="rgb" id="light_rgb_{group}" /><ref name="nir" id="light_nir_{group}_'
                                 f'{classes.get(sid, "led")}" />{band}</texture>'), body)
        return f'\n  <emitter type="{m.group(1)}" id="{sid}">{body}\n  </emitter>'

    text = DELTA_LIGHT.sub(delta, text)
    opening = re.search(r"<scene\b[^>]*>", text)
    declare = "".join(f'\n  <texture type="uniform" id="{u}"><float name="value" value="{uniform_tag(u)}" />'
                      f'</texture>' for u in BAND_UNIFORMS if u != NIR_BAND_ID)
    return text[:opening.end()] + declare + text[opening.end():]


_UNIT_RECT: list[Path] = []
_UNIT_DISK: list[Path] = []


_TAG = re.compile(r'<!--.*?-->|<(/?)([A-Za-z_][\w.:-]*)((?:[^>"]|"[^"]*")*?)(/?)>', re.S)
_REF_ID = re.compile(r'<ref\b[^>]*\bid="([^"]+)"')
_ATTR_ID = re.compile(r'\bid="([^"]+)"')


def strip_unreferenced(text: str, keep=()) -> tuple[str, int]:
    """Drop top-level <bsdf> and <texture> elements nothing refers to (no <ref id=...> outside the dropped
    ones), until none is left: Mitsuba loads every top-level object, and Dr.Jit traces every registered
    BSDF into a render's material call, dead or not. A Device 1 apartment's base.xml carries 562 shared
    BSDFs that no shape uses (its shapes have inline ones): ~3/4 of a recording's tracing and codegen, and
    1724 textures loaded for nothing. ``keep``: ids the server looks up by itself. Returns (text, count)."""
    spans, depth, open_ = [], 0, None
    for m in _TAG.finditer(text):
        if m.group(0).startswith("<!--"):
            continue
        closing, name, attrs, self_closing = m.groups()
        if closing:
            depth -= 1
            if depth == 1 and open_ is not None and open_[1] == name:
                spans.append((open_[0], m.end(), open_[2]))
                open_ = None
            continue
        if depth == 1 and name in ("bsdf", "texture"):
            found = _ATTR_ID.search(attrs)
            if self_closing:
                spans.append((m.start(), m.end(), found.group(1) if found else None))
            else:
                open_ = (m.start(), name, found.group(1) if found else None)
        if not self_closing:
            depth += 1

    def without(removed: set) -> str:
        out, last = [], 0
        for i in sorted(removed, key=lambda i: spans[i][0]):
            out.append(text[last:spans[i][0]])
            last = spans[i][1]
        return "".join(out) + text[last:]

    keep, removed = set(keep), set()
    while True:  # an element only a dropped one referred to goes too
        refs = set(_REF_ID.findall(without(removed)))
        dead = {i for i, (_, _, sid) in enumerate(spans)
                if i not in removed and sid is not None and sid not in refs and sid not in keep}
        if not dead:
            return without(removed), len(removed)
        removed |= dead


def shared_temp_file(name: str, write) -> Path:
    """A small file every server on this host uses, at one path (it is named in the scene XML). ``write(path)`` fills a
    file of this process, which then takes the name in one step: another server never reads it half written."""
    import tempfile

    path = Path(tempfile.gettempdir()) / name
    fd, part = tempfile.mkstemp(prefix=path.stem + "_", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    try:
        write(Path(part))
        os.chmod(part, 0o644)
        os.replace(part, path)
    except BaseException:
        Path(part).unlink(missing_ok=True)
        raise
    return path


def unit_rectangle_ply() -> Path:
    """Mitsuba's ``rectangle`` as a two-triangle PLY mesh (the same vertices, uvs and emitting side)."""
    if not _UNIT_RECT:
        text = ("ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\n"
                "property float z\nproperty float u\nproperty float v\nelement face 2\n"
                "property list uchar int vertex_indices\nend_header\n"
                "-1 -1 0 0 0\n1 -1 0 1 0\n1 1 0 1 1\n-1 1 0 0 1\n3 0 1 2\n3 2 3 0\n")
        _UNIT_RECT.append(shared_temp_file("opticalnav_unit_rectangle.ply", lambda p: p.write_text(text)))
    return _UNIT_RECT[0]


def unit_disk_ply(segments: int = 32) -> Path:
    """A unit disk in z = 0 facing +z, as a PLY fan (a pendant's glowing opening; moved by its vertices like
    the rectangle lights, so lighting modes never re-record)."""
    if not _UNIT_DISK:
        rim = [(math.cos(2 * math.pi * i / segments), math.sin(2 * math.pi * i / segments)) for i in range(segments)]
        verts = ["0 0 0 0.5 0.5"] + [f"{x:.6f} {y:.6f} 0 {0.5 + 0.5 * x:.6f} {0.5 + 0.5 * y:.6f}" for x, y in rim]
        faces = [f"3 0 {i + 1} {(i + 1) % segments + 1}" for i in range(segments)]  # counter-clockwise from +z
        text = ("ply\nformat ascii 1.0\n" f"element vertex {len(verts)}\n"
                "property float x\nproperty float y\nproperty float z\nproperty float u\nproperty float v\n"
                f"element face {segments}\nproperty list uchar int vertex_indices\nend_header\n"
                + "\n".join(verts + faces) + "\n")
        _UNIT_DISK.append(shared_temp_file(f"opticalnav_unit_disk_{segments}.ply", lambda p: p.write_text(text)))
    return _UNIT_DISK[0]


def lights_as_meshes(text: str, ids) -> str:
    """Rectangle lights as PLY meshes. A lighting mode lifts a removed light out of the room; for a
    rectangle that is a write of its to_world, and the first such write after a recording changed the
    frozen render's inputs (64 opaque variables per rectangle) and recorded again. A mesh moves by its
    vertices, which a replay takes as they are."""
    ply = unit_rectangle_ply()
    for sid in ids:
        text = text.replace(f'<shape type="rectangle" id="{sid}">',
                            f'<shape type="ply" id="{sid}">\n    <string name="filename" value="{ply}" />')
    return text


_LAMP = re.compile(r"^(\w*(?:Lamp|CeilingLight|Sconce|Chandelier|Pendant)\w*)Factory")
PLACEHOLDER = "PointLampFactory"  # in the id of every light box robomituba's importer makes
_SPAWN = re.compile(r"_(\d+)_\.spawn_asset_(\d+)$")
FIXTURE = "fixture"  # the kind of a lamp found by position alone (pair_lamp_lights), whatever its name
# a part named as the one that glows (a kit's "..._ir_led_panel_2"): of a ceiling fixture, only it glows
_GLOWING_PART = re.compile(r"led|panel|diffuser|bulb|glow|emissi|lens", re.I)
ORPHAN_DOWNLIGHT_R = 0.1  # m: the round downlight a light by no fixture becomes (instead of a 0.6 m square)


def notes_from_shapes(shapes: dict) -> list[dict]:
    """For a scene file written without opticalnav-obj notes (the oldest packs): what pair_lamp_lights needs, from
    the shapes themselves. A lamp by its id (``DeskLampFactory_<seed>_.spawn_asset_<n>``), a light box by its id,
    radiance and to_world scale (a rectangle's and a cube's half sides). Pairs by seed and spawn id only."""
    out = []
    for sid, m in shapes.items():
        if "__part_" in sid:
            continue
        if PLACEHOLDER in sid and "<emitter" in m.group(3):
            rgb = re.search(r'name="radiance" value="([^"]+)"', m.group(3))
            scale = {a: float(v) for a, v in re.findall(r'<scale\b[^>]*?\b([xyz])="([-\d.e]+)"', m.group(3))}
            sx, sy = 2 * scale.get("x", 1.0), 2 * scale.get("y", 1.0)
            size = [sx, 0.0, sy] if m.group(1) == "rectangle" else [sx, sy, 2 * scale.get("z", 1.0)]
            out.append({"id": sid, "is_emitter": True, "label": f"light:{sid}",
                        "emitter_radiance": [float(v) for v in rgb.group(1).replace(",", " ").split()] if rgb else None,
                        "geometry": {"size_m": size}})
        elif _LAMP.match(sid) and _SPAWN.search(sid):
            out.append({"id": sid, "label": sid})
    return out


_PART = re.compile(r"^(.+)__part_\d+$")


def whole_lamps(notes: list[dict]) -> list[dict]:
    """``notes`` with the parts of a lamp (``<id>__part_<n>``, the base id without a note of its own, its label a lamp's
    (_LAMP)) as one note: id the base, label the first part's, box the parts' union (centre x/z, size_m, base_height_m)."""
    groups: dict[str, list[dict]] = {}
    for o in notes:
        m = _PART.match(str(o.get("id") or ""))
        if m and not o.get("is_emitter") and _LAMP.match(str(o.get("label", ""))) and (o.get("geometry") or {}).get("center"):
            groups.setdefault(m.group(1), []).append(o)
    if not groups:
        return notes
    have = {o.get("id") for o in notes}
    out, done = [], set()
    for o in notes:
        m = _PART.match(str(o.get("id") or ""))
        base = m.group(1) if m else None
        if base not in groups or base in have:
            out.append(o)
            continue
        if base in done:
            continue
        done.add(base)
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for p in groups[base]:
            g = p["geometry"]
            sx, sy, sz = (float(v) for v in g.get("size_m") or [0.0, 0.0, 0.0])
            b = float(g.get("base_height_m") or 0.0)
            (cx, cz) = (float(v) for v in g["center"])
            lo = np.minimum(lo, [cx - sx / 2, b, cz - sz / 2])
            hi = np.maximum(hi, [cx + sx / 2, b + sy, cz + sz / 2])
        whole = dict(groups[base][0], id=base)
        whole["geometry"] = dict(groups[base][0]["geometry"], center=[float((lo[0] + hi[0]) / 2), float((lo[2] + hi[2]) / 2)],
                                 size_m=[float(v) for v in hi - lo], base_height_m=float(lo[1]))
        out.append(whole)
    return out


_SPAWN_NO = re.compile(r"\.spawn_asset_(\d+)")  # an id's first spawn number (a light's names its fixture's)


def pair_lamp_lights(notes: list[dict]) -> tuple[list[dict], dict, dict, list[dict]]:
    """The importer's light boxes (``PointLampFactory`` ids, a 0.6 m square or flat cube each) and the lamps that
    glow with them: (lamps, lamp id -> kind, lamp id -> its light, the lights left with no fixture).

    0. By the importer's own tag: a light whose note has ``metadata.fixture_id`` (apps/import_infinigen_scene.py,
       from the fixture mesh whose bounding box holds the light) takes that object. A light tagged ``null`` is
       one the importer found no fixture mesh for (kit_svc, sun, fill, windows): an orphan, whatever lies near.
       Several lights tagged with one object (the importer merges a track rail or a row of hanging bars into one
       mesh, so every spot on it names it) stay lights at their own places, as orphans: the mesh does not glow.
       A tag naming no object of the scene falls through to the rules below; a scene without tags only has them.
    1. By name: a lamp whose label names a lamp (_LAMP) takes the light of its factory seed and spawn id, else the
       nearest light with no seed of its own within 0.75 of its width (hand-built kits name lights by role:
       ``PointLampFactory_pendant_.spawn_asset_3``). A named lamp with no light stays a lamp (a dark one).
    2. By position, whatever the names: a light still alone takes the nearest asset (an id, a ``...Factory``
       label) whose footprint holds it (10 cm to spare) and whose height is within 0.6 m of it; of those, the one
       whose centre is nearest (1 cm steps), on a tie the one whose spawn number the light's id carries
       (``..._track_.spawn_asset_4_2`` -> ``TrackSpotFactory_<seed>_.spawn_asset_4``: cafeP_minimal's middle track
       spots sit at their 6 m rail's centre, and the rail, first in the list, won the tie and glowed whole): a track spot, a ceiling fixture of a kit, any fixture a new kit brings. Kind FIXTURE:
       what glows follows from its parts.
    3. Whatever is still alone (a light the importer placed by no mesh) is an orphan.

    A lamp written as parts, one note each (``<lamp>__part_<n>``: the .blend converter's split objects), is one
    lamp here, its box their union: paired alone, a pendant's cord took the light and glowed whole (cafeP_minimal)."""
    notes = whole_lamps(notes)
    lights = [o for o in notes if o.get("is_emitter") and PLACEHOLDER in str(o.get("id", ""))]
    keyed = {_SPAWN.search(o["id"]).groups(): o for o in lights if _SPAWN.search(o["id"])}
    loose = [o for o in lights if not _SPAWN.search(o["id"]) and (o.get("geometry") or {}).get("center")]
    lamps = [o for o in notes if not o.get("is_emitter") and o.get("id") and _LAMP.match(str(o.get("label", "")))]
    kinds = {o["id"]: _LAMP.match(o["label"]).group(1) for o in lamps}
    paired: dict[str, dict] = {}
    objects = {o["id"]: o for o in notes if not o.get("is_emitter") and o.get("id")}
    no_fixture = set()  # lights that stay where they are: tagged with no fixture, or sharing one with others
    shared = Counter((L.get("metadata") or {}).get("fixture_id") for L in lights)
    for light in lights:
        md = light.get("metadata") or {}
        if "fixture_id" not in md:
            continue
        fid = md["fixture_id"]
        if not fid or shared[fid] > 1:
            no_fixture.add(light["id"])
        elif fid in objects and fid not in paired:
            paired[fid] = light
            if fid not in kinds:
                lamps.append(objects[fid])
                kinds[fid] = _LAMP.match(str(objects[fid].get("label", ""))).group(1) \
                    if _LAMP.match(str(objects[fid].get("label", ""))) else FIXTURE
    tagged = {L["id"] for L in paired.values()}
    loose = [o for o in loose if o["id"] not in tagged]
    for o in lamps:
        if o["id"] in paired:
            continue
        spawn = _SPAWN.search(o["id"])
        light = keyed.get(spawn.groups()) if spawn else None
        if light is not None and light["id"] in tagged:
            light = None
        g = o.get("geometry") or {}
        if light is None and loose and g.get("center"):
            near = min(loose, key=lambda L: math.dist(L["geometry"]["center"], g["center"]))
            reach = 0.75 * max(float(v) for v in (g.get("size_m") or [0.0, 0.0, 0.0])[::2])
            if math.dist(near["geometry"]["center"], g["center"]) <= reach:
                light = near
                loose.remove(near)
        if light is not None:
            paired[o["id"]] = light
    taken = {L["id"] for L in paired.values()}
    named = {o["id"] for o in lamps}
    assets = [o for o in notes if not o.get("is_emitter") and o.get("id") and o["id"] not in named
              and "Factory" in str(o.get("label", "")) and (o.get("geometry") or {}).get("center")]

    def height(o: dict) -> tuple[float, float]:  # (base, top) as the note has them
        g = o.get("geometry") or {}
        base = float(g.get("base_height_m") or 0.0)
        return base, base + float((g.get("size_m") or [0.0, 0.0, 0.0])[1])

    orphans = []
    for light in lights:
        if light["id"] in taken:
            continue
        if light["id"] in no_fixture:
            orphans.append(light)
            continue
        g = light.get("geometry") or {}
        if not g.get("center"):
            orphans.append(light)
            continue
        (x, z), (lo, hi) = g["center"], height(light)
        y = (lo + hi) / 2
        spawn_no = (_SPAWN_NO.search(light["id"]) or [None, None])[1]
        fits = []
        for o in assets:
            c, s = o["geometry"]["center"], [float(v) for v in o["geometry"].get("size_m") or [0.0, 0.0, 0.0]]
            b, t = height(o)
            if abs(x - c[0]) <= s[0] / 2 + 0.1 and abs(z - c[1]) <= s[2] / 2 + 0.1 and b - 0.6 <= y <= t + 0.6:
                d = math.dist((x, z), c)
                same = spawn_no is not None and spawn_no == (_SPAWN_NO.search(o["id"]) or [None, None])[1]
                fits.append((round(d / 0.01), not same, d, o))
        if not fits:
            orphans.append(light)
            continue
        o = min(fits, key=lambda f: f[:3])[3]  # a tie by centre: the one the light's id names (a spot, not its rail)
        assets.remove(o)
        lamps.append(o)
        kinds[o["id"]] = FIXTURE
        paired[o["id"]] = light
    return lamps, kinds, paired, orphans


def cone_recess(radius: float, height: float, cone_deg: float) -> tuple[float, float]:
    """(depth, gain) to make a glowing disk of ``radius`` under a housing ``height`` tall shine in a cone of
    ``cone_deg`` (a Blender spot's spot_size). The disk is set back inside the housing by the depth at which the
    housing's mouth, the same radius, is seen under the cone's half angle (radius / tan(half)), at most 85% of the
    housing's height; its walls then cut what leaves to a cone, with no emitter that has a direction (every
    emitter here is a Lambertian area light, which the light levels, groups and bands all act on). The walls take
    flux that Blender's spot keeps (a spot is a point light cut to its cone), so the radiance is raised by
    1 / F, F the share of a Lambertian disk's flux that reaches a coaxial disk of the same radius across the
    depth ( (X - sqrt(X^2 - 4)) / 2 with X = 2 + (depth / radius)^2 ), at most 3: the walls (metal) reflect some."""
    half = math.radians(min(max(cone_deg, 5.0), 170.0) / 2.0)
    depth = min(0.85 * max(height, 0.0), radius / math.tan(half))
    x = 2.0 + (depth / max(radius, 1e-6)) ** 2
    share = 0.5 * (x - math.sqrt(max(x * x - 4.0, 0.0)))
    return depth, min(3.0, 1.0 / max(share, 1e-6))


IMPORTER_WATTS = 0.025  # the importer's box radiance, colour-free, is 1 + IMPORTER_WATTS x the Blender light's watts


def lamp_lights_text(text: str, mesh_info=None, lit: bool = True, mesh_bounds=None,
                     blender_power: bool = False, watt_gain: float = 1.0) -> tuple[str, list[str]]:
    """Lamps glow from their own parts instead of from boxes. Infinigen spawns a light (``PointLampFactory``) with
    only some of its lamps; robomituba's importer turns those into a flat emitter cube (0.6 x 0.6 x 0.08 m) at a
    desk or floor lamp's top and a 0.6 m square under a ceiling light, and the other lamps stay dark. A lamp is
    lit when a light shares its factory seed and spawn id (``DeskLampFactory_<seed>_.spawn_asset_<n>`` and
    ``light_.._PointLampFactory_<seed>_.spawn_asset_<n>``).

    * A lit lamp (``lit``): its light's power (radiance x emitting area) moves to the lamp's glowing part and the
      box goes: a desk or floor lamp's shade, every non-metal part of a ceiling light or chandelier. Labelled
      ``light:fixture:<lamp>``, so it stays in the scene's own lights (group "fixture", lighting modes) with the
      box's class. The boxes stuck out of the shades as glowing slabs and turned every lamp into a square.
    * A dark lamp: its shade gets an area emitter at the power of the scene's lamp lights of the same kind (desk,
      floor, ...; else their mean), group ``lamp`` (dark unless a view asks for it).

    A shade is, of the lamp's parts that are not metal, the one whose bottom is highest (the shade sits on the
    stand). A light hidden inside the shade, as first tried, reached the room only through paths that bounced
    into the shade and hit it by chance: fireflies over every wall (464 vs 49 bright outliers in a 256 spp view).
    A glowing part is sampled directly from everywhere. ``mesh_info(shape_type, filename)`` gives a part's
    (surface area, lowest y in its own frame): both sides of a shell emit. Without it, only a dark lamp with one
    non-metal part is lit (a cylinder from the lamp's recorded size standing in for its area) and lit lamps keep
    their boxes. Returns (text, the ids of the parts that now emit).

    Which lamp a light belongs to: pair_lamp_lights, by name and then by position. A fixture found by position
    alone (a kit's track spot or ceiling fixture, whatever it is called) glows as its parts say: all metal, from
    a disk across its opening (as a pendant's dome); flat (half as tall as wide), from its named diffuser (``led``,
    ``panel``, ...) or else every part that is not metal (as a ceiling light); else from its shade, or whole if
    it is one part. A light by no fixture at all
    becomes a round downlight (ORPHAN_DOWNLIGHT_R) where its square hung, at the square's power: no light of
    the scene stays a square (tools/light_audit.py lists what a scene's lights pair with).

    A pendant with a metal dome glows from a disk across the dome's opening, facing down, given
    ``mesh_bounds(shape_type, shape_body)`` (a part's world bounding box). Its bulb, the first try, held the
    light box's power in ~0.02 m2: a source that bright and small left fireflies on every glossy surface of
    the room. The disk spreads it over ~6x the area and is sampled directly from below. Without a dome
    (or the callback) the pendant glows from its lowest non-metal part, the bulb (its highest is the cord).

    ``blender_power``: a light with ``metadata.light.energy`` (Blender watts; not a SUN), or in a scene imported before the
    light export one whose watts the importer's radiance gives back (1 + 0.025 W, checked on 17 lights of 3 scenes
    and on the 3 kinds of stillroom's lights against its Cycles dump), glows at Blender's own
    power: a radiant flux of energy / pi (a point light's intensity is energy / (4 pi^2) W/sr, an area light's radiance
    energy / (pi^2 area)); a spot keeps the point light's intensity inside its cone. The importer's box radiance came
    to 1/7.5 of that for floorG's 60 W area lights and 1/3.5 to 1/10 for its point lights (its spots match)."""
    raw: dict[str, str] = {}  # note id -> the note as written, to drop a replaced box's note
    notes = []
    for note in re.findall(r"<!--opticalnav-obj:(\{.*?\})-->", text):
        try:
            obj = json.loads(note)
        except ValueError:
            continue
        notes.append(obj)
        if obj.get("id"):
            raw[obj["id"]] = note
    shapes = {m.group(2): m for m in re.finditer(r'\n  <shape type="([a-z_]+)" id="([^"]+)">(.*?)\n  </shape>', text, re.S)}
    lamps, kinds, paired, orphans = pair_lamp_lights(notes or notes_from_shapes(shapes))

    def blender_light(light: dict | None) -> tuple[str, float] | None:
        """(type, Blender watts) of a light when ``blender_power``: from metadata.light, else read back from the
        importer's box radiance (see IMPORTER_WATTS) for a scene imported before the light export; a SUN has no power
        here."""
        if not blender_power or not light:
            return None
        info = (light.get("metadata") or {}).get("light") or {}
        if info.get("energy"):
            return (info.get("type"), float(info["energy"])) if info.get("type") != "SUN" else None
        rad = light.get("emitter_radiance")
        if not rad or not str(light.get("id", "")).startswith("light_") or "softbox" in str(light["id"]):
            return None
        watts = (max(float(v) for v in rad) * float(light.get("emitter_intensity") or 1.0) - 1.0) / IMPORTER_WATTS
        if watts <= 0:
            return None
        kind = "SPOT" if "_track_" in light["id"] else "AREA" if "_hung_" in light["id"] else "POINT"
        return kind, watts

    def from_blender(light: dict | None) -> bool:
        return blender_light(light) is not None

    def light_power(light: dict) -> float | None:
        """Emitted power / pi of an importer's light box: radiance x its emitting area (``blender_power``: the
        light's own Blender energy / pi^2, the same measure)."""
        known = blender_light(light)
        if known is not None:
            # a spot keeps a point light's intensity inside its cone (energy / 4 pi^2 W/sr), which is what a
            # Lambertian disk's radiance x area gives on its axis
            return known[1] * watt_gain / ((4.0 if known[0] == "SPOT" else 1.0) * math.pi ** 2)
        if not light.get("emitter_radiance"):
            return None
        sx, sy, sz = (float(v) for v in (light.get("geometry") or {}).get("size_m") or [0.6, 0.08, 0.6])
        rad = float(np.mean(light["emitter_radiance"])) * float(light.get("emitter_intensity") or 1.0)
        kind = shapes[light["id"]].group(1) if light["id"] in shapes else "cube"
        return rad * (sx * sz if kind in ("rectangle", "disk") else 2 * (sx * sz + sx * sy + sy * sz))

    def tint(light: dict | None) -> tuple[float, float, float]:
        """The colour of a light that glows at its Blender power (``blender_power``): its metadata.light.color,
        else the importer's radiance over its largest channel (Blender's colour: the largest channel 1); white
        otherwise (a lamp the scene has no light for, or the importer's own power)."""
        if blender_light(light) is None:
            return (1.0, 1.0, 1.0)
        info = (light.get("metadata") or {}).get("light") or {}
        col = np.asarray(info.get("color") or light.get("emitter_radiance") or [1.0] * 3, float)
        col = col / max(float(col.max()), 1e-9) if not info.get("color") else col
        return tuple(float(c) for c in col[:3])

    def disk(sid: str, r: float, center, rad: float, note: dict, aim=None, col=(1.0, 1.0, 1.0)) -> None:
        """A disk of radius r facing the floor (or ``aim``, a unit vector), centred at ``center`` (x, y, z), glowing
        at ``rad``."""
        tilt = ""
        if aim is not None:  # turn the floor-facing normal (0, -1, 0) onto aim
            axis = np.cross([0.0, -1.0, 0.0], aim)
            sin = float(np.linalg.norm(axis))
            if sin > 1e-3:
                axis /= sin
                angle = math.degrees(math.atan2(sin, float(np.dot([0.0, -1.0, 0.0], aim))))
                tilt = (f'\n      <rotate x="{axis[0]:.6f}" y="{axis[1]:.6f}" z="{axis[2]:.6f}" angle="{angle:.4f}" />')
        xml.append(f'\n  <shape type="ply" id="{sid}">\n    <string name="filename" value="{unit_disk_ply()}" />'
                   f'\n    <transform name="to_world">\n      <scale value="{r:.6f}" />'
                   f'\n      <rotate x="1" angle="90" />{tilt}'  # +z (the disk's front) to -y: facing the floor
                   f'\n      <translate x="{center[0]:.6f}" y="{center[1]:.6f}" z="{center[2]:.6f}" />'
                   f'\n    </transform>\n    <bsdf type="diffuse" />'
                   f'\n    <emitter type="area">\n      <rgb name="radiance" value="{rad * col[0]:.4f} {rad * col[1]:.4f} {rad * col[2]:.4f}" />'
                   f'\n    </emitter>\n  </shape>')
        xml.append(f'\n  <!--opticalnav-obj:{json.dumps(note)}-->')
        added.append(sid)

    power: dict[str, list[float]] = {}
    for o in lamps:  # the scene's own lamp lights, per kind
        light = paired.get(o["id"])
        if light is not None and light_power(light) is not None:
            power.setdefault(kinds[o["id"]], []).append(light_power(light))
    every = [p for ps in power.values() for p in ps]
    default = float(np.mean(every)) if every else 2.0 * 0.912
    edits, added, xml, gone = [], [], [], []
    for o in lamps:
        kind = kinds[o["id"]]
        light = paired.get(o["id"])
        if light is not None and not (lit and mesh_info is not None and light["id"] in shapes):
            continue
        parts = [m for sid, m in shapes.items() if sid == o["id"] or sid.startswith(o["id"] + "__part_")]
        shades = [m for m in parts if "conductor" not in m.group(3) and "<emitter" not in m.group(3)]
        g = o.get("geometry") or {}
        sx, sy, sz = (float(v) for v in g.get("size_m") or [0.2, 0.5, 0.2])
        if kind == FIXTURE:  # found by position: what glows follows from its parts and its shape
            kind = "Pendant" if not shades else "Ceiling" if sy < 0.5 * max(sx, sz) else FIXTURE
        ceiling = "Ceiling" in kind or "Chandelier" in kind
        info = {}
        for m in shades:
            found = re.search(r'<string name="filename" value="([^"]+)"', m.group(3))
            if mesh_info is not None and found:
                with contextlib.suppress(Exception):
                    info[m.group(2)] = tuple(float(v) for v in mesh_info(m.group(1), found.group(1)))
        height = sy
        if light is not None and ceiling:  # a ceiling light's fixture glows whole, or its named diffuser
            shades = [m for m in shades if m.group(2) in info]
            shades = [m for m in shades if _GLOWING_PART.search(m.group(2)[len(o["id"]):])] or shades
        elif "Pendant" in kind:  # the dome's opening glows (see above), else the bulb
            dome = None
            for m in parts:
                if "conductor" in m.group(3) and mesh_bounds is not None:
                    with contextlib.suppress(Exception):
                        lo, hi = (np.asarray(v, float) for v in mesh_bounds(m.group(1), m.group(3)))
                        dome = (lo, hi) if dome is None else (np.minimum(dome[0], lo), np.maximum(dome[1], hi))
            if dome is not None:
                lo, hi = dome
                r = 0.47 * float(min(hi[0] - lo[0], hi[2] - lo[2]))
                own = light_power(light) if light is not None else None
                rad = (own if own is not None else float(np.mean(power.get(kind) or [default]))) / (math.pi * r * r)
                # a spot (metadata.light.spot_size_deg, from the importer): the disk sits back in the housing
                cone = (((light or {}).get("metadata") or {}).get("light") or {}).get("spot_size_deg")
                sink = 0.0
                aim = (((light or {}).get("metadata") or {}).get("light") or {}).get("direction")
                if aim is not None and len(aim) == 3:  # plan frame (x, y, z up) -> the scene's (x, up, y)
                    aim = np.array([aim[0], aim[2], aim[1]], float)
                    aim = aim / np.linalg.norm(aim) if np.linalg.norm(aim) > 1e-6 and aim[1] < -0.2 else None
                else:
                    aim = None
                if cone and 5.0 <= float(cone) < 170.0:
                    sink, gain = cone_recess(r, float(hi[1] - lo[1]), float(cone))
                    rad *= 1.0 if from_blender(light) else gain  # Blender's spot cone loses the flux the walls take
                sid = f"{o['id']}__glow"
                col = tint(light)
                disk(sid, r, ((lo[0] + hi[0]) / 2, lo[1] + sink, (lo[2] + hi[2]) / 2), rad,
                     {"id": sid, "type": "landmark", "is_emitter": True, "emitter_radiance": [round(rad * c, 4) for c in col],
                      "emitter_intensity": 1.0, "emitter_shape": "lamp_opening",
                      "label": f"light:{'fixture' if light is not None else 'lamp'}:{o['label']}",
                      "metadata": {"lamp": o["id"], "glowing_area_m2": round(math.pi * r * r, 4),
                                   "replaces": (light or {}).get("id"), "added_by": "opticalnav_sim lamp_lights_text"},
                      "geometry": o.get("geometry")}, aim, col)
                if light is not None:
                    gone.append(light["id"])
                continue
            shades = sorted((m for m in shades if m.group(2) in info), key=lambda m: info[m.group(2)][1])[:1]
        elif len(shades) > 1 or light is not None:  # the shade: the highest bottom, a quarter of the lamp up at least
            whole = [m for m in shades if m.group(2) in info] if kinds[o["id"]] == FIXTURE and len(shades) == 1 else []
            shades = sorted((m for m in shades if m.group(2) in info and info[m.group(2)][1] > 0.25 * height),
                            key=lambda m: info[m.group(2)][1])[-1:] or whole  # a fixture of one part: all of it
        if not shades or (light is None and len(shades) != 1):  # no telling which part glows: as it was
            continue
        area = sum(info.get(m.group(2), (0.0, 0.0))[0] for m in shades)
        if not area:  # a cylinder of the lamp's width, a third of its height, both sides
            area = 2 * math.pi * 0.5 * min(sx, sz) * sy / 3 * 2
        own = light_power(light) if light is not None else None
        rad = (own if own is not None else float(np.mean(power.get(kind) or [default]))) / max(area, 1e-4)
        col = tint(light)
        for shade in shades:
            sid = shade.group(2)
            edits.append((shade.end(3), f'\n    <emitter type="area">\n      <rgb name="radiance" value="{rad * col[0]:.4f} {rad * col[1]:.4f} {rad * col[2]:.4f}" />'
                                        f'\n    </emitter>'))
            note = {"id": sid, "type": "landmark", "is_emitter": True, "emitter_radiance": [round(rad * c, 4) for c in col],
                    "emitter_intensity": 1.0, "emitter_shape": "lamp_part" if ceiling else "lamp_shade",
                    "label": f"light:{'fixture' if light is not None else 'lamp'}:{o['label']}",
                    "metadata": {"lamp": o["id"], "glowing_area_m2": round(area, 4), "replaces": (light or {}).get("id"),
                                 "added_by": "opticalnav_sim lamp_lights_text"},
                    "geometry": o.get("geometry")}
            xml.append(f'\n  <!--opticalnav-obj:{json.dumps(note)}-->')
            added.append(sid)
        if light is not None:
            gone.append(light["id"])
    for light in orphans if lit else ():  # a light by no fixture: a round downlight where its square hung
        m = shapes.get(light["id"])
        own = light_power(light)
        if m is None or own is None:
            continue
        at = re.search(r'<translate x="([-\d.e]+)" y="([-\d.e]+)" z="([-\d.e]+)"', m.group(3))
        g = light.get("geometry") or {}
        size = [float(v) for v in g.get("size_m") or [0.6, 0.08, 0.6]]
        if at:
            center = [float(v) for v in at.groups()]
            center[1] -= size[1] / 2 if m.group(1) == "cube" else 0.0  # a box's bottom face
        elif g.get("center"):
            center = [float(g["center"][0]), float(g.get("base_height_m") or 0.0), float(g["center"][1])]
        else:
            continue
        r = ORPHAN_DOWNLIGHT_R
        rad = own / (math.pi * r * r)
        sid = f"{light['id']}__downlight"
        col = tint(light)
        disk(sid, r, center, rad,
             {"id": sid, "type": "landmark", "is_emitter": True, "emitter_radiance": [round(rad * c, 4) for c in col],
              "emitter_intensity": 1.0, "emitter_shape": "downlight",
              "label": f"light:fixture:CeilingDownlight:{light.get('label', light['id'])}",
              "metadata": {"glowing_area_m2": round(math.pi * r * r, 4), "replaces": light["id"],
                           "added_by": "opticalnav_sim lamp_lights_text (a light by no fixture)"},
              "geometry": g}, None, col)
        gone.append(light["id"])
    for at, emitter in sorted(edits, reverse=True):  # from the end, so earlier offsets hold
        text = text[:at] + emitter + text[at:]
    for lid in gone:  # the replaced boxes, and their notes (light_groups / light_classes read the notes)
        text = re.sub(rf'\n  <shape type="[a-z_]+" id="{re.escape(lid)}">.*?\n  </shape>', "", text, count=1, flags=re.S)
        if lid in raw:
            text = text.replace(f"<!--opticalnav-obj:{raw[lid]}-->", "", 1)
    if xml:
        end = text.rindex("</scene>")
        text = text[:end] + "".join(xml) + "\n" + text[end:]
    if blender_power:
        text = boxes_at_blender_power(text, notes, watt_gain)
    return text, added


POINT_EMITTERS = os.environ.get("OPTICALNAV_POINT_EMITTERS", "1") != "0"  # 0: spots as the earlier disk in a tube
SPOT_RADIUS_M = 0.25    # a spot this soft or harder is a point spot (its radius only softens shadows; PH33: 0.1 m)
POINT_SPHERE_M = 0.01   # a point light with a larger radius glows from a sphere of it (Cycles 4's sphere light)
DELTA_LIGHT = re.compile(r'\n  <emitter type="(spot|point)" id="([^"]+)">(.*?)\n  </emitter>', re.S)


def _light_frame(info: dict) -> np.ndarray | None:
    """A Blender light's axes in the scene's frame (columns: its x, y and the way it shines, Blender's -z), from
    metadata.light.basis (tools/blend_to_pack.py, the scene's frame) or its direction alone (plan frame: x, y, up)."""
    if info.get("basis"):
        b = np.asarray(info["basis"], float).reshape(3, 3)
        x, y, z = (b[:, k] / max(float(np.linalg.norm(b[:, k])), 1e-9) for k in range(3))
        return np.stack([x, y, -z], 1)
    d = info.get("direction")
    if not d or len(d) != 3:
        return None
    s = np.array([d[0], d[2], d[1]], float)
    s /= max(float(np.linalg.norm(s)), 1e-9)
    x = np.array([1.0, 0.0, 0.0]) - s[0] * s
    if np.linalg.norm(x) < 1e-3:
        x = np.array([0.0, 0.0, 1.0]) - s[2] * s
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(s, x), s], 1)


def area_rotation_xml(info: dict) -> str | None:
    """The rotation that turns a rectangle or disk (it shines along its +z) to shine the light's way, as a to_world
    ``<matrix>``; None when it shines straight down with no basis known (the converter's ``rotate x 90`` holds)."""
    f = _light_frame(info)
    if f is None or (not info.get("basis") and f[1, 2] < -0.999):
        return None
    x, s = f[:, 0], f[:, 2]
    y = np.cross(s, x)   # right-handed with x and the normal s
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = x, y, s
    return '<matrix value="' + " ".join(f"{v:.6f}" for v in m.ravel()) + '" />'


def spot_beam_deg(cone_deg: float, blend: float) -> float:
    """Mitsuba's spot beam_width for Blender's spot_size and spot_blend: Cycles 4 eases in over the inner
    ``blend`` of the cone's (1 - cos) range (a smoothstep); Mitsuba ramps linearly in angle from beam_width to
    cutoff_angle. The ramp starts where Cycles' smoothstep reaches full, so the beam's edge spans the same angles."""
    half = math.radians(cone_deg / 2.0)
    c = math.cos(half) + (1.0 - math.cos(half)) * min(max(blend, 0.0), 1.0)
    return max(min(math.degrees(math.acos(min(c, 1.0))), cone_deg / 2.0 - 1e-3), 0.0)


def point_light_xml(sid: str, info: dict, intensity: float, colour) -> str:
    """A Blender point or spot light as Mitsuba's own: ``point`` or ``spot`` (``intensity`` W/sr, times colour),
    a top-level emitter whose id is the light's; a point light with a radius over POINT_SPHERE_M glows from a
    sphere of that radius (radiance intensity / (pi r^2): a sphere's intensity is its radiance x pi r^2)."""
    p = info["position"]
    c = (float(p[0]), float(p[2]), float(p[1]))   # plan (x, y, up) -> the scene's (x, up, y)
    r = float(info.get("radius_m") or 0.0)
    rgb_ = " ".join(f"{intensity * float(v):.5f}" for v in colour)
    if info.get("type") == "POINT" and r > POINT_SPHERE_M:
        rad = " ".join(f"{intensity * float(v) / (math.pi * r * r):.5f}" for v in colour)
        return (f'\n  <shape type="sphere" id="{sid}">\n    <point name="center" x="{c[0]:.6f}" y="{c[1]:.6f}" z="{c[2]:.6f}" />'
                f'\n    <float name="radius" value="{r:.6f}" />\n    <bsdf type="diffuse" />'
                f'\n    <emitter type="area">\n      <rgb name="radiance" value="{rad}" />\n    </emitter>\n  </shape>')
    if info.get("type") == "POINT":
        return (f'\n  <emitter type="point" id="{sid}">\n    <point name="position" x="{c[0]:.6f}" y="{c[1]:.6f}" z="{c[2]:.6f}" />'
                f'\n    <rgb name="intensity" value="{rgb_}" />\n  </emitter>')
    f = _light_frame(info)
    t = (c[0] + f[0, 2], c[1] + f[1, 2], c[2] + f[2, 2])
    up = f[:, 1] if abs(float(f[1, 2])) > 0.99 else np.array([0.0, 1.0, 0.0])
    cone = float(info["spot_size_deg"])
    return (f'\n  <emitter type="spot" id="{sid}">\n    <transform name="to_world">'
            f'\n      <lookat origin="{c[0]:.6f}, {c[1]:.6f}, {c[2]:.6f}" target="{t[0]:.6f}, {t[1]:.6f}, {t[2]:.6f}"'
            f' up="{up[0]:.6f}, {up[1]:.6f}, {up[2]:.6f}" />\n    </transform>'
            f'\n    <rgb name="intensity" value="{rgb_}" />'
            f'\n    <float name="cutoff_angle" value="{min(cone / 2.0, 90.0):.4f}" />'
            f'\n    <float name="beam_width" value="{spot_beam_deg(min(cone, 180.0), float(info.get("spot_blend") or 0.0)):.4f}" />'
            f'\n  </emitter>')


def boxes_at_blender_power(text: str, notes: list[dict], watt_gain: float = 1.0) -> str:
    """The importer's light boxes that no lamp took over (``light_*`` shapes with an area emitter: a corridor's ceiling
    panels ``light_0_al``, say) at Blender's power as well: radiance = energy / (pi^2 x emitting area), times the
    light's colour (a spot: energy / 4 pi^2). The energy is the light's metadata.light.energy, else read back from the
    box's radiance (1 + IMPORTER_WATTS x watts, as for the lamps). Fill softboxes are left alone.

    ``watt_gain``: measured against Cycles (a lone light over a Lambertian plane, tools/blend_to_pack.py's check), Blender's
    area light radiates a flux of its watts (radiance W / (pi A)) and its point and spot lights W / (4 pi) W/sr: pi times what
    the formulas above give. The scenes converted straight from their .blend (``blend_direct_v1``) get pi; the importer's
    scenes keep 1, their fill and sky having been tuned against it."""
    meta = {n["id"]: ((n.get("metadata") or {}).get("light") or {}) for n in notes if n.get("id")}
    energy = {k: (v.get("energy"), v.get("type")) for k, v in meta.items()}
    housings: list[str] = []  # the tubes that cut a spot's emitter to its cone, added after the shapes
    has_sun = '<emitter type="directional"' in text

    def shape(m):
        sid, body = m.group(2), m.group(3)
        if not sid.startswith("light_") or sid.startswith(FILL_PREFIX) or "<emitter" not in body:
            return m.group(0)
        rad = re.search(r'(<rgb name="radiance" value=")([^"]+)(")', body)
        sc = re.search(r'<scale x="([\d.]+)" y="([\d.]+)"(?: z="([\d.]+)")? />', body)
        if rad is None or sc is None:
            return m.group(0)
        values = [float(v) for v in rad.group(2).split()]
        watts, kind = energy.get(sid, (None, None))
        if not watts:
            watts = (max(values) - 1.0) / IMPORTER_WATTS
        if kind == "SUN" and has_sun:  # the converter's box at a sun (tools/blend_to_pack.py before it skipped them): the
            return ""                  # scene's directional emitter is the sun, the box was a glowing square besides
        if watts <= 0 or kind == "SUN":
            return m.group(0)
        sx, sy = 2 * float(sc.group(1)), 2 * float(sc.group(2))
        kind_of_shape, shape_text = m.group(1), m.group(0)
        info = meta.get(sid, {})
        size = info.get("area_size_m")
        cone = info.get("spot_size_deg")
        pos = info.get("position")
        colour = np.asarray(info.get("color") or values, float)[:3]
        colour = colour if info.get("color") else colour / max(float(colour.max()), 1e-9)
        if POINT_EMITTERS and pos and len(pos) == 3 and (
                (info.get("type") == "SPOT" and cone and info.get("direction") and float(info.get("radius_m") or 0.0) <= SPOT_RADIUS_M)
                or info.get("type") == "POINT"):
            # Blender's own light at its intensity, energy / 4 pi W/sr (watt_gain pi on energy / 4 pi^2): a spot as
            # Mitsuba's ``spot``, a point as ``point`` or, with a radius, a glowing sphere (point_light_xml)
            return point_light_xml(sid, info, float(watts) * watt_gain / (4.0 * math.pi ** 2), colour)
        if info.get("type") == "SPOT" and cone and 5.0 <= float(cone) < 170.0 and pos and len(pos) == 3 and info.get("direction"):
            # a spot: a small disk at the light's place facing its direction, inside an absorbing tube as long as the
            # cone needs (the tube's mouth cuts the disk's Lambertian emission to the spot's cone, as the recess of a
            # fixture does), at the spot's intensity (energy / 4 pi^2 W/sr) on its axis
            r = min(max(float(info.get("radius_m") or 0.05), 0.02), 0.15)
            half = math.radians(float(cone) / 2.0)
            length = min(2.0 * r / math.tan(half), 0.6)
            d = np.array([info["direction"][0], info["direction"][2], info["direction"][1]], float)
            d /= max(float(np.linalg.norm(d)), 1e-9)
            tilt = ""
            axis = np.cross([0.0, -1.0, 0.0], d)
            sin = float(np.linalg.norm(axis))
            if sin > 1e-3:
                angle = math.degrees(math.atan2(sin, float(np.dot([0.0, -1.0, 0.0], d))))
                axis /= sin
                tilt = f'\n      <rotate x="{axis[0]:.6f}" y="{axis[1]:.6f}" z="{axis[2]:.6f}" angle="{angle:.4f}" />'
            c = [float(pos[0]), float(pos[2]), float(pos[1])]
            e = [c[i] + length * d[i] for i in range(3)]
            level = float(watts) * watt_gain / (4.0 * math.pi ** 2 * math.pi * r * r)
            new = " ".join(f"{level * x:.4f}" for x in colour)
            housings.append(
                f'\n  <shape type="cylinder" id="{sid}__housing">\n    <point name="p0" x="{c[0]:.6f}" y="{c[1]:.6f}" z="{c[2]:.6f}" />'
                f'\n    <point name="p1" x="{e[0]:.6f}" y="{e[1]:.6f}" z="{e[2]:.6f}" />\n    <float name="radius" value="{r:.6f}" />'
                '\n    <bsdf type="diffuse">\n      <rgb name="reflectance" value="0.02 0.02 0.02" />\n    </bsdf>\n  </shape>')
            return (f'\n  <shape type="disk" id="{sid}">\n    <transform name="to_world">\n      <scale value="{r:.6f}" />'
                    f'\n      <rotate x="1" angle="90" />{tilt}\n      <translate x="{c[0]:.6f}" y="{c[1]:.6f}" z="{c[2]:.6f}" />'
                    f'\n    </transform>\n    <bsdf type="diffuse" />\n    <emitter type="area">\n      <rgb name="radiance" value="{new}" />'
                    '\n    </emitter>\n  </shape>')
        if info.get("type") == "AREA" and size and info.get("area_shape") in ("DISK", "SQUARE", "RECTANGLE", "ELLIPSE"):
            # the light's own shape and size instead of the importer's 0.6 m square: a Blender area light's size is the
            # side of a square, the diameter of a disk or an ellipse's axes
            if info["area_shape"] in ("DISK", "ELLIPSE"):
                rx, ry = float(size[0]) / 2, float(size[-1]) / 2
                kind_of_shape = "disk"
                area = math.pi * rx * ry
            else:
                rx, ry = float(size[0]) / 2, float(size[-1]) / 2
                kind_of_shape = "rectangle"
                area = 4 * rx * ry
            shape_text = shape_text.replace(f'<shape type="{m.group(1)}"', f'<shape type="{kind_of_shape}"', 1)
            shape_text = shape_text.replace(sc.group(0), f'<scale x="{rx:.6f}" y="{ry:.6f}" />', 1)
            turn = area_rotation_xml(info)  # facing the light's own way (a wall washer, a tilted panel), not the floor
            if turn:
                shape_text = shape_text.replace('<rotate x="1" angle="90" />', turn, 1)
            pos = info.get("position")
            if pos and len(pos) == 3:  # plan frame (x, y, up) -> the scene's height
                shape_text = re.sub(r'(<translate x="[-\d.]+" y=")[-\d.]+(")', lambda t: f"{t.group(1)}{float(pos[2]):.6f}{t.group(2)}", shape_text, count=1)
        elif m.group(1) == "cube":
            sz = 2 * float(sc.group(3) or sc.group(2))
            area = 2 * (sx * sy + sx * sz + sy * sz)
        else:
            area = sx * sy
        level = watts * watt_gain / ((4.0 if kind == "SPOT" or "_track_" in sid else 1.0) * math.pi ** 2 * max(area, 1e-6))
        new = " ".join(f"{level * c:.4f}" for c in colour)
        return shape_text.replace(rad.group(0), rad.group(1) + new + rad.group(3), 1)

    out = re.sub(r'(?:\n  <shape type="([a-z_]+)" id="([^"]+)">)(.*?)(?:\n  </shape>)', lambda m: shape(m), text, flags=re.S)
    if housings:
        end = out.rindex("</scene>")
        out = out[:end] + "".join(housings) + "\n" + out[end:]
    return out


def scale_fill_text(text: str, gain: float) -> str:
    """The room softboxes' (``light_softbox_*``) emitter radiance times ``gain``, in a scene file's text."""
    def shape(m):
        if not m.group(2).startswith(FILL_PREFIX):
            return m.group(0)
        body = re.sub(r'(<rgb name="radiance" value=")([^"]+)(")',
                      lambda r: r.group(1) + " ".join(f"{float(v) * gain:.4f}" for v in r.group(2).split()) + r.group(3),
                      m.group(3))
        return m.group(1) + body + m.group(4)

    return re.sub(r'(\n  <shape type="[a-z_]+" id="([^"]+)">)(.*?)(\n  </shape>)', shape, text, flags=re.S)


ALPHA_CACHE = Path(os.environ.get("OPTICALNAV_ALPHA_CACHE", "~/.cache/opticalnav_sim/alpha_power")).expanduser()
ROUGH_BSDF = re.compile(r'(<bsdf type="(?:pplastic|roughconductor|roughdielectric|roughplastic)">)(.*?)(</bsdf>)', re.S)


def powered_alpha_texture(path: Path, power: float) -> Path:
    """A copy of a roughness texture with every value raised to ``power`` (16-bit grey PNG in ALPHA_CACHE,
    named by the source's file name: textures are content-addressed), written once."""
    out = ALPHA_CACHE / f"{path.stem}.p{power:g}.png"
    if not out.is_file():
        from PIL import Image

        with Image.open(path) as im:
            data = np.asarray(im)
        if data.ndim == 3:  # a grey map stored as RGB(A): the colour channels' mean
            data = data[..., :3].mean(axis=2)
        scale = 65535.0 if data.dtype == np.uint16 else 255.0
        grey = np.clip(np.rint((data.astype(np.float64) / scale) ** power * 65535.0), 0, 65535).astype(np.uint16)
        ALPHA_CACHE.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{os.getpid()}_{out.name}")
        Image.fromarray(grey).save(tmp)  # mode I;16
        os.replace(tmp, out)
    return out


def power_alpha_text(text: str, base_dir: Path, power: float = 2.0) -> str:
    """Blender's Principled roughness r is a microfacet alpha of r**2; the importer wrote r as the alpha, so
    every surface of its scenes came out twice as rough as in Blender (a floor of roughness 0.25 is alpha 0.25
    here, 0.0625 there: its window reflections smeared into a haze). The alpha of every rough plastic,
    conductor and dielectric of ``text``, a number or a roughness texture, raised to ``power``."""
    def block(m):
        body = re.sub(r'(<float name="alpha" value=")([-\d.eE]+)(")',
                      lambda a: f"{a.group(1)}{float(a.group(2)) ** power:.6f}{a.group(3)}", m.group(2))
        body = re.sub(r'(<texture name="alpha" type="bitmap">\s*<string name="filename" value=")([^"]+)(")',
                      lambda a: a.group(1) + str(powered_alpha_texture(base_dir / a.group(2), power)) + a.group(3), body)
        return m.group(1) + body + m.group(3)

    return ROUGH_BSDF.sub(block, text)


def scene_stats(mi, scene, text: str) -> dict:
    """What a loaded scene holds, for the viewer's scene tab: shapes, meshes, triangles, distinct BSDFs, image
    textures, emitters, and the scene text's size."""
    import drjit as dr

    shapes = scene.shapes()
    meshes = [sh for sh in shapes if sh.is_mesh()]
    try:
        bsdfs = len(np.unique(np.array(dr.reinterpret_array(mi.UInt32, scene.shapes_dr().bsdf()))))
    except Exception:  # noqa: BLE001 - a scalar variant has no pointer arrays
        bsdfs = None
    return {"shapes": len(shapes), "meshes": len(meshes), "triangles": int(sum(m.face_count() for m in meshes)),
            "vertices": int(sum(m.vertex_count() for m in meshes)), "bsdfs": bsdfs,
            "textures": len(set(re.findall(r'<texture\b[^>]*\btype="bitmap"[^>]*>\s*<string name="filename" value="([^"]+)"',
                                           text))),
            "emitters": len(scene.emitters()), "text_mb": round(len(text) / 1e6, 2)}


def gpu_memory() -> list[dict]:
    """Every GPU's memory in use (MB; all processes: WSL's nvidia-smi lists no per-process use)."""
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.strip().splitlines():
        index, name, used, total = (v.strip() for v in line.split(","))
        rows.append({"index": int(index), "name": name, "used_mb": int(used), "total_mb": int(total)})
    return rows


def _holders(target, depth: int = 5, most: int = 12) -> list:
    """Chains of objects holding ``target`` (gc referrers, interpreter frames and this function's own left out), each as
    'type:name <- type:name ...', for the eviction log."""
    import types

    def label(o):
        name = getattr(o, "__qualname__", None) or getattr(o, "__name__", None)
        if isinstance(o, dict):
            keys = [k for k in list(o)[:5] if isinstance(k, str)]
            return f"dict{keys}"
        if isinstance(o, (list, tuple)):
            return f"{type(o).__name__}[{len(o)}]"
        return f"{type(o).__name__}" + (f":{name}" if name else "")
    out, seen = [], {id(target)}
    walk = [(target, [])]
    while walk and len(out) < most:
        obj, path = walk.pop()
        refs = [r for r in gc.get_referrers(obj) if not isinstance(r, types.FrameType) and r is not walk and id(r) not in seen]
        if not refs or len(path) >= depth:
            out.append(" <- ".join(path) or "(none)")
            continue
        for r in refs[:4]:
            seen.add(id(r))
            if isinstance(r, types.ModuleType) or (isinstance(r, dict) and "__name__" in r and "__builtins__" in r):
                out.append(" <- ".join(path + [f"module {r.get('__name__') if isinstance(r, dict) else r.__name__}"]))
                continue
            walk.append((r, path + [label(r)]))
    return out


def host_rss_gb() -> float:
    """This process's resident memory (GB), from /proc (0 where there is none)."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
    except (OSError, ValueError, IndexError):
        return 0.0


def light_base(light_id: str) -> str:
    """The light a piece of a large emitter was cut from (its "<id>__e<k>" pieces: one light grid cell each), else itself."""
    return re.sub(r"__e\d+$", "", light_id)


def light_of_key(key: str) -> str:
    """The light's id in a radiance (``<id>.emitter.radiance...``) or point light's (``<id>.intensity...``) parameter key."""
    return key.split(".emitter.radiance")[0].split(".intensity.")[0]


def emitter_radiance(text: str) -> dict[str, float]:
    """Shape id -> mean radiance of its area emitter, as the scene file gives it."""
    out = {}
    for m in re.finditer(r'<shape type="[a-z_]+" id="([^"]+)">(.*?)</shape>', text, re.S):
        e = re.search(r'<emitter type="[a-z_]+">(.*?)</emitter>', m.group(2), re.S)
        r = re.search(r'name="radiance" value="([^"]+)"', e.group(1)) if e else None
        if r:
            with contextlib.suppress(ValueError):
                out[m.group(1)] = float(np.mean([float(v) for v in re.split(r"[ ,]+", r.group(1).strip())]))
    return out


# Large light meshes cut into pieces (split_emitter_meshes) and lights weighted by their distance from the camera
# (Resident.aim_emitter_weights): PH33's light is 58 % three LED meshes spanning the building (27 x 26 m); one emitter
# each, a light sample went to a strip in another corridor most of the time. Measured on PH33 (16 spp, relative MSE
# against 4096 spp): 1.37 -> 0.81, the same mean (unbiased: only the choice of light changes).
SPLIT_EMITTERS = os.environ.get("OPTICALNAV_SPLIT_EMITTERS", "1") != "0"
VIEW_WEIGHTS = os.environ.get("OPTICALNAV_VIEW_EMITTER_WEIGHTS", "1") != "0"
SPLIT_MIN_M = 2.0      # an emitting mesh whose box diagonal is longer than this is cut ...
SPLIT_CELL_M = 1.0     # ... into pieces of a cell this big (its triangles first cut to edges this long)
SPLIT_MAX_PIECES = 256  # ... and at most about this many: a bigger mesh gets bigger cells (GEN office floors' window backdrop
                        # cards and ground photos, kilometres wide, made 19,000-29,000 emitters and the recording passed 22 GB)
SPLIT_MAX_M = 60.0     # ... and one longer than this is not cut at all: a backdrop (a street card behind the windows, 90 m), one
                       # light the grid counts as everywhere (GRID_WIDE_M); cut, floorM2's eight cards made 2,048 of its 2,407
                       # emitters, stretched the grid over the 10 km to its room and the recording past the memory guard
REWEIGHT_MOVE_M = 1.0  # the camera this far from where the weights were made: made again
SPLIT_CACHE = Path(os.environ.get("OPTICALNAV_SIM_CACHE", Path.home() / ".cache" / "opticalnav_sim")) / "emitter_pieces"
_EMITTING_PLY = re.compile(r'(\n[ \t]*<!--opticalnav-obj:(\{[^\n]*\})-->)?\n([ \t]*)<shape type="ply" id="([^"]+)">(.*?)\n\3</shape>', re.S)


def _subdivide(v: np.ndarray, f: np.ndarray, edge: float) -> tuple[np.ndarray, np.ndarray]:
    """Triangles halved along their longest edge until no edge is longer than ``edge``."""
    v = [tuple(x) for x in v]
    todo, done = [tuple(x) for x in f], []
    while todo:
        a, b, c = todo.pop()
        P = (np.array(v[a]), np.array(v[b]), np.array(v[c]))
        lens = (np.linalg.norm(P[1] - P[0]), np.linalg.norm(P[2] - P[1]), np.linalg.norm(P[0] - P[2]))
        k = int(np.argmax(lens))
        if lens[k] <= edge or len(done) + len(todo) > 200_000:
            done.append((a, b, c))
            continue
        i, j, o = ((a, b, c), (b, c, a), (c, a, b))[k]
        v.append(tuple((np.array(v[i]) + np.array(v[j])) / 2.0))
        m = len(v) - 1
        todo += [(i, m, o), (m, j, o)]
    return np.array(v, np.float64), np.array(done, np.int64)


def split_emitter_meshes(mi, text: str, base_dir: Path) -> tuple[str, int]:
    """The scene text with every emitting PLY mesh longer than SPLIT_MIN_M (an LED strip along every corridor, a glow
    under every wall) written as pieces of SPLIT_CELL_M, each an emitter of its own (``<id>__e<k>``, its note's id
    changed, its geometry in world space): an emitter's own samples pick its triangles by area, wherever they are, so
    one mesh across a building sent most light samples away; as pieces, the emitter weights (aim_emitter_weights) pick
    the near ones. Only a constant radiance (a texture's uvs are not kept). The pieces are cached by the mesh file and
    its transform. Returns (text, pieces written)."""
    import hashlib
    count = 0

    def piece(m) -> str:
        nonlocal count
        note_raw, indent, sid, inner = m.group(2), m.group(3), m.group(4), m.group(5)
        if "<emitter" not in inner or "<texture" in inner.split("<emitter", 1)[1] or "<shape" in inner:
            return m.group(0)
        file = re.search(r'<string name="filename" value="([^"]+)"', inner)
        if file is None:
            return m.group(0)
        to_world = re.search(r'\s*<transform name="to_world"\s*>.*?</transform>', inner, re.S)
        path = Path(file.group(1)) if file.group(1).startswith("/") else base_dir / file.group(1)
        try:
            key = hashlib.sha1(f"{path.stat().st_size}|{path.stat().st_mtime_ns}|{to_world.group(0) if to_world else ''}|"
                               f"{SPLIT_MIN_M}|{SPLIT_CELL_M}|{SPLIT_MAX_PIECES}|{SPLIT_MAX_M}".encode()).hexdigest()[:16]
        except OSError:
            return m.group(0)
        folder = SPLIT_CACHE / f"{path.stem}_{key}"
        listing = folder / "pieces.json"
        if listing.is_file():
            files = json.loads(listing.read_text())
        else:
            geo = f'<shape version="3.0.0" type="ply"><string name="filename" value="{path}" />' \
                  f'{to_world.group(0) if to_world else ""}</shape>'
            mesh = mi.load_string(geo)
            ps = mi.traverse(mesh)
            v = np.array(ps["vertex_positions"], np.float64).reshape(-1, 3)
            f = np.array(ps["faces"], np.int64).reshape(-1, 3)
            if not len(f) or not SPLIT_MIN_M <= np.linalg.norm(v.max(0) - v.min(0)) <= SPLIT_MAX_M:
                files = []
            else:
                area = 0.5 * float(np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum())
                size = max(SPLIT_CELL_M, (area / SPLIT_MAX_PIECES) ** 0.5)
                v, f = _subdivide(v, f, size)
                cell = np.floor(v[f].mean(1) / size).astype(np.int64)
                _, group = np.unique(cell, axis=0, return_inverse=True)
                folder.mkdir(parents=True, exist_ok=True)
                files = []
                for g in range(int(group.max()) + 1):
                    tri = f[group.reshape(-1) == g]
                    used, inv = np.unique(tri, return_inverse=True)
                    pm = mi.Mesh(f"{sid}_{g}", len(used), len(tri))
                    q = mi.traverse(pm)
                    q["vertex_positions"] = type(q["vertex_positions"])(v[used].astype(np.float32).ravel())
                    q["faces"] = type(q["faces"])(inv.reshape(-1).astype(np.uint32))
                    q.update()
                    out = folder / f"{g}.ply"
                    pm.write_ply(str(out))
                    files.append(str(out))
            listing.parent.mkdir(parents=True, exist_ok=True)
            listing.write_text(json.dumps(files))
        if len(files) < 2:
            return m.group(0)
        rest = re.sub(r'\s*<string name="filename" value="[^"]+"\s*/>', "", inner, count=1)
        if to_world:
            rest = rest.replace(to_world.group(0), "", 1)
        rest = re.sub(r'\s*<boolean name="face_normals"[^>]*/>', "", rest)
        out = ""
        for k, fp in enumerate(files):
            pid = f"{sid}__e{k}"
            note = ""
            if note_raw:
                with contextlib.suppress(ValueError):
                    n = json.loads(note_raw)
                    n["id"] = pid
                    note = f"\n{indent}<!--opticalnav-obj:{json.dumps(n, separators=(',', ':'))}-->"
            out += (f'{note}\n{indent}<shape type="ply" id="{pid}">\n{indent}    <string name="filename" value="{fp}" />'
                    f'\n{indent}    <boolean name="face_normals" value="true" />{rest}\n{indent}</shape>')
        count += len(files)
        return out

    return _EMITTING_PLY.sub(piece, text), count


LIGHT_GRID = os.environ.get("OPTICALNAV_LIGHT_GRID", "1") != "0"
GRID_CELL_M = 1.0        # the light grid's cells (larger in a large scene: at most GRID_MAX_CELLS)
GRID_MAX_CELLS = 16384    # x the emitters x 12 bytes (PH33: 289 emitters, 3136 cells, 11 MB)
GRID_MAX_ENTRIES = 8_000_000   # cells x emitters (96 MB of tables)
GRID_PAD_M = 2.0
GRID_WIDE_M = 25.0
GRID_POINT_R = 0.05   # a point or spot light's size in the grid's weights
GRID_MIX = 0.1           # each cell's pmf mixed with this share of the scene's own (no light starves behind a wall)
GRID_SKY_M = 3.0         # the environment weighed as a light this far away
# Visibility in the light grid: each cell's weight of a light times the share of GRID_VIS_RAYS shadow rays, from random
# points of the cell to the light's centre, that reach it (at least GRID_VIS_FLOOR of it): a room's lights stop being
# picked for the street outside but for what its windows let through. 0: distance and power alone (as before).
# Unbiased either way (the pmf sampled is the one weighed; GRID_MIX keeps every light possible everywhere). PH56, 16 spp,
# relative MSE (16 renders, views 0 / 3 / 5): 1.03 / 1.37 / 0.82 without, 0.76 / 1.12 / 0.87 with 8 rays (3 s at load).
GRID_VIS_RAYS = int(os.environ.get("OPTICALNAV_GRID_VIS_RAYS", "8"))
GRID_VIS_FLOOR = 0.05


def surface_points(mi, scene, n: int, seed: int = 7) -> np.ndarray:
    """``n`` points on the scene's meshes (area-weighted, instanced copies left out), each 2 cm off its face along the
    face normal on a random side: where shading points are, so where shadow rays start."""
    rng = np.random.default_rng(seed)
    p = mi.traverse(scene)
    tris = []
    for k in p.keys():
        if not k.endswith(".vertex_positions"):
            continue
        fk = k[: -len("vertex_positions")] + "faces"
        if fk not in p.keys():
            continue
        v = np.array(p[k], np.float32).reshape(-1, 3)
        f = np.array(p[fk], np.int64).reshape(-1, 3)
        if len(f):
            tris.append(v[f])
    if not tris:
        return np.zeros((0, 3), np.float32)
    t = np.concatenate(tris)
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    nrm = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    pick = rng.choice(len(t), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = t[pick, 0] + u[:, None] * e1[pick] + v[:, None] * e2[pick]
    nn = nrm[pick] / np.maximum(2 * area[pick], 1e-12)[:, None]
    return (pts + nn * np.where(rng.random(n) < 0.5, 0.02, -0.02)[:, None]).astype(np.float32)


def grid_visibility(mi, scene, cells: np.ndarray, cell: float, centre: np.ndarray, radius: np.ndarray, rays: int,
                    chunk: int = 4_000_000) -> np.ndarray:
    """(cells x lights) share of up to ``rays`` shadow rays per pair, from points on the scene's surfaces in the cell
    (surface_points) to the light's centre, that nothing blocks, at least GRID_VIS_FLOOR; a cell without surfaces, and
    lights everywhere (radius < 0: the environment, a body's lamp), count as seen. The ray stops short of the light's
    bounding sphere (its housing, its glass) so the light itself never blocks. (From random points of the cell's
    volume nearly every ray started inside a building or the ground: 0.00 seen on PH56.)"""
    t = time.monotonic()
    n_c, n_l = len(cells), len(centre)
    vis = np.ones((n_c, n_l), np.float32)
    lights = np.flatnonzero(radius >= 0)
    if not len(lights):
        return vis
    rng = np.random.default_rng(7)
    pts = surface_points(mi, scene, max(64 * n_c, 200_000))
    lo = cells.min(0) - cell / 2
    dims = np.round((cells.max(0) - cells.min(0)) / cell).astype(np.int64) + 1
    q = np.clip(np.floor((pts - lo) / cell).astype(np.int64), 0, dims - 1)
    owner = (q[:, 2] * dims[1] + q[:, 1]) * dims[0] + q[:, 0]          # x fastest, as the grid's cells
    order = np.argsort(owner, kind="stable")
    owner, pts = owner[order], pts[order]
    starts = np.searchsorted(owner, np.arange(n_c))
    counts = np.searchsorted(owner, np.arange(n_c), side="right") - starts
    have = np.flatnonzero(counts > 0)
    # per cell with surfaces: ``rays`` of its points (with repeats when it has fewer)
    pick = starts[have, None] + (rng.random((len(have), rays)) * counts[have, None]).astype(np.int64)
    origins = pts[pick]                                                  # (cells with surfaces, rays, 3)
    pairs = len(have) * len(lights)
    per = max(1, chunk // rays)
    seen = np.zeros(pairs, np.float32)
    for start in range(0, pairs, per):
        idx = np.arange(start, min(pairs, start + per))
        ci, li = idx // len(lights), lights[idx % len(lights)]
        o = origins[ci].reshape(-1, 3)
        target = np.repeat(centre[li], rays, 0)
        d = target - o
        dist = np.linalg.norm(d, axis=1)
        reach = np.maximum(dist - np.repeat(radius[li], rays) - 0.05, 0.0)
        d = d / np.maximum(dist, 1e-6)[:, None]
        ray = mi.Ray3f(mi.Point3f(*[mi.Float(o[:, k].astype(np.float32)) for k in range(3)]),
                       mi.Vector3f(*[mi.Float(d[:, k].astype(np.float32)) for k in range(3)]))
        ray.maxt = mi.Float(reach.astype(np.float32))
        blocked = np.array(scene.ray_test(ray, mi.Bool(reach > 0)), bool)
        seen[idx] = (~blocked).reshape(-1, rays).mean(1)
    vis[np.ix_(have, lights)] = np.maximum(seen.reshape(len(have), len(lights)), GRID_VIS_FLOOR)
    print(f"[resident] light grid visibility: {len(have)} of {n_c} cells with surfaces x {len(lights)} lights x {rays} "
          f"rays in {time.monotonic() - t:.1f} s (mean seen {float(seen.mean()):.2f})", flush=True)
    return vis


def grid_visibility_cached(mi, scene, cells: np.ndarray, cell: float, centre: np.ndarray, radius: np.ndarray, rays: int,
                            stamp) -> np.ndarray:
    """grid_visibility, kept on disk per scene: keyed by the scene's files (``stamp``: its name and merge_stamp, None for no
    cache), its shape count, the grid's cells and the lights' places. 124 s of PH66's every load otherwise (6 s on a cafe).
    The lights come in another order from run to run (the scene's emitters, as its shapes): the key and the stored columns
    are in the order of their places, so a load finds what an earlier one kept."""
    import hashlib

    if stamp is None:
        return grid_visibility(mi, scene, cells, cell, centre, radius, rays)
    c64, r64 = np.ascontiguousarray(centre, np.float64).round(4), np.ascontiguousarray(radius, np.float64).round(4)
    order = np.lexsort((r64, c64[:, 2], c64[:, 1], c64[:, 0]))
    h = hashlib.sha1(json.dumps(["grid visibility v2", stamp, len(scene.shapes()), float(cell), int(rays),
                                 GRID_VIS_FLOOR]).encode())
    for a in (np.ascontiguousarray(cells, np.float64).round(4), c64[order], r64[order]):
        h.update(a.tobytes())
    path = ABORT_FILE.parent / "grid_visibility" / f"{h.hexdigest()}.npz"   # compressed: a few distinct values (k / rays)
    with contextlib.suppress(OSError, ValueError, KeyError):
        kept = np.load(path)["vis"]
        if kept.shape == (len(cells), len(centre)):
            vis = np.empty_like(kept)
            vis[:, order] = kept
            print(f"[resident] light grid visibility from the cache ({path.name})", flush=True)
            return vis
    vis = grid_visibility(mi, scene, cells, cell, centre, radius, rays)
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, vis=vis[:, order])
    return vis


# the environment's share of every cell's light samples, at least (when it is lit): the power weights give the sky one
# emitter's weight among a building's lamps (BUNDANG11_08: 1 of 124), but it is the near-infrared band's only light
# (indoor LEDs have none), so that band's light samples were 99 % lost and its walls lit by rare BSDF paths
GRID_SKY_SHARE = float(os.environ.get("OPTICALNAV_GRID_SKY_SHARE", "0"))


def grid_tables(geo: np.ndarray, power: np.ndarray, sky: int | None = None) -> tuple:
    """(pdf, prob, alias) per cell from the geometry's share (build_light_grid's ``geo``, cells x lights) and each light's
    power now: the pdf mixed with GRID_MIX of the plain power weights, so a light the geometry gives nothing keeps a chance.
    A light at power 0 (a scenario turned it off) gets none: its samples went to the lights that are on."""
    from . import alias
    power = np.maximum(np.asarray(power, np.float64), 0.0)
    if power.sum() <= 0:
        power = np.ones_like(power)
    w = geo.astype(np.float64) * power[None]
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-30)
    pdf = (1.0 - GRID_MIX) * w + GRID_MIX * (power / power.sum())[None]
    if sky is not None and GRID_SKY_SHARE > 0 and power[sky] > 0:
        have = pdf[:, sky:sky + 1]
        rest = np.maximum(1.0 - have, 1e-30)
        want = np.maximum(have, GRID_SKY_SHARE)
        pdf = pdf * (1.0 - want) / rest
        pdf[:, sky:sky + 1] = want
    prob, al = alias.tables(pdf)
    return pdf, prob, al


def build_portal_tab(mi, scene) -> np.ndarray:
    """The scene's glass panes as quads for path_nocaustics' portal: 9 floats each (centre, half edge u, half edge v). A pane is a
    connected piece of a shape whose BSDF is a smooth dielectric (a merged glass mesh holds many), flat (its thickness under a
    third of its smaller side) and at least PORTAL_MIN_AREA_M2; the largest PORTAL_MAX_PANES. Empty: no glass."""
    from scipy import sparse
    from scipy.sparse import csgraph
    params = mi.traverse(scene)
    quads = []
    for shape in scene.shapes():
        b = shape.bsdf()
        if b is None or "dielectric" not in b.class_name().lower() or "rough" in b.class_name().lower():
            continue
        kv, kf = f"{shape.id()}.vertex_positions", f"{shape.id()}.faces"
        if kv not in params or kf not in params:
            continue
        v = np.array(params[kv], np.float64).reshape(-1, 3)
        f = np.array(params[kf], np.int64).reshape(-1, 3)
        if not len(f):
            continue
        n = len(v)
        g = sparse.coo_matrix((np.ones(3 * len(f)), (np.r_[f[:, 0], f[:, 1], f[:, 2]], np.r_[f[:, 1], f[:, 2], f[:, 0]])), shape=(n, n))
        _, lab = csgraph.connected_components(g, directed=False)
        for c in np.unique(lab[f[:, 0]]):
            pts = v[np.unique(f[lab[f[:, 0]] == c].ravel())]
            mid = pts.mean(0)
            _, _, vt = np.linalg.svd(pts - mid, full_matrices=False)
            q = (pts - mid) @ vt.T
            lo, hi = q.min(0), q.max(0)
            ext = hi - lo
            if ext[2] > 0.33 * ext[1] or ext[0] * ext[1] < PORTAL_MIN_AREA_M2:
                continue
            centre = mid + vt.T @ ((lo + hi) / 2)
            quads.append((ext[0] * ext[1], np.r_[centre, vt[0] * ext[0] / 2, vt[1] * ext[1] / 2]))
    quads.sort(key=lambda t: -t[0])
    return np.array([q for _, q in quads[:PORTAL_MAX_PANES]], np.float32).reshape(-1)


def build_light_grid(mi, scene, stamp=None) -> dict | None:
    """path_nocaustics' spatial light selection (its grid_* parameters; Mitsuba build b7 and later): the scene's box
    in cells, each cell a pmf over the scene's emitters, their sampling weight (the power weights:
    emitter_power_weights; the flash's 0.001) over the squared distance from the cell's centre (at least the light's
    own size and half a cell), mixed with GRID_MIX of the plain weights, and its alias table. PH33: 16 spp light
    samples land on the near pieces of the LED strips instead of the building's (prototype: relative MSE 1.37 ->
    0.59 with the strips cut, the same mean). Returns the arrays by parameter name, or None (no or one emitter)."""
    import drjit as dr
    emitters = list(scene.emitters())
    n = len(emitters)
    if n < 2:
        return None
    shape_of = {id(s.emitter()): s for s in scene.shapes() if s.emitter() is not None}
    bb = scene.bbox()
    lo, hi = np.array(bb.min, np.float64).ravel(), np.array(bb.max, np.float64).ravel()
    base, centre, radius = np.zeros(n), np.zeros((n, 3)), np.zeros(n)
    spots: dict[int, tuple] = {}   # emitter index -> (axis, cutoff angle)
    for i, e in enumerate(emitters):
        base[i] = max(float(e.sampling_weight()), 0.0)
        s = shape_of.get(id(e))
        place = delta_light_place(mi, e) if s is None else None
        if place is not None:   # a point or spot light: where it is; a spot lights only its cone (below)
            centre[i], radius[i] = place[0], GRID_POINT_R
            if place[1] is not None:
                spots[i] = (place[1], math.radians(float(np.array(mi.traverse(e)["cutoff_angle"]).ravel()[0])))
        elif s is None or "__light" in s.id() or s.id().startswith(ASSIST_PREFIX):
            # the environment, a body's lamp and the camera's flash (they move): everywhere. The flash sits at the
            # origin until the first frame moves it; a scene far from the origin (floorM2 at z 10 km) had its grid
            # stretched over 10 km, 9.3 m cells, 58 of 15050 with a surface
            centre[i], radius[i] = (lo + hi) / 2, -1.0
        else:
            b = s.bbox()
            a, z = np.array(b.min, np.float64).ravel(), np.array(b.max, np.float64).ravel()
            centre[i], radius[i] = (a + z) / 2, 0.5 * float(np.linalg.norm(z - a))
    # the grid spans the lights (and GRID_PAD_M around them), not the scene: a ground plane or the robot's far props
    # made PH33's cells 7.5 m; a point outside takes the nearest edge cell
    radius[radius > GRID_WIDE_M] = -1.0   # a light wider than this (a sky dome): everywhere, as the environment
    lit = radius >= 0
    if lit.any():
        lo = np.maximum(lo, (centre[lit] - radius[lit, None]).min(0) - GRID_PAD_M)
        hi = np.minimum(hi, (centre[lit] + radius[lit, None]).max(0) + GRID_PAD_M)
    ext = np.maximum(hi - lo, 1e-3)
    cell = GRID_CELL_M
    max_cells = max(64, min(GRID_MAX_CELLS, GRID_MAX_ENTRIES // n))
    while np.prod(np.maximum(1, np.ceil(ext / cell))) > max_cells:
        cell *= 1.25
    dims = np.maximum(1, np.ceil(ext / cell)).astype(np.int64)
    axes = [lo[a] + (np.arange(dims[a]) + 0.5) * cell for a in range(3)]
    zz, yy, xx = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    cells = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], -1)        # x fastest, as grid_cell
    d2 = ((cells[:, None, :] - centre[None]) ** 2).sum(-1)
    floor = np.where(radius < 0, GRID_SKY_M ** 2, radius ** 2 + (cell / 2) ** 2)
    # the geometry's share of each light per cell, its power apart (grid_tables multiplies by the power): a lighting
    # scenario changes the powers and the tables are made again from this
    w = 1.0 / np.where(radius[None] < 0, floor[None], np.maximum(d2, floor[None]))
    for i, (axis, cut) in spots.items():   # a cell outside a spot's cone (widened by the cell's half diagonal): 2 %
        v = cells - centre[i]
        dist = np.maximum(np.linalg.norm(v, axis=1), 1e-6)
        ang = np.arccos(np.clip(v @ axis / dist, -1.0, 1.0))
        reach = cut + np.arcsin(np.minimum(1.0, 0.87 * cell / dist))
        w[:, i] *= np.where(ang <= reach, 1.0, 0.02)
    if GRID_VIS_RAYS > 0:
        w *= grid_visibility_cached(mi, scene, cells, cell, centre, radius, GRID_VIS_RAYS, stamp)
    geo = w.astype(np.float32)
    env = scene.environment()
    sky = next((i for i, e in enumerate(emitters) if env is not None and e is env), None)
    pdf, prob, alias = grid_tables(geo, base, sky)
    ids = np.array(dr.reinterpret_array(mi.UInt32, scene.emitters_dr()), np.int64)
    lut = np.zeros(int(ids.max()) + 1, np.uint32)
    lut[ids] = np.arange(n, dtype=np.uint32)
    meta = [lo[0], lo[1], lo[2], cell, dims[0], dims[1], dims[2], n]
    return {"grid_meta": mi.Float(np.array(meta, np.float32)), "grid_pdf": mi.Float(pdf.astype(np.float32).ravel()),
            "grid_prob": mi.Float(prob.ravel()),
            "grid_alias": mi.UInt32(alias.ravel()), "grid_lut": mi.UInt32(lut),
            "geo": geo, "base": base, "sky": sky, "emitter_shapes": [None if shape_of.get(id(e)) is None else shape_of[id(e)].id()
                                                         for e in emitters],
            "emitter_kinds": ["sun" if mi.has_flag(e.flags(), mi.EmitterFlags.DeltaDirection) else
                              "env" if e.is_environment() else "" for e in emitters],
            "cells": int(len(cells)), "cell_m": float(cell), "emitters": n, "everywhere": int((radius < 0).sum()),
            "span_m": [round(float(v), 1) for v in hi - lo]}


EMITTER_PLACES: dict = {}   # id(scene) -> {weight key: (centre, radius)}
EMITTER_POWER: dict = {}    # id(scene) -> {weight key: power}


def view_emitter_weights(power: dict, places: dict, eye: np.ndarray) -> dict:
    """Weights for an eye: each emitter's power over the square of its distance from the eye (at least its own radius
    and 1 m), averaging 1 (the environment keeps its share) with no light under 5 % of the mean."""
    raw = {}
    for k, p in power.items():
        # a light without a place (a sun: everywhere) counts as one GRID_SKY_M away, as its power was set (emitter_power_weights)
        c, r = places.get(k, (eye, GRID_SKY_M))
        raw[k] = p / max(float(np.linalg.norm(c - eye)), r, 1.0) ** 2
    mean = float(np.mean(list(raw.values())))
    return {k: max(w, 0.05 * mean) / mean for k, w in raw.items()}


def delta_light_place(mi, emitter):
    """(position, shining axis, solid angle) of a point or spot light (point_light_xml), else None."""
    kind = str(emitter).split("[", 1)[0].strip()
    if kind not in ("PointLight", "SpotLight"):
        return None
    pe = mi.traverse(emitter)
    if kind == "PointLight":
        pos = np.array(pe["position"], np.float64).ravel()[:3] if "position" in pe else \
            np.array(pe["to_world"].matrix, np.float64).reshape(4, 4)[:3, 3]
        return pos, None, 4.0 * math.pi
    m = np.array(pe["to_world"].matrix, np.float64).reshape(4, 4)
    cut = math.radians(float(np.array(pe["cutoff_angle"]).ravel()[0]))
    beam = math.radians(float(np.array(pe["beam_width"]).ravel()[0]))
    # the ramp from beam to cutoff counted at half: about the falloff's mean there
    half = 0.5 * (cut + beam)
    return m[:3, 3], m[:3, 2] / max(float(np.linalg.norm(m[:3, 2])), 1e-12), 2.0 * math.pi * (1.0 - math.cos(half))


def prime_textured_emitters(mi, scene, emitters: list | None = None) -> list:
    """Sample each emitter with an image (an area light's ``radiance`` bitmap: a street card, a screen, a sign) once, outside
    any freeze recording, so nothing it builds lazily on a first sample is built inside one ("Tried to record a memcpy_async
    operation, but the source pointer ... is unknown"). The server wraps these images in a bandscale with sample_uniform
    (uniform_image_emitters_text), which leaves nothing lazy; this stays for an image that reaches a scene some other way.
    ``emitters``: the list a first call returned, sampled again without the search. Returns the textured emitters."""
    import drjit as dr

    first = emitters is None
    if first:
        emitters = [e for e in scene.emitters() if any(k.endswith(".data") for k in mi.traverse(e).keys())]
    for e in emitters:
        si = dr.zeros(mi.SurfaceInteraction3f)
        si.p = mi.Point3f(0.0, 0.0, 0.0)
        ps, w = e.sample_position(0.0, mi.Point2f(0.5, 0.5))
        ds, w2 = e.sample_direction(si, mi.Point2f(0.5, 0.5))
        dr.eval(ps, w, ds, w2, e.pdf_direction(si, ds))
    if first and emitters:
        print(f"[resident] textured emitters primed: {len(emitters)}", flush=True)
    return emitters


def emitter_power_weights(mi, scene, radiance: dict[str, float]) -> dict[str, float]:
    """Pick the area emitters for next-event estimation in proportion to their power (radiance x area) instead of
    uniformly (Mitsuba's default, every ``sampling_weight`` 1): with 20-30 lights through an apartment, most
    light samples went to dim or distant ones and the rare one that met a bright lamp nearby was a speck. Unbiased
    (the pdf follows the weights). Weights average 1, so the environment (weight 1) keeps its share; a weight is
    at least 5% of the mean (no light starves); an emitter set otherwise (the flash: 0.001) keeps its own. Set
    once before any freeze recording. Returns parameter key -> weight."""
    import drjit as dr

    params = mi.traverse(scene)
    power = {}
    for shape in scene.shapes():
        if shape.emitter() is None or shape.id() not in radiance:
            continue
        key = f"{shape.id()}.emitter.sampling_weight"
        if key in params and float(params[key]) == 1.0:
            power[key] = radiance[shape.id()] * float(dr.ravel(shape.surface_area())[0])
            b = shape.bbox()
            lo, hi = np.array(b.min, np.float64).ravel(), np.array(b.max, np.float64).ravel()
            EMITTER_PLACES.setdefault(id(scene), {})[key] = ((lo + hi) / 2.0, 0.5 * float(np.linalg.norm(hi - lo)))
    for e in scene.emitters():   # point and spot lights (point_light_xml): power / pi = intensity x solid angle / pi
        place = delta_light_place(mi, e)
        key = f"{e.id()}.sampling_weight"
        if place is None and key in params and float(params[key]) == 1.0 and mi.has_flag(e.flags(), mi.EmitterFlags.DeltaDirection):
            # a sun: its irradiance as a light GRID_SKY_M away (the light grid weighs it there), in the area lights'
            # units (radiance x area / distance^2 is their irradiance). At weight 1 it was one lamp's share among
            # hundreds: GEN rooms' sun patches came from a few samples a pixel and the denoiser smoothed them away
            pe = mi.traverse(e)
            ik = next((k for k in ("irradiance.nested.value", "irradiance.value") if k in pe), None)
            level = float(np.mean(np.array(pe[ik]).ravel()[:3])) if ik else 1.0
            power[key] = level * GRID_SKY_M ** 2
            continue
        if place is None or key not in params or float(params[key]) != 1.0:
            continue
        pe = mi.traverse(e)
        ik = next((k for k in ("intensity.nested.value", "intensity.value") if k in pe), None)
        level = float(np.mean(np.array(pe[ik]).ravel()[:3])) if ik else 1.0
        power[key] = level * place[2] / math.pi
        EMITTER_PLACES.setdefault(id(scene), {})[key] = (place[0], 0.0)
    if len(power) < 2:
        return {}
    mean = float(np.mean(list(power.values())))
    weights = {k: max(p, 0.05 * mean) / mean for k, p in power.items()}
    EMITTER_POWER[id(scene)] = power
    for k, w in weights.items():
        params[k] = w
    params.update()
    return weights


def light_groups(text: str) -> dict[str, str]:
    """Shape id -> 'fixture' (Infinigen's own lights, converted to emitter cubes or ceiling panels at their
    lamp and ceiling-light meshes) or 'fill' (room softboxes robomituba's importer synthesizes to light rooms
    evenly: apps/import_infinigen_scene.py, label light:softbox:...)."""
    out = {}
    for note in re.findall(r"<!--opticalnav-obj:(\{.*?\})-->", text):
        try:
            obj = json.loads(note)
        except ValueError:
            continue
        if obj.get("is_emitter"):
            meta = obj.get("metadata") or {}
            if str(obj.get("label", "")).startswith("light:lamp:"):  # added to a dark lamp (lamp_lights_text)
                out[obj["id"]] = "lamp"
                continue
            fill = str(obj.get("label", "")).startswith("light:softbox") or meta.get("softbox_proxy") or meta.get("synthesized")
            out[obj["id"]] = "fill" if fill else "fixture"
    return out


def light_classes(text: str) -> dict[str, str]:
    """Shape id -> light class ('led' or 'incandescent') from the scene file's opticalnav-obj notes: a
    PointLampFactory lamp without a panel shape is a bulb (incandescent); ceiling panels and softboxes are
    LED. Lights without a note count as LED."""
    out = {}
    for note in re.findall(r"<!--opticalnav-obj:(\{.*?\})-->", text):
        try:
            obj = json.loads(note)
        except ValueError:
            continue
        if obj.get("is_emitter"):
            label = str(obj.get("label", ""))
            bulb = label.startswith("light:PointLampFactory") and not obj.get("emitter_shape")
            if label.startswith(("light:lamp:", "light:fixture:")):  # a lamp's glowing part: a bulb, unless a ceiling lamp
                bulb = "Ceiling" not in label and "Chandelier" not in label
            out[obj["id"]] = "incandescent" if bulb else "led"
    return out


SCENE_SKY = (0.55, 0.57, 0.60)  # the constant sky of every scene file (environment: constant)
ENV_RES = (1024, 512)  # every environment map is resampled to this, so swapping maps never re-records
DUAL_MARGIN = 3  # pixels a side each slot of a dual (visible | near-infrared) render has to spare at the seam
_BLANK_ENV: list[Path] = []


def blank_env_file(mi) -> Path:
    """An ENV_RES image file to create envmap emitters from (their pixels are written after loading)."""
    if not _BLANK_ENV:
        blank = mi.Bitmap(np.ones((ENV_RES[1], ENV_RES[0], 3), np.float32))
        _BLANK_ENV.append(shared_temp_file(f"opticalnav_env_{ENV_RES[0]}x{ENV_RES[1]}.exr", lambda p: blank.write(str(p))))
    return _BLANK_ENV[0]
ENV_ID = "environment"
ENV_EMITTER = re.compile(r'<emitter type="(constant|envmap)"\s*>(.*?)</emitter>', re.S)


@dataclass(frozen=True)
class Look:
    """What a frame shows besides the camera and the variant's passes. All of it is scene data, changed in
    GPU memory between frames, never part of a freeze recording."""
    hidden: frozenset = frozenset()  # shape ids left out (base: perturbed's mirror and glass cubes)
    lights: float = 1.0              # multiplier on every indoor emitter (the camera flash aside)
    env: str = "original"            # environment map name, or the scene's own sky
    env_scale: float = 1.0
    env_rotate_deg: float = 0.0
    band: int = 0                    # 0 visible, 1 pseudo near-infrared, 2 both in one render (dual sensor)
    nir: tuple = tuple(sorted(NIR_DEFAULTS.items()))  # near-infrared radiance per light class (and daylight)
    flash_rgb: bool = True           # the camera flash emits in the visible band
    flash_nir: bool = False          # ... and in the near-infrared band
    groups: tuple = ("fixture", "fill")  # light groups on (lighting mode); the others are dark and removed
    flash_scale: float = 1.0         # the flash's side x this, its radiance / this^2: the same power (fewer fireflies)
    flash_pdf: float = 20.0          # the flash pass's near-specular cut (path_nocaustics specular_pdf_threshold)
    max_depth: int = 0               # path length cap of every pass (Mitsuba's max_depth); 0: the scene's own
    rr_depth: int = 0                # the depth Russian roulette starts at (Mitsuba's rr_depth); 0: Mitsuba's 5
    caustics: bool = True            # the lights' passes keep caustics (light reaching an emitter past a near-specular bounce)
    split: bool = False              # the active pass as one path_nocaustics "split" path, not a passive and a flash path
    nir_range: tuple = (0.5, 1.0)    # pseudo near-infrared reflectance mapped onto this (rgb2nir low, high): 0.5..1 as is
    flash_offset: tuple = (0.0, 0.0, 0.0)  # the flash moved this far (m): right, up, forward of the level view
    unpolarized: bool = False        # a polarized scene rendered without polarization (path_nocaustics unpolarized)
    ris: int = 0                     # light candidates per light sample (path_nocaustics ris); 0: RIS_CANDIDATES
    clamp_indirect: float = 0.0      # Cycles' Clamp Indirect on RGB (path_nocaustics clamp_indirect); 0: off
    glass_split: float = 0.0         # the chance of a pane's reflection for a camera path (GLASS_SPLIT); 0: Fresnel's own
    polar_paths: str = "full"        # how a polarized path is carried (POLAR_PATHS, or "analyzer:<degrees>")
    cap_passes: bool = CAP_PASSES    # fireflies found by comparing the frame's replays (fireflies.PassCap)
    glass_nee: bool = True           # light samples through thin glass (GLASS_NEE): off for this view when False
    secondary_lod: bool = True       # fewer noise octaves after the first vertex (SECONDARY_LOD): exact when False
    far_albedo: bool = True          # far surfaces' indirect light by albedo (FAR_ALBEDO): exact when False
    rough_mean: bool = False         # roughness programs by their mean values (roughness_means_text): a moving camera's
    light_cache: int = 0             # a path ends at a table of the lights' light after this many rough bounces (LIGHT_CACHE); 0: traced on
    far_albedo_m: tuple = ()         # its band (near, far) in metres; () the server's FAR_ALBEDO_M
    light_scale: tuple = ()          # ((light id, factor), ...): single lights dimmed, brightened or off (0), e.g. clicked
    sun: float = 1.0                 # the scene's sun lamps (directional emitters) times this: 0 at night (lighting scenarios)
    max_radiance: float = 0.0        # a path sample's brightest channel is capped at this (0: no cap; path_nocaustics max_radiance): fireflies
    nir_materials: bool = False      # diffuse surfaces take their material class's near-infrared reflectance (nir_materials.py), not the pseudo one
    gate: tuple = ()                 # (lo, hi) m: the phasor sums count paths of this total length only (a transient bin), else ()
    phasor: tuple = ()               # modulation frequencies (Hz): the flash pass's phasors (path_nocaustics phasor_freqs), else ()
    portal: float = 0.0              # share of diffuse bounces aimed at the glass panes (PORTAL); 0 off
    shutter: tuple = ()              # camera poses (camera_to_world, 16 floats each) over the exposure: motion blur (launch)
    blurs: bool = False              # the camera asking blurs its moving frames: a pass split in two is recorded with the whole one

    def light_factor(self, light_id: str) -> float:
        """A single light's own factor (light_scale), 1 unless set: by the light's own id, a piece of a large one (split_
        emitters' "<id>__e<k>") by the light it was cut from."""
        if not self.light_scale:
            return 1.0
        own = dict(self.light_scale)
        return float(own.get(light_id, own.get(light_base(light_id), 1.0)))

    def light_level(self, light_class: str) -> float:
        """Indoor emitter radiance factor for a light class in this band (scenes without bandscale lights)."""
        return self.lights * (1.0 if self.band != 1 else dict(self.nir).get(light_class, 0.0))

    def sky_level(self) -> float:
        """The sky's scale: near-infrared only renders scale it by daylight's share; in a dual render the
        integrator scales the near-infrared slot's sky instead (path_nocaustics sky_nir)."""
        return self.env_scale * (1.0 if self.band != 1 else dict(self.nir).get("daylight", 0.0))

    def uniforms(self) -> dict[str, float]:
        """Values of the shared per-band light levels (band_lights_text)."""
        nir, out = dict(self.nir), {}
        for g in LIGHT_GROUPS:
            on = self.lights if g in self.groups else 0.0
            out[f"light_rgb_{g}"] = on
            for c in ("led", "incandescent"):
                out[f"light_nir_{g}_{c}"] = on * nir.get(c, 0.0)
        power = 1.0 / (self.flash_scale * self.flash_scale)  # a larger flash at the same power
        out.update(flash_rgb=float(self.flash_rgb) * power, flash_nir=float(self.flash_nir) * power,
                   nir_band=float(self.band == 1), nir_low=float(self.nir_range[0]), nir_high=float(self.nir_range[1]))
        out.update(nir_materials.uniform_values(bool(self.nir_materials)))   # a class's line or constant, or off (nir_materials.py)
        return out


def env_data(mi, path: Path, scale: float = 1.0, sun_deg: float = 0.0) -> np.ndarray:
    """An HDR environment image as linear RGB float32 at ENV_RES (height x width x 3), its sun spread over
    ``sun_deg`` degrees when given (see soften_sun)."""
    bitmap = mi.Bitmap(str(path)).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.Float32, srgb_gamma=False)
    data = np.array(bitmap.resample([ENV_RES[0], ENV_RES[1]]), dtype=np.float32) * scale
    return np.ascontiguousarray(soften_sun(data, sun_deg) if sun_deg > 0 else data)


def soften_sun(data: np.ndarray, sigma_deg: float, threshold: float = 50.0) -> np.ndarray:
    """Spread each tiny, very bright spot of an equirectangular environment (a sun) over a Gaussian of
    ``sigma_deg`` degrees, keeping its power and colour.

    Indoors, sunlight reaches a wall through window glass only along delta (glass) paths, which emitter
    sampling cannot trace: a path finds the sun only by chance, and a 0.5 degree sun carrying most of a
    map's light turns those rare hits into fireflies. A sun spread over a few degrees is hit hundreds of
    times more often at a matching fraction of the radiance, so the same light arrives with far less
    noise; sun shadows soften. Pixels brighter than ``threshold`` x the median luminance give up their
    excess; skies without such spots (overcast) are unchanged."""
    h, w, _ = data.shape
    lum = data @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    limit = threshold * max(float(np.median(lum)), 1e-6)
    hot = lum > limit
    if not hot.any():
        return data
    theta = (np.arange(h) + 0.5) / h * np.pi
    phi = (np.arange(w) + 0.5) / w * 2.0 * np.pi
    st, ct, sp, cp = np.sin(theta)[:, None], np.cos(theta)[:, None], np.sin(phi)[None, :], np.cos(phi)[None, :]
    dirs = np.stack([st * sp, np.broadcast_to(ct, (h, w)), -st * cp], axis=-1)  # any consistent sphere map
    area = np.broadcast_to(st, (h, w))  # solid angle per pixel, up to a constant
    out = data.copy()
    excess = np.where(hot[..., None], data * (1.0 - limit / np.maximum(lum, 1e-12))[..., None], 0.0)
    out -= excess
    # group the hot pixels into spots (greedy, by angle), then lay each spot's power down as a Gaussian
    ys, xs = np.nonzero(hot)
    order = np.argsort(-(lum[ys, xs] * area[ys, xs]))
    spots: list[list[int]] = []
    centres: list[np.ndarray] = []
    for i in order:
        d = dirs[ys[i], xs[i]]
        j = next((j for j, c in enumerate(centres) if float(c @ d) > np.cos(np.radians(10.0))), None)
        if j is None:
            spots.append([i]); centres.append(d)
        else:
            spots[j].append(i)
    sigma = np.radians(sigma_deg)
    for members in spots:
        my, mx = ys[members], xs[members]
        power = (excess[my, mx] * area[my, mx][:, None]).sum(axis=0)  # rgb
        weight = (lum[my, mx] * area[my, mx])[:, None]
        centre = (dirs[my, mx] * weight).sum(axis=0)
        centre /= np.linalg.norm(centre)
        angle = np.arccos(np.clip(dirs @ centre, -1.0, 1.0))
        kernel = np.exp(-0.5 * (angle / sigma) ** 2)
        out += kernel[..., None] * (power / (kernel * area).sum())[None, None, :]
    return out.astype(np.float32)


def controllable_env(mi, text: str, base: Path, blank: Path) -> tuple[str, np.ndarray | None]:
    """Replace the scene's environment emitter (a constant sky, or an envmap) with an envmap at ENV_RES
    under id ENV_ID, and return the image that reproduces the original. A constant becomes a uniform image
    (the same radiance from every direction); a scaled envmap file becomes its resampled pixels times the
    scale. Scenes with neither keep their text and get no environment control (None)."""
    found = ENV_EMITTER.search(text)
    if found is None:
        return text, None
    body = found.group(2)
    if found.group(1) == "constant":
        rgb = re.search(r'name="radiance" value="([^"]+)"', body)
        value = [float(v) for v in re.split(r"[ ,]+", rgb.group(1).strip())] if rgb else [1.0]
        original = np.empty((ENV_RES[1], ENV_RES[0], 3), np.float32)
        original[...] = np.array(value * 3 if len(value) == 1 else value, np.float32)
    else:
        file = re.search(r'name="filename" value="([^"]+)"', body).group(1)
        scale = re.search(r'name="scale" value="([^"]+)"', body)
        if re.search(r'name="to_world"', body):
            return text, None  # a rotated original is not reproduced; leave the scene as it is
        original = env_data(mi, base / file, float(scale.group(1)) if scale else 1.0)
    emitter = f'<emitter type="envmap" id="{ENV_ID}"><string name="filename" value="{blank}" /></emitter>'
    return text[:found.start()] + emitter + text[found.end():], original


def shape_index(text: str) -> dict:
    """Shape id -> (type, inner text) of a scene file's top-level shapes, read once (shape_vertices)."""
    return {m.group(2): (m.group(1), m.group(3))
            for m in re.finditer(r'\n  <shape type="([a-z_]+)" id="([^"]+)">(.*?)\n  </shape>', text, re.S)}


def shape_vertices(mi, text: str, shape_id: str, index: dict | None = None) -> np.ndarray:
    """World-space vertex positions (N x 3) of one top-level shape of a scene file, loaded on its own: the
    same plugin code the scene load runs, so the values match the loaded scene's bit for bit. ``index``: shape_index
    of ``text`` (else it is searched)."""
    if index is not None:
        found = index.get(shape_id)
        if found is None:
            raise RuntimeError(f"shape {shape_id!r} not found in the scene file")
        kind, inner = found
    else:
        m = re.search(rf'\n  <shape type="([a-z_]+)" id="{re.escape(shape_id)}">(.*?)\n  </shape>', text, re.S)
        if m is None:
            raise RuntimeError(f"shape {shape_id!r} not found in the scene file")
        kind, inner = m.group(1), m.group(2)
    # geometry only: materials, emitters and references to other objects stay out of a shape loaded alone.
    # BSDFs nest (twosided > normalmap > pplastic): remove the innermost ones until none is left
    body = re.sub(r'<ref\b[^>]*/>|<bsdf\b[^>]*/>|<emitter\b.*?</emitter>', "", inner, flags=re.S)
    while True:
        stripped = re.sub(r'<bsdf\b(?:(?!<bsdf\b).)*?</bsdf>', "", body, flags=re.S)
        if stripped == body:
            break
        body = stripped
    shape = mi.load_string(f'<shape version="3.0.0" type="{kind}">{body}<bsdf type="diffuse"/></shape>')
    return np.array(mi.traverse(shape)["vertex_positions"], dtype=np.float32).reshape(-1, 3)


OBJECT_GROUP_PREFIX, OBJECT_INSTANCE_PREFIX = "objgrp_", "objinst_"
# Pushed objects as instances (object_instances_text) in a scene loaded with bodies; 0: their meshes' vertices rewritten
OBJECT_INSTANCES = os.environ.get("OPTICALNAV_OBJECT_INSTANCES", "1") != "0"


def object_instances_text(text: str, objects: dict) -> tuple[str, dict]:
    """``text`` with each object's dyn_ meshes (``objects``: physics object id -> shape ids) moved into a shapegroup of its
    own and drawn through an instance, at rest where they were. Returns (text, object id -> instance id). Moving an
    object then writes its instance's transform alone: the top-level structure is rebuilt, no mesh is (rewriting a
    mesh's vertices cost ~0.4 ms a mesh, a GPU sync each for its bounding box, 21 ms for CS02's 14 objects, 63 meshes).
    A shape not found stays as it is."""
    groups, out, n = "", {}, 0
    for oid, sids in sorted(objects.items()):
        children = ""
        for sid in sids:
            m = re.search(rf'\n[ \t]*(?:<!--opticalnav-obj:[^\n]*-->\n[ \t]*)?<shape type="[a-z]+" id="{re.escape(sid)}">', text)
            if m is None:
                continue
            end = text.find("</shape>", m.end())
            if end < 0 or "<shape" in text[m.end():end]:   # a nested shape: not a plain mesh, left alone
                continue
            end += len("</shape>")
            element = text[m.start():end]
            element = re.sub(r'^\s*<!--opticalnav-obj:[^\n]*-->', "", element)   # the note stays out of the group
            children += element
            text = text[:m.start()] + text[end:]
        if not children:
            continue
        gid, iid = f"{OBJECT_GROUP_PREFIX}{n}", f"{OBJECT_INSTANCE_PREFIX}{n}"
        groups += (f'\n  <shape type="shapegroup" id="{gid}">{children}\n  </shape>'
                   f'\n  <shape type="instance" id="{iid}">\n    <ref id="{gid}" />\n  </shape>')
        out[oid] = iid
        n += 1
    if groups:
        end = text.rindex("</scene>")
        text = text[:end] + groups + "\n" + text[end:]
    return text, out


def instance_refs(text: str) -> dict:
    """Each instance shape's id -> the id of the shapegroup it draws (its ``<ref id>``)."""
    out = {}
    for m in re.finditer(r'<shape\b[^>]*\btype="instance"[^>]*>', text):
        sid = re.search(r'\bid="([^"]*)"', m.group(0))
        end = text.find("</shape>", m.end())
        ref = re.search(r'<ref\b[^>]*\bid="([^"]*)"', text[m.end():end if end >= 0 else None])
        if sid and ref:
            out[sid.group(1)] = ref.group(1)
    return out


def traversal_census(r) -> dict:
    """The JIT variables a frozen replay's input traversal visits on a resident scene, per object kind (each object
    with what it holds, nested ones included) and the time a walk takes: where the per-frame CPU of a replay goes."""
    import drjit as dr

    objects: dict[int, object] = {}
    for s in r.scene.shapes():
        objects.setdefault(id(s), s)
        b = s.bsdf()
        if b is not None:
            objects.setdefault(id(b), b)
    for e in r.scene.emitters():
        objects.setdefault(id(e), e)
    for s in r.scene.sensors():
        objects.setdefault(id(s), s)
    for it in r.integrators.values():
        objects.setdefault(id(it), it)
    kinds: dict[str, list] = {}
    total = 0
    previous = dr.flag(dr.JitFlag.EnableObjectTraversal)
    dr.set_flag(dr.JitFlag.EnableObjectTraversal, True)
    t = time.perf_counter()
    try:
        for o in objects.values():
            n = [0]
            def cb(*_):
                n[0] += 1
            o._traverse_1_cb_ro(cb)
            k = kinds.setdefault(type(o).__name__, [0, 0])
            k[0] += 1
            k[1] += n[0]
            total += n[0]
    finally:
        dr.set_flag(dr.JitFlag.EnableObjectTraversal, previous)
    walk_ms = 1000 * (time.perf_counter() - t)
    return {"objects": len(objects), "variables": total, "walk_ms": round(walk_ms, 1),
            "kinds": {k: {"objects": v[0], "variables": v[1]} for k, v in sorted(kinds.items(), key=lambda kv: -kv[1][1])}}


def locate_blocks(meshes: dict, blocks: dict) -> dict:
    """Where each vertex block sits among the scene's meshes: {name: (mesh key, first vertex, count)}.
    The loader merges meshes that share a BSDF into one mesh by appending their vertices, so a shape's
    vertices are one contiguous run in some mesh (its own, if nothing merged with it)."""
    out = {}
    pending = {}
    for name, block in blocks.items():   # a shape left alone is its own mesh
        own = f"{name}.vertex_positions"
        if own in meshes and np.array_equal(meshes[own], block):
            out[name] = (own, 0, len(block))
        else:
            pending[name] = block
    if not pending:
        return out
    # the rest: one pass over the meshes, matching the blocks' first vertices together (searched per block over
    # every mesh, PH56's 551 shapes took 50 s)
    def canon(a):     # float32 with -0.0 as +0.0: bits equal exactly when values are (the old search compared values)
        return np.ascontiguousarray(a, dtype=np.float32) + np.float32(0.0)
    def keys_of(a):   # one 64-bit key per vertex (its float bits), checked exactly below
        u = canon(a).view(np.uint32).reshape(-1, 3).astype(np.uint64)
        return (u[:, 0] * np.uint64(0x9E3779B97F4A7C15)) ^ (u[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F)) ^ u[:, 2]
    by_first: dict[bytes, list] = {}
    for name, block in pending.items():
        by_first.setdefault(canon(block[0]).tobytes(), []).append(name)
    firsts = keys_of(np.stack([b[0] for b in pending.values()]))
    for key, verts in meshes.items():
        if not pending:
            break
        taken: set[int] = set()   # runs claimed in this mesh: two equal shapes merged into it take one run each
        for s in np.flatnonzero(np.isin(keys_of(verts), firsts)):
            if int(s) in taken:
                continue
            for name in by_first.get(canon(verts[s]).tobytes(), ()):
                block = pending.get(name)
                if block is not None and s + len(block) <= len(verts) \
                        and np.array_equal(verts[s:s + len(block)], block):
                    out[name] = (key, int(s), len(block))
                    del pending[name]
                    taken.add(int(s))
                    break
    if pending:
        raise RuntimeError(f"shape {next(iter(pending))!r}: its vertices were not found in the loaded scene")
    return out


_RASTER_MTIME: list[float] = []


def _raster_module():
    """raster.py, imported when first asked for (torch, nvdiffrast); with OPTICALNAV_RASTER_RELOAD=1 reloaded
    whenever it or raster_gi.py changed, and each resident then builds its preview again (for working on it live)."""
    from . import raster, raster_gi
    if os.environ.get("OPTICALNAV_RASTER_RELOAD"):
        import importlib
        mtime = max(Path(m.__file__).stat().st_mtime for m in (raster, raster_gi))
        if _RASTER_MTIME and _RASTER_MTIME[0] != mtime:
            importlib.reload(raster_gi)
            raster = importlib.reload(raster)
        _RASTER_MTIME[:] = [mtime]
    return raster


def integrator_spec(xml: Path) -> dict:
    """max_depth and Stokes reference axis of a scene file's integrator."""
    text = xml.read_text()
    start = text.find("<integrator")
    head = text[start:text.find("<sensor", start)] if start >= 0 else ""
    depth = re.search(r'name="max_depth" value="(-?\d+)"', head)
    axis = re.search(r'name="reference_axis" x="([-\d.e]+)" y="([-\d.e]+)" z="([-\d.e]+)"', head)
    return {"max_depth": int(depth.group(1)) if depth else 6,
            "reference_axis": tuple(float(a) for a in axis.groups()) if axis else None}


def camera_move(c2w, poses: list):
    """path_nocaustics' ``rt_move`` for a camera at ``c2w`` whose exposure had ``poses`` (the middles of equal shares of it, in time order;
    camera_to_world): the camera's centre, its place and turn at the opening relative to ``c2w``, and how both went on until the closing,
    at an even pace. None when the poses are not on such a path (over 5 mm or a milliradian off: half a pixel) or turn over 0.2 rad."""
    from scipy.spatial.transform import Rotation
    c2w, n = np.asarray(c2w, np.float64).reshape(4, 4), len(poses)
    x = np.array([np.concatenate([m[:3, 3] - c2w[:3, 3], Rotation.from_matrix(m[:3, :3] @ c2w[:3, :3].T).as_rotvec()])
                  for m in (np.asarray(p, np.float64).reshape(4, 4) for p in poses)])
    at = (np.arange(n) + 0.5) / n
    slope = (x[-1] - x[0]) / (at[-1] - at[0])
    start = x.mean(0) - 0.5 * slope
    off = np.abs(x - (start + at[:, None] * slope)).max(0)
    if off[:3].max() > 5e-3 or off[3:].max() > 1e-3 or max(np.linalg.norm(start[3:]), np.linalg.norm((start + slope)[3:])) > 0.2:
        return None
    return tuple(float(v) for v in np.concatenate([c2w[:3, 3], start[:3], slope[:3], start[3:], slope[3:]]))


class Resident:
    """One loaded Mitsuba scene, driven only through mi.traverse() between renders.

    A scene with camera-assist shapes (an active variant's flash) renders several passes: "own" (the
    scene's integrator), "passive" (the assist shapes ignored, as if absent: the lights-only image) and
    "flash" (the flash as the only light, for two-pass active variants). The passes need
    path_nocaustics's assist modes; switching the flash on or off then reuses the loaded scene.

    Shapes a variant lacks (base has none of perturbed's mirror and glass cubes; ``hideable``) are hidden by
    collapsing their vertices to one point, which leaves only degenerate triangles that no ray or shadow
    meets, and restored from a copy: a variant switch edits memory and loads nothing.

    The rest of a frame's Look is scene data too: the indoor emitters' radiance (scaled from their loaded
    values) and the environment (an envmap at ENV_RES standing in for the scene's own sky, whose pixels,
    scale and rotation change in place). Each is written once as an opaque value before the first
    recording, so later changes replay the same recording."""

    hidden_specular = False  # the plugin knows ``hidden_specular`` (set by the server at start)
    flat_programs = False    # the plugin cyclestex knows ``flat_value`` (set by the server at start)
    shadow_rays = False      # the plugin knows ``shadow_loop`` (SHADOW_LOOP; set by the server at start)

    def __init__(self, mi, xml: Path, mode: str, flash: dict | None = None, freeze: bool = False,
                 flash_xml: Path | None = None, hideable=(), envs=None, freeze_spp: int = 0, nir: bool = False,
                 pool: dict | None = None, upgrade_flash: bool = False, hidden: str = "", fill_gain: float = 1.0,
                 blender_power: bool = False, alpha_power: float = 1.0, watt_gain: float = 1.0, bodies: str = "",
                 objects: dict | None = None, lamp_parts: bool = True):
        self.mi, self.mode = mi, mode
        # an RGBN variant: every render holds both bands (R, G, B lanes and the near-infrared lane)
        self.rgbn = "_rgbn" in mi.variant()
        started = time.monotonic()
        text = lit_scene_text(xml, flash_xml) if flash_xml is not None else xml.read_text()
        self.flat_roughness = 0   # roughness programs with a mean value
        if Resident.flat_programs:
            text, self.flat_roughness = roughness_means_text(text, xml.parent)
            if self.flat_roughness:
                print(f"[resident] {self.flat_roughness} roughness programs with a mean value (a view's \"rough_mean\")", flush=True)
        text = noise_octaves_text(flatten_blends_text(text) if FLATTEN_BLENDS else text)
        if bodies:  # robots and their equipment (bodies.scene_xml): instances a view places (set_bodies)
            end = text.rindex("</scene>")
            text = text[:end] + bodies + text[end:]
        # the objects a robot can push (physics.json, kept apart by tools/merge_meshes.py), each a shapegroup of its dyn_
        # meshes and an instance: pushed, only the instance's transform is written (set_objects)
        text, self.object_groups = object_instances_text(text, objects or {})
        self.hidden = hidden  # shape id prefix camera rays pass through (path_nocaustics "hidden"; FILL_PREFIX)
        self.upgraded_flash = False  # an old one-pass flash rendered as the current protocol (upgrade_flash_text)
        if flash is not None and flash.get("synthetic") and flash_xml is None:
            # a scene packed without an active variant: the dataset's flash added, rendered as the current protocol
            text, self.upgraded_flash = flash_scene_text(text, flash), True
        elif upgrade_flash and flash is not None and flash_xml is None:
            text, self.upgraded_flash = upgrade_flash_text(text, float(flash.get("polarizer_angle_deg") or 0.0))
        if mode == "rgb" and "_rgbn" not in mi.variant():   # an RGBN variant keeps the stokes wrapper: its AOVs hold the NIR lane
            text = rgb_scene_text(text)
        base_dir = xml.parent  # dark lamps' shades glow (group "lamp", dark by default)

        def mesh_info(kind: str, filename: str) -> tuple[float, float]:
            mesh = mi.load_dict({"type": kind, "filename": str(base_dir / filename)})
            return float(dr.ravel(mesh.surface_area())[0]), float(mesh.bbox().min.y)

        def mesh_bounds(kind: str, body: str):
            """A part's world bounding box: the shape loaded alone with its transform (as shape_vertices does)."""
            # the material and light out (a BSDF nests: twosided around roughconductor, so first <bsdf to last </bsdf>)
            body = re.sub(r'<ref\b[^>]*/>|<bsdf\b.*</bsdf>|<bsdf\b[^>]*/>|<emitter\b.*?</emitter>', "", body, flags=re.S)
            body = re.sub(r'(<string name="filename" value=")(?!/)', rf'\g<1>{base_dir}/', body)
            box = mi.load_string(f'<shape version="3.0.0" type="{kind}">{body}<bsdf type="diffuse"/></shape>').bbox()
            return [float(v) for v in dr.ravel(box.min)], [float(v) for v in dr.ravel(box.max)]

        import drjit as dr
        # OPTICALNAV_BOX_LIGHTS=1: lit lamps keep the importer's boxes (the earlier look, for comparisons).
        # lamp_parts False (a scene converted from its .blend): its lights are Blender's own, camera-hidden, at Blender's
        # place and cone (boxes_at_blender_power), so a lit lamp keeps its light; moved onto the lamp's parts it lit up
        # cafeP_minimal's black track spot heads whole and its pendant cords (Cycles shows neither)
        text, self.lamp_lights = lamp_lights_text(text, mesh_info, lit=lamp_parts and not os.environ.get("OPTICALNAV_BOX_LIGHTS"),
                                                  mesh_bounds=mesh_bounds, blender_power=blender_power, watt_gain=watt_gain)
        if alpha_power != 1.0:  # the simulator's own scenes: the importer's roughness as Blender's alpha (r**2)
            text = power_alpha_text(text, base_dir, alpha_power)
        if fill_gain != 1.0:  # the simulator's own scenes: the importer's room softboxes at a share of their radiance
            text = scale_fill_text(text, fill_gain)
        self.emitter_pieces = 0
        if SPLIT_EMITTERS:   # long light meshes as pieces (split_emitter_meshes): their light samples go to the near ones
            text, self.emitter_pieces = split_emitter_meshes(mi, text, base_dir)
        radiance = emitter_radiance(text)  # before the band transforms wrap them
        self.classes = light_classes(text)  # shape id -> 'led' | 'incandescent'
        self.groups = light_groups(text)  # shape id -> 'fixture' | 'fill' | 'lamp' (lighting modes remove whole groups)
        text = lights_as_meshes(text, self.groups)
        hideable = set(hideable) | {s for s in self.groups if re.search(rf'<shape type="[a-z_]+" id="{re.escape(s)}">', text)}
        # the scene's own perturbation (the dataset's mirrors and glass walls), hidden when a pool is used
        self.dataset_perturbation = {s for s in hideable if s.startswith(("mirror_auto_", "glass_auto_"))}
        # a pool of candidate mirrors and glass walls (tools/build_perturbation_pool.py), loaded hidden-able:
        # a view shows a density's share of it (see Renderer._pool_hidden)
        self.pool = pool
        if pool:
            end = text.rindex("</scene>")
            shapes = "".join(m["xml"] for m in pool["mirrors"]) + "".join(g["xml"] for g in pool["glass"])
            text = text[:end] + pool["bsdf_xml"] + shapes + "\n" + text[end:]
            hideable |= {m["id"] for m in pool["mirrors"]} | {g["id"] for g in pool["glass"]}
        if not PROCEDURAL:   # OPTICALNAV_PROCEDURAL=0: Blender's procedural nodes (cyclestex) off, their previews instead
            text = procedural_off_text(text)
        else:
            keep = program_budget_for(LOADING.get("scan"))
            text, demoted = program_budget_text(text, keep)
            if demoted:
                print(f"[resident] {demoted} procedural programs past {keep} (OPTICALNAV_PROGRAM_MAX={PROGRAM_MAX}"
                      f"{', lowered for this scene by the memory guard' if keep < PROGRAM_MAX else ''}) as their previews "
                      "(the least used)", flush=True)
        if nir:  # base colours behind one visible / near-infrared switch (rgb2nir), lights per band (bandscale)
            text = band_lights_text(nir_scene_text(text), self.classes, self.groups)
        text, n_img = uniform_image_emitters_text(text)
        if n_img:
            print(f"[resident] {n_img} image emitters sampled by area (bandscale sample_uniform)", flush=True)
        text, self.env_original = controllable_env(mi, text, xml.parent, blank_env_file(mi))
        if not os.environ.get("OPTICALNAV_KEEP_UNREFERENCED"):  # after every transform: they add referenced ids
            size = len(text)
            text, dropped = strip_unreferenced(text, keep={NIR_BAND_ID, *BAND_UNIFORMS})
            print(f"[resident] {dropped} unreferenced top-level bsdf/texture elements left out "
                  f"({(size - len(text)) / 1e6:.1f} MB of scene text)", flush=True)
        mi.Thread.thread().file_resolver().prepend(str(xml.parent))  # assets are relative to the XML
        self.name = f"{xml.parent.name}/{xml.name}" + (f"+{flash_xml.name}" if flash_xml is not None else "")
        self.score = progress.scene_score(text)  # sizes the recording-time estimate before any history
        text = compact_accel(name_suns(film_filter(text)))
        self.instance_groups = instance_refs(text)   # instance id -> its shapegroup's id: the raster preview draws their meshes
        self.geometry_epoch = 0   # counts moves of bodies and pushed objects (set_bodies, set_objects): the raster preview follows
        with progress.watch_load(mi, text, self.name):
            # one thread (LOAD_PARALLEL=0): objects get their registry ids in file order, the same every load, and so
            # does the render kernel (its dispatch tables follow those ids): its compiled form comes from the cache
            # OPTICALNAV_SCENEPACK=1: a scene with a scene.pack (tools/scene_pack.py) has its meshes and images read ahead by
            # a few threads while the objects are still built here, in order (scenepack.py); the files otherwise
            load_text, pack_reader = text, None
            if SCENEPACK:
                from . import scenepack
                load_text, pack_reader = scenepack.attach(mi, xml.parent, text)
            if os.environ.get("OPTICALNAV_DUMP_SCENE"):   # the text Mitsuba loads, for a standalone repro (a directory)
                with contextlib.suppress(OSError):
                    (Path(os.environ["OPTICALNAV_DUMP_SCENE"]) / f"{xml.parent.name}_{mode}.xml").write_text(load_text)
            try:
                self.scene = load_scene(mi, load_text, parallel=LOAD_PARALLEL)
            finally:
                if pack_reader is not None:
                    scenepack.detach(pack_reader)
        self.textured_emitters = prime_textured_emitters(mi, self.scene)
        # OPTICALNAV_UNIFORM_EMITTERS=1: Mitsuba's default, every emitter picked as often (for comparisons)
        self.emitter_weights = {} if os.environ.get("OPTICALNAV_UNIFORM_EMITTERS") else \
            emitter_power_weights(mi, self.scene, radiance)
        self.weights_eye = None   # where the emitter weights were last aimed from (aim_emitter_weights)
        self.light_grid = build_light_grid(mi, self.scene, [self.name, merge_stamp(xml.parent)]) \
            if LIGHT_GRID and self.emitter_weights else None
        if self.light_grid:
            g = self.light_grid
            print(f"[resident] light grid: {g['cells']} cells of {g['cell_m']:.2f} m over {g['emitters']} emitters "
                  f"({g['everywhere']} everywhere), span {g['span_m']} m", flush=True)
        self.load_s = time.monotonic() - started
        self.stats = scene_stats(mi, self.scene, text)  # the viewer's scene tab
        self.envs = envs  # name -> environment image at ENV_RES (Renderer.env_image)
        self.depth = {"own": integrator_spec(xml), "passive": integrator_spec(xml)}
        if flash_xml is not None:
            self.depth["flash"] = integrator_spec(flash_xml)
        elif self.upgraded_flash:  # the flash pass of an upgraded one-pass scene: its own integrator's depth
            self.depth["flash"] = integrator_spec(xml)
        self.integrators: dict[str, object] = {}
        keys = list(mi.traverse(self.scene).keys())
        self.k_to_world = next(k for k in keys if k.endswith("sensor.to_world"))
        self.k_fov = next(k for k in keys if k.endswith("sensor.x_fov"))
        self.k_size = next((k for k in keys if k.endswith("sensor.film.size")), None)
        self.flash = flash
        self.k_flash = next((k for k in keys if k.startswith("camera_assist_light") and k.endswith("to_world")), None)
        self.k_polarizer = next((k for k in keys if k.startswith("camera_assist_polarizer") and k.endswith("to_world")), None)
        # transforms a frame may write (flash, lights kept as rectangles, environment): see _evaluate_transforms
        self.k_transforms = [k for k in keys if k.endswith(".to_world") and k != self.k_to_world]
        if flash is not None and self.k_flash is None:
            raise RuntimeError(f"{xml}: flash scene has no camera_assist_light transform")
        # Camera-only updates traverse just the sensor: traversing and updating the whole scene (thousands
        # of textures and meshes) cost ~46 ms per frame on Device 1. A frame with the flash on also moves
        # the flash, written through the assist shapes alone (see _write_assist); a frame that changes the
        # Look takes the whole-scene path; with the flash off the assist shapes are parked once.
        self.sensor = self.scene.sensors()[0]
        self.assist_shapes = {s.id(): s for s in self.scene.shapes() if s.id().startswith(ASSIST_PREFIX)}
        self.body_shapes = {s.id(): s for s in self.scene.shapes() if s.id().startswith(body_models.BODY_PREFIX)}
        # physics object id -> its instance (object_instances_text), its transform written once now (evaluated: the
        # frozen renders' input layout is the same before and after the first push)
        by_id = {s.id(): s for s in self.scene.shapes() if s.id().startswith(OBJECT_INSTANCE_PREFIX)}
        self.object_instances = {oid: by_id[iid] for oid, iid in self.object_groups.items() if iid in by_id}
        if self.object_instances:
            import drjit as dr
            for inst in self.object_instances.values():
                ps = mi.traverse(inst)
                ps["to_world"] = mi.ScalarTransform4f()
                ps.update()
                dr.make_opaque(ps["to_world"])
            self.scene.parameters_changed([])
        self.body_pose: dict[str, bytes] = {}  # instance id -> the matrix last written
        sensor_keys = set(mi.traverse(self.sensor).keys())
        self.ks_size = "film.size" if "film.size" in sensor_keys else None
        self.size = self.fov = None
        self.pose = None  # (camera, size, fov, follow, look) last written to the scene
        self.parked = self.k_flash is None  # assist shapes out of the way (tiny), or none
        self.look = Look()  # what the scene shows now
        self.blocks: dict = {}  # shape id -> (mesh key, first vertex, count) in the loaded (merged) meshes
        self.transforms: dict[str, np.ndarray] = {}  # shape id -> loaded to_world, for shapes hidden by shrinking
        self.originals: dict[str, np.ndarray] = {}  # vertex positions (N x 3) of the meshes holding them
        if hideable:
            t = time.monotonic()
            source = text  # the scene as loaded (with any pool shapes)
            params = mi.traverse(self.scene)
            meshes = {k: np.array(params[k], dtype=np.float32).reshape(-1, 3)
                      for k in keys if k.endswith(".vertex_positions")}
            # shapes kept as a transform (rectangles: ceiling panels, softboxes) shrink in place instead
            self.transforms = {s: np.array(params[f"{s}.to_world"].matrix, dtype=np.float64).reshape(4, 4)
                               for s in sorted(hideable) if f"{s}.to_world" in params}
            # a shape that is a mesh of its own in the loaded scene (a large lamp cut into pieces: thousands of them)
            # reads its vertices from there, the same values; only shapes merged into others are loaded alone, from one
            # index of the file (searched per shape and each loaded alone, PH82's 2669 pieces took over 5 minutes)
            t_read = time.monotonic() - t
            index = shape_index(source)
            wanted = {s: meshes[f"{s}.vertex_positions"] if f"{s}.vertex_positions" in meshes
                      else shape_vertices(mi, source, s, index)
                      for s in sorted(hideable) if s not in self.transforms}
            t_alone = time.monotonic() - t - t_read
            self.blocks = locate_blocks(meshes, wanted)
            del wanted
            self.originals = {key: meshes[key] for key, _, _ in self.blocks.values()}
            del meshes, params
            print(f"[resident] {len(self.blocks)} hideable shapes in {len(self.originals)} meshes "
                  f"({sum(len(v) for v in self.originals.values())} vertices kept, {time.monotonic() - t:.1f} s: "
                  f"meshes read {t_read:.1f} s, shapes loaded alone {t_alone:.1f} s)", flush=True)
        # Indoor emitters: every emitter radiance but the camera flash's. Written back once (opaque) here.
        import drjit as dr

        params = mi.traverse(self.scene)
        # (type, loaded values) copied to the host: a reference to the parameter would alias the emitter's own
        # buffer, which the first write (lights off: 0) overwrites
        # plain, or behind bandscale; a point or spot light (point_light_xml) has an intensity instead
        self.delta_lights = {m.group(2) for m in DELTA_LIGHT.finditer(text)}
        emitted = (".emitter.radiance.value", ".emitter.radiance.nested.value")
        self.radiance = {k: (type(params[k]), np.array(params[k], dtype=np.float64).ravel()) for k in keys
                         if (k.endswith(emitted) or (k.split(".intensity.")[0] in self.delta_lights and
                                                     k.endswith((".intensity.value", ".intensity.nested.value"))))
                         and not k.startswith(ASSIST_PREFIX)}
        self.light_class = {k: self.classes.get(light_of_key(k), "led") for k in self.radiance}
        self.light_places = self._light_places({light_of_key(k) for k in self.radiance})
        # per-band light levels as shared uniforms (band_lights_text): written once per change, read per ray
        tags = {uniform_tag(u): u for u in BAND_UNIFORMS}
        self.band_keys = {}
        for k in keys:
            if k.endswith(".value") and not k.endswith(emitted):
                v = np.array(params[k], dtype=np.float64).ravel()
                if v.size == 1 and round(float(v[0]), 6) in tags:
                    self.band_keys.setdefault(tags[round(float(v[0]), 6)], k)
        for k in self.radiance:
            params[k] = self._radiance(k, 1.0)
        for u, k in self.band_keys.items():
            params[k] = dr.opaque(mi.Float, Look().uniforms()[u])
        # the camera flash's radiance, switched per band (an emitter without a colour texture: rgb or uniform)
        self.k_flash_radiance = next((k for k in keys if k.startswith("camera_assist_light")
                                      and k.endswith(emitted)), None)
        if self.k_flash_radiance is not None:
            self.radiance[self.k_flash_radiance] = (type(params[self.k_flash_radiance]),
                                                    np.array(params[self.k_flash_radiance], dtype=np.float64).ravel())
            params[self.k_flash_radiance] = self._radiance(self.k_flash_radiance, 1.0)
        # the suns (name_suns): their irradiance as loaded, scaled by Look.sun
        self.sun_keys = [k for k in keys if k.startswith(SUN_PREFIX) and k.endswith(".irradiance.value")]
        for k in self.sun_keys:
            self.radiance[k] = (type(params[k]), np.array(params[k], dtype=np.float64).ravel())
            params[k] = self._radiance(k, 1.0)
        self.k_band = self.band_keys.pop(NIR_BAND_ID, None)  # nir_band: the near-infrared-only switch
        if self.k_band is not None:
            params[self.k_band] = dr.opaque(mi.Float, 0.0)
        if self.env_original is not None:
            params[f"{ENV_ID}.data"] = mi.TensorXf(self.env_original)
            params[f"{ENV_ID}.scale"] = dr.opaque(mi.Float, 1.0)
            params[f"{ENV_ID}.to_world"] = mi.ScalarTransform4f()
        params.update()
        self._evaluate_transforms(params)
        del params
        counts = {c: list(self.light_class.values()).count(c) for c in sorted(set(self.light_class.values()))}
        lamp_parts = sum(1 for sid in self.lamp_lights if self.groups.get(sid) == "lamp")
        print(f"[resident] {len(self.light_class)} indoor emitters {counts} ({len(self.lamp_lights) - lamp_parts} lit "
              f"lamps' parts in place of boxes, {lamp_parts} dark lamps' shades in group 'lamp'), "
              f"{len(self.emitter_weights)} emitters weighted by power, environment "
              f"{'controllable' if self.env_original is not None else 'fixed'}, "
              f"near-infrared {'on' if self.k_band else 'off'}", flush=True)
        # dr.freeze records the render once per (spp, film size, seed) and replays its kernels, like
        # the production renderer on Device 1; without it every frame re-traces the scene.
        self.freeze = freeze
        # a request whose spp is a multiple of this replays the recording at this spp that many times (new
        # seeds, averaged), so a new spp records nothing; 0 records every spp as asked
        self.freeze_spp = int(freeze_spp)
        if self.freeze_spp > 16:
            # a pass of 64 samples is a wavefront of four times the paths: only with GPU memory to spare once the scene is
            # loaded (GYEONGGI14_02, 27.8 M triangles, ended at 19.9 of 32.6 GB in use with it; PH66, 30.5 M, at 29.8)
            gpus = gpu_memory()
            free = min((g["total_mb"] - g["used_mb"]) / 1024.0 for g in gpus) if gpus else None
            if free is not None and free < FREEZE_SPP_MIN_FREE_GB:
                print(f"[resident] {self.name}: {free:.1f} GB of GPU memory free after the load, passes of 16 samples "
                      f"instead of {self.freeze_spp} (under {FREEZE_SPP_MIN_FREE_GB:g} GB)", flush=True)
                self.freeze_spp = 16
            elif free is not None:
                print(f"[resident] {self.name}: {free:.1f} GB of GPU memory free after the load, passes of {self.freeze_spp} samples",
                      flush=True)
        self.sensor_input = FREEZE_INPUT == "sensor" and self.k_flash is None
        self.frozen: dict[tuple, object] = {}
        self.batch_sensors: dict[tuple, object] = {}
        self.dual_sensors: dict[tuple, object] = {}  # (width, height, hfov) -> batch sensor, visible | near-infrared
        self.dual_pose: dict[tuple, bytes] = {}
        self.frozen_args: dict[tuple, tuple] = {}  # recording key -> its inputs before the seed
        self.sky_nir = NIR_DEFAULTS["daylight"]
        self.flash_pdf = FLASH_PDF  # the flash pass's near-specular cut, set per launch from the view's Look
        self.max_depth = 0  # path length cap of every pass, set per launch (Look.max_depth); 0: the scene's own
        self.rr_depth = 0  # Russian roulette's first depth, set per launch (Look.rr_depth); 0: Mitsuba's 5
        self.caustics = True  # the passive and own passes keep caustics, set per launch (Look.caustics)
        self.max_radiance = 0.0  # per-sample brightness cap (Look.max_radiance); 0: none
        self.split = False  # the active pass on one path (Look.split), set per launch
        self.unpolarized = False  # Look.unpolarized: the passes' integrators without Mueller matrices, set per camera

    def integrator(self, name: str, sky: float | None = None):
        """path_nocaustics in an assist mode (or, for "own", as plain path: caustics kept, every emitter),
        with ``sky`` (default: daylight's near-infrared share) on the sky seen by a dual render's
        near-infrared slot. Without bandscale lights, "own" is the scene's own integrator (None)."""
        if name == "own" and not self.band_keys and not self.max_depth and not self.rr_depth and self.caustics \
                and not self.hidden and not self.unpolarized:
            return None
        sky = self.sky_nir if sky is None else float(sky)
        # the flash's near-specular cut (Look.flash_pdf); split cuts the flash's paths with it too
        pdf = float(self.flash_pdf) if name in ("flash", "split") else None
        if RUNTIME_SETTINGS and name != "own":
            return self._runtime_integrator(name, sky, pdf)
        key = (name, sky, pdf, self.max_depth, self.rr_depth, self.caustics, self.unpolarized, self.max_radiance)
        if key not in self.integrators:
            spec = dict(self.depth["passive" if name == "split" else name])
            if name == "split":  # one path long enough for both passes
                spec["max_depth"] = max(spec["max_depth"], self.depth["flash"]["max_depth"])
            if self.max_depth:  # a viewer's diagnostic: 1 emitters seen directly, 2 direct light, 3+ indirect bounces
                spec["max_depth"] = int(self.max_depth)
            if name == "own":
                inner = {"type": "path_nocaustics", "max_depth": spec["max_depth"], "caustics": self.caustics}
            elif name == "split":  # passive's emitters (caustics as asked) and the flash's own sample (never caustics)
                inner = {"type": "path_nocaustics", "max_depth": spec["max_depth"], "assist": ASSIST_PREFIX,
                         "assist_mode": "split", "caustics": self.caustics}
            else:
                inner = {"type": "path_nocaustics", "max_depth": spec["max_depth"], "assist": ASSIST_PREFIX,
                         "assist_mode": "exclude" if name == "passive" else "only",
                         "caustics": name == "passive" and self.caustics}
            inner["sky_nir"] = sky
            if self.max_radiance > 0.0:
                inner["max_radiance"] = float(self.max_radiance)
            if self.hidden:
                inner["hidden"] = self.hidden
                if self.hidden == HIDDEN_LIGHT_PREFIX and Resident.hidden_specular:
                    inner["hidden_specular"] = HIDDEN_SPEC_PREFIX
            if Resident.shadow_rays:
                inner.update(shadow_loop=True, shadow_pass=SHADOW_PASS_PREFIX, hidden_shadow=HIDDEN_SHADOW_PREFIX)
            if self.rr_depth:
                inner["rr_depth"] = int(self.rr_depth)
            if pdf is not None:
                inner["specular_pdf_threshold"] = pdf
            if self.unpolarized:   # the light's intensity alone: the unpolarized variant's speed on this scene
                inner["unpolarized"] = True
            if self.mode != "rgb" or self.rgbn:   # (unpolarized RGBN: the stokes wrapper writes the lanes, NIR among them)
                inner = {"type": "stokes", "integrator": inner}
                if spec["reference_axis"] is not None:
                    inner["reference_axis"] = self.mi.ScalarVector3f(*spec["reference_axis"])
            self.integrators[key] = self.mi.load_dict(inner)
            self._give_light_grid(self.integrators[key])
            if self.hidden or Resident.shadow_rays:
                self._give_hidden_tab(self.integrators[key], self.hidden,
                                      HIDDEN_SPEC_PREFIX if self.hidden == HIDDEN_LIGHT_PREFIX and Resident.hidden_specular else "")
        return self.integrators[key]

    def _runtime_integrator(self, name: str, sky: float, pdf):
        """RUNTIME_SETTINGS: the pass's one integrator (path_nocaustics runtime_settings), its inputs written now from the
        Look (max_depth, rr_depth, caustics, sky_nir, unpolarized) when they differ from the last written."""
        import drjit as dr

        mi = self.mi
        phasor = tuple(getattr(self, "phasor", ())) if name == "flash" else ()
        key = ("runtime", name, pdf, bool(self.unpolarized), float(self.max_radiance)) + (("phasor", phasor) if phasor else ()) \
            + ((self.polar_paths, self.mosaic_film) if getattr(self, "polar_paths", "full") != "full" else ())
        spec = dict(self.depth["passive" if name == "split" else name])
        if name == "split":
            spec["max_depth"] = max(spec["max_depth"], self.depth["flash"]["max_depth"])
        caustics = self.caustics if name in ("passive", "split") else False
        values = {"rt_max_depth": int(self.max_depth or spec["max_depth"]) & 0xFFFFFFFF,
                  "rt_rr_depth": int(self.rr_depth or 5),
                  "rt_caustics": int(bool(caustics)),
                  "rt_sky_nir": float(sky),
                  # Cycles' Clamp Indirect on the visible lanes (an RGB lights pass's fireflies); a plugin without it ignores it
                  "rt_clamp_indirect": float(getattr(self, "clamp_indirect", 0.0)) if name in ("passive", "split", "own") else 0.0,
                  "rt_glass_split": float(getattr(self, "glass_split", 0.0))}
        if RIS_CANDIDATES:
            values["rt_ris"] = max(int(getattr(self, "ris", 0) or RIS_CANDIDATES), 1)
        if GLASS_NEE:
            values["rt_glass"] = int(bool(getattr(self, "glass_nee", True)))
        if PORTAL:
            values["rt_portal"] = float(getattr(self, "portal", 0.0))
        if phasor:   # the plugin has the window inputs when it sums phasors
            lo, hi = tuple(getattr(self, "gate", ())) or (0.0, 1e30)
            values["rt_gate_lo"], values["rt_gate_hi"] = float(lo), float(hi)
        if SECONDARY_LOD:
            values["rt_lod"] = int(bool(getattr(self, "secondary_lod", True)))
        if FAR_ALBEDO:
            near, far = (tuple(getattr(self, "far_albedo_m", ())) or FAR_ALBEDO_M)[:2]
            values["rt_far_on"] = int(bool(getattr(self, "far_albedo", True)))
            values["rt_far_near"] = float(near)
            values["rt_far_far"] = float(max(far, near + 1e-3))
        cached = LIGHT_CACHE and not phasor and self.unpolarized and self.rgbn and name in ("split", "passive", "own")
        if cached:
            values["rt_cache"] = int(getattr(self, "light_cache_n", 0))
        moves = self._moves_in_one(name)
        it = self.integrators.get(key)
        if it is None:
            inner = {"type": "path_nocaustics", "runtime_settings": True, "max_depth": spec["max_depth"],
                     "sky_nir": float(sky), "caustics": bool(caustics), "unpolarized": bool(self.unpolarized)}
            inner.update(polar_options(getattr(self, "polar_paths", "full"), getattr(self, "mosaic_film", None)))
            if self.max_radiance > 0.0:
                inner["max_radiance"] = float(self.max_radiance)
            if RIS_CANDIDATES:
                inner["ris"] = RIS_CANDIDATES
            if GLASS_NEE:
                inner["glass_nee"] = True
            if SECONDARY_LOD:
                inner["secondary_lod"] = True
            if FAR_ALBEDO and not phasor:
                inner["far_albedo"] = True
            if cached:
                inner["light_cache"] = True
            if moves:
                inner["camera_move"] = True
            if phasor:
                inner["phasor_freqs"] = ",".join(repr(float(f)) for f in phasor)
                inner["phasor_lane"] = 3 if self.rgbn else -1
            if name != "own":
                inner["assist"] = ASSIST_PREFIX
                inner["assist_mode"] = "split" if name == "split" else "exclude" if name == "passive" else "only"
            if self.hidden:
                inner["hidden"] = self.hidden
                if self.hidden == HIDDEN_LIGHT_PREFIX and Resident.hidden_specular:
                    inner["hidden_specular"] = HIDDEN_SPEC_PREFIX
            if Resident.shadow_rays:
                inner.update(shadow_loop=True, shadow_pass=SHADOW_PASS_PREFIX, hidden_shadow=HIDDEN_SHADOW_PREFIX)
            if pdf is not None:
                inner["specular_pdf_threshold"] = pdf
            if self.mode != "rgb" or self.rgbn:
                inner = {"type": "stokes", "integrator": inner}
                if spec["reference_axis"] is not None:
                    inner["reference_axis"] = mi.ScalarVector3f(*spec["reference_axis"])
            it = self.integrators[key] = mi.load_dict(inner)
            self._give_light_grid(it)
            if PORTAL:   # the glass panes as quads, once per scene
                if getattr(self, "_portal_tab", None) is None:
                    tab = build_portal_tab(mi, self.scene)
                    self._portal_tab = mi.Float(tab) if len(tab) else None
                    print(f"[resident] portal: {len(tab) // 9} glass panes", flush=True)
                pt = mi.traverse(it)
                kt = next((k for k in pt.keys() if k.endswith("portal_tab")), None)
                if kt is None or not any(k.endswith("rt_portal") for k in pt.keys()):
                    # a plugin without the portal ignored the view's "portal" silently (the same picture as 0)
                    raise RuntimeError("OPTICALNAV_PORTAL=1, but this Mitsuba build's path_nocaustics has no portal "
                                       "(mitsuba/path_nocaustics.cpp, build it again)")
                if self._portal_tab is not None:
                    pt[kt] = self._portal_tab
                    pt.update()
            if FAR_ALBEDO:   # the shapes' albedo, once per scene (its kernels traced and compiled here, not in a recording)
                if getattr(self, "_albedo", None) is None:
                    self._albedo = mi.Float(self._albedo_cached().ravel())
                pa = mi.traverse(it)
                ka = next(k for k in pa.keys() if k.endswith("albedo_tab"))
                pa[ka] = self._albedo
                pa.update()
            if cached:
                self._give_light_cache(it)
            if self.hidden or Resident.shadow_rays:
                self._give_hidden_tab(it, self.hidden,
                                      HIDDEN_SPEC_PREFIX if self.hidden == HIDDEN_LIGHT_PREFIX and Resident.hidden_specular else "")
            self.__dict__.setdefault("_runtime_written", {})[key] = None
        if self._runtime_written.get(key) != values:
            p = mi.traverse(it)
            for k in p.keys():
                short = k.rsplit(".", 1)[-1]
                if short in values:   # opaque: a new value, the same recording
                    p[k] = dr.opaque(mi.Float if short in ("rt_sky_nir", "rt_far_near", "rt_far_far", "rt_portal", "rt_gate_lo", "rt_gate_hi", "rt_clamp_indirect", "rt_glass_split") else mi.UInt32, values[short])
            p.update()
            self._runtime_written[key] = dict(values)
        move = tuple(getattr(self, "camera_move", NO_MOVE))
        written = self.__dict__.setdefault("_move_written", {})
        if moves and written.get(key, NO_MOVE) != move:
            # no update(): the integrator's parameters_changed reads its light grid's box back from the GPU, which waits for every frame
            # still on it (14 to 29 ms of a turning robot's frame); it has nothing to do with this input
            p = mi.traverse(it)
            p[next(k for k in p.keys() if k.endswith("rt_move"))] = mi.Float(np.array(move, np.float32))
            written[key] = move
        return it

    def _moves_in_one(self, name: str) -> bool:
        """Whether this pass's integrator can blur a moving camera in one render (CAMERA_MOVE)."""
        return CAMERA_MOVE and RUNTIME_SETTINGS and self.unpolarized and self.rgbn and name in ("split", "passive", "own", "flash") \
            and not getattr(self, "phasor", ())

    def _light_cache(self):
        """The scene's LightCache, made at first use (its table empty until _fill_light_cache)."""
        if getattr(self, "light_cache", None) is None:
            from .lightcache import LightCache
            bb = self.scene.bbox()
            lo, hi = np.array(bb.min, np.float64).ravel(), np.array(bb.max, np.float64).ravel()
            if self.light_grid:   # around the lights, not a ground plane's kilometre
                m = np.array(self.light_grid["grid_meta"], np.float64)
                lo, hi = m[:3], m[:3] + m[3] * m[4:7]
            if getattr(self, "_albedo", None) is None:
                self._albedo = self.mi.Float(self._albedo_cached().ravel())
            self.light_cache = LightCache(self.mi, self.scene, lo, hi, self._albedo, avoid=(ASSIST_PREFIX, body_models.BODY_PREFIX))
        return self.light_cache

    def _give_light_cache(self, integrator) -> None:
        cache = self._light_cache()
        p = self.mi.traverse(integrator)
        keys = {k.rsplit(".", 1)[-1]: k for k in p.keys()}
        if "cache_tab" not in keys:
            raise RuntimeError("OPTICALNAV_LIGHT_CACHE=1, but this Mitsuba build's path_nocaustics has no light cache "
                               "(mitsuba/path_nocaustics.cpp, build it again)")
        p[keys["cache_meta"]], p[keys["cache_tab"]] = cache.meta, cache.tab
        p.update()

    def _fill_light_cache(self, look: Look, sky) -> None:
        """The light cache for this look's lights, when they are not the ones it was filled for: from the same random numbers each
        time, so a picture does not depend on what was shown before."""
        cache = self._light_cache()
        key = (dc_replace(look, flash_rgb=False, flash_nir=False, flash_scale=1.0, flash_pdf=0.0, flash_offset=(), max_depth=0, rr_depth=0,
                                   caustics=False, split=False, ris=0, glass_split=0.0, cap_passes=False, secondary_lod=True, light_cache=0,
                                   far_albedo=True, far_albedo_m=(), max_radiance=0.0, gate=(), phasor=(), portal=0.0, shutter=(), blurs=False), sky)
        if cache.key == key:
            return
        mi = self.mi
        if getattr(self, "_cache_filler", None) is None:
            inner = {"type": "path_nocaustics", "runtime_settings": True, "max_depth": 10, "rr_depth": 2, "caustics": False, "unpolarized": True,
                     "far_albedo": True, "light_cache": True, "cache_fill": True, "assist": ASSIST_PREFIX, "assist_mode": "exclude"}
            if RIS_CANDIDATES:
                inner["ris"] = RIS_CANDIDATES
            if SECONDARY_LOD:
                inner["secondary_lod"] = True
            if GLASS_NEE:
                inner["glass_nee"] = True   # the table's light goes through glass as the paths' does
            if self.hidden:
                inner["hidden"] = self.hidden
                if self.hidden == HIDDEN_LIGHT_PREFIX and Resident.hidden_specular:
                    inner["hidden_specular"] = HIDDEN_SPEC_PREFIX
            if Resident.shadow_rays:
                inner.update(shadow_loop=True, shadow_pass=SHADOW_PASS_PREFIX, hidden_shadow=HIDDEN_SHADOW_PREFIX)
            it = mi.load_dict(inner)
            self._give_light_grid(it)
            if getattr(self, "_albedo", None) is None:
                self._albedo = mi.Float(self._albedo_cached().ravel())
            p = mi.traverse(it)
            p["albedo_tab"], p["rt_far_near"], p["rt_far_far"] = self._albedo, mi.Float(0.0), mi.Float(0.001)
            p.update()
            if self.hidden or Resident.shadow_rays:
                self._give_hidden_tab(it, self.hidden,
                                      HIDDEN_SPEC_PREFIX if self.hidden == HIDDEN_LIGHT_PREFIX and Resident.hidden_specular else "")
            self._cache_filler = it
        it = self._cache_filler
        self._give_light_grid(it)   # its light weights as they are now
        p = mi.traverse(it)
        p["rt_sky_nir"] = mi.Float(float(1.0 if sky is None else sky))
        if GLASS_NEE:
            p["rt_glass"] = mi.UInt32(int(bool(look.glass_nee)))
        p.update()
        # without the robot: its lamps' light would stay in the table where they were at this moment (a wall 35 % too bright after half a
        # turn). A lamp of its own still lights what a path meets before it ends at the table.
        there = {sid: np.frombuffer(m, np.float64).reshape(4, 4).copy() for sid, m in self.body_pose.items()}
        if there:
            self.park_bodies()
        try:
            seconds = cache.fill(it)
        finally:
            if there:
                self.set_bodies(there)
        cache.key = key
        for name, integrator in self.integrators.items():
            if any(k.rsplit(".", 1)[-1] == "cache_tab" for k in mi.traverse(integrator).keys()):
                self._give_light_cache(integrator)
        print(f"[resident] light cache: {self.sides_text(cache)} filled in {1000 * seconds:.0f} ms", flush=True)

    @staticmethod
    def sides_text(cache) -> str:
        return (f"{' x '.join(str(int(v)) for v in cache.dims)} cells of {cache.cell:.2f} m ({cache.sides * 16 / 2**20:.1f} MB), "
                f"{cache.samples} samples, {100 * cache.known:.0f} % of the cells met")

    def _albedo_cached(self) -> np.ndarray:
        """albedo_table (see ``_albedo_table_cached``), its NIR lane scaled by OPTICALNAV_FAR_N_GAIN (an experiment, default 1)."""
        table = self._albedo_table_cached()
        gain = float(os.environ.get("OPTICALNAV_FAR_N_GAIN", "1"))
        if gain != 1.0:
            table = table.copy()
            table[:, 3] = np.clip(table[:, 3] * gain, 0.0, 1.0)
            print(f"[resident] albedo table: NIR lane x {gain} (OPTICALNAV_FAR_N_GAIN)", flush=True)
        return table

    def _albedo_table_cached(self) -> np.ndarray:
        """albedo_table, kept on disk per scene: keyed by the scene's files (merge_stamp) and its shapes' ids in registry
        order (a robot's bodies or another load order: computed again). 57 s on PH56 otherwise, every load."""
        import hashlib
        import drjit as dr

        mi = self.mi
        ids = np.array(dr.reinterpret_array(mi.UInt32, self.scene.shapes_dr()), np.int64)
        names = [sh.id() for sh in self.scene.shapes()]
        # the shapes' registry ids by name, sorted: scene.shapes() lists them in another order from run to run (the ids
        # per name stay), and unnamed shapes only by their count
        pairs = sorted((n, i) for n, i in zip(names, ids.tolist()) if n)
        key = hashlib.sha1(json.dumps(["albedo v3 (limited after the mean)", merge_stamp(Path(getattr(self, "scene_dir", "") or ".")),
                                       str(getattr(self, "name", "")), pairs,
                                       sum(1 for n in names if not n)]).encode()).hexdigest()
        path = ABORT_FILE.parent / "albedo" / f"{key}.npy"
        with contextlib.suppress(OSError, ValueError):
            table = np.load(path)
            print(f"[resident] albedo table from the cache ({path.name})", flush=True)
            return table
        table = albedo_table(mi, self.scene)
        trim_jit_tables("albedo table")
        with contextlib.suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, table)
        return table

    def _give_hidden_tab(self, integrator, hidden: str, spec: str) -> bool:
        """path_nocaustics's hidden shapes as a table (shape registry id -> 1 hidden, 3 hidden_specular too) instead of
        its comparison with each one: those ids follow the scene's parallel load order, so the comparisons made the
        render kernel's code, and its cache key, differ from run to run (every first frame compiled anew). A build
        without ``hidden_tab`` keeps comparing. True when given."""
        import drjit as dr
        p = self.mi.traverse(integrator)
        prefix = "integrator." if "integrator.hidden_tab" in p.keys() else ""
        if prefix + "hidden_tab" not in p.keys():
            return False
        shapes = list(self.scene.shapes())
        ids = np.array(dr.reinterpret_array(self.mi.UInt32, self.scene.shapes_dr()), np.int64)
        tab = np.zeros(int(ids.max()) + 1 if len(ids) else 1, np.uint32)
        for s, rid in zip(shapes, ids):
            sid = s.id()
            is_spec = bool(spec) and sid.startswith(spec)
            if is_spec or (hidden and sid.startswith(hidden)):
                tab[rid] = 3 if is_spec else 1
            if Resident.shadow_rays:   # 4: shadow rays go through; 8: hidden, yet casts shadows
                if sid.startswith(SHADOW_PASS_PREFIX):
                    tab[rid] |= 4
                if sid.startswith(HIDDEN_SHADOW_PREFIX):
                    tab[rid] |= 8
        p[prefix + "hidden_tab"] = self.mi.UInt32(tab)
        p.update()
        return True

    def _give_light_grid(self, integrator) -> bool:
        """The scene's light grid (build_light_grid) into a path_nocaustics (inside its stokes wrapper or not); a build
        without grid parameters (before b7) keeps the scene's own light sampling. True when given."""
        grid = getattr(self, "light_grid", None)
        if not grid:
            return False
        p = self.mi.traverse(integrator)
        prefix = "integrator." if "integrator.grid_pdf" in p.keys() else ""
        if prefix + "grid_pdf" not in p.keys():
            return False
        for k in ("grid_meta", "grid_pdf", "grid_prob", "grid_alias", "grid_lut"):
            p[prefix + k] = grid[k]
        p.update()
        first = not getattr(self, "grid_used", False)
        if first:
            print("[resident] light grid in the integrator: emitters picked per place", flush=True)
        self.grid_used = True
        if first:
            # _write_look skips the reweighting while no integrator has the grid: a scene first shown at night kept the
            # grid of its load (sun and sky at full weight) until some later view changed the look, so the same view came
            # out differently on a fresh server and after a day view (2026-12-18)
            self._reweight_grid(self.look)
        return True

    def _key(self, spp: int, width: int, height: int, pass_name: str, dual, sky) -> tuple:
        """A recording's key: what is baked into it (spp, film size, the integrators and their settings)."""
        tail = ("dual", sky) if dual is not None else ("rgbn", sky) if self.rgbn else ()
        if pass_name in ("active", "flash") and self.flash_pdf != FLASH_PDF:
            tail += ("flash_pdf", float(self.flash_pdf))
        if self.max_depth and not RUNTIME_SETTINGS:
            tail += ("max_depth", int(self.max_depth))
        if self.rr_depth and not RUNTIME_SETTINGS:
            tail += ("rr_depth", int(self.rr_depth))
        if not self.caustics and pass_name != "flash" and not RUNTIME_SETTINGS:
            tail += ("no_caustics",)
        if pass_name == "active" and self.split:
            tail += ("split",)
        if self.unpolarized:   # a constant of the traced code (both paths in one recording: 19.5 GB on PH56)
            tail += ("unpolarized",)
        if getattr(self, "polar_paths", "full") != "full":
            tail += ("polar_paths", self.polar_paths)
        if getattr(self, "rough_mean", False):
            tail += ("rough_mean",)
        if getattr(self, "phasor", ()) and pass_name == "flash":   # its own integrator, its own film channels
            tail += ("phasor", tuple(self.phasor))
        return (int(spp), int(width), int(height), pass_name) + tail

    def pass_integrators(self, pass_name: str, sky: float | None = None) -> tuple:
        """The integrators a pass renders and adds up: "active" is the passive and the flash pass in one
        call (one frozen replay a frame instead of two: Dr.Jit walks the scene's inputs once per replay)."""
        names = (("split",) if self.split else ("passive", "flash")) if pass_name == "active" else (pass_name,)
        return tuple(self.integrator(n, sky) for n in names)

    def _traced(self, flat: bool, *args):
        """render_passes, traced with roughness programs by their means (``flat``) or run (cyclestex ``flat_value``). Each recording
        carries its own ``flat``: one that is made again (_absorb) keeps its form whatever the view shown now asks."""
        os.environ["OPTICALNAV_CTEX_FLAT"] = "1" if flat else "0"
        try:
            return self.render_passes(*args)
        finally:
            os.environ["OPTICALNAV_CTEX_FLAT"] = "0"

    def render_passes(self, scene, sensor, integrators: tuple, spp: int, seed):
        """The sum of one render per integrator (same sensor, spp and seed). A two-pass frame is linear in
        its passes (active = passive + flash, a Stokes sum), so the sum is the frame."""
        mi = self.mi
        img = None
        for it in integrators:
            one = mi.render(scene, sensor=sensor if sensor is not None else 0, integrator=it, spp=spp, seed=seed)
            img = one if img is None else img + one
        return img

    def dual_sensor(self, c2w: np.ndarray, width: int, height: int, hfov_deg: float, spp: int = 1):
        """A batch sensor of two copies of the camera, the second's rays at time 1 (slot_time): the visible
        band left, the near-infrared band right (rgb2nir, bandscale and sky_nir read the ray's time), in one
        render. Each slot has DUAL_MARGIN extra pixels a side (field of view widened to match), cropped off
        afterwards, so the reconstruction filter does not blend the two bands at the seam."""
        import drjit as dr

        mi = self.mi
        key = (int(width), int(height), round(float(hfov_deg), 6))
        if key not in self.dual_sensors:
            wm = int(width) + 2 * DUAL_MARGIN
            fov = math.degrees(2.0 * math.atan(math.tan(math.radians(float(hfov_deg)) / 2.0) * wm / int(width)))
            slot = {"type": "perspective", "fov": fov, "fov_axis": "x"}
            self.dual_sensors[key] = mi.load_dict({
                "type": "batch", "slot_time": True, "slot0": dict(slot), "slot1": dict(slot),
                "film": {"type": "hdrfilm", "width": 2 * wm, "height": int(height), "rfilter": {"type": RFILTER}},
                "sampler": {"type": "independent", "sample_count": 1}})
            # Every frozen render sees this sensor (registry), and its first render filled two things that
            # start empty: the slot of each ray last sampled (m_last_index) and the film's storage. That
            # changed every recording's inputs and each recorded again. Filled here as a render fills them:
            # one sample_ray at a render's wavefront size, the film prepared for the integrator's channels.
            sensor = self.dual_sensors[key]
            zero = dr.zeros(mi.Float, 2 * wm * int(height) * int(spp))
            dr.eval(sensor.sample_ray(zero, zero, mi.Point2f(zero, zero), mi.Point2f(zero, zero)))
            sensor.film().prepare(self.integrator("own").aov_names())
        sensor = self.dual_sensors[key]
        pose = np.asarray(c2w, dtype=np.float64).tobytes()
        if self.dual_pose.get(key) != pose:
            origin, target, up = frames.lookat(c2w)
            camera = mi.ScalarTransform4f.look_at(origin=origin, target=target, up=up)
            p = mi.traverse(sensor)
            first = key not in self.dual_pose
            for k in [k for k in p.keys() if k.endswith("to_world")]:
                p[k] = camera
            if first:
                p.update()
            for k in [k for k in p.keys() if k.endswith("to_world")]:  # one input layout (_evaluate_transforms);
                dr.make_opaque(p[k])  # later moves skip parameters_changed: it waits for the GPU (_camera_only)
            self.dual_pose[key] = pose
        return sensor

    def render(self, c2w: np.ndarray, width: int, height: int, hfov_deg: float, spp: int, seed: int,
               pass_name: str = "own", follow: bool | None = None, look: Look = Look()) -> np.ndarray:
        img, self.breakdown = self.finish(self.launch(c2w, width, height, hfov_deg, spp, seed, pass_name, follow,
                                                      look))
        return img

    def aim_emitter_weights(self, eye: np.ndarray) -> bool:
        """The emitters' sampling weights for a camera at ``eye`` (view_emitter_weights), made again when it has moved
        REWEIGHT_MOVE_M since: the lights near the view get the light samples. True when written."""
        power, places = EMITTER_POWER.get(id(self.scene)), EMITTER_PLACES.get(id(self.scene))
        if not VIEW_WEIGHTS or not self.emitter_weights or not power or not places or getattr(self, "grid_used", False):
            return False   # (the light grid picks per point: the camera's weights would only be what its base reads)
        if self.weights_eye is not None and float(np.linalg.norm(eye - self.weights_eye)) < REWEIGHT_MOVE_M:
            return False
        p = self.mi.traverse(self.scene)
        for k, w in view_emitter_weights(power, places, eye).items():
            p[k] = w
        p.update()
        self.weights_eye = np.array(eye, np.float64)
        return True

    def _set_camera(self, c2w: np.ndarray, width: int, height: int, hfov_deg: float, follow: bool,
                    look: Look = Look()) -> dict:
        """Write the camera, the assist shapes and the Look into the scene, unless already there."""
        mi = self.mi
        self.unpolarized = bool(look.unpolarized) and self.mode == "polar"   # integrators and recording keys (see integrator)
        pose = (np.asarray(c2w, dtype=np.float64).tobytes(), int(width), int(height), float(hfov_deg), follow, look)
        if pose == self.pose:
            return {"traverse_s": 0.0, "update_s": 0.0}
        # the camera's poses while the shutter is open are nothing written with the Look: left in it, every moving frame was a new Look and
        # walked the whole scene (20 ms). The flash stands at the middle one for the whole exposure (_shutter_camera)
        lit_from = np.asarray(look.shutter[len(look.shutter) // 2], np.float64).reshape(4, 4) if len(look.shutter) > 1 else c2w
        look = dc_replace(look, shutter=())
        t0 = time.perf_counter()
        self.aim_emitter_weights(np.asarray(c2w, np.float64)[:3, 3])   # the lights near this camera picked more often
        origin, target, up = frames.lookat(c2w)
        camera = mi.ScalarTransform4f.look_at(origin=origin, target=target, up=up)
        # The camera is always written through the sensor alone. Written through the whole scene's parameters
        # instead (a frame that also moves the flash or changes the Look), it left the frozen render's inputs
        # 64 opaque variables apart from a camera-only frame (43627 vs 43691 on Device 1), so a viewer that
        # walks and switches modes recorded again and again.
        ps = mi.traverse(self.sensor)  # fresh map: a frozen replay swaps the variables an old map holds
        t1 = time.perf_counter()
        ps["to_world"] = camera
        lens = self.fov != float(hfov_deg) or (self.ks_size is not None and self.size != (int(width), int(height)))
        if self.fov != float(hfov_deg):  # only when changed: a Python float rewritten every frame is a new input
            ps["x_fov"] = float(hfov_deg)
        if self.ks_size is not None and self.size != (int(width), int(height)):
            ps[self.ks_size] = mi.ScalarVector2u(int(width), int(height))
        if lens or self.pose is None:
            ps.update()
        else:
            # A camera move only: the value written, evaluated, and no parameters_changed. The perspective sensor's
            # parameters_changed reassigns its to_world field, whose scalar copy is read back from the GPU
            # (field::operator=, dr::slice): it waited for every pass still on the GPU, so a frame's camera write
            # never overlapped the previous frame's rendering (GPU 61 ms + CPU 58 ms per 16 spp pass, in series).
            # Rays are made from the value alone (sample_ray), so the image is the same (5e-4 on a test scene).
            self._camera_only(ps, camera)
        t2 = time.perf_counter()
        if not (not follow and self.parked and look == self.look):
            # a Look change writes through the whole scene's parameters; a frame that only moves the flash
            # writes the assist shapes alone (the whole-scene traverse was ~46 ms of every moving frame)
            p = mi.traverse(self.scene) if look != self.look else None
            if self.k_flash is not None:
                # following: the flash rides 0.2 m behind the camera, facing its view. Parked: with bandscale lights it is
                # dark (its uniforms) and lifted 3 m at full size, as removed lights are; without them it
                # shrinks to nothing, as before. Either write is evaluated after the update (see
                # _evaluate_transforms), so moving it never changes the frozen render's inputs.
                lift = not follow and bool(self.band_keys)
                # PC_OPTICALNAV_RENDER's ablation (worst view, 1024 spp): the dataset's 0.12 x 0.08 m flash left 4414
                # bright outliers; the same power from 2x and 3x the side, 408 and 19 (look.flash_scale)
                k = float(look.flash_scale) if follow else 1.0
                size = [s * k for s in self.flash["size_world"]] if follow or lift else (1e-6, 1e-6)
                d = float(self.flash["distance_m"])
                up = np.eye(4)
                up[1, 3] = 3.0 if lift else 0.0
                writes = {self.k_flash: up @ flash_matrix(lit_from, size, d)}
                if self.k_polarizer is not None:
                    writes[self.k_polarizer] = up @ flash_matrix(
                        lit_from, size, d + 0.01, float(self.flash.get("polarizer_angle_deg") or 0.0))
                if follow and any(look.flash_offset):  # off the camera's axis (the viewer's rig editor), still facing its view
                    for k in writes:
                        writes[k][:3, 3] += level_offset(lit_from, look.flash_offset)
                self._write_assist(p, writes)
                self.parked = not follow
            if p is not None:
                self._write_look(p, look)
                p.update()
                self._evaluate_transforms(p)
        self.settle_scene()   # links moved, and no flash written above
        self.fov, self.size, self.pose = float(hfov_deg), (int(width), int(height)), pose
        return {"traverse_s": t1 - t0, "update_s": t2 - t1, "scene_update_s": time.perf_counter() - t2}

    def _shutter_camera(self, c2w: np.ndarray) -> None:
        """The camera alone at one of its poses while the shutter is open (_set_camera has set the frame up). The flash stays where the middle of
        the exposure has it, and the robot's links where the frame has them: it moves a few centimetres at most in an exposure, and writing it rebuilt the scene's top-level
        structure, which waited for every pass on the GPU: eight poses, eight waits."""
        origin, target, up = frames.lookat(c2w)
        ps = self.mi.traverse(self.sensor)
        camera = self.mi.ScalarTransform4f.look_at(origin=origin, target=target, up=up)
        ps["to_world"] = camera
        self._camera_only(ps, camera)

    def _pixel_dirs(self, width: int, height: int, hfov_deg: float) -> None:
        """Cache the unit camera-space directions through each pixel's centre (self._depth_dirs) and their depth per
        metre (self._depth_inv) for this size and field of view."""
        mi = self.mi
        key = (int(width), int(height), round(float(hfov_deg), 6))
        if getattr(self, "_depth_key", None) != key:
            t = math.tan(math.radians(float(hfov_deg)) / 2.0)
            u = (2.0 * (np.arange(width) + 0.5) / width - 1.0) * t
            v = (1.0 - 2.0 * (np.arange(height) + 0.5) / height) * t * height / width
            uu, vv = np.meshgrid(u, v)
            inv = 1.0 / np.sqrt(uu * uu + vv * vv + 1.0)  # a unit ray's distance per metre of depth
            self._depth_dirs = [mi.Float(np.ascontiguousarray(a.ravel(), dtype=np.float32))
                                for a in (uu * inv, vv * inv, -inv)]
            self._depth_inv = mi.Float(np.ascontiguousarray(inv.ravel(), dtype=np.float32))
            self._depth_key = key

    def depth_image(self, c2w: np.ndarray, width: int, height: int, hfov_deg: float):
        """Queue the depth (m along the view axis; 0 where a ray leaves the scene) through each pixel's centre of
        the camera ``c2w``, against the scene as the last launch left it (hidden shapes, mirrors). One ray a pixel,
        no antialiasing. The pixel directions are cached per size; the camera goes in as opaque values, so every
        frame replays the same kernel. Returns a Dr.Jit array scheduled on the GPU (read it with np.array)."""
        import drjit as dr
        mi = self.mi
        self._pixel_dirs(width, height, hfov_deg)
        m = np.asarray(c2w, dtype=np.float64)
        r = [[dr.opaque(mi.Float, float(m[i, j])) for j in range(3)] for i in range(3)]
        cx, cy, cz = self._depth_dirs
        d = mi.Vector3f(*(r[i][0] * cx + r[i][1] * cy + r[i][2] * cz for i in range(3)))
        o = mi.Point3f(*(dr.opaque(mi.Float, float(m[i, 3])) for i in range(3)))
        pi = self.scene.ray_intersect_preliminary(mi.Ray3f(o, d), coherent=True)
        t = pi.t
        valid = pi.is_valid()
        if self.hidden:   # the room softboxes the camera sees through: a depth sensor too
            for _ in range(2):
                unseen = valid & self._unseen(pi.shape)
                if not getattr(self, "_unseen_shapes", None):
                    break
                pi2 = self.scene.ray_intersect_preliminary(mi.Ray3f(o + d * (t + 1e-4), d), unseen)
                valid = dr.select(unseen, pi2.is_valid(), valid)
                t = dr.select(unseen, t + 1e-4 + pi2.t, t)
                pi.shape = dr.select(unseen, pi2.shape, pi.shape)
        z = dr.select(valid, t * self._depth_inv, 0.0)
        dr.schedule(z)
        return z

    def instance_table(self) -> dict:
        """Stable indices of the scene's shapes and materials (1-based, by sorted id: the same every load, unlike
        registry ids) and their GPU lookup tables by registry id. Static geometry is merged by material ("merged_<material>"),
        so an index there is a material group, not an object; movable objects ("dyn_...") are one shape each."""
        if getattr(self, "_instances", None) is None:
            import drjit as dr
            mi = self.mi
            shapes = list(self.scene.shapes())
            reg = np.array(dr.reinterpret_array(mi.UInt32, self.scene.shapes_dr()), np.int64)
            names = sorted({s.id() for s in shapes})
            mats = sorted({(s.bsdf().id() if s.bsdf() is not None else "") for s in shapes} - {""})
            ni, nm = {n: i + 1 for i, n in enumerate(names)}, {n: i + 1 for i, n in enumerate(mats)}
            size = int(reg.max()) + 2 if len(reg) else 2          # the last entry: a hit on no listed shape (an instance's part)
            lut_i, lut_m = np.zeros(size, np.uint32), np.zeros(size, np.uint32)
            for r, s in zip(reg, shapes):
                lut_i[r] = ni[s.id()]
                lut_m[r] = nm.get(s.bsdf().id() if s.bsdf() is not None else "", 0)
            self._instances = {"names": names, "materials": mats, "size": size,
                               "lut_i": mi.UInt32(lut_i), "lut_m": mi.UInt32(lut_m)}
        return self._instances

    def instance_image(self, c2w: np.ndarray, width: int, height: int, hfov_deg: float):
        """Queue the shape instance and material index (instance_table) of the first surface through each pixel's
        centre, 0 where the ray leaves the scene (hidden shapes passed through, as depth_image does). Returns two
        Dr.Jit UInt32 arrays scheduled on the GPU."""
        import drjit as dr
        mi = self.mi
        tab = self.instance_table()
        self._pixel_dirs(width, height, hfov_deg)
        m = np.asarray(c2w, dtype=np.float64)
        r = [[dr.opaque(mi.Float, float(m[i, j])) for j in range(3)] for i in range(3)]
        cx, cy, cz = self._depth_dirs
        d = mi.Vector3f(*(r[i][0] * cx + r[i][1] * cy + r[i][2] * cz for i in range(3)))
        o = mi.Point3f(*(dr.opaque(mi.Float, float(m[i, 3])) for i in range(3)))
        pi = self.scene.ray_intersect_preliminary(mi.Ray3f(o, d), coherent=True)
        valid, t, shape = pi.is_valid(), pi.t, pi.shape
        if self.hidden:
            for _ in range(2):
                unseen = valid & self._unseen(shape)
                if not getattr(self, "_unseen_shapes", None):
                    break
                pi2 = self.scene.ray_intersect_preliminary(mi.Ray3f(o + d * (t + 1e-4), d), unseen)
                valid = dr.select(unseen, pi2.is_valid(), valid)
                t = dr.select(unseen, t + 1e-4 + pi2.t, t)
                shape = dr.select(unseen, pi2.shape, shape)
        sid = dr.minimum(dr.reinterpret_array(mi.UInt32, shape), tab["size"] - 1)
        inst = dr.select(valid, dr.gather(mi.UInt32, tab["lut_i"], sid), 0)
        mat = dr.select(valid, dr.gather(mi.UInt32, tab["lut_m"], sid), 0)
        dr.schedule(inst, mat)
        return inst, mat

    def guide_images(self, c2w: np.ndarray, width: int, height: int, hfov_deg: float, through: bool = False):
        """Queue the denoiser's guides for the camera ``c2w``: (albedo, normals), each a flat H*W*3 Dr.Jit array: the
        diffuse reflectance of the BSDF the ray through each pixel's centre meets first (its procedural textures too)
        and that surface's shading normal in world space (0 where the ray leaves the scene). A frozen function (the
        BSDF call is traced once; the camera goes in as opaque values). An RGBN variant adds a third: the near-infrared lane's
        reflectance (H*W), the near-infrared image's own guide (a leaf is dark in red and bright there).

        ``through``: the ray goes straight on through smooth glass (six surfaces at most) to what the pixel shows. Stopped at
        the pane, all behind it had the albedo 0 and the pane's normal: no edges for the denoiser to keep."""
        import drjit as dr
        mi = self.mi
        self._pixel_dirs(width, height, hfov_deg)
        hides = bool(getattr(self, "hidden", None))
        if hides:   # the lights the camera sees through (softboxes, a .blend's hidden lamps): the guides do too
            self._unseen_build()
        key = (int(width), int(height), bool(through), hides)
        frozen = self.__dict__.setdefault("_guide_frozen", {})
        if key not in frozen:
            def guides(scene, cx, cy, cz, r, o, unseen, pixel):
                def reach(x, y):
                    d = mi.Vector3f(*(r[i][0] * x + r[i][1] * y + r[i][2] * cz for i in range(3)))
                    ray = mi.Ray3f(mi.Point3f(*o), d)
                    if through or unseen is not None:
                        def step(ray, going, n):
                            si = scene.ray_intersect(ray, ray_flags=mi.RayFlags.Minimal, coherent=True, active=going)
                            pane = dr.zeros(mi.Bool, dr.width(d))
                            if through:
                                flags = si.bsdf().flags()
                                pane = (mi.has_flag(flags, mi.BSDFFlags.DeltaTransmission) | mi.has_flag(flags, mi.BSDFFlags.Null)) \
                                    & ~mi.has_flag(flags, mi.BSDFFlags.Smooth)
                            if unseen is not None:   # (_unseen, the table an argument of the frozen function)
                                idx = dr.reinterpret_array(mi.UInt32, si.shape)
                                pane |= dr.gather(mi.Bool, unseen, dr.minimum(idx, dr.width(unseen) - 1)) & (idx < dr.width(unseen))
                            going = going & si.is_valid() & pane
                            ray = dr.select(going, si.spawn_ray(d), ray)
                            return ray, going, n + 1
                        ray, _, _ = dr.while_loop((ray, dr.full(mi.Bool, True, dr.width(d)), dr.zeros(mi.UInt32, dr.width(d))),
                                                  lambda ray, going, n: going & (n < 6), step, label="guides_through_glass")
                    return ray
                si = scene.ray_intersect(reach(cx, cy), ray_flags=mi.RayFlags.All, coherent=True)
                # a lamp's rim covers part of a pixel its centre's ray misses: four more rays, towards the corners
                lamp = si.is_valid() & si.shape.is_emitter()
                for ox, oy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                    step_ = 0.375 * pixel * dr.abs(cz)
                    at = scene.ray_intersect(reach(cx + ox * step_, cy + oy * step_), ray_flags=mi.RayFlags.Minimal, coherent=True)
                    lamp |= at.is_valid() & at.shape.is_emitter()
                valid = si.is_valid()
                bsdf = si.bsdf()
                a = bsdf.eval_diffuse_reflectance(si, valid)
                a = mi.unpolarized_spectrum(a) if mi.is_polarized else a
                n = si.sh_frame.n
                # the default eval_diffuse_reflectance is the BSDF towards the normal times pi: a glossy peak (25 on a
                # rough conductor) is clipped to white
                albedo = [dr.select(valid, dr.clip(a[k], 0.0, 1.0), 0.0) for k in range(4 if len(a) > 3 else 3)]
                # interleaved H*W*3 as the denoiser's tensors want them (in the recording: traced every frame it took a few ms)
                count = dr.width(cx)
                flat_a, flat_n = dr.zeros(mi.Float, 3 * count), dr.zeros(mi.Float, 3 * count)
                idx = dr.arange(mi.UInt32, count) * 3
                for k in range(3):
                    dr.scatter(flat_a, albedo[k], idx + k)
                    dr.scatter(flat_n, dr.select(valid, n[k], 0.0), idx + k)
                lamps = dr.select(lamp, mi.Float(1.0), 0.0)
                return (flat_a, flat_n, *albedo[3:], lamps)
            frozen[key] = static_cache(dr.freeze(guides, backend=dr.JitBackend.CUDA, auto_opaque=False,
                                                 warn_after=FREEZE_WARN_AFTER))
        m = np.asarray(c2w, dtype=np.float64)
        r = [[dr.opaque(mi.Float, float(m[i, j])) for j in range(3)] for i in range(3)]
        o = [dr.opaque(mi.Float, float(m[i, 3])) for i in range(3)]
        n_before = getattr(frozen[key], "n_recordings", 0)
        out = frozen[key](self.scene, *self._depth_dirs, r, o, self._unseen_table if hides else None,
                          dr.opaque(mi.Float, 2.0 * math.tan(math.radians(float(hfov_deg)) / 2) / int(width)))
        if getattr(frozen[key], "n_recordings", 0) > n_before:
            trim_jit_tables("denoiser guides")
        dr.schedule(*out)
        return Guides(out[:-1], out[-1])

    LIDAR_BOUNCES = 3        # a LiDAR ray follows mirrors and glass this many surfaces deep (lidar_image)
    LIDAR_GLASS_T = 0.92     # what one glass surface lets through (Fresnel at normal incidence, n = 1.5)
    LIDAR_MIRROR_R = 0.90    # what a smooth conductor (a mirror) gives back of a LiDAR's light
    LIDAR_CHANNELS = ("range_m", "return", "cos", "first_m", "first_kind", "first_cos")
    LIDAR_LAMP = 0.5         # what a lamp's glowing part (black to the path tracer: it only emits) returns (estimate)

    LIDAR_MIRROR_ALPHA = 0.05   # a conductor this smooth (GGX alpha, no diffuse part) is a mirror to a LiDAR (raster.py's too)

    def _mirror_like(self, bsdf) -> bool:
        """Whether a BSDF is a conductor alone, smoother than LIDAR_MIRROR_ALPHA (a mirror made of a rough conductor of
        tiny roughness: the path tracer draws it as a mirror, but its flags say glossy)."""
        keys = list(self.mi.traverse(bsdf).keys())
        if any(k.split(".")[-1] in ("diffuse_reflectance", "reflectance") or "diffuse_reflectance." in k
               or ".reflectance." in k or k.startswith("reflectance.") for k in keys):
            return False
        if not any(k.split(".")[-1] in ("k", "specular_reflectance") or ".k." in k or "specular_reflectance." in k for k in keys):
            return False
        params = self.mi.traverse(bsdf)
        alphas = [k for k in keys if k.split(".")[-1] in ("alpha", "alpha_u", "alpha_v")]
        return all(np.size(params[k]) <= 4 and float(np.max(np.array(params[k]))) < self.LIDAR_MIRROR_ALPHA for k in alphas)

    def _shape_table(self, name: str, pick):
        """A Bool table by shape registry id: ``pick(shape)`` for each of the scene's shapes (built once per name)."""
        import drjit as dr
        mi = self.mi
        tables = self.__dict__.setdefault("_shape_tables", {})
        if name not in tables:
            ids = []
            for s in self.scene.shapes():
                try:
                    yes = pick(s)
                except Exception:  # noqa: BLE001 - a BSDF the test cannot read: not picked
                    yes = False
                if yes:
                    ids.append(int(dr.reinterpret_array(mi.UInt32, mi.ShapePtr(s))[0]))
            table = np.zeros(max(ids, default=0) + 2, bool)
            table[ids] = True
            tables[name] = (mi.Bool(table), len(ids))
        return tables[name]

    def _in_table(self, name: str, pick, shape_ptr):
        import drjit as dr
        mi = self.mi
        table, _ = self._shape_table(name, pick)
        idx = dr.reinterpret_array(mi.UInt32, shape_ptr)
        n = dr.width(table)
        return dr.gather(mi.Bool, table, dr.minimum(idx, n - 1)) & (idx < n)

    def _unseen_build(self) -> None:
        import drjit as dr
        mi = self.mi
        if getattr(self, "_unseen_table", None) is None:
            ids = [int(dr.reinterpret_array(mi.UInt32, mi.ShapePtr(s))[0]) for s in self.scene.shapes()
                   if self.hidden and s.id().startswith(self.hidden)]
            table = np.zeros(max(ids, default=0) + 2, bool)
            table[ids] = True
            self._unseen_shapes = ids
            self._unseen_table = mi.Bool(table)

    def _unseen(self, shape_ptr):
        """Whether each ray's shape is one the camera sees through (the room softboxes: ``hidden``), as a Dr.Jit Bool:
        a table by the shapes' registry ids, one gather."""
        import drjit as dr
        mi = self.mi
        self._unseen_build()
        idx = dr.reinterpret_array(mi.UInt32, shape_ptr)
        n = dr.width(self._unseen_table)
        return dr.gather(mi.Bool, self._unseen_table, dr.minimum(idx, n - 1)) & (idx < n)

    def lidar_image(self, c2w: np.ndarray, width: int, height: int, hfov_deg: float) -> list:
        """What a LiDAR beam through each pixel's centre meets (hw.sensing.OusterLidar's noise model reads it), as
        Dr.Jit arrays (LIDAR_CHANNELS), queued on the GPU:

        * ``range_m``: the path length to the first surface that sends light back (0: none), along the ray: through
          glass and off mirrors (delta BSDFs), up to LIDAR_BOUNCES surfaces, so a mirror gives phantom points behind it;
        * ``return``: that surface's monostatic reflectance in the near-infrared lane (the RGBN variant's fourth, as
          rgb2nir gives it; a LiDAR's 865 nm): pi times the BSDF evaluated with the light going back the way it came,
          its cosine included, so a white Lambertian surface head-on gives 1 and at 60 degrees 0.5; glossy surfaces
          give their highlight's value toward the sensor; times what the glass and mirrors on the way let through;
        * ``cos``: the cosine of the incidence there;
        * ``first_m``, ``first_kind``, ``first_cos``: the first surface when it is glass (2) or a mirror (1), else 0:
          a real LiDAR sometimes sees the glass itself near normal incidence.

        Glass is passed straight (no refraction offset). The scene as the last launch left it, as depth_image."""
        import drjit as dr
        mi = self.mi
        self.depth_image(c2w, width, height, hfov_deg)   # the pixel directions, cached per size (and a depth, unused)
        m = np.asarray(c2w, dtype=np.float64)
        r = [dr.opaque(mi.Float, float(m[i, j])) for i in range(3) for j in range(3)]
        o = [dr.opaque(mi.Float, float(m[i, 3])) for i in range(3)]
        cx, cy, cz = self._depth_dirs
        # the shape tables the kernel reads, made before it is traced
        self._unseen_build()
        mirror, _ = self._shape_table("mirror", lambda sh: sh.bsdf() is not None and self._mirror_like(sh.bsdf()))
        tables = [self._unseen_table, mirror]
        if not self.freeze:
            out = self._lidar_trace(self.scene, cx, cy, cz, o, r, tables)
        else:
            # frozen as the renders are: tracing the BSDF calls of every material (a robot's bodies bring dozens) took a
            # minute a scan; a replay takes milliseconds
            frozen = self.__dict__.setdefault("_lidar_frozen", {})
            key = (int(width), int(height))
            if key not in frozen:
                frozen[key] = static_cache(dr.freeze(
                    lambda scene, cx, cy, cz, o, r, t: self._lidar_trace(scene, cx, cy, cz, o, r, t),
                    backend=dr.JitBackend.CUDA, auto_opaque=False, warn_after=4))
            n_before = getattr(frozen[key], "n_recordings", 0)
            out = frozen[key](self.scene, cx, cy, cz, o, r, tables)
            if getattr(frozen[key], "n_recordings", 0) > n_before:
                print(f"[freeze] lidar trace recorded: {self.name} {key} (now {frozen[key].n_recordings})", flush=True)
                trim_jit_tables("lidar trace")
        out = list(out)
        dr.schedule(*out)
        return out

    def _lidar_trace(self, scene, cx, cy, cz, o, r, tables) -> list:
        """lidar_image's kernel: ``o`` the origin (3 opaque Floats), ``r`` the rotation (9, row by row), ``tables`` the
        shapes it passes through and the mirrors (Bool tables by registry id: inputs, for a frozen kernel)."""
        import drjit as dr
        mi = self.mi

        def lookup(table, shape_ptr):
            idx = dr.reinterpret_array(mi.UInt32, shape_ptr)
            n = dr.width(table)
            return dr.gather(mi.Bool, table, dr.minimum(idx, n - 1)) & (idx < n)
        d = mi.Vector3f(*(r[3 * i] * cx + r[3 * i + 1] * cy + r[3 * i + 2] * cz for i in range(3)))
        o = mi.Point3f(*o)
        ray = mi.Ray3f(o, d)
        n = dr.width(cx)
        F = mi.Float
        first_m, first_kind, first_cos = dr.zeros(F, n), dr.zeros(F, n), dr.zeros(F, n)
        total, through = dr.zeros(F, n), dr.full(F, 1.0, n)
        end_o, end_d, end_total = mi.Point3f(o), mi.Vector3f(d), dr.zeros(F, n)
        found = dr.zeros(mi.Bool, n)
        active = dr.full(mi.Bool, True, n)
        first = dr.full(mi.Bool, True, n)          # no glass or mirror met yet
        BF = mi.BSDFFlags
        # follow each ray through what it passes (glass, the room softboxes) and off mirrors, by the BSDFs' flags alone;
        # the BSDF itself is evaluated once, at the surface each ray ends on (tracing an evaluation of every material
        # of the scene is what costs)
        for k in range(self.LIDAR_BOUNCES + 2):
            si = scene.ray_intersect(ray, active)
            hit = active & si.is_valid()
            unseen = hit & lookup(tables[0], si.shape)     # what the camera sees through, the LiDAR does too
            valid = hit & ~unseen
            fl = si.bsdf(ray).flags()
            smooth_r = mi.has_flag(fl, BF.DeltaReflection)
            smooth_t = mi.has_flag(fl, BF.DeltaTransmission)
            rough = mi.has_flag(fl, BF.Diffuse) | mi.has_flag(fl, BF.Glossy)
            mirror = lookup(tables[1], si.shape)
            smooth_r |= mirror
            delta = ((smooth_r | smooth_t) & ~rough) | mirror
            stop = valid & ~delta
            end_o = dr.select(stop, ray.o, end_o)
            end_d = dr.select(stop, ray.d, end_d)
            end_total = dr.select(stop, total, end_total)
            found |= stop
            c = dr.abs(mi.Frame3f.cos_theta(si.wi))
            meet = valid & delta & first
            first_m = dr.select(meet, total + si.t, first_m)
            first_kind = dr.select(meet, dr.select(smooth_t, 2.0, 1.0), first_kind)
            first_cos = dr.select(meet, c, first_cos)
            first &= ~(valid & delta)
            go = valid & delta
            reflected = ray.d - 2.0 * dr.dot(ray.d, si.n) * si.n
            through = dr.select(go, through * dr.select(smooth_t, self.LIDAR_GLASS_T, self.LIDAR_MIRROR_R), through)
            total = dr.select(go | unseen, total + si.t, total)
            ray = si.spawn_ray(dr.select(smooth_t | unseen, ray.d, reflected))
            active = go | unseen
        # the surface each ray ends on, again, and its BSDF toward the sensor
        ray = mi.Ray3f(end_o, end_d)
        si = scene.ray_intersect(ray, found)
        found &= si.is_valid()
        cos_i = mi.Frame3f.cos_theta(si.wi)
        # the back of a one-sided BSDF is black to the path tracer, but a real surface returns a laser either way: seen
        # from behind, it is read as from the front
        si.wi = dr.select(cos_i < 0.0, mi.Vector3f(si.wi.x, si.wi.y, -si.wi.z), si.wi)
        f = mi.unpolarized_spectrum(si.bsdf(ray).eval(mi.BSDFContext(), si, si.wi, found))
        rho = dr.pi * dr.maximum(f[3], 0.0)
        lamp = found & (rho <= 0.0) & (si.emitter(scene) != None)  # noqa: E711 - a Dr.Jit pointer array
        c = dr.abs(cos_i)
        rho = dr.select(lamp, self.LIDAR_LAMP * c, rho)
        rng = dr.select(found, end_total + si.t, 0.0)
        ret = dr.select(found, through * rho, 0.0)
        cos = dr.select(found, c, 0.0)
        return [rng, ret, cos, first_m, first_kind, first_cos]

    def raster_views(self, cams: list, width: int, height: int, hfov_deg: float, follow: bool, look: Look,
                     aa: str = "edge", solid: bool = False, solid_filter: str | None = None) -> tuple:
        """The rasterized preview (raster.py) of each camera, with the scene as ``look`` has it (written into the
        scene as a launch would, so the path tracer and the preview always show the same state). Returns
        (each view's Stokes images [S0..S3] in R, G, B and near-infrared lanes, depths, timing parts)."""
        raster = _raster_module()
        follow = bool(follow and self.k_flash is not None)
        parts = {"scene_update_s": 0.0, "raster_build_s": 0.0, "raster_s": 0.0}
        views, depths = [], []
        for c2w in cams:
            t0 = time.perf_counter()
            # the flash stays parked: the preview lights it itself, and moving its rectangle every frame rebuilt its
            # acceleration structure (a path frame puts it back at the camera when it writes its own pose)
            self._set_camera(c2w, width, height, hfov_deg, False, look)
            t1 = time.perf_counter()
            if getattr(self, "_raster", None) is None or type(self._raster) is not raster.RasterScene:
                self._raster = None
                self._raster = raster.RasterScene(self)
                self._raster.scene_dir, self._raster.scene_xml = getattr(self, "scene_dir", None), getattr(self, "scene_xml", "base.xml")
                parts["raster_build_s"] += self._raster.build_s
            self._raster.sync(look.hidden)
            self._raster.follow_moves()   # bodies and pushed objects where this view placed them
            t2 = time.perf_counter()
            lanes, z = self._raster.render_solid(c2w, width, height, hfov_deg, look, aa, solid_filter) if solid else \
                self._raster.render(c2w, width, height, hfov_deg, look, follow, aa)
            parts["scene_update_s"] += t1 - t0
            parts["raster_s"] += time.perf_counter() - t2
            views.append(lanes)
            depths.append(z)
        parts["wait_s"] = parts["raster_s"]
        return views, depths, parts

    def _write_assist(self, p, writes: dict) -> None:
        """Write the assist shapes' transforms: into ``p`` (the whole scene's parameters, updated by the
        caller), or, without it, through each shape's own parameters and then the scene, whose update
        rebuilds only the small acceleration structure they are in (the Mitsuba build's selective GAS
        rebuild; before it, every move rebuilt every mesh of the scene, ~40 ms on Device 1)."""
        import drjit as dr

        mi = self.mi
        if p is not None:
            for k, m in writes.items():
                p[k] = mi.ScalarTransform4f(m.tolist())
            return
        for k, m in writes.items():
            ps = mi.traverse(self.assist_shapes[k[:-len(".to_world")]])
            ps["to_world"] = mi.ScalarTransform4f(m.tolist())
            ps.update()
            dr.make_opaque(ps["to_world"])  # evaluated, as _evaluate_transforms would
        self._scene_due = True
        self.settle_scene()   # with the links set_bodies moved, if any

    def set_bodies(self, poses: dict, settle: bool = True) -> float:
        """Place the bodies' links: instance id -> object-to-world 4x4. A changed instance is written through its own
        parameters and evaluated (as the flash is, see _write_assist), then the scene rebuilds its top-level
        structure alone: the links' meshes are in shapegroups, built once. ``settle`` False leaves that to the camera's
        write that follows (_set_camera), which moves the flash too: one build a frame, not two (a scene with 736,000
        copies of plants builds it over all of them). Returns the seconds it took."""
        import drjit as dr

        t0, mi, moved, placed = time.perf_counter(), self.mi, False, []
        for sid, m in poses.items():
            if sid not in self.body_shapes:
                raise ValueError(f"no body link {sid!r} in this scene")
            m = np.ascontiguousarray(m, dtype=np.float64).reshape(4, 4)
            if self.body_pose.get(sid) == m.tobytes():
                continue
            shape = self.body_shapes[sid]
            ps, at = mi.traverse(shape), mi.ScalarTransform4f(m.tolist())
            if self._takes_placed(sid):
                ps["to_world_host"] = at
                shape.parameters_changed(["placed"])
                placed.append((ps["to_world"], at))
            else:   # (a lamp's rectangle)
                ps["to_world"] = at
                ps.update()
                dr.make_opaque(ps["to_world"])
            self.body_pose[sid], moved = m.tobytes(), True
        if placed:   # all links' numbers in one upload (parameters_changed(["to_world"]) would evaluate them one by one)
            self._transforms_together(placed)
        if moved:
            self._scene_due = True
            self.geometry_epoch += 1
        if settle:
            self.settle_scene()
        return time.perf_counter() - t0

    def settle_scene(self) -> None:
        """The scene's top-level structure built anew if links moved since it was (set_bodies with ``settle`` False)."""
        if getattr(self, "_scene_due", False):
            self._scene_due = False
            self.scene.parameters_changed([])

    # simulator frame (x = X, y = -Z, z = Y of the scene files) <- Mitsuba's (Y up): a physics pose change into the scene's
    SIM_FROM_MI = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])

    def set_objects(self, poses: dict, shapes_of: dict) -> float:
        """Move pushed objects: physics object id -> the change of its pose since the scene file (simulator frame, 4x4).
        Each of its dyn_ meshes (a mesh of its own: tools/merge_meshes.py BODY_ATTRIBUTE) gets its loaded vertices and
        normals moved by it, written through the mesh's own parameters; then the scene rebuilds just those meshes'
        acceleration structures (the selective GAS rebuild the flash uses, _write_assist). An object not named any
        more goes back where the file put it. Returns the seconds it took."""
        import drjit as dr

        t0, mi = time.perf_counter(), self.mi
        if not hasattr(self, "object_pose"):
            self.object_pose: dict[str, bytes] = {}     # object id -> the change last written
            self.object_rest: dict[str, tuple] = {}     # dyn_ shape id -> (its shape, positions N x 3, normals or None)
            self.dyn_shapes = {s.id(): s for s in self.scene.shapes() if s.id().startswith("dyn_")}
        wanted = dict(poses)
        for oid in [o for o in self.object_pose if o not in wanted]:
            wanted[oid] = np.eye(4)
        changed = False
        for oid, m in wanted.items():
            m = np.ascontiguousarray(m, dtype=np.float64).reshape(4, 4)
            if self.object_pose.get(oid, np.eye(4).tobytes()) == m.tobytes():
                continue
            mm = np.linalg.inv(self.SIM_FROM_MI) @ m @ self.SIM_FROM_MI   # the same change in the scene's frame
            inst = getattr(self, "object_instances", {}).get(oid)
            if inst is not None:   # an instance (a scene loaded with bodies): its transform alone, no mesh rebuilt
                ps = mi.traverse(inst)
                ps["to_world"] = mi.ScalarTransform4f(mm.tolist())
                ps.update()
                dr.make_opaque(ps["to_world"])
                changed = True
                if np.allclose(m, np.eye(4)):
                    self.object_pose.pop(oid, None)
                else:
                    self.object_pose[oid] = m.tobytes()
                continue
            rot, move = mm[:3, :3].astype(np.float32), mm[:3, 3].astype(np.float32)
            for sid in shapes_of.get(oid, ()):
                shape = self.dyn_shapes.get(sid)
                if shape is None:
                    continue   # merged into another mesh by the loader (a scene merged before BODY_ATTRIBUTE): stays put
                if sid not in self.object_rest:
                    ps = mi.traverse(shape)
                    pos = np.array(ps["vertex_positions"], dtype=np.float32).reshape(-1, 3)
                    nrm = np.array(ps["vertex_normals"], dtype=np.float32).reshape(-1, 3) \
                        if "vertex_normals" in ps.keys() and dr.width(ps["vertex_normals"]) else None
                    self.object_rest[sid] = (shape, pos, nrm)
                shape, pos, nrm = self.object_rest[sid]
                ps = mi.traverse(shape)
                ps["vertex_positions"] = mi.Float((pos @ rot.T + move).ravel())
                if nrm is not None:
                    ps["vertex_normals"] = mi.Float((nrm @ rot.T).ravel())
                ps.update()
                changed = True
            if np.allclose(m, np.eye(4)):
                self.object_pose.pop(oid, None)
            else:
                self.object_pose[oid] = m.tobytes()
        if changed:
            self.scene.parameters_changed([])
            self.geometry_epoch += 1
        self.objects_s = time.perf_counter() - t0   # in the next launch's time split (objects_s)
        return self.objects_s

    def intensity_lanes(self, img):
        """An RGBN Stokes film (a Dr.Jit tensor, 19 or 20 channels) cut down on the GPU to R, G, B and the near-infrared
        lane of S0 before it is read back: an unpolarized frame needs nothing else (15 MB -> 3 MB at 512 x 384)."""
        nph = 2 * len(getattr(self, "phasor", ())) + 1 if getattr(self, "phasor", ()) else 0   # phasor channels, last
        if not hasattr(img, "shape") or len(img.shape) != 3 or img.shape[2] - nph not in (19, 20):
            return img
        off = img.shape[2] - nph - 16
        tail = img.shape[2] - nph
        # the phasor channels are the film's last ones, kept only when there are some (an empty piece breaks dr.concat)
        pieces = [img[:, :, 0:3], img[:, :, off + 3:off + 4]] + ([img[:, :, tail:]] if nph else [])
        if isinstance(img, np.ndarray):   # already read back (a path that hands numpy here): the same cut on the host
            return np.concatenate(pieces, axis=2)
        import drjit as dr
        return dr.concat(pieces, axis=2)

    def park_bodies(self) -> None:
        """Every body link (and lamp) back where a load puts it, far below the scene: out of sight and out of the light,
        while the scene stays loaded for the next view that places them."""
        far = np.eye(4)
        far[1, 3] = -1000.0
        lamp = np.diag([0.001, 0.001, 0.001, 1.0])
        lamp[1, 3] = -1000.0
        self.set_bodies({sid: (lamp if "__light" in sid else far) for sid in self.body_shapes})

    def _camera_only(self, ps, camera) -> None:
        """A sensor's new to_world ``camera``, evaluated in place, without the sensor's parameters_changed (see _set_camera)."""
        self._transforms_together([(ps["to_world"], camera)])

    def _transforms_together(self, pairs: list) -> None:
        """Evaluated values for the transforms just written, (the scene's own transform object, the ScalarTransform4f written) each: one
        upload and one kernel for all. dr.make_opaque sends each of a transform's 32 numbers as a command of its own; a robot's 17
        links and four camera poses were some 700 a frame, and with two frames under way the driver's queue was full: the render thread
        waited in it for the GPU, 14 to 18 ms of every frame (GYEONGGI14_03 with a Ranger Mini, 2026-12-22)."""
        import drjit as dr

        mi = self.mi
        host = np.concatenate([np.concatenate([np.array(at.matrix, np.float32).ravel(), np.array(at.inverse_transpose, np.float32).ravel()])
                               for _, at in pairs])
        if getattr(self, "_zero", None) is None:
            self._zero = dr.opaque(mi.UInt32, 0)   # (an index known while tracing is read out at once, one command each again)
        table = mi.Float(host)
        values = [dr.gather(mi.Float, table, self._zero + k) for k in range(len(host))]
        dr.eval(values)
        k = 0
        for there, _ in pairs:
            for m in (there.matrix, there.inverse_transpose):
                for i in range(4):
                    for j in range(4):
                        m[i, j] = values[k]
                        k += 1

    def _takes_placed(self, sid: str) -> bool:
        """Whether this body shape is an instance whose plugin knows parameters_changed(["placed"]) (mitsuba/instance_placed.patch); a
        lamp's rectangle is none. Asked once a shape."""
        known = self.__dict__.setdefault("_placed_known", {})
        if sid not in known:
            text = str(self.body_shapes[sid])
            known[sid] = "placed = accepted" in text
            if text.startswith("Instance[") and not known[sid] and not getattr(self, "_placed_told", False):
                self._placed_told = True
                print("[resident] this Mitsuba build's instances take no placed transforms: a robot's links are written one by one", flush=True)
        return known[sid]

    def _evaluate_transforms(self, p) -> None:
        """Evaluate every shape and environment transform in place. A transform written from the host (a
        ScalarTransform4f) stays a literal until a render evaluates it, so a frame that moved the flash and
        one that did not gave the frozen render two input layouts (the flash rectangle's matrix and inverse:
        64 opaque variables, 43627 vs 43691 on Device 1), and each recording recorded once more on the
        first frame of the other kind. Evaluated right after the write, it always has one layout."""
        import drjit as dr

        for k in self.k_transforms:
            dr.make_opaque(p[k])

    def _radiance(self, key: str, level: float):
        """An indoor emitter's loaded radiance times ``level``, as a new opaque value: an evaluated variable
        the frozen replay reads, never a literal (0 * radiance would fold to one and record again)."""
        import drjit as dr

        # One variable per channel, made with dr.opaque: built from Python floats and then made opaque,
        # equal values (grey lights, lights of one colour, every channel at level 0) share one literal, so
        # the count of the frozen render's opaque inputs followed the values (42405 vs 42469 on Device 1)
        # and the first light switch recorded again.
        mi, (kind, values) = self.mi, self.radiance[key]
        channels = [dr.opaque(mi.Float, float(v) * float(level)) for v in values]
        return kind(*channels) if len(channels) > 1 else kind(channels[0])

    def _light_places(self, ids: set) -> dict:
        """Light id -> {"kind": area | point | spot, "centre": [x, y, z] (scene frame), "radius": m}, made at load (host
        data: GET /v1/lights reads it from another thread)."""
        mi, out = self.mi, {}
        for shape in self.scene.shapes():
            if shape.emitter() is not None and shape.id() in ids:
                b = shape.bbox()
                lo, hi = np.array(b.min, np.float64).ravel(), np.array(b.max, np.float64).ravel()
                out[shape.id()] = {"kind": "area", "centre": ((lo + hi) / 2.0).tolist(),
                                   "radius": 0.5 * float(np.linalg.norm(hi - lo))}
        for e in self.scene.emitters():
            if e.id() in ids:
                place = delta_light_place(mi, e)
                if place is not None:
                    out[e.id()] = {"kind": "spot" if place[1] is not None else "point",
                                   "centre": np.asarray(place[0], np.float64).tolist(), "radius": 0.0}
        return out

    def lights_near(self, point, radius: float = 1.5, most: int = 8) -> list:
        """The lights within ``radius`` m of ``point`` (scene frame), nearest first: what a click on a lamp means."""
        p = np.asarray(point, np.float64)
        found: dict = {}   # a large light's pieces (split_emitters) as the one light: its nearest piece's distance
        for lid, place in self.light_places.items():
            d = max(0.0, float(np.linalg.norm(np.asarray(place["centre"]) - p)) - place["radius"])
            base = light_base(lid)
            if d <= radius and (base not in found or d < found[base]["distance_m"]):
                found[base] = {"id": base, "kind": place["kind"], "distance_m": round(d, 3),
                               "group": self.groups.get(lid), "class": self.classes.get(lid),
                               "centre": [round(float(v), 3) for v in place["centre"]], "radius_m": round(place["radius"], 3),
                               "pieces": sum(1 for x in self.light_places if light_base(x) == base)}
        return sorted(found.values(), key=lambda x: x["distance_m"])[:most]

    def _emitter_level(self, key: str, look: Look) -> float:
        """An indoor emitter's radiance factor: 0 when removed; else 1 with bandscale lights (the shared
        uniforms carry the levels), or its level for this band without them."""
        light = light_of_key(key)
        if light in look.hidden and light in self.delta_lights:
            return 0.0   # a point or spot light: no shape to lift away, so dark
        if self.band_keys:  # levels and lighting modes are in the shared uniforms: the radiance as loaded, times its own factor
            return look.light_factor(light)
        if light in look.hidden:
            return 0.0
        return look.light_level(self.light_class[key]) * look.light_factor(light)

    @staticmethod
    def _flash_level(look: Look) -> float:
        return float(look.flash_nir if look.band == 1 else look.flash_rgb) / (look.flash_scale * look.flash_scale)

    def _write_look(self, p, look: Look) -> None:
        """Hidden shapes, indoor light level and environment: only what differs from the scene's Look."""
        import drjit as dr

        mi, now = self.mi, self.look
        for shape in (look.hidden ^ now.hidden) & set(self.transforms):
            # lifted 3 m, through the ceiling, at full size: shrinking it changed the frozen render's inputs
            # (Dr.Jit: opaque variables 42431 -> 43327) and every lighting switch recorded again (~90 s)
            m = self.transforms[shape].copy()
            if shape in look.hidden:
                m[1, 3] += 3.0
            p[f"{shape}.to_world"] = mi.ScalarTransform4f(m.tolist())
        for key in {self.blocks[s][0] for s in look.hidden ^ now.hidden if s in self.blocks}:
            verts = self.originals[key].copy()
            for shape in look.hidden & set(self.blocks):
                k, start, n = self.blocks[shape]
                if k != key:
                    continue
                if shape in self.groups:  # a light: lifted 3 m at full size (a collapsed emitter's area-sampling
                    verts[start:start + n] += np.array([0.0, 3.0, 0.0], np.float32)  # data changes layout)
                else:  # every vertex onto the first: degenerate triangles, never hit
                    verts[start:start + n] = verts[start]
            p[key] = mi.Float(verts.ravel())
        for k in self.light_class:
            level, before = self._emitter_level(k, look), self._emitter_level(k, now)
            if level != before:  # a removed light (lighting mode) is hidden and dark
                p[k] = self._radiance(k, level)
        if self.band_keys:  # per-band levels: shared uniforms the lights (bandscale) read per ray
            vals, was = look.uniforms(), now.uniforms()
            for u, k in self.band_keys.items():  # (nir_band is k_band, below)
                if vals[u] != was[u]:
                    p[k] = dr.opaque(mi.Float, vals[u])
        elif self.k_flash_radiance is not None and self._flash_level(look) != self._flash_level(now):
            p[self.k_flash_radiance] = self._radiance(self.k_flash_radiance, self._flash_level(look))
        if (look.band == 1) != (now.band == 1):
            if self.k_band is None:
                raise ValueError("near-infrared needs the rgb2nir plugin (see mitsuba/rgb2nir.cpp)")
            p[self.k_band] = dr.opaque(mi.Float, 1.0 if look.band == 1 else 0.0)
        if look.sun != now.sun:
            for k in self.sun_keys:
                p[k] = self._radiance(k, float(look.sun))
        if self.env_original is not None:
            if look.env != now.env:
                p[f"{ENV_ID}.data"] = mi.TensorXf(self.env_original if look.env == "original" else self.envs(look.env))
            if look.sky_level() != now.sky_level():
                p[f"{ENV_ID}.scale"] = dr.opaque(mi.Float, float(look.sky_level()))
            if look.env_rotate_deg != now.env_rotate_deg:
                p[f"{ENV_ID}.to_world"] = mi.ScalarTransform4f().rotate([0, 1, 0], float(look.env_rotate_deg))
        elif (look.env, look.env_scale, look.env_rotate_deg) != ("original", 1.0, 0.0):
            raise ValueError("this scene's environment cannot be changed (no constant sky or plain envmap)")
        self.look = look
        self._reweight_grid(look)

    def _grid_power(self, look: Look) -> np.ndarray | None:
        """Each light-grid emitter's power now, relative to the load (build_light_grid's ``base``): an indoor light
        its level and its own factor (0 when removed), a sun Look.sun, the environment its sky level."""
        g = getattr(self, "light_grid", None)
        if not g:
            return None
        if not hasattr(self, "_grid_keys"):
            by_light = {}
            for k in self.light_class:
                by_light.setdefault(light_of_key(k), k)
            self._grid_keys = [by_light.get(sid) if sid else None for sid in g["emitter_shapes"]]
        f = np.ones(len(g["base"]))
        for i, (k, kind) in enumerate(zip(self._grid_keys, g["emitter_kinds"])):
            if kind == "sun":
                f[i] = float(look.sun)
            elif kind == "env":
                f[i] = float(look.sky_level())
            elif k is not None:
                light = light_of_key(k)
                f[i] = 0.0 if light in look.hidden else look.light_factor(light) * float(look.lights)
        return g["base"] * f

    def _reweight_grid(self, look: Look) -> None:
        """The light grid's tables made again when the lights' powers changed (a lighting scenario turned most of them
        off: their samples went on finding nothing, the frame noisy exactly where a dark scene is shown). Same array
        sizes: a value change for the frozen render, not a new recording."""
        power = self._grid_power(look)
        if power is None or not getattr(self, "grid_used", False):
            return
        last = getattr(self, "_grid_power_now", None)
        if last is None:
            last = self.light_grid["base"]
        if np.allclose(power, last, rtol=1e-4, atol=1e-12):
            return
        t = time.monotonic()
        pdf, prob, al = grid_tables(self.light_grid["geo"], power, self.light_grid.get("sky"))
        mi = self.mi
        self.light_grid.update({"grid_pdf": mi.Float(pdf.astype(np.float32).ravel()), "grid_prob": mi.Float(prob.ravel()),
                                "grid_alias": mi.UInt32(al.ravel())})
        for it in self.integrators.values():
            self._give_light_grid(it)
        self._grid_power_now = power
        print(f"[resident] light grid weighted by the lights now: {int((power > 0).sum())} of {len(power)} emitters lit "
              f"({time.monotonic() - t:.2f} s)", flush=True)

    def launch(self, c2w: np.ndarray, width: int, height: int, hfov_deg: float, spp: int, seed: int,
               pass_name: str = "own", follow: bool | None = None, look: Look = Look()) -> tuple:
        """Set the camera and queue the render on the GPU. Returns a handle for ``finish``, which waits for
        the GPU and reads the image back, so the caller can queue the next view in between (CUDA runs
        the queued kernels in order). ``follow``: keep the flash at the camera (default: when the scene
        has one); ``look``: hidden shapes, lights and environment. Every pass of one frame passes the same values."""
        mi = self.mi
        follow = (self.k_flash is not None) if follow is None else bool(follow and self.k_flash is not None)
        crop = self._recorded_host(width, height, spp, pass_name, look)
        if crop is not None:   # rendered at a recorded size, the centre cut out in finish
            W, H = crop
            crop = [(W - int(width)) // 2, (H - int(height)) // 2, int(width), int(height)]
            hfov_deg = math.degrees(2.0 * math.atan(math.tan(math.radians(float(hfov_deg)) / 2.0) * W / int(width)))
            width, height = W, H
        breakdown = self._set_camera(c2w, width, height, hfov_deg, follow, look)
        self.flash_pdf = float(look.flash_pdf)  # the flash pass's near-specular cut: integrators and recording keys
        self.max_depth = int(look.max_depth)  # likewise
        self.rr_depth = int(look.rr_depth)  # likewise
        self.caustics = bool(look.caustics)  # likewise
        self.max_radiance = float(look.max_radiance)  # a compile-time constant of the integrator: its own recording
        self.split = bool(look.split)  # likewise
        self.ris = int(look.ris or RIS_CANDIDATES)  # light candidates (an input of the runtime integrators)
        self.clamp_indirect = float(look.clamp_indirect)  # likewise
        self.glass_split = float(look.glass_split)        # likewise
        self.polar_paths = "full" if self.unpolarized else look.polar_paths   # a constant of the traced code: a recording of its own
        self.rough_mean = bool(look.rough_mean and self.unpolarized and getattr(self, "flat_roughness", 0))   # likewise
        self.mosaic_film = None                                               # (width, spp) of a pass, for a mosaic's integrator
        self.glass_nee = bool(look.glass_nee)  # light samples through glass (likewise)
        self.secondary_lod = bool(look.secondary_lod)  # fewer noise octaves after the first vertex (likewise)
        self.portal = float(look.portal)  # the share of bounces aimed at the glass panes (likewise)
        self.gate = tuple(look.gate)  # a transient bin's window on the phasor sums (a runtime input)
        self.phasor = tuple(look.phasor)  # the flash pass's phasor frequencies (likewise): the film has 2 F + 1 more channels
        self.far_albedo = bool(look.far_albedo)  # far surfaces' indirect light by albedo (likewise)
        self.far_albedo_m = tuple(look.far_albedo_m) or FAR_ALBEDO_M
        # both bands at once: the near-infrared lane of an RGBN variant, else the dual sensor; the sky in the
        # near-infrared at daylight's share either way
        fs = self.freeze_spp
        per_call = fs if self.freeze and fs and int(spp) > fs and int(spp) % fs == 0 else int(spp)  # see below
        both = look.band == 2 or self.rgbn
        dual = self.dual_sensor(c2w, width, height, hfov_deg, per_call) if both and not self.rgbn else None
        sky = dict(look.nir).get("daylight", self.sky_nir) if both else None
        self.light_cache_n = int(look.light_cache) if LIGHT_CACHE and self.rgbn and look.unpolarized and not look.phasor else 0
        if self.light_cache_n:
            self._fill_light_cache(look, sky)
        if not self.freeze:
            # passes of at most SPP_CHUNK samples, averaged by sample count
            its = self.pass_integrators(pass_name, sky)
            total, done, acc, i = int(spp), 0, None, 0
            while done < total:
                n = min(SPP_CHUNK[self.mode], total - done)
                img = np.array(self._traced(getattr(self, "rough_mean", False), self.scene, dual if dual is not None else self.sensor, its, n,
                                                  (int(seed) + 104729 * i) & 0xFFFFFFFF), dtype=np.float64) * n
                acc = img if acc is None else acc + img
                done, i = done + n, i + 1
            return (acc / total).astype(np.float32), breakdown
        import drjit as dr

        spp, repeats = int(spp), 1
        shutter = [np.asarray(m, np.float64).reshape(4, 4) for m in look.shutter]
        self.camera_move, in_one = NO_MOVE, self._moves_in_one("split" if pass_name == "active" and self.split else pass_name) \
            and dual is None and not look.cap_passes
        if in_one and len(shutter) > 1:
            move = camera_move(c2w, shutter)
            if move is not None:
                self.camera_move, shutter = move, []
        if len(shutter) > 1:   # motion blur: the samples split evenly over the camera's poses of the exposure
            spp //= len(shutter)
        if self.freeze_spp and spp > self.freeze_spp and spp % self.freeze_spp == 0:
            # a pose's (or the view's) samples in replays of the recorded pass: 64 spp over two poses is no 32 spp recording
            spp, repeats = self.freeze_spp, spp // self.freeze_spp
        per_pose = repeats
        repeats *= max(1, len(shutter))
        if self.polar_paths.startswith("mosaic"):
            self.mosaic_film = (int(width), int(spp))
        key = self._key(spp, width, height, pass_name, dual, sky)
        t2 = time.perf_counter()
        if key not in self.frozen:  # spp and film size are baked into each recording
            # A frozen render's inputs include every live sensor, shape and emitter (Dr.Jit's registry), not
            # just its arguments: the dual sensor made on the first two-band frame changed every recording
            # made before it ("number of elements in the input changed from 181902 to 181905") and each
            # recorded again. Made with the first recording at this size, it is there for all of them.
            if self.band_keys and dual is None and not self.rgbn:
                self.dual_sensor(c2w, width, height, hfov_deg, spp)
            # The pass asked for alone. Recording the light on ("active") with the light off ("passive") ahead of time
            # made a switch of the light replay at once, but a robot's cameras never light it: that recording (~24 s a
            # camera size) went to waste for every one of them. A switch of the light now records once, when asked
            # (OPTICALNAV_RECORD_BOTH=1: as before). The flash's place and the hidden shapes are scene data.
            both = RECORD_BOTH_PASSES and "flash" in self.depth and pass_name != "own"
            names = ("active", "passive") if both else ()
            names += (pass_name,) if pass_name not in names else ()
            # A camera that blurs splits a moving frame's pass over two poses (hw.motion.steps), at half the samples: that
            # recording is made now too, not at the robot's first turn
            counts = [spp]
            if ((look.blurs and not in_one) or len(shutter) > 1) and self.freeze_spp:
                counts += [n for n in (self.freeze_spp, self.freeze_spp // 2)
                           if n >= 8 and n != spp and self._key(n, width, height, pass_name, dual, sky) not in self.frozen]
            # one wait to the viewer: each pass's recording, then settling (progress.FREEZE.job: "step k of n")
            progress.FREEZE.job_begin(len(names) * len(counts) + 1)
            try:
                for n in counts:
                    for name in names:
                        progress.FREEZE.job_step(PASS_PHASE.get(name, name))
                        self._prepare_inputs(dual if dual is not None else self.sensor, self.pass_integrators(name, sky)[0])
                        self._record(n, int(width), int(height), name, dual, sky)
                progress.FREEZE.job_step("settle")
                self._absorb([self._key(n, width, height, name, dual, sky) for n in counts for name in names])
                if dual is None:
                    self._switch_spp(key, int(width), int(height), sky)
            finally:
                progress.FREEZE.job_end()
            t2 = time.perf_counter()
        # a replay whose inputs changed layout records again: report it like a recording (see progress.py)
        progress.FREEZE.begin(f"{self.name}|{self.mode}|{pass_name}|{spp}|{width}x{height}", calls=1, remember=False,
                              score=self.score)
        try:
            if dual is None:
                self._restore_sensor(int(width), int(height), spp, pass_name, sky)
            if RUNTIME_SETTINGS:   # this frame's max_depth, rr_depth, caustics and sky share into the integrators replayed
                self.pass_integrators(pass_name, sky)
            args = self.frozen_args[key]
            n_before = getattr(self.frozen[key], "n_recordings", 0)
            if len(shutter) > 1:
                self._shutter_camera(shutter[0])
            img = self.frozen[key](*args, dr.opaque(mi.UInt32, (int(seed) * repeats) & 0xFFFFFFFF))  # replays (the seed wraps in 32 bits: a seed of 4e9 x 64 repeats overflowed), launching the kernels
            # A moving exposure: each of its poses on its own when it has CAP_POSE_PASSES replays, else all together over 5x5
            # pixels (the poses are about 1.5 px apart: a small lamp that moves is found again next to where it was; over 3x3
            # its streak came out 18-32 % darker than plainly averaged, over 5x5 4-12 %; 8 poses of 8 spp still 21 %). Not on phasor sums (signed)
            caps = None
            if repeats > 1 and look.cap_passes and dual is None and not look.phasor:
                from .fireflies import PassCap
                each = len(shutter) > 1 and per_pose >= CAP_POSE_PASSES
                new_cap = lambda: PassCap(mi, bool(look.unpolarized), reach=2 if len(shutter) > 1 and not each else 1)
                caps = [new_cap()]
                caps[0].add(img)
            for i in range(1, repeats):  # same distribution as one render at spp x repeats
                if len(shutter) > 1 and i % per_pose == 0:   # the camera where it is at this share of the exposure
                    self._shutter_camera(shutter[i // per_pose])
                one = self.frozen[key](*args, dr.opaque(mi.UInt32, (int(seed) * repeats + i) & 0xFFFFFFFF))
                if caps is not None:
                    if each and i % per_pose == 0:   # the pose before is complete
                        caps[-1] = caps[-1].result()
                        caps.append(new_cap())
                    caps[-1].add(one)
                else:
                    img = img + one
            if len(shutter) > 1:   # back where the view says it is (the guides and depth images are of that pose)
                self._shutter_camera(c2w)
        finally:
            progress.FREEZE.end(False)
        n_after = getattr(self.frozen[key], "n_recordings", 0)
        if n_after > n_before:   # a replay that recorded: what changed is in Dr.Jit's warning just before
            print(f"[freeze] replay recorded again: {self.name} {key} (now {n_after} recordings)", flush=True)
            trim_jit_tables(f"recording again {key[:4]}")   # a recording's trace grew the tables as the first did
            self._sig_diff(f"replay {key[:4]}")
        self._sig_note(f"replay {key[:4]}")
        if caps is not None:
            caps[-1] = caps[-1].result()
            img = caps[0]
            for one in caps[1:]:
                img = img + one
            if len(caps) > 1:
                img = img / float(len(caps))
        elif repeats > 1:
            img = img / float(repeats)
        breakdown["replay_s"] = time.perf_counter() - t2
        breakdown["objects_s"] = self.__dict__.pop("objects_s", 0.0)   # pushed objects moved for this frame (set_objects)
        stats = getattr(getattr(self.frozen[key], "frozen", None), "static_cache_stats", None)
        if stats is not None:   # Dr.Jit's static cache (STATIC_CACHE): how the replays went, now and then in the log
            self._replays = getattr(self, "_replays", 0) + 1
            if self._replays in (3, 30) or self._replays % 300 == 0:
                print(f"[freeze] static cache after {self._replays} replays: {dict(stats)} "
                      f"(replay {1000 * breakdown['replay_s']:.1f} ms)", flush=True)
        return (img, breakdown, crop) if crop is not None else (img, breakdown)

    def _place_shapes(self, p, hidden: frozenset) -> None:
        """Write every hideable shape as ``hidden`` has it (see _write_look): lights lifted 3 m at full
        size, other shapes collapsed to a point, the rest as loaded."""
        mi = self.mi
        for shape, m0 in self.transforms.items():
            m = m0.copy()
            if shape in hidden:
                m[1, 3] += 3.0
            p[f"{shape}.to_world"] = mi.ScalarTransform4f(m.tolist())
        for key in {k for k, _, _ in self.blocks.values()}:
            verts = self.originals[key].copy()
            for shape, (k, start, n) in self.blocks.items():
                if k == key and shape in hidden:
                    if shape in self.groups:
                        verts[start:start + n] += np.array([0.0, 3.0, 0.0], np.float32)
                    else:
                        verts[start:start + n] = verts[start]
            p[key] = mi.Float(verts.ravel())

    SETTLE_PARTS = ("radiance", "sky", "skymap", "flash", "lights")

    def _change_values(self, factor: float, saved: dict, parts=SETTLE_PARTS) -> None:
        """One step of _absorb's value change: factor 0 turns every light and the sky off, shows another sky map,
        moves the flash and lifts every light (or puts it down); factor 1 puts all of it back as the Look has it.
        ``parts``: which of these (OPTICALNAV_SETTLE_PARTS: one at a time, to find the one that records again)."""
        import drjit as dr

        mi = self.mi
        lights = {s for s in self.groups if s in self.transforms or s in self.blocks}
        other = next(iter(sorted(getattr(self.envs, "__self__", None).envmaps)), None) \
            if self.envs is not None and getattr(self.envs, "__self__", None) is not None else None
        p = mi.traverse(self.scene)
        for k in self.light_class if "radiance" in parts else ():
            p[k] = self._radiance(k, self._emitter_level(k, self.look) * factor)
        if self.env_original is not None:
            if "sky" in parts:
                p[f"{ENV_ID}.scale"] = dr.opaque(mi.Float, float(self.look.sky_level()) * factor)
        if "sky" in parts:
            for k in self.sun_keys:
                p[k] = self._radiance(k, float(self.look.sun) * factor)
            if other is not None and "skymap" in parts:  # another map's pixels, then the current sky's again
                current = self.env_original if self.look.env == "original" else self.envs(self.look.env)
                p[f"{ENV_ID}.data"] = mi.TensorXf(self.envs(other) if factor == 0.0 else current)
        shift = np.eye(4)
        shift[1, 3] = 1e-3 * (1.0 - factor)
        # a moved transform: the flash (an acceleration-structure rebuild)
        for k in [k for k in (self.k_flash,) if k is not None and "flash" in parts]:
            if factor == 0.0:
                saved[k] = np.array(p[k].matrix, dtype=np.float64).reshape(4, 4)
            p[k] = mi.ScalarTransform4f((shift @ saved[k]).tolist())  # shifted, then exactly back
        if lights and "lights" in parts:  # every light lifted (or put down) once, then as the scene has it
            flipped = lights - self.look.hidden if factor == 0.0 else frozenset()
            self._place_shapes(p, (self.look.hidden - lights) | flipped | (
                (self.look.hidden & lights) if factor == 1.0 else frozenset()))
        p.update()
        self._evaluate_transforms(p)

    def _absorb(self, keys: list) -> None:
        """After a recording, the first time a shape moves (an acceleration-structure rebuild) and the first
        change of some values made every frozen function record once more (Dr.Jit: "The number of opaque
        variables in the input changed from 43831 to 44727", 64 per rectangle moved for the first time;
        ~85 s each on Device 1, then never again for that shape). Make those changes now (every light lifted
        and put back, lights and sky off, another sky map, the flash moved) and replay every recording after
        each, so the cost lands in this recording instead of on a later switch."""
        import drjit as dr

        mi = self.mi
        if not self.radiance and self.env_original is None:
            return
        before = sum(getattr(f, "n_recordings", 0) for f in self.frozen.values())
        settle_t = time.monotonic()
        keys = sorted(self.frozen, key=str)  # every recording, older ones too: the scene's layout is shared
        saved: dict[str, np.ndarray] = {}
        if FREEZE_DEBUG:   # Dr.Jit says at Info which input changed when a replay records again
            dr.set_log_level(dr.LogLevel.Info)
            self._sig_note("before settling")
        with ACTIVITY.doing("recording (settling: one value change)"):
            one_by_one = os.environ.get("OPTICALNAV_SETTLE_PARTS")
            steps = [(f, (part,)) for part in one_by_one.split(",") for f in (0.0, 1.0)] if one_by_one else \
                [(f, self.SETTLE_PARTS if SETTLE_SKYMAP else tuple(x for x in self.SETTLE_PARTS if x != "skymap"))
                 for f in (0.0, 1.0)]
            for factor, parts in steps:
                n0 = sum(getattr(f, "n_recordings", 0) for f in self.frozen.values())
                self._change_values(factor, saved, parts)
                for key in keys:
                    # A replay that records again bakes the film's size of the moment into the recording: a recording
                    # of another size, replayed here with the film at the size just recorded, came back at that size
                    # from then on (16 x 16 images for 792 x 514 views, after a 16 x 16 view was recorded on the same
                    # scene). Those are left alone: used next at their own size, they settle there. (Setting the film
                    # to each recording's size first changed the inputs again: recorded over and over, then CUDA 700.)
                    if key[0] != "batch" and "dual" not in key and self.size is not None \
                            and (int(key[1]), int(key[2])) != self.size:
                        continue
                    progress.FREEZE.begin(f"{self.name}|{self.mode}|{key[3]}|{key[0]}|{key[1]}x{key[2]}", calls=1,
                                          remember=False, score=self.score)
                    try:
                        dr.eval(self.frozen[key](*self.frozen_args[key], dr.opaque(mi.UInt32, 0)))
                    finally:
                        progress.FREEZE.end(False)
                if one_by_one:
                    print(f"[freeze] settle step {parts[0]} x{factor:g}: "
                          f"{sum(getattr(f, 'n_recordings', 0) for f in self.frozen.values()) - n0} recording(s)", flush=True)
        if FREEZE_DEBUG:
            dr.set_log_level(dr.LogLevel.Warn)
            self._sig_diff("settling")
        if os.environ.get("OPTICALNAV_TRAVERSAL_CENSUS"):   # on this (the render) thread: a walk from another one hung it
            print(f"[freeze] traversal census: {json.dumps(traversal_census(self))}", flush=True)
        after = sum(getattr(f, "n_recordings", 0) for f in self.frozen.values())
        if after > before:   # settling recorded again: its trace grew the tables too
            trim_jit_tables("settling")
        if getattr(self, "switch_scan", None):   # the memory this scene took, its first recordings included
            SWITCH_NEED.done("mitsuba", self.switch_scan)
        print(f"[freeze] settle after a value change: {after - before} more recording(s) "
              f"({time.monotonic() - settle_t:.1f} s)", flush=True)

    def _signature(self) -> dict:
        """(OPTICALNAV_FREEZE_DEBUG) Each scene and integrator parameter's Dr.Jit state and size: what a recording takes
        as its inputs, to find what changed when a replay records again."""
        out = {}
        for prefix, obj in [("", self.scene), *((f"it:{k}.", v) for k, v in self.integrators.items())]:
            try:
                p = self.mi.traverse(obj)
            except Exception:  # noqa: BLE001
                continue
            for k in p.keys():
                try:
                    v = p[k]
                    out[prefix + k] = (str(getattr(v, "state", type(v).__name__)), int(getattr(v, "__len__", lambda: 1)()))
                except Exception:  # noqa: BLE001
                    pass
        return out

    def _sig_note(self, what: str) -> None:
        if FREEZE_DEBUG:
            self._last_sig = (what, self._signature())

    def _sig_diff(self, what: str) -> None:
        last = getattr(self, "_last_sig", None)
        if not FREEZE_DEBUG or last is None:
            return
        now = self._signature()
        diff = {k: (last[1].get(k), now.get(k)) for k in set(last[1]) | set(now) if last[1].get(k) != now.get(k)}
        print(f"[freeze-debug] {what}: {len(diff)} inputs differ since {last[0]}: "
              f"{sorted(diff.items())[:25]}", flush=True)

    def _record(self, spp: int, width: int, height: int, pass_name: str, dual=None, sky=None) -> None:
        """Record the frozen render of one pass. The seed is an input rather than a constant, so one
        recording serves every seed (progressive viewers render the same camera again and again with new
        seeds); every input changes between frames, so all are recorded opaque rather than as literals."""
        import drjit as dr

        key = self._key(spp, width, height, pass_name, dual, sky)
        if key in self.frozen:
            return
        flat = bool(getattr(self, "rough_mean", False))
        print(f"[freeze] new recording: {self.name} {key}", flush=True)
        rss_before = host_rss_gb()
        mi, its = self.mi, self.pass_integrators(pass_name, sky)
        progress.FREEZE.begin(f"{self.name}|{self.mode}|{pass_name}|{spp}|{width}x{height}", calls=2, score=self.score)
        ok = False
        with ACTIVITY.doing(f"recording {spp} spp {width}x{height}" + ("" if pass_name == "own" else f" {pass_name}")):
            # the integrators are inputs too: their light grid (light_grid) is arrays a recording must not capture
            if dual is not None:  # scene and dual sensor are inputs: slot poses change between frames
                frozen = static_cache(dr.freeze(lambda scene, sn, it_, sd, n=spp, flat=flat: self._traced(flat, scene, sn, it_, n, sd),
                                                backend=dr.JitBackend.CUDA, auto_opaque=False,
                                                warn_after=FREEZE_WARN_AFTER))
                self.frozen_args[key] = (self.scene, dual, its)
                self._settle(frozen, self.scene, dual, its)
            elif self.sensor_input:
                scene = self.scene
                frozen = dr.freeze(lambda sn, it_, sd, n=spp, flat=flat: self._traced(flat, scene, sn, it_, n, sd),
                                   backend=dr.JitBackend.CUDA, auto_opaque=False, warn_after=FREEZE_WARN_AFTER)
                self.frozen_args[key] = (self.sensor, its)
                self._settle(frozen, self.sensor, its)
            elif STATIC_CACHE and hasattr(getattr(dr.freeze(lambda: None), "frozen", None), "static_cache"):
                # the scene's sensor as an argument too: the film the render writes sits on it (static_cache)
                frozen = static_cache(dr.freeze(lambda scene, sn, it_, sd, n=spp, flat=flat: self._traced(flat, scene, sn, it_, n, sd),
                                                backend=dr.JitBackend.CUDA, auto_opaque=False,
                                                warn_after=FREEZE_WARN_AFTER))
                self.frozen_args[key] = (self.scene, self.sensor, its)
                self._settle(frozen, self.scene, self.sensor, its)
            else:
                frozen = dr.freeze(lambda scene, it_, sd, n=spp, flat=flat: self._traced(flat, scene, None, it_, n, sd),
                                   backend=dr.JitBackend.CUDA, auto_opaque=False, warn_after=FREEZE_WARN_AFTER)
                self.frozen_args[key] = (self.scene, its)
                self._settle(frozen, self.scene, its)
            self.frozen[key] = frozen  # listed by /v1/status only once both recordings are done
            if dual is None:  # the scene's sensor as this recording's renders left it (see _restore_sensor)
                self._sensor_state = (width, height, spp, pass_name)
            ok = True
        progress.FREEZE.end(ok)
        trim_jit_tables(f"recording {key[:4]}")
        if os.environ.get("OPTICALNAV_RECORD_MEMDIAG") and not getattr(Resident, "_memdiag_done", False):
            Resident._memdiag_done = True   # once a server run: the dropped recording is made again by the next frame
            self._memdiag(key, rss_before)

    def _memdiag(self, key, rss_before: float) -> None:
        """(OPTICALNAV_RECORD_MEMDIAG) What a recording keeps in host memory: the server's RSS after it, after the
        collector and malloc trim, after Dr.Jit's in-memory kernel cache is flushed (compiled kernels, OptiX pipelines),
        and after the recording itself is dropped (recorded again on the next frame)."""
        import gc
        import drjit as dr

        steps = [("before", rss_before), ("recorded", host_rss_gb())]
        gc.collect()
        trim_host_memory()
        steps.append(("gc+trim", host_rss_gb()))
        with contextlib.suppress(Exception):
            dr.sync_thread()
            dr.flush_kernel_cache()
            trim_host_memory()
            steps.append(("kernel cache flushed", host_rss_gb()))
        f = self.frozen.pop(key)
        self.frozen_args.pop(key, None)
        with contextlib.suppress(Exception):
            f.frozen.clear()
        del f
        gc.collect()
        dr.flush_malloc_cache()
        trim_host_memory()
        steps.append(("recording dropped", host_rss_gb()))
        print("[memdiag] " + ", ".join(f"{k} {v:.2f} GB" for k, v in steps), flush=True)
        by: dict[str, float] = {}
        name = "?"
        with open("/proc/self/smaps") as fh:   # resident memory per mapping (heap, anonymous, driver libraries)
            for line in fh:
                head = line.split()
                if head and "-" in head[0] and len(head) >= 5 and not head[0].endswith(":"):
                    name = head[5] if len(head) > 5 else "[anon]"
                    name = name.rsplit("/", 1)[-1]
                elif head and head[0] == "Rss:":
                    by[name] = by.get(name, 0.0) + int(head[1]) / 1048576.0
        top = sorted(by.items(), key=lambda kv: -kv[1])[:8]
        with contextlib.suppress(Exception):   # glibc's own view: memory its arenas hold (in use or free) vs mapped directly
            import ctypes
            import re as _re
            libc = ctypes.CDLL("libc.so.6")
            libc.fopen.restype = ctypes.c_void_p
            path = f"/tmp/opticalnav_malloc_info_{os.getpid()}.xml"
            fp = libc.fopen(path.encode(), b"w")
            libc.malloc_info(0, ctypes.c_void_p(fp))
            libc.fclose(ctypes.c_void_p(fp))
            xml = open(path).read()
            os.unlink(path)
            tail = xml[xml.rfind("</heap>"):]
            vals = {m.group(1) + ("_" + m.group(2) if m.group(2) else ""): int(m.group(3))
                    for m in _re.finditer(r'<(\w+) type="(\w+)" count="\d+" size="(\d+)"', tail)}
            sys_ = {m.group(1): int(m.group(2)) for m in _re.finditer(r'<system type="(\w+)" size="(\d+)"', tail)}
            print(f"[memdiag] malloc arenas: heaps {xml.count('<heap ')}, system {sys_}, totals {vals}", flush=True)
        print("[memdiag] resident by mapping: " + ", ".join(f"{k} {v:.2f} GB" for k, v in top), flush=True)

    def finish(self, handle: tuple) -> tuple[np.ndarray, dict]:
        crop = handle[2] if len(handle) > 2 else None   # (x, y, w, h) of a view rendered at a recorded size
        img, breakdown = self._finish(handle[:2])
        if crop is not None:   # see _recorded_host
            x, y, w, h = crop
            img = np.ascontiguousarray(img[y:y + h, x:x + w])
        return img, breakdown

    def _recorded_host(self, width: int, height: int, spp: int, pass_name: str, look) -> tuple | None:
        """CROP_TO_RECORDED: (W, H) of the smallest single-view recording that can render a ``width`` x ``height`` view
        (same spp per call, pass and settings, at least as large, even margins), or None (this size is recorded, or none
        fits: it records)."""
        if not (CROP_TO_RECORDED and self.freeze) or (look.band == 2 and not self.rgbn) or look.polar_paths != "full":
            return None
        fs = self.freeze_spp
        per_call = fs if fs and int(spp) > fs and int(spp) % fs == 0 else int(spp)
        sky = dict(look.nir).get("daylight", self.sky_nir) if self.rgbn else None
        saved = (self.flash_pdf, self.max_depth, self.rr_depth, self.caustics, self.split, self.unpolarized)
        try:   # the key this view would have, with its Look's settings
            self.flash_pdf, self.max_depth, self.rr_depth = float(look.flash_pdf), int(look.max_depth), int(look.rr_depth)
            self.caustics, self.split = bool(look.caustics), bool(look.split)
            self.unpolarized = bool(look.unpolarized) and self.mode == "polar"
            want = self._key(per_call, width, height, pass_name, None, sky)
        finally:
            (self.flash_pdf, self.max_depth, self.rr_depth, self.caustics, self.split, self.unpolarized) = saved
        if want in self.frozen:
            return None
        fits = [(k[1] * k[2], k[1], k[2]) for k in list(self.frozen)
                if k[0] != "batch" and k[0] == want[0] and k[3:] == want[3:] and k[1] >= width and k[2] >= height
                and (k[1] - width) % 2 == 0 and (k[2] - height) % 2 == 0]
        return min(fits)[1:] if fits else None

    def _finish(self, handle: tuple) -> tuple[np.ndarray, dict]:
        img, breakdown = handle
        if isinstance(img, np.ndarray):
            return img, breakdown
        import drjit as dr

        t0 = time.perf_counter()
        if hasattr(img, "result"):  # a copy queued behind this view's kernels (readback.AsyncReadback)
            out = img.result()  # waits for this view alone, not for views queued after it
            return out, {**breakdown, "wait_s": time.perf_counter() - t0, "readback_s": 0.0}
        dr.sync_thread()  # wait for this view's kernels (and any queued before them)
        t1 = time.perf_counter()
        out = np.array(img)
        return out, {**breakdown, "wait_s": t1 - t0, "readback_s": time.perf_counter() - t1}

    def _prepare_inputs(self, sensor, integrator) -> None:
        """Put the scene and ``sensor`` in the state a render leaves them in, before recording with them.
        A frozen render's first call evaluates its literal inputs (every shape, emitter and sensor of the
        scene: Dr.Jit's registry) and its render prepares the film's storage, so its second call saw other
        inputs and recorded the whole render again (79 s, then 71 s on Device 1). A frozen function that
        only takes the scene and the sensor evaluates the same inputs in a moment."""
        import drjit as dr

        mi = self.mi
        integrator = integrator if integrator is not None else self.scene.integrator()
        sensor.film().prepare(integrator.aov_names())
        if getattr(self, "_touch", None) is None:
            self._touch = dr.freeze(lambda scene, sn: dr.zeros(mi.Float, 1), backend=dr.JitBackend.CUDA,
                                    auto_opaque=False)
        dr.eval(self._touch(self.scene, sensor))

    def _switch_spp(self, key: tuple, width: int, height: int, sky) -> None:
        """The sensor's film and sampler are inputs of a recording, and _restore_sensor sets them up again for another
        spp: the first replay after a switch recorded once more ("opaque variables ... changed from 34823 to 34813"),
        each way, seconds to a minute into driving. Switch between ``key`` and the other sample counts recorded at its
        size here, both ways, so those recordings are made with it."""
        import drjit as dr

        others = [k for k in self.frozen if k != key and k[1:] == key[1:]]
        if not others:
            return
        pass_name = key[3]
        before = sum(getattr(f, "n_recordings", 0) for f in self.frozen.values())
        t = time.monotonic()
        with ACTIVITY.doing(f"recording (switching samples: {width}x{height})"):
            for other in others:
                for k in (key, other, key, other):
                    self._restore_sensor(width, height, int(k[0]), pass_name, sky)
                    if RUNTIME_SETTINGS:
                        self.pass_integrators(pass_name, sky)
                    dr.eval(self.frozen[k](*self.frozen_args[k], dr.opaque(self.mi.UInt32, 0)))
        made = sum(getattr(f, "n_recordings", 0) for f in self.frozen.values()) - before
        if made:
            trim_jit_tables("switching samples")
        print(f"[freeze] switching samples at {width}x{height}: {made} more recording(s) ({time.monotonic() - t:.1f} s)",
              flush=True)

    def _restore_sensor(self, width: int, height: int, spp: int, pass_name: str, sky) -> None:
        """Before replaying a recording through the scene's one sensor, give the sensor's film storage and sampler
        the size that recording saw. A render leaves both at its own size (film.prepare, sampler.seed with the
        wavefront w x h x spp) and both are inputs of every frozen render: with cameras of several sizes on one
        scene (a robot's rig and the editor view), each size's replay found the previous size's storage and recorded
        again ("opaque variables in the input changed from 53872 to 53812", "elements ... 206528 to 149087"),
        every switch, ~10 s each. Done only when the size changed since the last render."""
        state = (width, height, spp, pass_name)
        if getattr(self, "_sensor_state", None) == state:
            return
        integrator = self.pass_integrators(pass_name, sky)[0]
        self.sensor.film().prepare(integrator.aov_names())
        sampler = self.sensor.sampler()
        if sampler.sample_count() != spp:
            sampler.set_sample_count(spp)
        sampler.seed(0, width * height * spp)
        self._sensor_state = state

    def _settle(self, frozen, *args) -> None:
        """Record, then replay once. The second call used to record the render again (79 s, then 71 s on
        Device 1: the first call had evaluated its inputs, see _prepare_inputs); it now replays, and still
        catches anything else a first render leaves different, here rather than on a viewer's next frame."""
        import drjit as dr

        for call in range(2):
            t = time.monotonic()
            progress.FREEZE.next_call()
            dr.eval(frozen(*args, dr.opaque(self.mi.UInt32, 0)))
            trim_host_memory()
            print(f"[freeze] call {call + 1}: {time.monotonic() - t:.1f} s ({getattr(frozen, 'n_recordings', '?')} "
                  f"recording(s))", flush=True)

    def render_many(self, cams: list, width: int, height: int, hfov_deg: float, spp: int, seed: int,
                    pass_name: str = "own", follow: bool | None = None, look: Look = Look()) -> list:
        """K views in one render call through a resident ``batch`` sensor.

        Tracing the scene (materials, lights, geometry) dominates a call and does not depend on the
        cameras, so one call for K views pays it once. The camera-aligned flash of an active scene
        follows a single camera, so those views still render one at a time.
        """
        follow = (self.k_flash is not None) if follow is None else bool(follow and self.k_flash is not None)
        fovs = [float(f) for f in (hfov_deg if isinstance(hfov_deg, (list, tuple)) else [hfov_deg] * len(cams))]
        # one at a time: a single view; the flash, which follows one camera; two bands through the dual sensor (an
        # RGBN variant holds both in one render, so it batches)
        if len(cams) == 1 or follow or (look.band == 2 and not self.rgbn):
            return [self.render(c, width, height, f, spp, seed, pass_name, follow, look) for c, f in zip(cams, fovs)]
        hfov_deg = fovs[0]
        if not self.parked or look != self.look:  # the batch sensor sees the scene as set here
            self._set_camera(cams[0], width, height, hfov_deg, False, look)
        mi, k = self.mi, len(cams)
        integrator = self.integrator(pass_name)
        looks = []
        for c in cams:
            origin, target, up = frames.lookat(c)
            looks.append(mi.ScalarTransform4f.look_at(origin=origin, target=target, up=up))
        key = (k, int(width), int(height), tuple(round(f, 6) for f in fovs))
        if key not in self.batch_sensors:
            spec = {"type": "batch", "film": {"type": "hdrfilm", "width": k * int(width), "height": int(height),
                                               "rfilter": {"type": RFILTER}},
                    "sampler": {"type": "independent", "sample_count": 1}}
            for i, look in enumerate(looks):   # each slot its own lens (field of view)
                spec[f"slot{i}"] = {"type": "perspective", "fov": fovs[i], "fov_axis": "x", "to_world": look}
            self.batch_sensors[key] = mi.load_dict(spec)
        sensor = self.batch_sensors[key]
        p = mi.traverse(sensor)
        for i, look in enumerate(looks):
            p[f"slot_{i}.to_world"] = look
        p.update()
        if not self.freeze:
            # the per-pass memory budget is SPP_CHUNK samples for each of the K views together
            per_pass = max(1, SPP_CHUNK[self.mode] // k)
            total, done, acc, i = int(spp), 0, None, 0
            while done < total:
                n = min(per_pass, total - done)
                img = np.array(mi.render(self.scene, sensor=sensor, integrator=integrator, spp=n,
                                         seed=(int(seed) + 104729 * i) & 0xFFFFFFFF), dtype=np.float64) * n
                acc = img if acc is None else acc + img
                done, i = done + n, i + 1
            img = (acc / total).astype(np.float32)
        else:
            import drjit as dr

            fkey = ("batch",) + key + (int(spp), pass_name)
            if fkey not in self.frozen:
                print(f"[freeze] new recording: {self.name} {fkey}", flush=True)
                # the sensor and seed are arguments, not closure values: a frozen replay only sees updated
                # slot poses on objects it receives as inputs (production keeps its batch sensor inside the scene)
                self.frozen[fkey] = static_cache(dr.freeze(
                    lambda scene, sn, it, sd, n=int(spp):
                    mi.render(scene, sensor=sn, integrator=it, spp=n, seed=sd),
                    backend=dr.JitBackend.CUDA, auto_opaque=False, warn_after=FREEZE_WARN_AFTER))
                self.frozen_args[fkey] = (self.scene, sensor, integrator)   # what _absorb replays it with, as the others
                self._prepare_inputs(sensor, integrator)
                self._settle(self.frozen[fkey], self.scene, sensor, integrator)
                trim_jit_tables(f"batch recording {fkey[:5]}")
            n_before = getattr(self.frozen[fkey], "n_recordings", 0)
            img = self.frozen[fkey](self.scene, sensor, integrator, dr.opaque(mi.UInt32, int(seed)))
            if getattr(self.frozen[fkey], "n_recordings", 0) > n_before:
                print(f"[freeze] batch replay recorded again: {self.name} {fkey}", flush=True)
                trim_jit_tables("batch recording again")
            img = np.array(self.intensity_lanes(img) if self.unpolarized and self.rgbn else img)
        w = int(width)
        return [img[:, i * w:(i + 1) * w] for i in range(k)]


def level_offset(c2w: np.ndarray, offset) -> np.ndarray:
    """``offset`` (right, up, forward; metres) in world space, in the level frame of the view: the camera's right and
    forward with the pitch taken out, and world up. A pitched camera moves the light as a level one would."""
    right = np.array(c2w[:3, 0], dtype=np.float64)
    right[1] = 0.0
    right /= np.linalg.norm(right)
    forward = np.cross((0.0, 1.0, 0.0), right)  # columns (right, up, -forward): up x right = forward
    o = [float(v) for v in offset] + [0.0] * (3 - len(offset))
    return right * o[0] + np.array((0.0, o[1], 0.0)) + forward * o[2]


def flash_matrix(c2w: np.ndarray, size_world, distance_m: float, roll_deg: float = 0.0) -> np.ndarray:
    """Camera-aligned rectangle (port of multimodal._camera_aligned_rectangle_matrix)."""
    right = c2w[:3, 0] / np.linalg.norm(c2w[:3, 0])
    up = c2w[:3, 1] / np.linalg.norm(c2w[:3, 1])
    forward = -c2w[:3, 2] / np.linalg.norm(c2w[:3, 2])
    if abs(roll_deg) > 1e-6:
        a = np.deg2rad(roll_deg)
        right, up = right * np.cos(a) + up * np.sin(a), -right * np.sin(a) + up * np.cos(a)
        right, up = right / np.linalg.norm(right), up / np.linalg.norm(up)
    m = np.eye(4)
    m[:3, 0] = right * (float(size_world[0]) * 0.5)
    m[:3, 1] = up * (float(size_world[1]) * 0.5)
    m[:3, 2] = forward
    m[:3, 3] = c2w[:3, 3] - forward * float(distance_m)
    return m


class MainThreadExecutor:
    """Runs submitted jobs on the thread that calls run_forever(). Mitsuba keeps its variant and
    file resolver per thread, and loading an RGB scene from a worker thread segfaulted on the OptiX 7
    build, so all Mitsuba work stays on the main thread while HTTP is served from a background one."""

    def __init__(self):
        self.jobs: "queue.Queue[tuple]" = queue.Queue()
        self.main = threading.get_ident()
        self.pending = None   # (finish, future) of the pipelined job whose GPU work is in flight

    def flush(self) -> None:
        """Finish the job in flight now. Its closure holds the scene it rendered, so a scene being let go has to
        wait for it (main thread; a no-op when nothing is in flight)."""
        pending, self.pending = self.pending, None
        if pending:
            self._complete(pending)

    def submit(self, fn, *args) -> Future:
        future = Future()
        if threading.get_ident() == self.main:  # start-up work (preload) before the loop runs
            future.set_result(fn(*args))
        else:
            self.jobs.put((fn, args, future, False))
        return future

    def submit_pipelined(self, start, *args) -> Future:
        """``start(*args)`` queues GPU work and returns ``finish()``, which completes the job. The loop starts
        the next queued job before finishing this one, so the CPU work of one view (camera update, kernel
        launch, readback, post-processing) overlaps the GPU work of its neighbour."""
        future = Future()
        self.jobs.put((start, args, future, True))
        return future

    @staticmethod
    def _complete(pending) -> None:
        finish, future = pending
        try:
            future.set_result(finish())
        except BaseException as exc:  # noqa: BLE001 - delivered to the waiting request
            future.set_exception(exc)

    def run_forever(self) -> None:
        while True:
            try:  # with work in flight, take the next job only if it is already waiting
                fn, args, future, pipelined = self.jobs.get(timeout=0.002) if self.pending else self.jobs.get()
            except queue.Empty:
                self.flush()
                continue
            if fn is None:
                self.flush()
                return
            if not pipelined:
                self.flush()
                try:
                    future.set_result(fn(*args))
                except BaseException as exc:  # noqa: BLE001
                    future.set_exception(exc)
                continue
            try:
                finish = fn(*args)
            except BaseException as exc:  # noqa: BLE001
                future.set_exception(exc)
                continue
            finally:
                fn = args = None
            self.flush()
            self.pending = (finish, future)
            finish = None   # no local keeps a finished job's closure (and its scene) until the next one


class Renderer:
    """Mitsuba work runs on the main thread (see MainThreadExecutor); one process serialises its renders."""

    def __init__(self, pack, variant: str | None, max_resident: int, freeze: str = "auto",
                 rgb_variant: str | None = None, modes: tuple[str, ...] = ("polar",), kernel_history: bool = False,
                 envmap_dir: Path | None = None, sun_deg: float = 8.0, freeze_spp: int = 16,
                 default_sky: str | None = None, default_sky_rotate: float = 0.0, fill_gain: float = 1.0,
                 default_depth: int = 0, lamp_power: str = "importer", alpha_power: float = 1.0,
                 cycles_gpu: str = "share", cycles_device: str = "OPTIX", ser: bool = True):
        import drjit as dr
        import mitsuba as mi

        # Shader execution reordering (see ser_lock). Before anything is recorded: it is compiled into the kernels.
        self.ser = bool(ser)
        dr.set_flag(dr.JitFlag.ShaderExecutionReordering, self.ser)

        available = mi.variants()
        wanted = {"polar": variant, "rgb": rgb_variant}
        self.variant_of = {}
        for mode in modes:
            chosen = wanted[mode] or next((v for v in MODE_VARIANTS[mode] if v in available), None)
            if chosen not in available:
                raise SystemExit(f"no Mitsuba variant for {mode} mode (available: {available})")
            self.variant_of[mode] = chosen
        # one or more packs (--pack repeated): a scene comes from the first pack that has it
        self.packs = [Path(p) for p in (pack if isinstance(pack, (list, tuple)) else [pack])]
        self.mi, self.dr, self.pack = mi, dr, self.packs[0]
        # frames read back behind their own kernels, so the next frame's CPU half overlaps this one's GPU
        # (readback.py); OPTICALNAV_ASYNC_READBACK=0 reads back as before (a whole-stream sync)
        self.readback = None
        if os.environ.get("OPTICALNAV_ASYNC_READBACK", "1") != "0":
            from . import readback
            self.readback = readback.AsyncReadback.create()
        print(f"[serve] async readback: {'on' if self.readback is not None else 'off'}", flush=True)
        self.variant = next(iter(self.variant_of.values()))
        mi.set_variant(self.variant)
        # Per-kernel codegen / compile / GPU times split a frame into tracing vs ray tracing, but reading the
        # history synchronises the device, which stops one view's GPU work overlapping the next one's CPU
        # work. Off by default; --kernel-history turns it on for measurements (benchmark_modes, frame_overhead).
        self.kernel_history = bool(kernel_history)
        dr.set_flag(dr.JitFlag.KernelHistory, self.kernel_history)
        if os.environ.get("OPTICALNAV_PRINT_IR"):   # every kernel's code into the log (finding what changes a kernel's hash)
            dr.set_flag(dr.JitFlag.PrintIR, True)
            dr.set_log_level(dr.LogLevel.Info)
        # ponytail: one render loop per server process; run one server per GPU to scale out.
        self.executor = MainThreadExecutor()
        self.max_resident = max(1, max_resident)
        self.meta, self.pack_of = {}, {}  # scan -> scene.json, scan -> its pack
        for p in self.packs:
            for scene_json in sorted((p / "scenes").glob("*/scene.json")):
                scan = scene_json.parent.name
                if scan in self.pack_of:
                    print(f"[pack] {scan} is in {self.pack_of[scan]} and {p}: serving the first", flush=True)
                    continue
                self.meta[scan], self.pack_of[scan] = json.loads(scene_json.read_text()), p
        # resident scenes by (scan, xml, flash_xml, mode); a variant renders on one of them (see plan)
        self.cache: OrderedDict[tuple, Resident] = OrderedDict()
        self.body_models: dict[str, dict] = {}  # name -> bodies.build_model (POST /v1/bodies)
        self.on_scene_loaded = None   # called with (scan, None) when a scene becomes resident (make_handler: the session record follows)
        self.plans: dict[tuple[str, str, str], tuple] = {}
        self.merge_checked: set[str] = set()   # scans merge_if_needed has looked at in this process
        self.merge_lock = threading.Lock()
        self.denoisers: dict[tuple[str, int, int], object] = {}
        # path_nocaustics with camera-assist modes (an older build of the plugin has none: active variants
        # that need it are hidden, and one-pass active variants keep a resident scene of their own)
        self.progress_log = progress.install()  # Dr.Jit's log feeds freeze-recording progress
        self.has_rgb2nir = self._has_plugin({"type": "rgb2nir", "nested": {"type": "rgb", "value": [0.5, 0.5, 0.5]}})
        self.has_nocaustics = self._has_plugin({"type": "path_nocaustics", "assist": ASSIST_PREFIX,
                                                "assist_mode": "exclude"})
        # path_nocaustics's "split" mode: an active frame on one path (an older plugin has none: two paths)
        self.has_split = self.has_nocaustics and self._has_plugin({"type": "path_nocaustics", "assist": ASSIST_PREFIX,
                                                                    "assist_mode": "split"})
        # path_nocaustics's "hidden": the room softboxes stay out of the camera's view (an older plugin: they show)
        self.has_hidden = self.has_nocaustics and self._has_plugin({"type": "path_nocaustics", "hidden": FILL_PREFIX})
        # an older plugin lacks ``hidden_specular``: such lights then show in reflections and through glass
        Resident.flat_programs = self._has_plugin({"type": "cyclestex", "program": "const 1", "flat_value": 0.5})
        Resident.hidden_specular = self.has_hidden and self._has_plugin(
            {"type": "path_nocaustics", "hidden": HIDDEN_LIGHT_PREFIX, "hidden_specular": HIDDEN_SPEC_PREFIX})
        Resident.shadow_rays = SHADOW_LOOP and self.has_nocaustics and self._has_plugin(
            {"type": "path_nocaustics", "shadow_loop": True, "shadow_pass": SHADOW_PASS_PREFIX, "hidden_shadow": HIDDEN_SHADOW_PREFIX})
        print(f"[serve] shadow rays: {'shadow_loop, shadow_pass, hidden_shadow' if Resident.shadow_rays else 'plain'}", flush=True)
        # path_nocaustics's "unpolarized" (2026-11-26): the rgb mode renders the polarized RGBN scene without Mueller
        # matrices (S0 per lane, 5.5 ms against 67 ms a 512x384 16 spp CS02 frame, the cuda_rgbn variant's own 5.4 ms):
        # one scene in memory for both modes, one load, recordings of one scene
        self.shared_rgb = False
        if "polar" in self.variant_of and "_rgbn_polarized" in self.variant_of["polar"] and self.has_nocaustics:
            prev = mi.variant()
            mi.set_variant(self.variant_of["polar"])
            try:
                probe = mi.load_dict({"type": "path_nocaustics", "unpolarized": True})
                self.shared_rgb = "unpolarized = true" in str(probe)
            except Exception:  # noqa: BLE001 - an older plugin: the rgb mode keeps its own scene
                self.shared_rgb = False
            mi.set_variant(prev)
            if self.shared_rgb and "rgb" in self.variant_of:
                self.variant_of["rgb"] = self.variant_of["polar"]
        self.freeze = hasattr(dr, "freeze") if freeze == "auto" else freeze == "on"
        self.preloading: list[list[str]] = []  # [scan, variant, mode] of --preload loads not done yet (main)
        # environment maps a view may ask for by name (file stem): <pack>/envmaps unless --envmaps says otherwise
        folder = Path(envmap_dir) if envmap_dir else next((p / "envmaps" for p in self.packs if (p / "envmaps").is_dir()),
                                                          self.pack / "envmaps")
        self.envmaps = {f.stem: f for f in sorted(folder.glob("*")) if f.suffix.lower() in (".exr", ".hdr")} \
            if folder.is_dir() else {}
        self.env_cache: dict[str, np.ndarray] = {}
        self.sky_gain: dict[str, float] = {}
        self.sun_deg = float(sun_deg)
        self.default_sky, self.default_sky_rotate = default_sky, float(default_sky_rotate)  # see sky_for
        self.fill_gain, self.default_depth = float(fill_gain), int(default_depth)  # the simulator's own scenes, see own_scene
        self.alpha_power = float(alpha_power)
        self.lamp_power = lamp_power  # "blender": the simulator's own scenes light at their Blender watts
        self.freeze_spp = int(freeze_spp)
        # the Cycles backend (cycles_backend.py): one Blender process, for the last scene asked for. "share": it and the
        # Mitsuba scenes stay on the GPU together, each freed for the other when the GPU runs out of memory;
        # "exclusive": asking for one frees the other at once
        self.cycles_gpu, self.cycles_device = cycles_gpu, cycles_device
        self.cycles = None  # (scan, CyclesWorker)
        for scan in self.meta:
            synthesize_variants(self.meta[scan], (self.scene_dir(scan) / "perturbation_pool.json").is_file(),
                                self.has_nocaustics)
            self.register_sky(scan)

    blend_pack: Path | None = None
    blend_files: dict = {}  # id -> .blend offered in the viewer's scene list (--blend-dir / --blend-tsv), converted when chosen

    def register_body(self, name: str, descriptor: dict) -> dict:
        """A body model views may place (bodies.py): its links' meshes are written once, by the descriptor's hash."""
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", str(name)):
            raise ValueError("a body model's name is 1..64 letters, digits, '_', '.', '-'")
        links = dict(descriptor.get("links") or {})
        if not links or len(links) > 256 or sum(len(v) for v in links.values()) > 2048:
            raise ValueError("a body model has 1..256 links and at most 2048 primitives")
        model = body_models.build_model(str(name), {"links": links})
        self.body_models[str(name)] = model
        return {"model": model["name"], "key": model["key"], "links": sorted(model["links"])}

    def register_scene(self, pack: Path, scan: str) -> None:
        """Serve a scene that appeared after the start (one just converted from its .blend)."""
        if pack not in self.packs:
            self.packs.append(pack)
        self.meta[scan] = json.loads((pack / "scenes" / scan / "scene.json").read_text())
        self.pack_of[scan] = pack
        self.plans = {k: v for k, v in self.plans.items() if k[0] != scan}
        synthesize_variants(self.meta[scan], (pack / "scenes" / scan / "perturbation_pool.json").is_file(), self.has_nocaustics)
        self.register_sky(scan)

    def scene_freeze_spp(self, scan: str) -> int:
        """The samples one recorded pass holds for ``scan``: the server's --freeze-spp, 16 at most for a scene of over
        FREEZE_SPP_HEAVY_TRIS triangles. A pass of 64 samples is a wavefront of four times the paths: PH66 (30 M triangles)
        rendered with 29.8 of the GPU's 32.6 GB in use, a cafe of 4 M with 19.9."""
        tris = ((self.meta.get(scan) or {}).get("converter") or {}).get("report", {}).get("triangles") or 0
        if self.freeze_spp > 16 and tris > FREEZE_SPP_HEAVY_TRIS:
            print(f"[serve] {scan}: {tris / 1e6:.1f} M triangles, passes of 16 samples instead of {self.freeze_spp}", flush=True)
            return 16
        return self.freeze_spp

    def lighting_roles(self, scan: str) -> tuple[dict, dict]:
        """(light id -> role, light id -> note) of a scene's lights (lighting.classify), from its base.xml, kept per scan."""
        from . import lighting as lighting_mod
        cache = self.__dict__.setdefault("_lighting_roles", {})
        if scan not in cache:
            text = (self.scene_dir(scan) / "base.xml").read_text()
            notes = lighting_mod.emitter_notes(text)
            cache[scan] = (lighting_mod.classify(notes, light_groups(text)), notes)
        return cache[scan]

    def lighting(self, scan: str, scenario) -> dict:
        """A lighting scenario resolved for ``scan`` (lighting.resolve): per-light factors, daylight, what was chosen."""
        from . import lighting as lighting_mod
        roles, notes = self.lighting_roles(scan)
        out = lighting_mod.resolve(scenario, roles, notes)
        out["roles"] = lighting_mod.summary(roles)
        return out

    def blend_list(self) -> list[dict]:
        """Every .blend the viewer may pick: id, file, and whether its scene is already served."""
        out = {sid: {"id": sid, "path": str(path), "ready": sid in self.meta} for sid, path in self.blend_files.items()}
        for scan, meta in self.meta.items():  # served ones, whatever their pack, with their source file
            if meta.get("blend", {}).get("linked") or meta.get("converter"):
                out.setdefault(scan, {"id": scan, "path": (meta.get("converter") or {}).get("source") or meta["blend"]["file"], "ready": True})
        return sorted(out.values(), key=lambda b: b["id"])

    def open_blend(self, sid_or_path: str) -> str:
        """Convert (once) and serve a .blend by listed id or file path; returns the scene id."""
        from . import blend_scenes
        if sid_or_path in self.blend_files:
            sid, blend = sid_or_path, Path(self.blend_files[sid_or_path])
        elif sid_or_path in self.meta and not Path(sid_or_path).suffix:
            # a scene already served (converted beside the library, e.g. tools/blend_to_pack.py --scene-id ...): as it is
            return sid_or_path
        else:
            sid, blend = blend_scenes.parse_spec(sid_or_path)
        # one conversion of a scene at a time: a second request (a client that gave up waiting and asked again) waits for
        # the first and takes its result, instead of starting over beside it and moving its files away mid-way
        with self.__dict__.setdefault("_blend_locks_lock", threading.Lock()):
            lock = self.__dict__.setdefault("_blend_locks", {}).setdefault(sid, threading.Lock())
        with lock, ACTIVITY.doing(f"converting {sid} in Blender"):
            blend_scenes.ensure(self.blend_pack, sid, blend, moved=getattr(self, "blend_moves", {}),
                               any_converter=True)   # a converter edit alone does not reconvert a served scene (stale() lists them)
        self.register_scene(self.blend_pack, sid)  # also when it was converted again: its scene.json is read anew
        return sid

    def register_sky(self, scan: str) -> None:
        """The world a scene converted from its .blend carries (scene.json "sky": the Blender world rendered as an equirectangular
        EXR, strength included) as an environment map named ``<scan>:sky``."""
        sky = self.meta[scan].get("sky")
        if sky and (self.scene_dir(scan) / sky["file"]).is_file():
            self.envmaps[f"{scan}:sky"] = self.scene_dir(scan) / sky["file"]

    def scene_dir(self, scan: str) -> Path:
        return self.pack_of.get(scan, self.pack) / "scenes" / scan

    def blend_of(self, scan: str) -> tuple[Path, tuple] | None:
        """(the scene's .blend, its origin offset) when scene.json carries one (tools/attach_blend.py), else None."""
        blend = self.meta[scan].get("blend")
        if not blend:
            return None
        path = self.scene_dir(scan) / blend["file"]
        try:
            if not path.is_file():
                return None
        except OSError:   # a working copy another user made (a peer converting as root: /root/.cache/...) is not ours to read
            return None
        if blend.get("origin"):   # a working copy (blend_paths): Cycles needs where the original is, for its relative paths
            return path, tuple(blend["origin_offset"]), {"origin": blend["origin"], "moves": blend.get("moves")}
        return path, tuple(blend["origin_offset"])

    def cycles_worker(self, scan: str):
        """The Blender process of a scene's .blend, started when needed (the one of another scene is closed first)."""
        from . import cycles_backend
        if self.cycles is not None and self.cycles[0] == scan and self.cycles[1].alive():
            return self.cycles[1]
        self.free_cycles()
        blend = self.blend_of(scan)
        if blend is None:
            raise ValueError(f"{scan} has no .blend (tools/attach_blend.py)")
        # the host's memory too: Blender holding a large .blend (PH56: 14.8 GB) beside a resident Mitsuba scene (11 GB) took
        # the machine to 96 %, the kernel ended Blender and the memory guard the server
        if self.cycles_gpu == "exclusive" or SWITCH_NEED.must_free_other("cycles", scan):
            self.free_mitsuba()
        SWITCH_NEED.begin("cycles", scan)
        def stage(name: str) -> None:   # the .blend is open; Cycles prepares its GPU kernels for this scene's features
            ACTIVITY.rename(f"preparing Cycles kernels for {scan}")
        with ACTIVITY.doing(f"loading {scan} in Blender"):
            try:
                worker = cycles_backend.CyclesWorker(blend[0], blend[1], self.cycles_device, on_stage=stage,
                                                     paths=blend[2] if len(blend) > 2 else None)
            except cycles_backend.CyclesError as exc:
                if not cycles_backend.is_oom(exc):
                    raise
                self.free_mitsuba()  # the GPU is full: hand the Mitsuba scenes' memory back and try again
                ACTIVITY.rename(f"loading {scan} in Blender")
                worker = cycles_backend.CyclesWorker(blend[0], blend[1], self.cycles_device, on_stage=stage,
                                                     paths=blend[2] if len(blend) > 2 else None)
        self.cycles = (scan, worker)
        SWITCH_NEED.done("cycles", scan)
        print(f"[cycles] {scan}: {blend[0].name} ready in {worker.load_s:.0f}s (GPU kernels {worker.info.get('warm_s')}s) {worker.info}", flush=True)
        return worker

    def free_cycles(self) -> bool:
        """Stop the Blender process (its GPU memory goes back); True when there was one."""
        if self.cycles is None:
            return False
        scan, worker = self.cycles
        self.cycles = None
        worker.close()
        print(f"[cycles] {scan} freed", flush=True)
        return True

    def free_mitsuba(self) -> bool:
        """Drop every resident Mitsuba scene and Dr.Jit's cached GPU buffers (main thread; from elsewhere it queues)."""
        if threading.current_thread() is not threading.main_thread():
            return self.executor.submit(self.free_mitsuba).result()
        had = bool(self.cache)
        while self.cache:   # each let go as an eviction does (its recordings close over it: _evict)
            self._evict(self.cache.popitem(last=False)[1])
        gc.collect()
        self.dr.flush_malloc_cache()
        if had:
            print("[mitsuba] resident scenes freed", flush=True)
        return had

    def refresh_physics(self, scan: str) -> dict:
        """Decisions set by hand changed (the viewer's 고정 / 밂 / 움직임: physics_overrides.json): find the movable objects
        and merge again now (merge_if_needed), and drop the loaded scene when that changed its files (the next view
        loads it again, the objects to push kept apart as the new decisions say)."""
        if scan not in self.meta:
            raise ValueError(f"unknown scan {scan!r}")
        with self.merge_lock:
            self.merge_checked.discard(scan)
        changed = bool(self.merge_if_needed(scan))
        if changed:
            self.drop_scene(scan)
        return {"changed": changed}

    def drop_scene(self, scan: str) -> bool:
        """The resident scenes of ``scan`` dropped (main thread; from elsewhere it queues)."""
        if threading.current_thread() is not threading.main_thread():
            return self.executor.submit(self.drop_scene, scan).result()
        keys = [k for k in self.cache if k[0] == scan]
        if keys:
            self.executor.flush()
        for k in keys:   # as an eviction: its recordings close over it, so dropping the cache's entry frees nothing
            self._evict(self.cache.pop(k))
        self.last_solid = None
        gc.collect()
        self.dr.flush_malloc_cache()
        if keys:
            print(f"[mitsuba] {scan} dropped: its files changed", flush=True)
        return bool(keys)

    def merge_if_needed(self, scan: str) -> bool:
        """The first time a scene is opened in this process: its static meshes of one material merged into one
        (tools/merge_meshes.py --if-needed, a subprocess: its Mitsuba runs scalar_rgb, which must not switch this
        process's variant), then its scene.json read again. Thousands of shapes in a scene file left the loaded meshes
        with registry ids in the thousands, and with a robot (instances) in the scene every frozen replay rebuilt call
        tables that long (REF_CS02: 4964 shapes -> 215, a replay 16.5 -> 8.6 ms, the load 0.8 -> 0.1 s). A scene already
        merged costs a text scan (~2 s with the interpreter's start); a failure serves the scene as it is.
        OPTICALNAV_SIM_MERGE=0 turns it off."""
        import subprocess
        import sys

        with self.merge_lock:
            if scan in self.merge_checked or os.environ.get("OPTICALNAV_SIM_MERGE", "1") == "0":
                return False
            self.merge_checked.add(scan)
            tools = Path(__file__).resolve().parents[1] / "tools"
            if not (tools / "merge_meshes.py").is_file() or scan not in self.pack_of:
                return False
            # a scene checked before (by any run of the server) whose files have not changed since: no check (the two
            # tools' interpreters and Mitsuba start took 8-10 s per scene and server start, "merging meshes" on the page)
            stamp = merge_stamp(Path(self.pack_of[scan]) / "scenes" / scan)
            if stamp is not None and MERGE_STAMPS.get(scan) == stamp:
                return False
            started = time.monotonic()
            changed = False
            # first which objects a robot could push (tools/physics_tag.py: physics.json), then the merge, which keeps
            # those apart as one body each (physics.keep: the reachable ones by default)
            for tool, what in (("physics_tag.py", "finding movable objects in"), ("merge_meshes.py", "merging meshes of")):
                if not (tools / tool).is_file():
                    continue
                with ACTIVITY.doing(f"{what} {scan}"):
                    try:
                        done = subprocess.run([sys.executable, str(tools / tool), "--pack", str(self.pack_of[scan]),
                                               "--scene", scan, "--if-needed"], capture_output=True, text=True, timeout=3600)
                    except subprocess.TimeoutExpired:
                        print(f"[merge] {scan}: {tool} gave no answer in an hour, served as it is", flush=True)
                        return changed
                said = (done.stdout or "").strip()
                if done.returncode:
                    print(f"[merge] {scan}: {tool} failed (exit {done.returncode}), served as it is: "
                          f"{(done.stderr or said)[-800:]}", flush=True)
                    return changed
                if "nothing to do" not in said:
                    changed = True
                    print(f"[merge] {said[-400:]}", flush=True)
            if changed and SCENEPACK and (tools / "scene_pack.py").is_file():
                # the merge wrote new meshes into base.xml: a pack written before it holds none of them (42 scenes of
                # blend-cache on 12-22: GYEONGGI14_03 read 277 of its 872 files one by one off the network share)
                with ACTIVITY.doing(f"packing {scan}"):
                    try:
                        done = subprocess.run([sys.executable, str(tools / "scene_pack.py"), "--pack", str(self.pack_of[scan]),
                                               "--scene", scan], capture_output=True, text=True, timeout=3600)
                        said = (done.stdout or done.stderr or "").strip()[-400:]
                        print(f"[pack] {said if not done.returncode else f'failed (exit {done.returncode}): {said}'}", flush=True)
                    except subprocess.TimeoutExpired:
                        print(f"[pack] {scan}: scene_pack.py gave no answer in an hour, its files load one by one", flush=True)
            if changed:
                self.reload_meta(scan)
                print(f"[merge] {scan} ready in {time.monotonic() - started:.0f} s", flush=True)
            stamp = merge_stamp(Path(self.pack_of[scan]) / "scenes" / scan)   # after the tools: what they left
            if stamp is not None:
                MERGE_STAMPS.put(scan, stamp)
            return changed

    def object_shapes(self, scan: str) -> dict:
        """Physics object id -> the dyn_ shapes that draw it (physics.json's merge record, tools/merge_meshes.py), for the
        objects kept apart as bodies; read again when the file changes."""
        path = self.scene_dir(scan) / "physics.json"
        try:
            stamp = path.stat().st_mtime_ns
        except OSError:
            return {}
        cache = self.__dict__.setdefault("_object_shapes", {})
        if cache.get(scan, (None,))[0] != stamp:
            merge = (json.loads(path.read_text()).get("merge") or {}).get("objects") or {}
            cache[scan] = (stamp, {oid: [s for s in v.get("shapes", []) if s.startswith("dyn_")]
                                   for oid, v in merge.items() if v.get("kept")})
        return cache[scan][1]

    def reload_meta(self, scan: str) -> None:
        """Read a scene's scene.json again (after compact_on_start rewrote it); its plans go with the old one."""
        self.meta[scan] = json.loads((self.scene_dir(scan) / "scene.json").read_text())
        synthesize_variants(self.meta[scan], (self.scene_dir(scan) / "perturbation_pool.json").is_file(),
                            self.has_nocaustics)
        self.plans = {k: v for k, v in self.plans.items() if k[0] != scan}
    def pool(self, scan: str) -> dict | None:
        """The scene's perturbation pool (scenes/<scan>/perturbation_pool.json), if built."""
        path = self.scene_dir(scan) / "perturbation_pool.json"
        return json.loads(path.read_text()) if path.is_file() else None

    def own_scene(self, scan: str, variant: str = "base") -> bool:
        """A scene staged without a render (``staged_without_render_v1``): the simulator's own, with no dataset
        frames to match, so its look defaults (sky, fill, depth) may differ from the dataset's."""
        variants = self.meta[scan]["variants"]
        entry = variants.get(variant, {})
        if entry.get("synthetic"):  # "perturbed", "active_polar": the viewer's flash and mirrors on the base scene file
            entry = variants.get("base", {})
        return entry.get("protocol") in OWN_PROTOCOLS

    def direct_scene(self, scan: str) -> bool:
        """A scene converted straight from its .blend (tools/blend_to_pack.py): its alpha is already Blender's roughness
        squared, so ``--alpha-power`` is not applied again."""
        return self.meta[scan]["variants"].get("base", {}).get("protocol") == "blend_direct_v1"

    def sky_for(self, scan: str, variant: str) -> tuple[str, float, float] | None:
        """(map, gain, rotation) of the default sky for a view that asks for the scene's own environment, or None.

        A scene staged without a render (the simulator's own scenes, ``staged_without_render_v1``) has only a
        flat constant sky (radiance 0.55 0.57 0.60): no sun, no gradient, no horizon, so light through a window
        has no direction and no shadow. They get ``--default-sky`` instead, an HDR sky with its sun (spread over
        --sun-deg), scaled so its mean radiance equals the constant's (the interior lights were set against it,
        so the exterior stays as bright overall). The dataset's scenes keep their own sky: their frames are
        compared with the stored ones."""
        sky = self.meta[scan].get("sky")
        if sky and f"{scan}:sky" in self.envmaps and self.direct_scene(scan):
            return f"{scan}:sky", float(sky.get("gain", 1.0)), float(sky.get("rotation_deg", 0.0))  # its own world, as Blender has it
        if not self.default_sky or self.default_sky not in self.envmaps:
            return None
        if not self.own_scene(scan, variant):
            return None
        if self.default_sky not in self.sky_gain:
            data = self.env_image(self.default_sky)
            rows = np.cos(np.linspace(np.pi / 2, -np.pi / 2, data.shape[0], dtype=np.float32))[:, None]  # solid angle
            mean = float(((data @ stokes.LUMA) * rows).sum() / (rows.sum() * data.shape[1]))
            self.sky_gain[self.default_sky] = float(np.mean(SCENE_SKY)) / max(mean, 1e-6)
        return self.default_sky, self.sky_gain[self.default_sky], self.default_sky_rotate

    def env_image(self, name: str) -> np.ndarray:
        """An environment map of the --envmaps directory at ENV_RES (loaded once)."""
        if name not in self.env_cache:
            self.env_cache[name] = env_data(self.mi, self.envmaps[name], sun_deg=self.sun_deg)
        return self.env_cache[name]

    def _has_plugin(self, spec: dict) -> bool:
        try:
            self.mi.load_dict(spec)
            return True
        except Exception:  # noqa: BLE001 - absent plugin raises a variant-specific error type
            return False

    def variants(self, scan: str) -> list[str]:
        return [name for name, v in self.meta[scan]["variants"].items()
                if self.has_nocaustics or not v.get("flash_xml")]

    def scene_mode(self, mode: str) -> str:
        """The mode whose resident scene renders ``mode``: the rgb mode on the polarized scene when shared_rgb."""
        return "polar" if mode == "rgb" and self.shared_rgb else mode

    def _on_main(self, mode: str, fn, *args):
        def job():
            if self.mi.variant() != self.variant_of[mode]:
                self.mi.set_variant(self.variant_of[mode])
            return fn(*args)
        return self.executor.submit(job).result()

    def preload(self, scan: str, variant: str, mode: str = "polar") -> float:
        mode = self.scene_mode(mode)
        return self._on_main(mode, lambda: self._resident(self.plan(scan, variant, mode)[0], variant).load_s)

    def plan(self, scan: str, variant: str, mode: str) -> tuple[tuple, tuple[str, ...], bool, frozenset]:
        """(resident scene key, passes, flash follows the camera, hidden shape ids) for one variant.

        One resident scene per scan hosts every variant it can: the active variant's scene (the one with
        a flash; needs path_nocaustics) or else perturbed's. A variant whose scene file is the host's minus
        some shapes renders on the host with those shapes hidden: base is perturbed without its mirror and
        glass cubes, perturbed is the active scene without its flash. On an active host the "passive" pass
        ignores the flash, and a two-pass active variant adds a "flash" pass. Switching among them edits
        memory and loads nothing; each pass records its freeze once per spp and size."""
        key = (scan, variant, mode)
        if key in self.plans:
            return self.plans[key]
        self.merge_if_needed(scan)   # before anything reads the scene's files (the variants' shapes, its scene.json)
        variants = self.meta[scan]["variants"]
        spec = variants[variant]
        if spec.get("flash_xml") and not self.has_nocaustics:
            raise ValueError(f"variant {variant!r} needs the path_nocaustics integrator, absent from this Mitsuba build")
        lit_name = next((name for name, v in variants.items() if v.get("flash")), None)
        usable = lit_name is not None and (self.has_nocaustics or not variants[lit_name].get("flash_xml"))
        host_name = lit_name if usable else "perturbed" if "perturbed" in variants else None
        hidden = self._hidden(scan, variant, host_name) if host_name is not None else None
        if hidden is not None:
            host = variants[host_name]
            rkey = (scan, host["xml"], host.get("flash_xml"), mode)
            # an old one-pass active scene is rendered as the current protocol too (upgrade_flash_text): two passes
            two_pass = bool(host.get("flash_xml")) or (self.has_nocaustics and bool(host.get("flash")))
            if two_pass:  # the passive pass leaves the camera-assist shapes out by itself; never hide them
                hidden = tuple(s for s in hidden if not s.startswith(ASSIST_PREFIX))
            # Two-pass: "passive" ignores the flash (it sits at the camera when the light is on) and "flash"
            # adds it. One pass: the scene's own integrator for all variants, the flash and its polarizer
            # shrunk to nothing while the light is off, so on and off share one freeze recording.
            if variant == host_name and host.get("flash"):
                plan = (rkey, ("passive", "flash") if two_pass else ("own",), True, frozenset())
            else:
                plan = (rkey, ("passive",) if two_pass else ("own",), False, frozenset(hidden))
        else:
            plan = ((scan, spec["xml"], None, mode), ("own",), bool(spec.get("flash")), frozenset())
        self.plans[key] = plan
        return plan

    def _hidden(self, scan: str, variant: str, host_name: str) -> tuple[str, ...] | None:
        """Shape ids to hide on the host's scene to get this variant's, or None when it is not the host's
        scene minus some shapes (see plan)."""
        variants = self.meta[scan]["variants"]
        spec, host = variants[variant], variants[host_name]
        if variant == host_name:
            return ()
        if spec.get("flash"):
            return None
        if spec["xml"] == host["xml"]:  # two-pass: the active variant's passive scene file
            return ()
        base = self.scene_dir(scan)
        return extra_shapes((base / host["xml"]).read_text(), (base / spec["xml"]).read_text())

    def served(self) -> list[tuple[tuple, Resident, tuple]]:
        """((scan, variant, mode), resident scene, passes) for every variant a resident scene renders."""
        cache, plans = dict(self.cache), list(self.plans.items())
        out = []
        for key, plan in plans:
            rkey = plan[0]
            if rkey not in cache:   # the scene loaded with a robot's bodies (rkey + the bodies) serves its views as well
                rkey = next((k for k in reversed(cache) if k[:4] == rkey and len(k) > 4), None)
            if rkey is not None:
                out.append((key, cache[rkey], plan[1]))
        return out

    @staticmethod
    def recorded(resident: Resident, passes: tuple) -> list:
        """[spp, width, height] of the single-view freeze recordings that cover every pass."""
        keys = [f for f in list(resident.frozen) if f[0] != "batch"]
        run = ("active",) if tuple(passes) == ("passive", "flash") else tuple(passes)
        return sorted(list(s) for s in {f[:3] for f in keys} if all(any(f[:4] == s + (p,) for f in keys) for p in run))

    def _resident(self, rkey: tuple, variant: str) -> Resident:
        if rkey in self.cache:
            self.cache.move_to_end(rkey)
            return self.cache[rkey]
        scan, xml, flash_xml, mode, *with_bodies = rkey
        held = last_abort()
        if held and held.get("scan") == scan:
            left = int(ABORT_HOLD_S - (time.time() - float(held["time"])))
            raise RuntimeError(f"메모리 부족으로 로드 실패: {scan} 로드 중 메모리가 {100 * held['used']:.0f}% "
                               f"({held['total_gb']} GB 중)를 넘어 렌더 서버를 내렸습니다. {left // 60}분 {left % 60}초 뒤 다시 "
                               f"시도할 수 있습니다 (더 작은 씬이나 다른 씬은 바로 됩니다)")
        LOADING["scan"] = scan
        if self.cycles is not None and (self.cycles_gpu == "exclusive" or SWITCH_NEED.must_free_other("mitsuba", scan)):
            self.free_cycles()
        SWITCH_NEED.begin("mitsuba", scan)   # done after its first recordings (Resident._absorb)   # (the host's memory as well as the GPU's: see cycles_worker)
        while len(self.cache) >= self.max_resident:
            self.executor.flush()   # a frame in flight holds the scene that is about to go
            self._evict(self.cache.popitem(last=False)[1])
            # Dr.Jit keeps freed GPU buffers in its allocation cache; hand them back before the next scene
            # loads, or the old scene's memory and the new one's add up (28 of 32.6 GB on Device 1 while a
            # variant switch loaded, with another process holding 8.8 GB) and freeze recordings fail
            self.dr.flush_malloc_cache()
            trim_host_memory()
        # what decides the peak memory: is the old scene gone now, before the new one is read?
        if self.__dict__.get("_evicted"):
            gc.collect()
            for name, gone in self._evicted:
                print(f"[evict] {name} before the next load: {'freed' if gone() is None else 'STILL REFERENCED'}", flush=True)
                if gone() is not None:
                    for line in _holders(gone()):
                        print(f"[evict]   {line}", flush=True)
        base = self.scene_dir(scan)  # XML asset paths are relative to this directory
        # the flash of the active variant this scene file carries (or, two-pass, takes from flash_xml)
        flash = next((v["flash"] for v in self.meta[scan]["variants"].values()
                      if v.get("flash") and v["xml"] == xml and v.get("flash_xml") == flash_xml), None)
        hideable = set()  # shapes some variant on this scene leaves out (plans also feed /v1/status)
        for other in self.variants(scan):
            with contextlib.suppress(Exception):
                plan = self.plan(scan, other, mode)
                if plan[0] == rkey:
                    hideable |= plan[3]
        with ACTIVITY.doing(f"loading {scan} {variant}"):
            own = self.own_scene(scan, variant)
            loaded = self._load_resident(
                self.mi, base / xml, mode, flash=flash, freeze=self.freeze,
                flash_xml=base / flash_xml if flash_xml else None, hideable=hideable,
                envs=self.env_image, freeze_spp=self.scene_freeze_spp(scan), nir=self.has_rgb2nir,
                pool=self.pool(scan), upgrade_flash=self.has_nocaustics,
                hidden=((HIDDEN_LIGHT_PREFIX if self.direct_scene(scan) else FILL_PREFIX)
                        if getattr(self, "has_hidden", False) else ""),
                fill_gain=self.fill_gain if own else 1.0,
                blender_power=self.lamp_power == "blender" and own,
                alpha_power=self.alpha_power if own and not self.direct_scene(scan) else 1.0,
                watt_gain=math.pi if self.direct_scene(scan) else 1.0,
                lamp_parts=not self.direct_scene(scan),
                bodies=body_models.scene_xml(self.body_models, [(b, name) for b, name, _ in with_bodies[0]])
                if with_bodies else "",
                objects=self.object_shapes(scan) if with_bodies and OBJECT_INSTANCES else None)   # pushed: instances
        loaded.switch_scan = scan
        loaded.scene_dir, loaded.scene_xml = base, xml   # the Solid preview's object filters read the scene's parts
        self.cache[rkey] = loaded
        if self.on_scene_loaded is not None:
            with contextlib.suppress(Exception):   # a record that fails must not fail the load
                self.on_scene_loaded(rkey[0], None)
        # the scenes let go before this load: freed by now? (the GPU loop's last job keeps one until the next is done)
        gc.collect()
        for name, gone in self.__dict__.pop("_evicted", []):
            print(f"[evict] {name} after the next load: {'freed' if gone() is None else 'STILL REFERENCED'} "
                  f"(server {host_rss_gb():.1f} GB)", flush=True)
        self.dr.flush_malloc_cache()
        trim_host_memory()
        return loaded

    def _evict(self, old: "Resident") -> None:
        """Let a scene taken out of the cache go, really. Its frozen renders close over it (the recordings' lambdas
        call its render_passes) through Dr.Jit's C++ objects, a cycle the collector does not see, and the server's last
        Solid frame holds its raster scene: an evicted outdoor scene (47 M triangles) stayed in memory while the next
        one loaded, 19 GB on a 23 GB machine, swapping until nothing answered. Its recordings, sensors and raster
        scene are dropped here; the log says whether it was freed."""
        import weakref

        before = host_rss_gb()
        if getattr(self, "last_solid", None) is not None and self.last_solid is getattr(old, "_raster", None):
            self.last_solid = None
        for name in ("frozen", "_lidar_frozen"):   # their recordings and static caches (which hold the scene's arrays)
            for f in list(getattr(old, name, {}).values()):
                with contextlib.suppress(Exception):
                    f.frozen.clear()
        for name in ("frozen", "frozen_args", "dual_sensors", "batch_sensors", "dual_pose", "_lidar_frozen"):
            with contextlib.suppress(Exception):
                getattr(old, name).clear()
        for name in ("_touch", "_raster"):
            if hasattr(old, name):
                setattr(old, name, None)
        # any other frozen function it keeps (their lambdas close over it): dropped too
        for name, value in list(vars(old).items()):
            if type(value).__name__ == "FrozenFunction":
                setattr(old, name, None)
            elif isinstance(value, dict) and any(type(v).__name__ == "FrozenFunction" for v in list(value.values())[:8]):
                value.clear()
        with contextlib.suppress(Exception):
            EMITTER_PLACES.pop(id(old.scene), None)
            EMITTER_POWER.pop(id(old.scene), None)
        gone = weakref.ref(old)
        name = getattr(old, "name", "?")
        self.__dict__.setdefault("_evicted", []).append((name, gone))
        del old
        gc.collect()
        self.dr.flush_malloc_cache()
        trim_host_memory()
        # no verdict here: the caller still holds the argument. "before the next load" (_resident) says whether it went
        print(f"[evict] {name}: let go, host memory {before:.1f} -> {host_rss_gb():.1f} GB", flush=True)

    def _load_resident(self, *args, **kwargs) -> Resident:
        """Resident(...), but a load that runs the GPU out of memory while the Blender process holds some gives that back
        and tries once more."""
        try:
            return Resident(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - Dr.Jit raises RuntimeError("... out of memory ...")
            from . import cycles_backend
            if self.cycles is None or not cycles_backend.is_oom(exc):
                raise
            self.free_cycles()
            gc.collect()
            self.dr.flush_malloc_cache()
            return Resident(*args, **kwargs)

    def _denoise(self, mode: str, img: np.ndarray, guide: tuple | None = None, upscale: bool = False,
                 gain: float | None = None, keep: bool = True) -> np.ndarray:
        """OptiX AI denoiser on one non-negative HxWx3 radiance image (runs on the mode's worker), lone fireflies
        brought down to their neighbours first (despeckle): the denoiser keeps an isolated bright pixel as a feature.
        ``guide``: (albedo HxWx3, world normals HxWx3, camera-to-world 4x4) of the view (Resident.guide_images).
        ``upscale``: OptiX's 2x upscaling model (2H x 2W out; Mitsuba with mitsuba/mitsuba_optix_upscale_denoiser.patch).
        ``gain``: the dots' light given back (dot_gain); None: this picture's own.
        ``keep``: lamps and bright pixels keep the input (keep_mask); False: the caller does it (_denoise_stokes)."""
        mi = self.mi
        raw = np.clip(np.nan_to_num(img), 0.0, None)
        img = despeckle(raw)
        img = img * np.float32(dot_gain([(raw, img)]) if gain is None else gain)
        h, w = img.shape[:2]
        noisy = mi.TensorXf(np.ascontiguousarray(np.clip(np.nan_to_num(img), 0.0, None), dtype=np.float32))
        if upscale:
            key = (mode, w, h, "upscale")
            if key not in self.denoisers:
                try:
                    self.denoisers[key] = mi.OptixDenoiser(input_size=mi.ScalarVector2u(w, h), upscale=True)
                except TypeError as exc:
                    raise ValueError("this Mitsuba build has no upscaling denoiser "
                                     "(mitsuba/mitsuba_optix_upscale_denoiser.patch, build b12)") from exc
            return np.array(self.denoisers[key](noisy))[:, :, :3]
        if guide is None:
            key = (mode, w, h)
            if key not in self.denoisers:
                self.denoisers[key] = mi.OptixDenoiser(input_size=mi.ScalarVector2u(w, h))
            return np.array(self.denoisers[key](noisy))[:, :, :3]
        albedo, normals, c2w, *lamps = guide
        key = (mode, w, h, "guides")
        if key not in self.denoisers:
            self.denoisers[key] = mi.OptixDenoiser(input_size=mi.ScalarVector2u(w, h), albedo=True, normals=True)
        m = np.asarray(c2w, np.float64)
        eye, fwd, up = m[:3, 3], -m[:3, 2], m[:3, 1]
        # the normals into the frame of a Mitsuba camera at this pose (what the denoiser expects of to_sensor)
        to_sensor = mi.ScalarTransform4f().look_at(origin=eye.tolist(), target=(eye + fwd).tolist(), up=up.tolist()).inverse()
        out = self.denoisers[key](noisy, albedo=mi.TensorXf(np.ascontiguousarray(albedo, np.float32)),
                                  normals=mi.TensorXf(np.ascontiguousarray(normals, np.float32)), to_sensor=to_sensor)
        out = np.array(out)[:, :, :3]
        if KEEP_LAMPS and keep:
            out = np.where(keep_mask(img, lamps[0] if lamps else None)[..., None], img, out)
        return out

    def _denoise_gpu(self, img, guide: tuple, c2w, bands: str):
        """_denoise of an RGBN view still on the GPU: ``img`` an H x W x 4 tensor (R, G, B, near-infrared), ``guide``
        Resident.guide_images' arrays. Returns {band: H x W x 3 tensor} (0 visible, 1 near-infrared) for ``bands``; the
        fireflies are brought down as ``despeckle`` does, each band by its own brightness."""
        import drjit as dr
        mi = self.mi
        h, w = int(img.shape[0]), int(img.shape[1])
        wanted = {"rgb": (0,), "nir": (1,)}.get(bands, (0, 1))
        fkey = (w, h, wanted, len(guide) > 2)
        frozen = self.__dict__.setdefault("_despeckle_frozen", {})
        if fkey not in frozen:
            def prepare(flat, nir_albedo, ratio=4.0):
                i = dr.arange(mi.UInt32, w * h)
                y, x = mi.Int32(i // w), mi.Int32(i % w)
                out = []
                for band in wanted:
                    c = [dr.gather(mi.Float, flat, i * 4 + k) for k in ((0, 1, 2) if band == 0 else (3,))]
                    c = [dr.clip(dr.select(dr.isnan(v), 0.0, v), 0.0, float(np.finfo(np.float32).max)) for v in c]   # np.nan_to_num
                    lum = sum(c[1:], c[0]) / len(c)
                    dr.eval(lum, *c)
                    near = dr.zeros(mi.Float, w * h)
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if dy or dx:
                                at = dr.clip(y + dy, 0, h - 1) * w + dr.clip(x + dx, 0, w - 1)
                                near = dr.maximum(near, dr.gather(mi.Float, lum, mi.UInt32(at)))
                    scale = dr.select(lum > ratio * near + 1e-6, near / dr.maximum(lum, 1e-12), 1.0)
                    scale = scale * dot_gain_gpu(mi, [(lum, scale)])
                    flat3 = dr.zeros(mi.Float, 3 * w * h)
                    for k in range(3):
                        dr.scatter(flat3, c[k % len(c)] * scale, i * 3 + k)
                    out.append(flat3)
                grey = dr.zeros(mi.Float, 3 * w * h)
                if nir_albedo is not None:
                    for k in range(3):
                        dr.scatter(grey, nir_albedo, i * 3 + k)
                return out, grey
            frozen[fkey] = static_cache(dr.freeze(prepare, backend=dr.JitBackend.CUDA, auto_opaque=False))
        flats, grey = frozen[fkey](img.array, guide[2] if len(guide) > 2 else None)
        clean = Renderer._optix_guided(self, w, h, guide[1], c2w)
        return {band: keep_lamps_gpu(mi, [flat], [clean(flat, grey if band == 1 and len(guide) > 2 else guide[0])],
                                     getattr(guide, "lamps", None))[0] for band, flat in zip(wanted, flats)}

    def _optix_guided(self, w: int, h: int, normals, c2w):
        """The guided OptiX denoiser of this size as a call (flat H W 3 image, its flat albedo) -> H x W x 3 tensor, all on the GPU."""
        mi = self.mi
        key = ("rgb", w, h, "guides")
        if key not in self.denoisers:
            self.denoisers[key] = mi.OptixDenoiser(input_size=mi.ScalarVector2u(w, h), albedo=True, normals=True)
        m = np.asarray(c2w, np.float64)
        eye, fwd, up = m[:3, 3], -m[:3, 2], m[:3, 1]
        to_sensor = mi.ScalarTransform4f().look_at(origin=eye.tolist(), target=(eye + fwd).tolist(), up=up.tolist()).inverse()
        shape = (h, w, 3)
        n = mi.TensorXf(normals, shape)
        return lambda flat, albedo: self.denoisers[key](mi.TensorXf(flat, shape), to_sensor=to_sensor, normals=n, albedo=mi.TensorXf(albedo, shape))

    def _denoise_gpu_stokes(self, img, guide: tuple, c2w, bands: str, half: bool = False):
        """_denoise_stokes of an RGBN view still on the GPU: ``img`` the Stokes film (H x W x 19 or 20). Returns (a flat GPU array, what
        makes {0: H x W x 12 (S0..S3 as R, G, B), 1: H x W x 4 (near-infrared S0..S3)} of it once read back, for ``bands``).
        ``half``: rounded to float16 on the GPU, the reply's type: 15 ms of NumPy at 512 x 384."""
        import drjit as dr
        mi = self.mi
        h, w, channels = (int(v) for v in img.shape)
        off, n = {19: 3, 20: 4}[channels], w * h
        wanted = {"rgb": (0,), "nir": (1,)}.get(bands, (0, 1))
        lanes = {0: (0, 1, 2), 1: (3,)}
        fkey = (w, h, channels, wanted, len(guide) > 2, bool(half))
        frozen = self.__dict__.setdefault("_stokes_frozen", {})
        if fkey not in frozen:
            signs = ((1, 1.0), (1, -1.0), (2, 1.0), (2, -1.0))     # polarizers at 0, 90, 45, 135 degrees: (S0 +- S1) / 2, (S0 +- S2) / 2

            def prepare(flat, nir_albedo, ratio=4.0):
                i = dr.arange(mi.UInt32, n)
                y, x = mi.Int32(i // w), mi.Int32(i % w)
                film = lambda k, lane: dr.gather(mi.Float, flat, i * channels + (off + 4 * k + lane))
                seen = []
                for band in wanted:
                    s0 = [film(0, c) for c in lanes[band]]
                    for k, sign in signs:
                        c = [(a + sign * film(k, lane)) / 2 for a, lane in zip(s0, lanes[band])]
                        c = [dr.clip(dr.select(dr.isnan(v), 0.0, v), 0.0, float(np.finfo(np.float32).max)) for v in c]
                        seen.append((sum(c[1:], c[0]) / len(c), c))
                dr.eval(seen)
                out, scales = [], []
                for lum, c in seen:
                    near = dr.zeros(mi.Float, n)
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if dy or dx:
                                near = dr.maximum(near, dr.gather(mi.Float, lum, mi.UInt32(dr.clip(y + dy, 0, h - 1) * w + dr.clip(x + dx, 0, w - 1))))
                    scales.append(dr.select(lum > ratio * near + 1e-6, near / dr.maximum(lum, 1e-12), 1.0))
                gains = [dot_gain_gpu(mi, [(seen[j][0], scales[j]) for j in range(4 * b, 4 * b + 4)], looks=4) for b in range(len(wanted))]
                for j, (_, c) in enumerate(seen):
                    scale = scales[j] * gains[j // 4]
                    flat3 = dr.zeros(mi.Float, 3 * n)
                    for k in range(3):
                        dr.scatter(flat3, c[k % len(c)] * scale, i * 3 + k)
                    out.append(flat3)
                grey = dr.zeros(mi.Float, 3 * n)
                if nir_albedo is not None:
                    for k in range(3):
                        dr.scatter(grey, nir_albedo, i * 3 + k)
                return out, grey

            def combine(flat, *images):
                i = dr.arange(mi.UInt32, n)
                values = []
                for b, band in enumerate(wanted):
                    v = [[dr.gather(mi.Float, im, i * 3 + k) for k in range(3)] for im in images[4 * b:4 * b + 4]]
                    if band == 1:
                        v = [[sum(q * float(l) for q, l in zip(c, LUMA))] for c in v]
                    i0, i90, i45, i135 = v
                    values += [(a + b_ + c + d) / 2 for a, b_, c, d in zip(*v)] + [a - b_ for a, b_ in zip(i0, i90)] + [a - b_ for a, b_ in zip(i45, i135)]
                    values += [dr.gather(mi.Float, flat, i * channels + (off + 12 + lane)) for lane in lanes[band]]
                from drjit.cuda import Float16
                kind = Float16 if half else mi.Float
                out = dr.zeros(kind, len(values) * n)
                for k, q in enumerate(values):     # a plane after the other
                    dr.scatter(out, kind(q), i + k * n)
                return out
            freeze = lambda f: static_cache(dr.freeze(f, backend=dr.JitBackend.CUDA, auto_opaque=False))
            frozen[fkey] = freeze(prepare), freeze(combine)
        prepare, combine = frozen[fkey]
        flats, grey = prepare(img.array, guide[2] if len(guide) > 2 else None)
        lamps = getattr(guide, "lamps", None)   # the four angles keep the same pixels, chosen by S0 (their first two add up to it)
        clean = Renderer._optix_guided(self, w, h, guide[1], c2w)
        images = []
        for b, band in enumerate(wanted):
            four = flats[4 * b:4 * b + 4]
            out4 = [clean(flat, grey if band == 1 and len(guide) > 2 else guide[0]) for flat in four]
            images += [o.array for o in keep_lamps_gpu(mi, four, out4, lamps, four[0] + four[1])]
        out = combine(img.array, *images)
        dr.eval(out)
        sizes = [12 if band == 0 else 4 for band in wanted]

        def unpack(a: np.ndarray) -> dict:
            planes = a.reshape(-1, h, w)
            at, got = 0, {}
            for band, k in zip(wanted, sizes):
                got[band] = planes[at:at + k].transpose(1, 2, 0)
                at += k
            return got
        return out, unpack

    def _denoise_gpu_mosaic(self, img, guide: tuple, c2w, bands: str):
        """A mosaic film ("polar_paths": "mosaic": each pixel behind its own polarizer, in S0) denoised on the GPU: the pixels of each of the
        four angles are a picture of half the size, denoised as _denoise does with the guides of those pixels, and go back to their
        places. Returns (a flat GPU array, what makes {0: H x W x 3, 1: H x W x 1} of it once read back, for ``bands``)."""
        import drjit as dr
        mi = self.mi
        h, w, channels = (int(v) for v in img.shape)
        off, n, hw, hh = {19: 3, 20: 4}[channels], w * h, w // 2, h // 2
        wanted = {"rgb": (0,), "nir": (1,)}.get(bands, (0, 1))
        fkey = (w, h, channels, wanted, len(guide) > 2)
        frozen = self.__dict__.setdefault("_mosaic_frozen", {})
        if fkey not in frozen:
            def places():
                i = dr.arange(mi.UInt32, hw * hh)
                y, x = i // hw, i % hw
                return i, mi.Int32(y), mi.Int32(x), [(2 * y + (p >> 1)) * w + 2 * x + (p & 1) for p in range(4)]

            def three(i, values):
                out = dr.zeros(mi.Float, 3 * hw * hh)
                for k in range(3):
                    dr.scatter(out, values[k % len(values)], i * 3 + k)
                return out

            def prepare(flat, albedo, normals, nir_albedo, lamps, ratio=4.0):
                i, y, x, at = places()
                seen = []
                for p in range(4):
                    for band in wanted:
                        c = [dr.gather(mi.Float, flat, at[p] * channels + off + lane) for lane in ((0, 1, 2) if band == 0 else (3,))]
                        c = [dr.clip(dr.select(dr.isnan(v), 0.0, v), 0.0, float(np.finfo(np.float32).max)) for v in c]
                        seen.append((sum(c[1:], c[0]) / len(c), c))
                dr.eval(seen)
                images, scales = [], []
                for lum, _ in seen:
                    near = dr.zeros(mi.Float, hw * hh)
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if dy or dx:
                                near = dr.maximum(near, dr.gather(mi.Float, lum, mi.UInt32(dr.clip(y + dy, 0, hh - 1) * hw + dr.clip(x + dx, 0, hw - 1))))
                    scales.append(dr.select(lum > ratio * near + 1e-6, near / dr.maximum(lum, 1e-12), 1.0))
                bands_ = len(wanted)
                gains = [dot_gain_gpu(mi, [(seen[j][0], scales[j]) for j in range(b, 4 * bands_, bands_)]) for b in range(bands_)]
                for j, (_, c) in enumerate(seen):
                    images.append(three(i, [v * scales[j] * gains[j % bands_] for v in c]))
                pick = lambda a, p: three(i, [dr.gather(mi.Float, a, at[p] * 3 + k) for k in range(3)])
                greys = [three(i, [dr.gather(mi.Float, nir_albedo, at[p])]) if nir_albedo is not None else pick(albedo, p) for p in range(4)]
                seen_lamps = [dr.gather(mi.Float, lamps, at[p]) if lamps is not None else None for p in range(4)]
                return images, [pick(albedo, p) for p in range(4)], [pick(normals, p) for p in range(4)], greys, seen_lamps

            def combine(*images):
                i, _, _, at = places()
                out = dr.zeros(mi.Float, sum(3 if band == 0 else 1 for band in wanted) * n)
                for p in range(4):
                    plane = 0
                    for b, band in enumerate(wanted):
                        c = [dr.gather(mi.Float, images[p * len(wanted) + b], i * 3 + k) for k in range(3)]
                        for v in (c if band == 0 else [sum(q * float(l) for q, l in zip(c, LUMA))]):
                            dr.scatter(out, v, at[p] + plane * n)
                            plane += 1
                return out
            freeze = lambda f: static_cache(dr.freeze(f, backend=dr.JitBackend.CUDA, auto_opaque=False))
            frozen[fkey] = freeze(prepare), freeze(combine)
        prepare, combine = frozen[fkey]
        images, albedos, normals, greys, lamps = prepare(img.array, guide[0], guide[1], guide[2] if len(guide) > 2 else None, getattr(guide, "lamps", None))
        cleans = [Renderer._optix_guided(self, hw, hh, normals[p], c2w) for p in range(4)]
        got4 = [[cleans[p](images[p * len(wanted) + b], albedos[p] if band == 0 else greys[p]) for p in range(4)] for b, band in enumerate(wanted)]
        for b in range(len(wanted)):   # each angle's picture has its own pixels of a 2 x 2 block: S0 of the block is half the four's sum
            light = sum((images[q * len(wanted) + b] for q in range(1, 4)), images[b]) / 2
            got4[b] = [keep_lamps_gpu(mi, [images[p * len(wanted) + b]], [got4[b][p]], lamps[p], light)[0] for p in range(4)]
        done = [got4[b][p].array for p in range(4) for b in range(len(wanted))]
        out = combine(*done)
        dr.eval(out)

        def unpack(a: np.ndarray) -> dict:
            planes, at, got = a.reshape(-1, h, w), 0, {}
            for band in wanted:
                k = 3 if band == 0 else 1
                got[band] = np.ascontiguousarray(planes[at:at + k].transpose(1, 2, 0))
                at += k
            return got
        return out, unpack

    def _denoise_stokes(self, mode: str, s0, s1, s2, guide: tuple | None = None) -> tuple:
        """An intensity denoiser cannot take signed S1/S2: denoise what linear polarizers at 0/90/45/135
        degrees would see, then recombine (S3 stays as given)."""
        seen = [(s0 + s1) / 2, (s0 - s1) / 2, (s0 + s2) / 2, (s0 - s2) / 2]
        raw = [np.clip(np.nan_to_num(x), 0.0, None) for x in seen]
        kept = [despeckle(x) for x in raw]
        gain = dot_gain(list(zip(raw, kept)), looks=4)
        got = [self._denoise(mode, x, guide, gain=gain, keep=False) for x in seen]
        if guide is not None and KEEP_LAMPS:   # the four angles keep the same pixels, chosen by S0
            hot = keep_mask((kept[0] + kept[1]) * np.float32(gain), guide[3] if len(guide) > 3 else None)[..., None]
            got = [np.where(hot, k * np.float32(gain), g) for k, g in zip(kept, got)]
        i0, i90, i45, i135 = got
        return (i0 + i90 + i45 + i135) / 2, i0 - i90, i45 - i135

    @staticmethod
    def _temporal_check(view: dict) -> tuple:
        """A view's "temporal": {"stream": id, "time": s (optional)}: (stream, time, whether it asked for its depth).
        Not combined (yet) with what changes the picture's pixels after the render or spreads it over poses."""
        t = view["temporal"]
        if not isinstance(t, dict) or not str(t.get("stream", "")):
            raise ValueError('"temporal" is {"stream": id, "time": seconds (optional)}')
        if not view.get("denoise"):
            raise ValueError('"temporal" is a denoiser: it needs "denoise": true')
        if view.get("renderer", "path") != "path" or str(view.get("bands", "rgb")) != "rgb":
            raise ValueError('"temporal" is for the path tracer\'s visible band ("bands": "rgb")')
        cam = view.get("camera") if isinstance(view.get("camera"), dict) else {}
        if float(view.get("render_scale", 1.0)) != 1.0 or view.get("upscale") or cam.get("lens") \
                or view.get("shutter_path") or cam.get("motion"):
            raise ValueError('"temporal" is not combined yet with render_scale/upscale, "camera": {"lens"/"motion"} '
                             'or shutter_path')
        return str(t["stream"]), (None if t.get("time") is None else float(t["time"])), bool(view.get("depth"))

    @staticmethod
    def temporal_flow(c2w, prev_c2w, depth, prev_depth, hfov_deg: float) -> tuple[np.ndarray, float]:
        """OptiX's flow (H x W x 2, pixels: where a pixel's surface is now minus where it was in the last frame) from
        this frame's depth (m along the axis, 0: no surface) and the two poses, with no new rays: each pixel's point is
        its depth along its direction (Resident._pixel_dirs' u, v), put into the last camera. Also the share of pixels
        the last frame saw (inside it, its depth there within 5 %): under a half, the stream starts again."""
        h, w = depth.shape
        t = math.tan(math.radians(hfov_deg) / 2)
        u = (2.0 * (np.arange(w) + 0.5) / w - 1.0) * t
        v = (1.0 - 2.0 * (np.arange(h) + 0.5) / h) * t * h / w
        z = np.where(depth > 0, depth, 1e4)                    # the sky: far away (the turn alone moves it)
        pc = np.stack(np.broadcast_arrays(u[None, :] * z, v[:, None] * z, -z), -1)   # camera space (-z forward)
        m, mp = np.asarray(c2w, np.float64), np.asarray(prev_c2w, np.float64)
        q = (pc @ m[:3, :3].T + m[:3, 3] - mp[:3, 3]) @ mp[:3, :3]    # into the last camera
        zq = np.maximum(-q[..., 2], 1e-6)
        x = (q[..., 0] / zq / t + 1.0) * w / 2.0
        y = (1.0 - q[..., 1] / zq / t * w / h) * h / 2.0
        gx, gy = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        flow = np.stack([gx - x, gy - y], -1).astype(np.float32)
        inside = (q[..., 2] < 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        xi, yi = np.clip(x.astype(np.int64), 0, w - 1), np.clip(y.astype(np.int64), 0, h - 1)
        zp = np.where(prev_depth[yi, xi] > 0, prev_depth[yi, xi], 1e4)
        seen = inside & (np.abs(zp - zq) < 0.05 * zq)
        return flow, float(seen.mean())

    def _temporal(self, mode: str, stream: tuple, view: dict, c2w, out: dict) -> dict:
        """A "temporal" view's raw render denoised by OptiX's temporal model against its stream's last output, moved
        along the camera's motion (temporal_flow). The stream starts again (its first frame denoised against itself)
        when its scene, size, mode or field of view change, its time goes back, a seed comes again, or the camera moved
        so far that the last frame saw under half of this one. Polarized: the four linear polarizers' images, each its
        own history (as _denoise_stokes). No guides: they made the temporal model worse (scale_sweep/temporal_*)."""
        mi = self.mi
        name, t, keep_depth = stream
        depth = np.asarray(out["depth"], np.float32)
        h, w = depth.shape
        hfov, seed = float(view["hfov_deg"]), int(view.get("seed", 0))
        sig = (view["scan"], view.get("variant"), mode, w, h, round(hfov, 6))
        streams = self.__dict__.setdefault("temporal_streams", collections.OrderedDict())
        st = streams.pop(name, None)
        if st is not None and (st["sig"] != sig or seed in st["seeds"]
                               or (t is not None and st["time"] is not None and t <= st["time"])):
            st = None
        flow, seen = (None, 0.0) if st is None else self.temporal_flow(c2w, st["c2w"], depth, st["depth"], hfov)
        if seen < 0.5:
            st = None

        def job():
            key = (mode, w, h, "temporal")
            if key not in self.denoisers:
                self.denoisers[key] = mi.OptixDenoiser(input_size=mi.ScalarVector2u(w, h), temporal=True)
            dn = self.denoisers[key]
            dummy = mi.TensorXf(np.zeros((h, w, 3), np.float32))   # sizes are checked even when there are no guides
            fl = mi.TensorXf(np.zeros((h, w, 2), np.float32) if flow is None else flow)

            def dots_out(images, looks=1):   # despeckled, their dots' light given back as one gain (dot_gain)
                raw = [np.clip(np.nan_to_num(x), 0.0, None) for x in images]
                kept = [despeckle(x) for x in raw]
                gain = np.float32(dot_gain(list(zip(raw, kept)), looks))
                return [x * gain for x in kept]

            def one(k, img):
                noisy = mi.TensorXf(np.ascontiguousarray(img, np.float32))
                prev = noisy if st is None else st["prev"][k]
                y = mi.TensorXf(np.ascontiguousarray(np.array(dn(noisy, albedo=dummy, normals=dummy, flow=fl,
                                                                 previous_denoised=prev))[:, :, :3]))
                prevs[k] = y
                return np.array(y)

            prevs = {}
            if "radiance" in out:
                res = {"radiance": one("radiance", dots_out([out["radiance"]])[0])}
            else:
                s0, s1, s2 = (np.asarray(out[k], np.float32) for k in ("s0", "s1", "s2"))
                seen_ = dots_out([(s0 + s1) / 2, (s0 - s1) / 2, (s0 + s2) / 2, (s0 - s2) / 2], looks=4)
                i0, i90, i45, i135 = (one(k, x) for k, x in zip(("i0", "i90", "i45", "i135"), seen_))
                s0 = (i0 + i90 + i45 + i135) / 2
                res = {"s0": s0, "s1": i0 - i90, "s2": i45 - i135, "rgb_src": s0}
            return res, prevs

        res, prevs = self._on_main(mode, job)
        seeds = ({seed} if st is None else st["seeds"] | {seed})
        streams[name] = {"sig": sig, "c2w": np.asarray(c2w, np.float64), "depth": depth, "prev": prevs,
                         "time": t, "seeds": seeds if len(seeds) < 4096 else {seed}}
        while len(streams) > TEMPORAL_STREAMS:
            streams.popitem(last=False)
        out = dict(out, **res)
        out["temporal"] = np.array([0.0 if st is None else 1.0, seen], np.float32)   # [continued, share seen]
        if not keep_depth:
            out.pop("depth")
        return out

    def denoise_images(self, arrays: dict) -> dict:
        """OptiX-denoise finished images (``s0``, ``s1``, ``s2`` or ``radiance``, HxWx3, and/or the
        near-infrared ``nir_s0``, ``nir_s1``, ``nir_s2``, HxW): a progressive viewer accumulates raw passes
        and denoises the running mean, rather than averaging denoised passes, which keeps only what every
        pass's denoiser agreed on and smears detail. Both bands in one call: one trip to the main thread."""
        mode = "polar" if "s0" in arrays or "nir_s0" in arrays else "rgb"
        mode = self.scene_mode(mode) if hasattr(self, "scene_mode") else mode
        mode = mode if mode in self.variant_of else next(iter(self.variant_of))

        def job():
            out = {}
            if "s0" in arrays:
                s0, s1, s2 = (np.asarray(arrays[k], dtype=np.float32) for k in ("s0", "s1", "s2"))
                out.update(zip(("s0", "s1", "s2"), self._denoise_stokes(mode, s0, s1, s2)))
            if "nir_s0" in arrays:  # grey: denoised as three equal channels
                grey = [np.repeat(np.asarray(arrays[f"nir_s{k}"], dtype=np.float32)[..., None], 3, axis=2)
                        for k in range(3)]
                out.update({f"nir_s{k}": v[..., 0] for k, v in enumerate(self._denoise_stokes(mode, *grey))})
            if "radiance" in arrays:   # "upscale" (a 1-element array, nonzero): 2x upscaling model, radiance only
                up = bool(np.asarray(arrays["upscale"]).ravel()[0]) if "upscale" in arrays else False
                out["radiance"] = self._denoise(mode, np.asarray(arrays["radiance"], dtype=np.float32), upscale=up)
            if "nir" in arrays:  # an unpolarized near-infrared intensity (HxW): one run, as three equal channels
                grey = np.repeat(np.asarray(arrays["nir"], dtype=np.float32)[..., None], 3, axis=2)
                out["nir"] = self._denoise(mode, grey)[..., 0]
            return out
        return self._on_main(mode, job)

    @staticmethod
    def pool_selection(pool: dict, mirrors: tuple) -> tuple[list[dict], list[dict]]:
        """(mirrors, glass walls) of a pool a view's ``"mirrors"`` shows: a density's share of the mirrors
        (density in robomituba's units, the pool holding ``density_max``'s worth), and the first glass walls by
        rank, only those that leave the R2R graph whole unless ``glass_blocking``."""
        density, glass, blocking = mirrors
        n = min(len(pool["mirrors"]), int(round(len(pool["mirrors"]) * density / max(pool["density_max"], 1e-9))))
        walls = [g for g in pool["glass"] if blocking or not g["splits_r2r"]][:glass]
        return pool["mirrors"][:n], walls

    def _pool_hidden(self, resident: Resident, mirrors: tuple | None) -> frozenset:
        """Pool shapes to hide: all of them for the variant's own perturbation, else the ones the view's share
        leaves out together with the dataset's own mirrors and glass walls."""
        pool = resident.pool
        if not pool:
            if mirrors is not None and (mirrors[0] > 0 or mirrors[1] > 0):   # nothing asked for: a scene without a pool has it
                raise ValueError("this scene has no perturbation pool (tools/build_perturbation_pool.py)")
            return frozenset()
        every = {m["id"] for m in pool["mirrors"]} | {g["id"] for g in pool["glass"]}
        if mirrors is None:
            return frozenset(every)
        shown_m, shown_g = self.pool_selection(pool, mirrors)
        return frozenset(every - {m["id"] for m in shown_m} - {g["id"] for g in shown_g}) | resident.dataset_perturbation

    def _check(self, view: dict) -> tuple:
        """Validate one view; returns (group key, camera_to_world)."""
        quality = view.get("quality", "default")
        if quality not in ("default", "reference"):
            raise ValueError("quality must be 'default' or 'reference'")
        if quality == "reference":
            view = {**QUALITY_REFERENCE, **view}
            view["spp"] = max(int(view["spp"]), REFERENCE_MIN_SPP)
        scan, variant = view["scan"], view["variant"]
        mode, denoise = view.get("mode", "polar"), bool(view.get("denoise", False))
        if scan not in self.meta:
            raise ValueError(f"unknown scan {scan!r}")
        if variant not in self.meta[scan]["variants"]:
            raise ValueError(f"unknown variant {variant!r} for {scan}")
        if mode not in self.variant_of:
            raise ValueError(f"mode {mode!r} unavailable on this server (have {sorted(self.variant_of)})")
        c2w = np.asarray(view["camera_to_world"], dtype=np.float64).reshape(4, 4)
        width, height = int(view["width"]), int(view["height"])
        spp, seed, hfov = int(view["spp"]), int(view.get("seed", 0)), float(view["hfov_deg"])
        if not (0 < width * height <= MAX_PIXELS and 0 < spp <= MAX_SPP and 1.0 <= hfov <= 170.0):
            raise ValueError("width/height/spp/hfov_deg out of range")
        if not np.all(np.isfinite(c2w)):
            raise ValueError("camera_to_world must be finite")
        lights = float(view.get("lights", 1.0))
        env = view.get("env") or {}
        env = {"map": env} if isinstance(env, str) else dict(env)
        env_map, env_scale, env_rot = str(env.get("map", "original")), float(env.get("scale", 1.0)), float(env.get("rotate_deg", 0.0))
        if not (0.0 <= lights <= 1e3 and 0.0 <= env_scale <= 1e3 and np.isfinite(env_rot)):
            raise ValueError("lights / env scale out of range")
        if env_map != "original" and env_map not in self.envmaps:
            raise ValueError(f"unknown environment map {env_map!r} (have {sorted(self.envmaps)})")
        if env_map == "original" and (sky := self.sky_for(scan, variant)) is not None:  # the simulator's scenes: a real sky
            env_map, env_scale, env_rot = sky[0], env_scale * sky[1], env_rot + sky[2]
        bands, flash_band = str(view.get("bands", "rgb")), str(view.get("flash_band", "rgb"))
        if bands not in ("rgb", "nir", "both") or flash_band not in ("rgb", "nir", "both"):
            raise ValueError("bands and flash_band are 'rgb', 'nir' or 'both'")
        if bands != "rgb" and not self.has_rgb2nir:
            raise ValueError("near-infrared needs the rgb2nir plugin in this Mitsuba build (mitsuba/rgb2nir.cpp)")
        nir = dict(NIR_DEFAULTS)
        nir.update({k: float(v) for k, v in dict(view.get("nir") or {}).items() if k in NIR_DEFAULTS})
        lighting = str(view.get("lighting", "all"))
        if lighting not in LIGHTING:
            raise ValueError(f"lighting must be one of {sorted(LIGHTING)}")
        lamps = bool(view.get("lamps", False))  # also light the lamps the scene left dark (lamp_lights_text)
        flash_scale = float(view.get("flash_scale", 1.0))  # a larger flash at the same power (Look.flash_scale)
        if not 0.25 <= flash_scale <= 8.0:
            raise ValueError("flash_scale must be 0.25..8")
        flash_offset = tuple(float(v) for v in (view.get("flash_offset") or (0.0, 0.0, 0.0)))  # right, up, forward (m)
        if len(flash_offset) not in (2, 3) or not all(abs(v) <= 2.0 for v in flash_offset):
            raise ValueError("flash_offset is [right, up, forward] in metres, each within 2")
        flash_offset = (flash_offset + (0.0,))[:3]
        max_depth = int(view.get("max_depth") or 0)  # every pass's path length cap; 0 or absent: the scene's own
        if not max_depth and self.default_depth and self.own_scene(scan, variant):
            max_depth = self.default_depth
        rr_depth = int(view.get("rr_depth") or 0)  # Russian roulette from this depth; 0 or absent: Mitsuba's 5
        ris = int(view.get("ris") or 0)   # light candidates per light sample (RIS); 0 or absent: the server's default
        # Cycles' Clamp Indirect (a .blend's light paths, e.g. 10): each RGB contribution after the first bounce at most this;
        # biased and darker, the near-infrared lane untouched. 0 or absent: off
        polar_paths = str(view.get("polar_paths", "full"))   # how a polarized path is carried (POLAR_PATHS)
        polar_options(polar_paths)                           # (ValueError for an unknown one)
        if polar_paths.startswith("mosaic"):
            if mode != "polar" or not RUNTIME_SETTINGS or not self.freeze:
                raise ValueError('"polar_paths": "mosaic" needs "mode": "polar" on a server with frozen passes and runtime settings')
            if int(view["width"]) % 2 or int(view["height"]) % 2 or view.get("shutter_path") or view.get("upscale") \
                    or float(view.get("render_scale", 1.0)) != 1.0 or (isinstance(view.get("camera"), dict) and view["camera"].get("lens")):
                raise ValueError('"polar_paths": "mosaic" is a sensor\'s pixels: an even size, no motion blur, scaling or lens')
        if mode != "polar" or not RUNTIME_SETTINGS:
            polar_paths = "full"
        clamp_indirect = float(view.get("clamp_indirect") or 0.0)
        if not 0.0 <= clamp_indirect <= 1e9:
            raise ValueError("clamp_indirect out of range")
        glass_split = float(view.get("glass_split", GLASS_SPLIT))   # the chance a camera path takes a pane's reflection; 0: Fresnel's own
        if not 0.0 <= glass_split <= 0.9:
            raise ValueError("glass_split is 0..0.9")
        glass_nee = bool(view.get("glass_nee", True))   # light samples through thin glass (GLASS_NEE)
        # fireflies capped by comparing the replays (fireflies.py); not for the denoiser by default: a capped dot is low enough for despeckle
        # to miss and bright enough for the denoiser to keep, a worm on the wall (GYEONGGI14_02, 64 spp near-infrared: rms 13.6, 10.9 without)
        cap_passes = bool(view.get("cap_passes", CAP_PASSES and not denoise))
        if polar_paths.startswith("mosaic"):
            cap_passes = False   # (neighbours see other polarizers: PassCap would take their difference for a firefly)
        secondary_lod = bool(view.get("secondary_lod", True))   # fewer noise octaves after the first vertex
        portal = float(view.get("portal", 0.0))
        if not 0.0 <= portal <= 0.9:
            raise ValueError("portal is 0..0.9 (the share of diffuse bounces aimed at the windows)")
        if portal and not PORTAL:
            raise ValueError("portal needs a server started with OPTICALNAV_PORTAL=1")
        far_albedo = bool(view.get("far_albedo", True))   # far surfaces' indirect light by albedo (FAR_ALBEDO)
        # "phasor": {"freqs_hz": [..]} (1..4): the camera flash's light as phasors per modulation frequency (an iToF sensor's
        # multipath, hw.tof): outputs "phasor" (F, 2, H, W) Re, Im and "phasor_total" (H, W), the near-infrared lane
        phasor = ()
        if view.get("phasor") is not None:
            ph = view["phasor"]
            freqs = tuple(float(f) for f in (ph.get("freqs_hz") if isinstance(ph, dict) else None) or ())
            if not 1 <= len(freqs) <= 4 or not all(1e3 <= f <= 1e10 for f in freqs):
                raise ValueError('"phasor" is {"freqs_hz": [1..4 frequencies, 1 kHz .. 10 GHz]}')
            if view.get("renderer", "path") != "path" or str(view.get("bands", "rgb")) != "nir" or denoise:
                raise ValueError('"phasor" is for the path tracer\'s near-infrared band ("bands": "nir"), not denoised')
            if view.get("shutter_path") or view.get("render_scale", 1.0) != 1.0 or view.get("upscale") or view.get("temporal"):
                raise ValueError('"phasor" is not combined with shutter_path, render_scale/upscale or "temporal"')
            phasor = freqs
            if "flash_band" not in view:
                flash_band = "nir"   # the flash that lights the near-infrared band (the default lights RGB only)
            elif flash_band == "rgb":
                raise ValueError('"phasor" needs a flash that lights the near-infrared band ("flash_band": "nir")')
            far_albedo = False   # a far vertex's albedo shortcut has no path length: this view traces them all
        # "transient": {"bins": B (1..64, default 16), "dt_s": 0.5e-9, "t0_s": 0.0}: the flash's light by time of flight (flash -> surface ->
        # camera, absolute from the flash, c dt long a bin): "transient" (B, H, W) and "transient_edges_s" (B + 1). B renders of the one
        # recording, each with a time window; the view's own spp is each bin's (cost B times the view's). Near-infrared lane, no denoise.
        transient = ()
        if view.get("transient") is not None:
            tr = view["transient"] if isinstance(view["transient"], dict) else {}
            B, dt, t0 = int(tr.get("bins", 16)), float(tr.get("dt_s", 0.5e-9)), float(tr.get("t0_s", 0.0))
            if not 1 <= B <= 64 or not 1e-12 <= dt <= 1e-6 or not 0.0 <= t0 <= 1e-6:
                raise ValueError('"transient" is {"bins": 1..64, "dt_s": 1 ps .. 1 us, "t0_s": 0 .. 1 us}')
            if view.get("phasor") is not None:
                raise ValueError('"transient" and "phasor" are separate views')
            if not RUNTIME_SETTINGS:
                raise ValueError('"transient" needs a server started with OPTICALNAV_RUNTIME_SETTINGS=1 (its windows are runtime inputs)')
            if view.get("renderer", "path") != "path" or str(view.get("bands", "rgb")) != "nir" or denoise:
                raise ValueError('"transient" is for the path tracer\'s near-infrared band ("bands": "nir"), not denoised')
            if view.get("shutter_path") or view.get("render_scale", 1.0) != 1.0 or view.get("upscale") or view.get("temporal"):
                raise ValueError('"transient" is not combined with shutter_path, render_scale/upscale or "temporal"')
            transient = (B, dt, t0)
            phasor = (1e6,)   # the machinery of the phasor sums: its total is the window's energy
            if "flash_band" not in view:
                flash_band = "nir"
            elif flash_band == "rgb":
                raise ValueError('"transient" needs a flash that lights the near-infrared band ("flash_band": "nir")')
            far_albedo = False
        far_albedo_m = tuple(float(v) for v in (view.get("far_albedo_m") or ()))[:2]
        rough_mean = bool(view.get("rough_mean", False))   # procedural roughness by its mean (roughness_means_text): unpolarized views only
        if rough_mean and mode != "rgb":
            raise ValueError('"rough_mean" is for unpolarized views ("mode": "rgb"): polarization keeps the materials as they are')
        light_cache = int(view.get("light_cache") or 0)   # paths end at the light cache after this many rough bounces (LIGHT_CACHE)
        if not 0 <= light_cache <= 16:
            raise ValueError("light_cache is 0 (off) .. 16 rough bounces")
        if light_cache and (phasor or mode != "rgb"):
            raise ValueError('"light_cache" is for unpolarized views ("mode": "rgb") without "phasor" or "transient"')
        if not 0 <= ris <= 64:
            raise ValueError("ris must be 0 (the server's default) .. 64")
        if not 0 <= rr_depth <= 64:
            raise ValueError("rr_depth must be 0 (Mitsuba's 5) .. 64")
        caustics = bool(view.get("caustics", True))  # False: the lights' passes drop caustics as the flash pass does
        # the active pass on one path (path_nocaustics "split") when the plugin can; "active_split": false, two paths.
        # Checked against two paths at 1024 spp (20263004, sim vanilla_r2): means within 0.1% (RGB and NIR), the
        # same outliers, GPU per 16 spp frame 143 -> 101 and 111 -> 77 ms
        split = bool(view.get("active_split", True)) and bool(getattr(self, "has_split", False))
        # pseudo near-infrared reflectance, 0.5..1 by robomituba's formula, mapped onto [low, high] (rgb2nir)
        max_radiance = float(view.get("max_radiance") or 0.0)   # a cap on one path sample's brightest channel, every band alike
        if not 0.0 <= max_radiance <= 1e9:
            raise ValueError("max_radiance out of range")
        nir_materials_on = bool(view.get("nir_materials", False))   # material classes' near-infrared reflectance (nir_materials.py)
        if nir_materials_on and not NIR_MATERIALS:
            raise ValueError("nir_materials needs a server started with OPTICALNAV_NIR_MATERIALS=1")
        nir_range = tuple(float(v) for v in (view.get("nir_range") or (0.5, 1.0)))
        if len(nir_range) != 2 or not 0.0 <= nir_range[0] <= nir_range[1] <= 1.0:
            raise ValueError("nir_range is [low, high] with 0 <= low <= high <= 1")
        if not 0 <= max_depth <= 64:
            raise ValueError("max_depth must be 0 (the scene's own) .. 64")
        flash_pdf = float(view.get("flash_caustic_pdf", FLASH_PDF))  # the flash pass's near-specular cut (FLASH_PDF)
        if not 0.1 <= flash_pdf <= 1e4:
            raise ValueError("flash_caustic_pdf must be 0.1..10000")
        mirrors = view.get("mirrors")  # None: the variant's own; else a share of the scene's perturbation pool
        if mirrors is not None:
            mirrors = (float(dict(mirrors).get("density", 1.0)), int(dict(mirrors).get("glass", 0)),
                       bool(dict(mirrors).get("glass_blocking", False)))
            if not (0.0 <= mirrors[0] <= 100.0 and 0 <= mirrors[1] <= 64):
                raise ValueError("mirrors.density must be 0..100 and mirrors.glass 0..64")
        renderer = str(view.get("renderer", "path"))  # "raster": the rasterized preview (raster.py); "cycles": its .blend
        # "depth": no image, the depth alone (one ray a pixel, nothing sampled or recorded: hw.sensing's depth sensors)
        # "solid": a structural preview of the raster scene (raster.RasterScene.render_solid: material colours, a studio light)
        # "lidar": what a LiDAR beam meets through each pixel (Resident.lidar_image: path length through glass and off
        # mirrors, near-infrared return, incidence), for hw.sensing's LiDAR noise models
        if renderer not in ("path", "raster", "solid", "cycles", "depth", "lidar"):
            raise ValueError("renderer must be 'path', 'raster', 'cycles' or 'depth'")
        # the Solid preview's filter (solid_filters.NAMES): one property in colour, the rest grey
        # ``solid_overlay``: the filter alone (flat colours, alpha: what it marks), to lay over a path or raster picture
        solid_filter = solid_filters.check(view.get("solid_filter"), bool(view.get("solid_overlay"))) if renderer == "solid" else None
        if renderer in ("raster", "solid"):   # drawn from the RGBN polar variant whatever the mode: its Stokes images, not "radiance"
            mode = "polar"         # (an "rgb" raster request came back empty: the rgb reply keeps "radiance" alone)
        if renderer == "cycles" and self.blend_of(scan) is None:
            raise ValueError(f"{scan} has no .blend for the Cycles backend (tools/attach_blend.py)")
        if renderer == "cycles" and bands == "nir":
            raise ValueError("the Cycles backend renders RGB only")
        raster_aa = str(view.get("raster_aa", "edge"))  # the preview's antialiasing (raster.AA_MODES; edge: nearly free)
        if raster_aa not in ("off", "edge", "ssaa2"):
            raise ValueError("raster_aa must be 'off', 'edge' or 'ssaa2'")
        # bodies: [{"id", "model" (POST /v1/bodies), "links": {link: object-to-world 4x4}}]. Which bodies a view
        # holds picks its resident scene (they are loaded with it); their poses are scene data, written per frame.
        placed = []
        for b in view.get("bodies") or ():
            model = self.body_models.get(str(b.get("model")))
            if model is None:
                raise ValueError(f"unknown body model {b.get('model')!r} (register it: POST /v1/bodies)")
            if set(b.get("links") or {}) != set(model["links"]):
                raise ValueError(f"body {b.get('id')!r} needs a pose for each link of {model['name']}: {sorted(model['links'])}")
            poses = [(body_models.instance_id(b["id"], link), np.ascontiguousarray(m, dtype=np.float64).reshape(4, 4).tobytes())
                     for link, m in b["links"].items()]
            for link, m in b["links"].items():   # the lights on a link move with it (rectangles of their own)
                poses += [(body_models.light_id(b["id"], link, i), np.ascontiguousarray(at).tobytes())
                          for i, at in body_models.light_poses(model, link, m)]
            poses = tuple(sorted(poses))
            placed.append((str(b["id"]), f"{model['name']}", model["key"], poses))
        placed = tuple(sorted(placed))
        if len({p[0] for p in placed}) != len(placed):
            raise ValueError("body ids repeat in one view")
        if placed and renderer not in ("path", "depth", "lidar", "raster", "solid"):
            raise ValueError("bodies are drawn by the path tracer and the raster previews (not by Cycles)")
        # objects: {physics object id: 4x4}: a movable object pushed by the physics step (hw/physics.py), as the change of
        # its pose since the scene file (simulator frame: x = X, y = -Z, z = Y); its dyn_ meshes are moved by it
        moved = []
        for oid, m in sorted(dict(view.get("objects") or {}).items()):
            m = np.ascontiguousarray(m, dtype=np.float64).reshape(4, 4)
            if not np.all(np.isfinite(m)):
                raise ValueError(f"object {oid!r}: a pose that is not finite")
            moved.append((str(oid), m.tobytes()))
        moved = tuple(moved)
        if moved and renderer not in ("path", "depth", "lidar", "raster", "solid"):
            raise ValueError("moved objects are drawn by the path tracer and the raster previews (not by Cycles)")
        # light_scale: {light id: factor}: single lights dimmed, brightened or off (0), as a click on a lamp sets them
        light_scale = tuple(sorted((str(k), float(v)) for k, v in dict(view.get("light_scale") or {}).items()
                                   if float(v) != 1.0))
        if not all(0.0 <= v <= 100.0 for _, v in light_scale):
            raise ValueError("light_scale factors must be 0..100")
        # motion blur: the camera's poses while the shutter is open (camera_to_world each, in time order); the frame's
        # samples are spread over them evenly (spp a multiple of their count), each pose its share, one denoise at the end
        shutter, blurs = (), bool(view.get("motion_blur"))
        if view.get("shutter_path"):
            path = [np.asarray(m, dtype=np.float64).reshape(4, 4) for m in view["shutter_path"]]
            if not 1 <= len(path) <= 16 or not all(np.all(np.isfinite(m)) for m in path):
                raise ValueError("shutter_path is 1..16 finite 4x4 camera_to_world matrices")
            if spp % len(path):
                raise ValueError(f"spp ({spp}) must be a multiple of the shutter path's {len(path)} poses")
            if len(path) > 1:
                shutter = tuple(tuple(float(v) for v in m.ravel()) for m in path)
        # a lighting scenario (lighting.py): each light's factor by its role, the daylight (sky and sun), seeded variation;
        # a view's own light_scale entries win over the scenario's
        sun = 1.0
        if view.get("scenario") is not None:
            res = self.lighting(scan, view["scenario"])
            merged = dict(res["light_scale"])
            merged.update(dict(light_scale))
            light_scale = tuple(sorted((k, float(v)) for k, v in merged.items() if float(v) != 1.0))
            env_scale *= float(res["daylight"])
            sun = float(res["sun"])
        look = (lights, env_map, env_scale, env_rot % 360.0, bands, flash_band, tuple(sorted(nir.items())), lighting,
                mirrors, lamps, flash_scale, flash_pdf, flash_offset, max_depth, caustics, split, nir_range, rr_depth,
                renderer, raster_aa, placed, moved, solid_filter, light_scale, ris, glass_nee, secondary_lod,
                far_albedo, far_albedo_m, sun, shutter, blurs, portal, phasor, transient, nir_materials_on, max_radiance,
                clamp_indirect, cap_passes, glass_split, light_cache, polar_paths, rough_mean)
        return (scan, variant, mode, width, height, hfov, spp, seed, denoise, look), c2w

    def _start(self, key: tuple, cams: list, submitted: float, depth: bool = False, hfovs: list | None = None,
               only_resident: bool = False, aov: bool = False, jai: tuple | None = None, half: bool = False,
               flir: dict | None = None):
        """Main-thread half one: queue the views on the GPU. Returns the second half (see submit_pipelined).
        ``jai``: (JaiPictures, seed) of a single view's camera (_jai_behind): its picture is queued behind the denoiser (out["jai"]).
        ``half``: a polarized view's images may come as float16 (nothing but the reply reads them).
        ``flir``: how a mosaic view's polarization camera takes it (_flir_behind), queued behind the denoiser too (out["developed"]).
        ``hfovs``: each camera's field of view (several cameras in one batch call); default the key's.
        ``only_resident``: render only if the scene is loaded now (checked here, on the thread that loads and evicts, so
        no request queued before this one can have swapped it unseen): a viewer asks so, and never takes the GPU back."""
        started = time.perf_counter()
        scan, variant, mode, width, height, hfov, spp, seed, denoise, (lights, env, env_scale, env_rot, bands,
                                                                        flash_band, nir, lighting, mirrors, lamps,
                                                                        flash_scale, flash_pdf, flash_offset, max_depth,
                                                                        caustics, split, nir_range, rr_depth,
                                                                        renderer, raster_aa, placed, moved,
                                                                        solid_filter, light_scale, ris, glass_nee,
                                                                        secondary_lod, far_albedo, far_albedo_m,
                                                                        sun, shutter, blurs, portal, phasor, transient, nir_materials_on, max_radiance,
                                                                        clamp_indirect, cap_passes, glass_split, light_cache, polar_paths, rough_mean) = key
        if renderer == "cycles":  # a Blender process, not a Mitsuba scene: nothing of the path tracer is loaded for it
            return self._cycles_start(key, cams, started - submitted)
        if only_resident and not any(k[0] == scan for k in self.cache):
            raise SceneNotResident(scan, [k[0] for k in self.cache])
        if self.mi.variant() != self.variant_of[mode]:
            self.mi.set_variant(self.variant_of[mode])
        unpolarized = mode == "rgb" and self.shared_rgb   # the polarized scene, its integrators without Mueller matrices
        with ACTIVITY.doing("rendering"):
            rkey, passes, follow, hidden = self.plan(scan, variant, self.scene_mode(mode))
            parked = False
            if placed:  # a scene with these bodies in it is another resident scene (their meshes load with it)
                rkey = rkey + (tuple((b, name, mkey) for b, name, mkey, _ in placed),)
                if rkey not in self.cache:
                    print(f"[bodies] a scene with {len(placed)} bodies: {[(b, name, str(mkey)[:10]) for b, name, mkey, _ in placed]}",
                          flush=True)
            else:
                # no bodies asked for (a robot taken away, the raster preview): the scene already loaded with bodies
                # serves, its bodies parked below the scene, instead of loading the place again without them
                with_bodies = next((k for k in reversed(self.cache) if k[:4] == rkey and len(k) > 4), None)
                if with_bodies is not None:
                    rkey, parked = with_bodies, True
            resident = self._resident(rkey, variant)
            if placed:
                resident.set_bodies({sid: np.frombuffer(m, dtype=np.float64).reshape(4, 4)
                                     for _, _, _, poses in placed for sid, m in poses},
                                    settle=len(cams) != 1 or renderer in ("raster", "solid", "depth", "lidar"))
            elif parked:
                resident.park_bodies()
            resident.set_objects({oid: np.frombuffer(m, dtype=np.float64).reshape(4, 4) for oid, m in moved},
                                 self.object_shapes(scan))
            # lighting mode (and the lamps added to dark lamps, when asked for): the light groups it leaves out
            # are removed from the scene (hidden), not just dimmed
            groups = LIGHTING[lighting] + (("lamp",) if lamps else ())
            # a lamp's own glowing part (lamp_lights_text) is the lamp: it goes dark (its group's uniforms), not away
            parts = set(resident.lamp_lights)
            hidden = frozenset(hidden) | {s for s, g in resident.groups.items() if g not in groups and g != "lamp"
                                          and s not in parts and (s in resident.blocks or s in resident.transforms)}
            if mirrors is None and self.meta[scan]["variants"][variant].get("pool_share"):
                mirrors = tuple(self.meta[scan]["variants"][variant]["pool_share"])  # a synthetic variant's mirrors
            hidden = hidden | self._pool_hidden(resident, mirrors)
            # one look per band: visible (0) and pseudo near-infrared (1), the same recordings for both
            # the flash emits only for the active variant (elsewhere it is parked, dark)
            flash = {"flash_rgb": follow and flash_band in ("rgb", "both"),
                     "flash_nir": follow and flash_band in ("nir", "both")}
            if resident.band_keys and (bands == "both" or resident.rgbn):
                # one render, both bands: the RGBN variant's lanes (whichever bands are asked: the same render
                # serves all three), else the dual sensor
                looks = {2: Look(hidden, lights, env, env_scale, env_rot, band=2, nir=nir, **flash, groups=groups, flash_scale=flash_scale,
                               flash_pdf=flash_pdf, flash_offset=flash_offset, max_depth=max_depth, caustics=caustics,
                               split=split, nir_range=nir_range, rr_depth=rr_depth, unpolarized=unpolarized,
                               light_scale=light_scale, ris=ris, clamp_indirect=clamp_indirect, cap_passes=cap_passes, glass_split=glass_split, polar_paths=polar_paths, glass_nee=glass_nee, secondary_lod=secondary_lod,
                               far_albedo=far_albedo, far_albedo_m=far_albedo_m, light_cache=light_cache, rough_mean=rough_mean, sun=sun, shutter=shutter, blurs=blurs, portal=portal, phasor=phasor, nir_materials=nir_materials_on, max_radiance=max_radiance)}
            else:  # one band per render
                looks = {b: Look(hidden, lights, env, env_scale, env_rot, band=b, nir=nir, **flash, groups=groups, flash_scale=flash_scale,
                               flash_pdf=flash_pdf, flash_offset=flash_offset, max_depth=max_depth, caustics=caustics,
                               split=split, nir_range=nir_range, rr_depth=rr_depth, unpolarized=unpolarized,
                               light_scale=light_scale, ris=ris, clamp_indirect=clamp_indirect, cap_passes=cap_passes, glass_split=glass_split, polar_paths=polar_paths, glass_nee=glass_nee, secondary_lod=secondary_lod,
                               far_albedo=far_albedo, far_albedo_m=far_albedo_m, light_cache=light_cache, rough_mean=rough_mean, sun=sun, shutter=shutter, blurs=blurs, portal=portal, phasor=phasor, nir_materials=nir_materials_on, max_radiance=max_radiance)
                         for b in {"rgb": (0,), "nir": (1,), "both": (0, 1)}[bands]}
            if renderer in ("raster", "solid"):  # the rasterized preview (raster.py): drawn here, one image a view
                return self._raster_start(key, resident, cams, next(iter(looks.values())), follow, started - submitted,
                                          bands, depth, raster_aa, solid=renderer == "solid", solid_filter=solid_filter)
            if renderer == "depth":
                return self._depth_start(resident, cams, width, height, hfov, next(iter(looks.values())), started - submitted)
            if renderer == "lidar":
                return self._lidar_start(resident, cams, width, height, hfov, next(iter(looks.values())), started - submitted)
            if self.kernel_history:
                self.dr.kernel_history()  # discard kernels launched before this call
            t0 = time.perf_counter()
            denoised, jai_picture, unpack_stokes, flir_picture = False, None, None, None
            mosaic = polar_paths.startswith("mosaic")
            if len(cams) == 1:  # the pipelined path
                # a two-pass frame (active = passive + flash, a linear Stokes sum) is one "active" render call
                run = ("active",) if passes == ("passive", "flash") else passes
                if phasor and len(cams) != 1:
                    raise ValueError('"phasor" views are rendered one at a time')
                if phasor:   # the camera flash alone: its light's paths carry the phase of the illuminated scene
                    if "flash" not in passes:
                        raise ValueError('"phasor" needs a variant with the camera flash (an active one)')
                    run = ("flash",)
                if transient:   # one launch a bin: the same recording, its window as the runtime input (lo, hi path length, m)
                    if "flash" not in passes:
                        raise ValueError('"transient" needs a variant with the camera flash (an active one)')
                    B, dt, t0 = transient
                    edges = (t0 + dt * np.arange(B + 1)) * 299792458.0
                    handles = {b: [resident.launch(cams[0], width, height, hfov, spp, seed, "flash", follow,
                                                   dc_replace(look, gate=(float(edges[i]), float(edges[i + 1]))))
                                   for i in range(B)] for b, look in looks.items()}
                else:
                    handles = {b: [resident.launch(cams[0], width, height, hfov, spp, seed, p, follow, look)
                                   for p in run] for b, look in looks.items()}
                if len(run) > 1 and not transient:  # added on the GPU, read back once
                    handles = {b: [self._sum_handles(hs)] for b, hs in handles.items()}
                if unpolarized and resident.rgbn:  # S0 is all an unpolarized frame reads: 4 of the film's 19 channels
                    handles = {b: [(resident.intensity_lanes(h[0]), *h[1:]) for h in hs] for b, hs in handles.items()}
                # denoised on the GPU, behind the passes: {band: (H x W x 3 image, time split)} (DENOISE_GPU)
                only = [h for hs in handles.values() for h in hs]
                if DENOISE_GPU and DENOISE_GUIDES and denoise and mode == "rgb" and resident.rgbn and not phasor and not transient \
                        and len(only) == 1 and len(only[0]) == 2 and hasattr(only[0][0], "array") and hasattr(resident, "guide_images"):
                    film = resident.intensity_lanes(only[0][0])
                    if len(film.shape) == 3 and film.shape[2] == 4:
                        t_guides = time.perf_counter()
                        guide = resident.guide_images(cams[0], width, height, hfov, GUIDES_THROUGH_GLASS)
                        t_clean = time.perf_counter()
                        clean = self._denoise_gpu(film, guide, cams[0], bands)
                        split_ = {**only[0][1], "guides_s": t_clean - t_guides, "clean_s": time.perf_counter() - t_clean}
                        handles = {b: [(x, split_ if i == 0 else {})] for i, (b, x) in enumerate(clean.items())}
                        denoised = True
                        if jai is not None and len(clean) == 2:
                            dr, mi = self.dr, self.mi
                            at = dr.arange(mi.UInt32, int(width) * int(height)) * 3
                            grey = sum(dr.gather(mi.Float, clean[1].array, at + k) * float(LUMA[k]) for k in range(3))
                            jai_picture = self._jai_queue(jai, clean[0].array, grey, int(height), int(width))
                elif jai is not None and not denoise and mode == "rgb" and resident.rgbn and not phasor and not transient \
                        and len(only) == 1 and hasattr(only[0][0], "array") and len(only[0][0].shape) == 3 and only[0][0].shape[2] == 4:
                    # not denoised: the picture made of the film itself. Without this it went to the host and back, 90 ms a frame on a driving
                    # robot (2026-12-22)
                    dr, mi, flat, n = self.dr, self.mi, only[0][0].array, int(width) * int(height)
                    i, light = dr.arange(mi.UInt32, n), dr.zeros(mi.Float, 3 * n)
                    for k in range(3):
                        dr.scatter(light, dr.gather(mi.Float, flat, i * 4 + k), i * 3 + k)
                    jai_picture = self._jai_queue(jai, light, dr.gather(mi.Float, flat, i * 4 + 3), int(height), int(width))
                elif DENOISE_GPU and DENOISE_GUIDES and denoise and mode == "polar" and resident.rgbn and not phasor and not transient \
                        and len(only) == 1 and len(only[0]) == 2 and hasattr(only[0][0], "array") and hasattr(resident, "guide_images") \
                        and len(only[0][0].shape) == 3 and only[0][0].shape[2] in (19, 20):
                    t_guides = time.perf_counter()
                    guide = resident.guide_images(cams[0], width, height, hfov, GUIDES_THROUGH_GLASS)
                    t_clean = time.perf_counter()
                    flat, unpack_stokes = self._denoise_gpu_mosaic(only[0][0], guide, cams[0], bands) if mosaic \
                        else self._denoise_gpu_stokes(only[0][0], guide, cams[0], bands, half)
                    if mosaic and flir is not None and bands != "nir":
                        flir_picture = self._develop_flir(flir, flat, int(height), int(width), float(hfov))
                    split_ = {**only[0][1], "guides_s": t_clean - t_guides, "clean_s": time.perf_counter() - t_clean}
                    handles = {0: [(flat if self.readback is None else self.readback.start(flat, (self.dr.width(flat),)), split_)]}
                    denoised = True
                if self.readback is not None and unpack_stokes is None:  # each image copied out behind its own kernels (readback.py)
                    handles = {b: [(h[0] if isinstance(h[0], np.ndarray) else self.readback.start(h[0]), *h[1:])
                                   for h in hs] for b, hs in handles.items()}
            else:  # batch sensor: completes here
                batch = {b: [resident.render_many(cams, width, height, hfovs or hfov, spp, seed, p, follow, look)
                             for p in passes] for b, look in looks.items()}
            # the denoiser's guides (DENOISE_GUIDES, Resident.guide_images) for a single view, queued behind its passes
            guides = [resident.guide_images(cams[0], width, height, hfov, GUIDES_THROUGH_GLASS)] \
                if denoise and not denoised and DENOISE_GUIDES and len(cams) == 1 and hasattr(resident, "guide_images") else None
            if guides is not None:
                self.dr.eval(*guides[0])
            # each view's depth (Resident.depth_image), queued behind its passes: the scene as they rendered it
            depths = [resident.depth_image(c, width, height, (hfovs or [hfov] * len(cams))[n])
                      for n, c in enumerate(cams)] if depth else None
            if depths is not None:
                self.dr.eval(*depths)
                if self.readback is not None and len(cams) == 1:
                    depths = [self.readback.start(z, (int(height), int(width))) for z in depths]
            # each view's ground-truth AOVs (a view's "aov"): albedo and world normal (Resident.guide_images), shape
            # instance and material indices (Resident.instance_image); one ray a pixel, the scene as the passes left it
            aovs = None
            if aov and hasattr(resident, "instance_image"):
                aovs = [(resident.guide_images(c, width, height, (hfovs or [hfov] * len(cams))[n]),
                         resident.instance_image(c, width, height, (hfovs or [hfov] * len(cams))[n])) for n, c in enumerate(cams)]
                self.dr.eval(*[x for g, ids in aovs for x in (*g, *ids)])
            launch_s = time.perf_counter() - t0

        def finish():
            with ACTIVITY.doing("rendering"):
                t1 = time.perf_counter()
                parts: dict[str, float] = {"queue_s": started - submitted, "launch_s": launch_s}
                if len(cams) == 1:
                    done = {b: [resident.finish(h) for h in hs] for b, hs in handles.items()}
                    if phasor:   # the last 2 F + 1 channels (Re, Im per frequency, total) are not a band's
                        nph = 2 * len(phasor) + 1
                        phasor_raw = next(iter(done.values()))[0][0][..., -nph:].astype(np.float32)
                        if transient:   # a bin each launch: its window's energy (the total channel)
                            transient_bins = np.stack([img[..., -1] for img, _ in next(iter(done.values()))]).astype(np.float32)
                            done = {b: [d[0]] for b, d in done.items()}
                        done = {b: [(img[..., :-nph], bd) for img, bd in d] for b, d in done.items()}
                    per_band = {b: [[img] for img, _ in d] for b, d in done.items()}
                    if unpack_stokes is not None:
                        per_band = {b: [[img]] for b, img in unpack_stokes(done[0][0][0]).items()}
                    breakdowns = [bd for d in done.values() for _, bd in d]
                else:
                    per_band, breakdowns = batch, [getattr(resident, "breakdown", None) or {}]
                for b in breakdowns:
                    for k, v in b.items():
                        parts[k] = parts.get(k, 0.0) + v
                guide_maps = None if guides is None else [
                    (np.array(a, dtype=np.float32).reshape(int(height), int(width), 3),
                     np.array(n, dtype=np.float32).reshape(int(height), int(width), 3), np.asarray(cams[0], np.float64),
                     None if getattr(g, "lamps", None) is None else np.array(g.lamps).reshape(int(height), int(width)) > 0.5)
                    for g in guides for a, n in [g[:2]]]
                # the near-infrared image's: its own reflectance as three equal channels, the same normals
                nir_guides = None if guides is None else [
                    (np.repeat(np.array(g[2], dtype=np.float32).reshape(int(height), int(width), 1), 3, axis=2) if len(g) > 2 else m[0],
                     *m[1:]) for g, m in zip(guides, guide_maps)]
                depth_maps = None if depths is None else [
                    z.result() if hasattr(z, "result") else np.array(z, dtype=np.float32).reshape(int(height), int(width))
                    for z in depths]
                aov_maps = None if aovs is None else [
                    {"albedo": np.array(g[0], dtype=np.float32).reshape(int(height), int(width), 3),
                     "normal": np.array(g[1], dtype=np.float32).reshape(int(height), int(width), 3),
                     "instance": np.array(ids[0], dtype=np.int32).reshape(int(height), int(width)),
                     "material": np.array(ids[1], dtype=np.int32).reshape(int(height), int(width))} for g, ids in aovs]
                jai_out = None if jai_picture is None else jai_picture[1](
                    jai_picture[0].result() if hasattr(jai_picture[0], "result") else np.array(jai_picture[0], dtype=np.float32))
                flir_out = None if flir_picture is None else flir_picture[1](
                    flir_picture[0].result() if hasattr(flir_picture[0], "result") else np.array(flir_picture[0], dtype=np.float32))
                render_s = launch_s + time.perf_counter() - t1

            def assemble():
                bands_out = per_band
                if denoised:   # split into its bands already
                    pass
                elif resident.rgbn:  # R, G, B and near-infrared lanes: the RGB layout, per band asked for
                    bands_out = {}
                    for b, views in per_band.items():
                        for want in ((0, 1) if b == 2 else (b,)):
                            if want == 0 and bands == "nir" or want == 1 and bands == "rgb":
                                continue
                            split = stokes.rgbn_intensity if mode == "rgb" else stokes.rgbn_band   # (rgb: S0 is all it reads)
                            bands_out[want] = [[split(v, want) for v in vs] for vs in views]
                elif 2 in per_band:  # dual: visible slot left, near-infrared right, margins cropped
                    wm, m = int(width) + 2 * DUAL_MARGIN, DUAL_MARGIN
                    bands_out = dict(per_band)
                    dual = bands_out.pop(2)
                    bands_out[0] = [[v[:, m:m + int(width)] for v in views] for views in dual]
                    bands_out[1] = [[v[:, wm + m:wm + m + int(width)] for v in views] for views in dual]
                outs, *rest = self._assemble(key, cams, bands_out, parts, render_s, guide_maps, nir_guides, denoised)
                if transient:
                    for out in outs:
                        out["transient"] = np.ascontiguousarray(transient_bins)
                        out["transient_edges_s"] = (transient[2] + transient[1] * np.arange(transient[0] + 1)).astype(np.float64)
                elif phasor:
                    for out in outs:
                        out["phasor"] = np.ascontiguousarray(
                            phasor_raw[..., :-1].reshape(phasor_raw.shape[0], phasor_raw.shape[1], len(phasor), 2)
                            .transpose(2, 3, 0, 1))
                        out["phasor_total"] = np.ascontiguousarray(phasor_raw[..., -1])
                if mosaic and not denoised:   # the film's S0 holds it
                    for out in outs:
                        taken = {k: out.pop(k, None) for k in ("rgb_src", "s0", "s1", "s2", "s3", "nir_s0", "nir_s1", "nir_s2", "nir_s3")}
                        out.update({name: np.ascontiguousarray(taken[k]) for name, k in (("mosaic", "s0"), ("nir_mosaic", "nir_s0")) if taken[k] is not None})
                if jai_out is not None:
                    outs[0]["jai"] = jai_out
                if flir_out is not None:
                    outs[0]["developed"] = flir_out
                for out, z in zip(outs, depth_maps or []):
                    out["depth"] = z
                for out, a in zip(outs, aov_maps or []):
                    out.update(a)
                return (outs, *rest)

            # The render thread only reads back (above). Splitting the film into bands and Stokes images, adding
            # the passes up and converting them (5-6 ms a pass at 512x384) run on the request's thread
            # (render_views), so the render thread starts the next pass meanwhile. The denoiser (OptiX) and the
            # kernel history stay on the render thread.
            if denoise and not denoised or self.kernel_history:
                return assemble()
            return assemble
        return finish

    def _cycles_start(self, key: tuple, cams: list, queue_s: float):
        """_start for the Cycles backend: the Blender process is brought up here (main thread: in "exclusive" it frees the
        Mitsuba scenes first); the frames are rendered by the second half, on the request's thread, so the Mitsuba
        renders go on meanwhile. RGB only: S0 is the radiance, S1 to S3 are zero (Cycles is not polarized)."""
        scan, mode, width, height, hfov, spp, seed, denoise = key[0], key[2], key[3], key[4], key[5], key[6], key[7], key[8]
        worker = self.cycles_worker(scan)

        def assemble():
            from . import cycles_backend
            t0 = time.perf_counter()
            outs, gpu_s = [], 0.0
            for i, c2w in enumerate(cams):
                try:
                    img, rep = worker.render(c2w, width, height, hfov, spp, seed + i, denoise)
                except cycles_backend.CyclesError as exc:
                    if not cycles_backend.is_oom(exc):
                        raise
                    self.free_mitsuba()  # the GPU is full: the Mitsuba scenes' memory goes back, once more
                    img, rep = worker.render(c2w, width, height, hfov, spp, seed + i, denoise)
                gpu_s += rep.get("render_s", 0.0)
                if mode == "rgb":
                    outs.append({"radiance": img})
                else:
                    zero = np.zeros_like(img)
                    outs.append({"rgb_src": img, "s0": img, "s1": zero, "s2": zero, "s3": zero})
            render_s = time.perf_counter() - t0
            kernels = {"kernels": 0, "codegen_s": 0.0, "compile_s": 0.0, "gpu_s": gpu_s, "queue_s": queue_s,
                       "launch_s": 0.0, "split_s": 0.0}
            return outs, kernels, render_s, 0.0
        return lambda: assemble

    def _depth_start(self, resident, cams: list, width: int, height: int, hfov: float, look, queue_s: float):
        """_start for a view that asks for depth alone: the look written into the scene as a launch would write it, one
        ray a pixel (Resident.depth_image)."""
        t0 = time.perf_counter()
        with ACTIVITY.doing("rendering"):
            resident._set_camera(cams[0], width, height, hfov, False, look)
            depths = [resident.depth_image(c, width, height, hfov) for c in cams]
            self.dr.eval(*depths)
            maps = [np.array(z, dtype=np.float32).reshape(int(height), int(width)) for z in depths]
        render_s = time.perf_counter() - t0
        kernels = {"kernels": 0, "codegen_s": 0.0, "compile_s": 0.0, "gpu_s": 0.0, "queue_s": queue_s, "launch_s": 0.0, "split_s": 0.0}
        return lambda: lambda: ([{"depth": z} for z in maps], kernels, render_s, 0.0)

    def _lidar_start(self, resident, cams: list, width: int, height: int, hfov: float, look, queue_s: float):
        """_start for a LiDAR view (Resident.lidar_image): H x W x 6 float32 (LIDAR_CHANNELS) per camera."""
        t0 = time.perf_counter()
        with ACTIVITY.doing("rendering"):
            resident._set_camera(cams[0], width, height, hfov, False, look)
            chans = [resident.lidar_image(c, width, height, hfov) for c in cams]
            self.dr.eval(*[a for ch in chans for a in ch])
            maps = [np.stack([np.array(a, dtype=np.float32).reshape(int(height), int(width)) for a in ch], axis=-1)
                    for ch in chans]
        render_s = time.perf_counter() - t0
        kernels = {"kernels": 0, "codegen_s": 0.0, "compile_s": 0.0, "gpu_s": 0.0, "queue_s": queue_s, "launch_s": 0.0, "split_s": 0.0}
        return lambda: lambda: ([{"lidar": z} for z in maps], kernels, render_s, 0.0)

    def _raster_start(self, key: tuple, resident, cams: list, look, follow: bool, queue_s: float, bands: str,
                      depth: bool, aa: str = "edge", solid: bool = False, solid_filter: str | None = None):
        """_start for the rasterized preview: the views drawn and read back here, handed on in the path tracer's
        bands (RGB Stokes images, near-infrared ones) without its film split."""
        if not resident.rgbn:
            raise ValueError("the raster preview needs the RGBN polar variant (cuda_rgbn_polarized)")
        t0 = time.perf_counter()
        width, height, hfov = key[3], key[4], key[5]
        with ACTIVITY.doing("rasterizing"):
            views, depths, parts = resident.raster_views(cams, width, height, hfov, follow, look, aa, solid, solid_filter)
        if solid:
            self.last_solid = resident._raster   # what GET /v1/pick reads
        render_s = time.perf_counter() - t0
        parts.update(queue_s=queue_s, launch_s=0.0)

        def finish():
            def assemble():
                t1 = time.perf_counter()
                outs = []
                for lanes, z in zip(views, depths):
                    zero = np.zeros_like(lanes[0])
                    # S0..S3: R, G, B, near-infrared; the Solid preview has S0 alone (no polarization to send)
                    stokes_ = [v for v in lanes[:1]] if solid else [zero if v is None else v for v in lanes]
                    out = {}
                    if bands != "nir":
                        out.update({"rgb_src": stokes_[0][..., :3], **{f"s{k}": v[..., :3] for k, v in enumerate(stokes_)}})
                    if bands != "rgb":
                        out.update({f"nir_s{k}": v[..., 3] for k, v in enumerate(stokes_)})
                    if depth:
                        out["depth"] = z
                    outs.append(out)
                kernels = {"kernels": 0, "codegen_s": 0.0, "compile_s": 0.0, "gpu_s": 0.0, **parts,
                           "split_s": time.perf_counter() - t1}
                return outs, kernels, render_s, 0.0
            return assemble
        return finish

    @staticmethod
    def _sum_handles(handles: list) -> tuple:
        """One handle for several passes of a view: their images added (lazily, on the GPU when frozen) and
        their timings summed. The film's colour channels are S0, so the sum's are the summed S0 too."""
        img, breakdown = handles[0][0], dict(handles[0][1])
        for h in handles[1:]:
            img = img + h[0]
            for k, v in h[1].items():
                breakdown[k] = breakdown.get(k, 0.0) + v
        return (img, breakdown, *handles[0][2:])   # (a crop: every pass of a view renders the same way)

    def _assemble(self, key: tuple, cams: list, per_band: dict, parts: dict, render_s: float,
                  guides: list | None = None, nir_guides: list | None = None, denoised: bool = False) -> tuple:
        """``denoised``: the images come denoised (_denoise_gpu)."""
        scan, variant, mode, width, height, hfov, spp, seed, denoise = key[:9]
        denoise = denoise and not denoised
        t1 = time.perf_counter()
        kernels = {"kernels": 0, "codegen_s": 0.0, "compile_s": 0.0, "gpu_s": 0.0}
        if self.kernel_history:
            history = self.dr.kernel_history()
            if os.environ.get("OPTICALNAV_KERNEL_LOG"):   # each kernel of a frame: its type, size and GPU ms (a measurement)
                print("[kernels] " + "  ".join(f"{str(h.get('type')).split('.')[-1]}:{h.get('size', 0)}:{h.get('execution_time', 0):.2f}" for h in history), flush=True)
            kernels = {  # milliseconds in Dr.Jit's history -> seconds
                "kernels": len(history),
                "codegen_s": sum(k.get("codegen_time", 0.0) for k in history) / 1000.0,
                "compile_s": sum(k.get("backend_time", 0.0) for k in history) / 1000.0,
                "gpu_s": sum(k.get("execution_time", 0.0) for k in history) / 1000.0,
            }
        outs = []
        for i in range(len(cams)):
            out = {}
            guide, nir_guide = guides[i] if guides else None, nir_guides[i] if nir_guides else None
            if denoised and mode != "rgb" and all(b[0][i].shape[2] < 4 for b in per_band.values()):   # (_denoise_gpu_mosaic)
                if 1 in per_band:
                    out["nir_mosaic"] = per_band[1][0][i][:, :, 0]
                if 0 in per_band:
                    out["mosaic"] = per_band[0][0][i]
                outs.append(out)
                continue
            if denoised and mode != "rgb":   # S0..S3 a band (_denoise_gpu_stokes)
                if 1 in per_band:
                    out.update({f"nir_s{k}": per_band[1][0][i][:, :, k] for k in range(4)})
                if 0 in per_band:
                    s = per_band[0][0][i]
                    out.update({f"s{k}": s[:, :, 3 * k:3 * k + 3] for k in range(4)}, rgb_src=s[:, :, :3])
                outs.append(out)
                continue
            if 1 in per_band:  # near-infrared: the luminance of the band's (grey-material) render
                passes = [views[i] for views in per_band[1]]
                if mode == "rgb":
                    rad = passes[0][:, :, :3] if len(passes) == 1 else sum(p[:, :, :3] for p in passes)
                    out["nir"] = (self._denoise(mode, rad, nir_guide) if denoise else rad) @ LUMA
                else:
                    split = [stokes.split_channels(p)[1:] for p in passes]
                    n0, n1, n2, n3 = (sum(s[k] for s in split) for k in range(4))
                    if denoise:
                        n0, n1, n2 = self._denoise_stokes(mode, n0, n1, n2, nir_guide)
                    out.update({f"nir_s{k}": v @ LUMA for k, v in enumerate((n0, n1, n2, n3))})
            if 0 not in per_band:
                outs.append(out)
                continue
            passes = [views[i] for views in per_band[0]]
            if mode == "rgb":
                # one pass: its R, G, B as they are (the reply's dtype conversion makes the one copy); several: summed
                out["radiance"] = passes[0][:, :, :3] if len(passes) == 1 else sum(p[:, :, :3] for p in passes)
                if denoise:
                    out["radiance"] = self._denoise(mode, out["radiance"], guide)
            else:
                rgb, s0, s1, s2, s3 = stokes.split_channels(passes[0])
                for extra in passes[1:]:  # active = passive (path) + flash (path_nocaustics), linear Stokes sum
                    _, f0, f1, f2, f3 = stokes.split_channels(extra)
                    s0, s1, s2, s3 = s0 + f0, s1 + f1, s2 + f2, s3 + f3
                    rgb = s0
                if denoise:
                    s0, s1, s2 = self._denoise_stokes(mode, s0, s1, s2, guide)
                    rgb = s0
                out.update({"rgb_src": rgb, "s0": s0, "s1": s1, "s2": s2, "s3": s3})
            outs.append(out)
        kernels.update(parts)
        kernels["split_s"] = time.perf_counter() - t1
        return outs, kernels, render_s, time.perf_counter() - t1

    @staticmethod
    def _preview_of(view: dict):
        """A view's "preview": true (the dataset's recipe), false (none) or "quick" (rgb mode: exposure and sRGB only)."""
        p = view.get("preview", True)
        return "quick" if p == "quick" else bool(p)

    @staticmethod
    def camera_motion_path(view: dict) -> tuple[list | None, float]:
        """A view's ``"camera": {"motion": {"velocity": [x, y, z] m/s, "angular_velocity": [x, y, z] rad/s}}`` (the
        scene's frame, as camera_to_world; the turn about the camera's own centre) as its shutter path: the camera's poses
        while the shutter is open, the exposure ending at camera_to_world. The exposure: the camera's ``exposure_s`` when
        set, else ``previous_exposure_s`` (the last frame's "exposure"[0], as a camera's auto exposure meters the frame
        before), else the auto exposure's longest time (30 ms: where a room's light puts it). Poses as hw.sim.SimWorld picks
        them: the blur in pixels (a surface 2 m away) over 1.5, a power of two up to 8 leaving each pose 8 samples or more;
        None under 0.75 px. Returns (path or None, exposure seconds)."""
        from scipy.spatial.transform import Rotation
        from .hw.sensor import ExposureControl
        cam = view.get("camera")
        motion = cam.get("motion") if isinstance(cam, dict) else None
        t_exp = float((cam or {}).get("exposure_s") or (cam or {}).get("previous_exposure_s")
                      or ExposureControl().exposure_limits[1]) if isinstance(cam, dict) else 0.0
        if not motion:
            return None, t_exp
        v = np.asarray(motion.get("velocity", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
        w = np.asarray(motion.get("angular_velocity", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
        if not (np.all(np.isfinite(v)) and np.all(np.isfinite(w)) and 0.0 < t_exp <= 1.0):
            raise ValueError("camera motion: finite velocity, angular_velocity; exposure 0..1 s")
        from .hw import motion
        f_px = float(view["width"]) / (2.0 * math.tan(math.radians(float(view["hfov_deg"])) / 2.0))
        blur_px = motion.blur_px(f_px, float(np.linalg.norm(w)) * t_exp, float(np.linalg.norm(v)) * t_exp)
        k = motion.steps(blur_px, spp=int(view.get("spp", 1)))
        if blur_px < 0.75 or k == 1:
            return None, t_exp
        M = np.asarray(view["camera_to_world"], dtype=np.float64).reshape(4, 4)
        out = []
        for j in range(k):
            t = -t_exp * (1.0 - (j + 0.5) / k)      # seconds before the end of the exposure (< 0)
            m = M.copy()
            m[:3, :3] = Rotation.from_rotvec(w * t).as_matrix() @ M[:3, :3]
            m[:3, 3] = M[:3, 3] + v * t
            out.append(m.tolist())
        return out, t_exp

    def _rescale(self, mode: str, out: dict, w: int, h: int, upscale: bool) -> dict:
        """A view rendered at a fraction of its size brought back to w x h: radiance through OptiX's 2x upscaling denoiser
        first when ``upscale`` (on the GPU thread), then Lanczos to w x h (cv2, else PIL); depth, albedo and normal
        bilinear, instance and material by nearest pixel. Stokes images of a polar view are resampled, not upscaled."""
        from PIL import Image as _Image
        cv2 = None
        try:
            import cv2
        except Exception:  # noqa: BLE001
            pass

        def resize(a, interp):
            a = np.asarray(a)
            if a.shape[0] == h and a.shape[1] == w:
                return a
            if cv2 is not None and a.dtype != np.int32:
                return cv2.resize(np.ascontiguousarray(a, np.float32), (w, h),
                                  interpolation={"lanczos": cv2.INTER_LANCZOS4, "linear": cv2.INTER_LINEAR}[interp])
            if a.dtype == np.int32 or interp == "nearest":
                yi = np.clip(((np.arange(h) + 0.5) * a.shape[0] / h).astype(int), 0, a.shape[0] - 1)
                xi = np.clip(((np.arange(w) + 0.5) * a.shape[1] / w).astype(int), 0, a.shape[1] - 1)
                return a[yi][:, xi]
            f = _Image.LANCZOS if interp == "lanczos" else _Image.BILINEAR
            chans = [a] if a.ndim == 2 else [a[..., k] for k in range(a.shape[2])]
            r = [np.asarray(_Image.fromarray(np.ascontiguousarray(c, np.float32)).resize((w, h), f)) for c in chans]
            return r[0] if a.ndim == 2 else np.stack(r, -1)
        if upscale and "radiance" in out:
            rad = np.asarray(out["radiance"], np.float32)[..., :3]
            out["radiance"] = self._on_main(self.scene_mode(mode) if hasattr(self, "scene_mode") else mode,
                                            lambda: self._denoise(mode, rad, upscale=True))
        for k in ("radiance", "s0", "s1", "s2", "s3"):
            if k in out and out[k] is not None:
                out[k] = resize(out[k], "lanczos")
        for k in ("depth", "albedo", "normal"):
            if k in out:
                out[k] = resize(out[k], "linear")
        for k in ("instance", "material"):
            if k in out:
                out[k] = resize(np.asarray(out[k], np.int32), "nearest")
        return out

    @staticmethod
    def camera_lens_plan(view: dict) -> tuple:
        """A view's ``"camera": {"lens": true}``: the camera model's intrinsics at the view's width x height (its lens
        distortion; the aspect must be the camera's: 4:3 for the TRI032S) and the wider pinhole render that holds every
        ray of it (hw.optics.render_plan). The view's own hfov_deg is ignored: the lens sets the field of view."""
        from .hw import optics
        cam = view["camera"]
        model = cam.get("model", "LucidTRI032S")
        spec = Renderer.camera_spec(cam)
        full = spec.full_intrinsics()
        w, h = int(view["width"]), int(view["height"])
        if abs(w / h - full.width / full.height) > 0.01:
            raise ValueError(f'"lens": {model} pictures are {full.width}:{full.height}; {w} x {h} is another aspect')
        k = full.scaled(w, h)
        return k, optics.render_plan(k)

    # the factory names "camera" took first, as the configuration's registry names them
    CAMERA_ALIASES = {"LucidTRI032S": "lucid_tri032s", "LucidTDR054S": "lucid_tdr054s", "FlirBFS51S5PC": "flir_bfs_51s5pc"}

    @staticmethod
    def camera_spec(cam: dict):
        """A view's "camera" model (default the TRI032S) from the robot configurations' camera registry (hw.config.CAMERAS:
        lucid_tri032s, lucid_tdr054s, flir_bfs_51s5pc, oak_d_pro_rgb, and any a robot file registers; the factory names
        LucidTRI032S, LucidTDR054S, FlirBFS51S5PC too). "profile": "datasheet": the maker's numbers in full where the
        model has them (the TRI032S: EMVA 1288 K, dark current, DSNU, PRNU, the lens's published relative illumination);
        the default stays as the VLN runs of 2026-12 had it."""
        from .hw import config
        name = cam.get("model", "LucidTRI032S")
        key = Renderer.CAMERA_ALIASES.get(name, name)
        if key not in config.CAMERAS:
            raise ValueError(f"camera model {name!r}: one of {', '.join(sorted(config.CAMERAS))}")
        factory = config.CAMERAS[key]
        if cam.get("profile", "default") == "datasheet":
            try:
                return factory(datasheet=True)
            except TypeError:   # a model without datasheet numbers beyond its default
                pass
        return factory()

    @staticmethod
    def _camera_image(view: dict, out: dict, intrinsics=None, jai=None) -> dict[str, np.ndarray]:
        """A view's ``"camera"``: its "rgb" as the robot's camera takes it, in place of the preview's per-frame exposure
        (which makes a dark room as bright as a lit one, without noise). ``true`` or a model name (hw.cameras, default
        "LucidTRI032S"), or {"model", "exposure_s", "gain_db", "noise", "seed", "isp_exposure", "isp_gain"}: exposure_s null
        (default) is the camera's settled auto exposure (time up to 30 ms, then gain up to 24 dB), so dim light is darker
        and noisier. The ISP maps the raw to 8 bits with a fixed gain (``isp_gain``, 1: saturation is white) unless
        ``isp_exposure`` is "auto" (the 99th percentile to white, as a phone would). The reply adds "exposure": [seconds,
        gain dB]. Noise follows the view's seed.

        A two-sensor JAI Fusion ("jai_fs1600d", "jai_fs3200d") takes a view rendered with "mode": "rgb", "bands": "both": see _prism_image."""
        from types import SimpleNamespace
        from .hw import cameras, isp, sensor
        from .hw.optics import Intrinsics
        cam = view["camera"]
        cam = {"model": cam} if isinstance(cam, str) else (dict(cam) if isinstance(cam, dict) else {})
        spec = Renderer.camera_spec(cam)
        if hasattr(spec, "nir_sensor"):
            return Renderer._prism_image(view, cam, out, jai)
        if spec.sensor.band == "nir":   # a near-infrared camera: the view's NIR lane (rendered with "bands": "nir" or "both")
            from .hw.sim import nir_as_stokes
            out = {k: v for k, v in nir_as_stokes(out).items() if k != "radiance"}
        if out.get("developed") is not None:   # made behind the render already (_start, _develop_flir)
            return dict(out["developed"])
        mosaic = out.get("mosaic")   # "polar_paths": "mosaic": the light behind each pixel's polarizer already
        if mosaic is not None and not spec.polarized:
            raise ValueError(f'"polar_paths": "mosaic" is a polarization sensor\'s light, {spec.model} has none')
        s0 = mosaic if mosaic is not None else out.get("radiance") if out.get("radiance") is not None else out.get("s0")
        if s0 is None:
            raise ValueError('"camera" needs an image (rgb or polar mode)')
        s0 = np.asarray(s0, np.float64)[..., :3]
        h, w = s0.shape[:2]
        if intrinsics is None:   # a pinhole of the view's field of view
            fx = (w / 2) / math.tan(math.radians(float(view.get("hfov_deg", 60.0))) / 2)
            intrinsics = Intrinsics(w, h, fx, fx, (w - 1) / 2, (h - 1) / 2)
        if spec.polarized and mosaic is None and (out.get("s1") is None or out.get("s2") is None):
            raise ValueError(f'"camera" {spec.model} is a polarization camera: render the view in mode "polar"')
        from .hw.transform import camera_from_render, optical_pose
        pose = optical_pose(camera_from_render(view["camera_to_world"])) if view.get("camera_to_world") is not None else None
        frame = SimpleNamespace(s0=s0, s1=out.get("s1"), s2=out.get("s2"), s3=None, pose=pose, time=0.0, intrinsics=intrinsics)
        exposure_s, gain_db = cam.get("exposure_s"), float(cam.get("gain_db", 0.0))
        if mosaic is not None:
            colour = sensor.mosaic(spec.sensor.cfa, h, w, spec.sensor.polarizer_deg)[0]
            light = np.maximum(np.take_along_axis(s0, colour[..., None], 2)[..., 0] * sensor.vignetting(intrinsics, spec.lens.falloff), 0.0)
        else:
            light = sensor.irradiance(frame, spec)
        if exposure_s and cam.get("auto_gain"):   # a time the motion blur fixed: the auto exposure's gain for it
            t = float(exposure_s)
            gain_db += sensor.ExposureControl(exposure_limits=(t, t)).settle(frame, spec, light)[1]
        elif not exposure_s:   # a still view has no frames before it: the auto exposure as it settles on this one
            exposure_s, auto_gain = sensor.ExposureControl().settle(frame, spec, light)
            gain_db += auto_gain
        cfg = spec.processing()
        if cfg.tone == "srgb" and cam.get("isp_exposure", "fixed") == "auto":   # asked: the 99th percentile to white, as a phone does
            import dataclasses
            cfg = dataclasses.replace(cfg, exposure="auto")
        elif cfg.tone == "srgb":
            # a machine vision camera's output is its raw scaled to 8 bits: no digital re-exposure after the sensor's
            # own (the ISP's "auto" stretches the 99th percentile to white, which lifts a dark frame again)
            import dataclasses
            cfg = dataclasses.replace(cfg, exposure=float(cam.get("isp_gain", 1.0)))
        # the camera pipeline the robot's cameras run too (hw.offload.develop). "binning": sensor pixels one rendered
        # pixel stands for (4: the 2048-wide sensor read out at 512), their noise averaged; 1 (default) one pixel
        from .hw import offload
        raw, img = offload.develop(spec, light, float(exposure_s), gain_db, int(cam.get("seed", view.get("seed", 0))),
                                   float(cam.get("binning", 1.0)), intrinsics, pose, 0.0, bool(cam.get("noise", True)),
                                   int(cam.get("unit", 0)), cfg)
        img = np.asarray(img)
        if img.dtype != np.uint8:
            img = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
        told = {"rgb": img, "exposure": np.array([raw.exposure_s, raw.gain_db], np.float32)}
        if mosaic is not None:   # what the sensor puts out, and what its maker's SDK makes of it, at half the size
            pol = isp.polarization(raw)
            told.update(camera_raw=raw.data, **{f"camera_{k}": np.asarray(pol[k], np.float32) for k in ("s0", "s1", "s2")})
        return told

    @staticmethod
    def _prism_image(view: dict, cam: dict, out: dict, jai=None) -> dict[str, np.ndarray]:
        """A view's "camera" that is a JAI Fusion: both channels as the camera puts them out (hw.jai_picture), each at its own auto exposure.
        "rgb" (uint8, gamma and black level in), "nir_camera" (uint8, the same of the near-infrared sensor), "nir_linear" (float32 0..1, before
        gamma, the black level off: for a policy that tone-maps near-infrared itself), "exposure" and "nir_exposure" ([seconds, gain dB]). The
        reply's "radiance" and "nir" stay the render's light. Options: "gamma" (0.45), "black_level" (a share of the range, 16/1023 assumed),
        "max_exposure_s" (0.03), "max_gain_db" (24), "exposure_s" (that time, auto gain), "noise", "seed", "unit"; "exposure" and
        "nir_exposure" ([seconds, dB]: held), "target" (the two meters'), "optics" (_prism_lens). "meter": what each channel's meter read.
        ``jai``: what develops a JaiPictures' frame (_develop_jai; None: the camera itself, on the host)."""
        if out.get("radiance") is None or out.get("nir") is None:
            raise ValueError('"camera": a JAI Fusion needs the view in "mode": "rgb" with "bands": "both"')
        if cam.get("lens"):
            raise ValueError('"camera": {"lens"} is not made for a JAI Fusion yet')
        camera, seed = Renderer._prism_camera(view, cam)
        if out.get("jai") is not None:   # made behind the render already (_start)
            got = out["jai"]
        else:
            light = (*Renderer._prism_lit(view, cam, np.asarray(out["radiance"])[..., :3], np.asarray(out["nir"])), seed)
            got = jai(camera, *light) if jai is not None else camera(*light)
        told = {k: np.array([v["exposure_ms"] / 1e3, v["gain_db"]], np.float32) for k, v in got["exposure"].items()}
        return {"rgb": got["rgb"], "nir_camera": got["nir"], "nir_linear": got["nir_linear"], "exposure": told["rgb"], "nir_exposure": told["nir"],
                "meter": np.array([got["exposure"][k].get("level", 0.0) for k in ("rgb", "nir")], np.float32)}

    @staticmethod
    def _prism_lens(view: dict, cam: dict) -> tuple | None:
        """(map_x, map_y, falloff) of a JAI view's "optics" ({"width", "height", "fx", "fy", "cx", "cy", "dist", "falloff"}: the camera's intrinsics; the
        view is the pinhole render that holds them, hw.optics.render_plan), or None. The picture is then the lens's, at its own size."""
        o = cam.get("optics")
        if not o:
            return None
        from .hw import config, optics, sensor
        k = optics.Intrinsics(int(o["width"]), int(o["height"]), *(float(o[n]) for n in ("fx", "fy", "cx", "cy")), tuple(float(v) for v in o.get("dist", ())))
        size = (int(view["width"]), int(view["height"]))
        if not (16 <= k.width <= size[0] and 16 <= k.height <= size[1]):
            raise ValueError('"camera": {"optics"} must be 16 pixels or more and no larger than the view')
        falloff = float(o["falloff"]) if "falloff" in o else float(config.CAMERAS[cam["model"]]().lens.falloff)
        key = (k, size, falloff)
        if key not in PRISM_LENSES:
            plan = optics.render_plan(k, canvas=size)
            if (plan.width, plan.height) != size:
                raise ValueError(f'"camera": {{"optics"}} needs a view of {plan.width} x {plan.height}, not {size[0]} x {size[1]}')
            if len(PRISM_LENSES) > 8:
                PRISM_LENSES.clear()
            PRISM_LENSES[key] = (plan.map_x, plan.map_y, sensor.vignetting(k, falloff).astype(np.float32))
        return PRISM_LENSES[key]

    @staticmethod
    def _prism_lit(view: dict, cam: dict, radiance, nir) -> tuple:
        """A finished render's light as the camera's lens images it (_prism_lens), on the host."""
        lens = Renderer._prism_lens(view, cam)
        if lens is None:
            return radiance, nir
        from .hw import optics
        radiance, nir = (optics.remap(np.ascontiguousarray(a, np.float32), *lens[:2]) for a in (radiance, nir))
        return radiance * lens[2][..., None], nir * lens[2]

    def _jai_queue(self, jai: tuple, radiance, nir, h: int, w: int) -> tuple:
        """A JAI Fusion's picture (``jai``: _jai_behind) of light on the GPU, flat arrays: (what is read back, what unpacks it)."""
        dr = self.dr
        tidy = lambda v: dr.clip(dr.select(dr.isnan(v), 0.0, v), 0.0, 6e4)
        got, unpack = self._jai_on_gpu().queue(jai[0], *self._jai_light(tidy(radiance), tidy(nir), h, w, jai[2]), jai[1])
        return (got if self.readback is None else self.readback.start(got, (dr.width(got),)), unpack)

    def _jai_light(self, radiance, nir, h: int, w: int, lens) -> tuple:
        return (radiance, nir, h, w) if lens is None else self._jai_on_gpu().through_lens(radiance, nir, h, w, lens)

    def develop_images(self, camera: dict, radiance: np.ndarray, nir: np.ndarray) -> dict:
        """POST /v1/develop: a finished render (a mean of passes) through a JAI Fusion, as a view's "camera" takes its own render."""
        if radiance.ndim != 3 or radiance.shape[2] != 3 or nir.shape != radiance.shape[:2]:
            raise ValueError("radiance H x W x 3 and nir H x W of one render")
        view = {"camera": camera, "width": radiance.shape[1], "height": radiance.shape[0]}
        return self._prism_image(view, camera, {"radiance": radiance, "nir": nir}, self._develop_jai)

    @staticmethod
    def _prism_camera(view: dict, cam: dict) -> tuple:
        """(JaiPictures, seed) of a view's JAI "camera" options; ValueError for one out of range."""
        from .hw.jai_picture import JaiPictures
        gamma, top_s, top_db = float(cam.get("gamma", 0.45)), float(cam.get("max_exposure_s", 0.03)), float(cam.get("max_gain_db", 24.0))
        black = cam.get("black_level")
        if not 0.45 <= gamma <= 1.0 or not 1e-4 <= top_s <= 8.0 or not 0.0 <= top_db <= 24.0 or (black is not None and not 0.0 <= float(black) <= 0.25):
            raise ValueError('a JAI Fusion: "gamma" 0.45..1, "max_exposure_s" 0.0001..8, "max_gain_db" 0..24, "black_level" 0..0.25')
        fixed = cam.get("exposure_s")
        limits = {"exposure_limits": (float(fixed), float(fixed)) if fixed else (1.0e-4, top_s), "gain_limits": (0.0, top_db)}
        both = []
        for name in ("exposure", "nir_exposure"):   # [seconds, dB]: this frame's setting, held (a robot's own auto exposure); "target": the meter's
            held, one = cam.get(name), dict(limits)
            if held is not None:
                t, g = float(held[0]), float(held[1])
                if not 1e-5 <= t <= 8.0 or not 0.0 <= g <= 24.0:
                    raise ValueError(f'a JAI Fusion: "{name}" [seconds 0.00001..8, dB 0..24]')
                one = {"exposure_limits": (t, t), "gain_limits": (g, g)}
            both.append(one)
        if cam.get("target") is not None:
            both[0]["target"], both[1]["target"] = (min(max(float(v), 1e-3), 1.0) for v in cam["target"])
        camera = JaiPictures(cam["model"], exposure=both[0], nir_exposure=both[1], black_level=None if black is None else float(black), gamma=gamma,
                             noise=bool(cam.get("noise", True)), unit=int(cam.get("unit", 0)))
        return camera, int(cam.get("seed", view.get("seed", 0)))

    def _develop_jai(self, camera, radiance, nir, seed: int) -> dict:
        """A JAI Fusion's picture (hw.jai_picture.JaiPictures), on the render thread's GPU when it can be (JAI_GPU). On a request's thread."""
        from .hw.jai_gpu import JaiGpu
        if not (JAI_GPU and self.freeze and JaiGpu.supports(camera)):
            return camera(radiance, nir, seed)
        return self.executor.submit_pipelined(self._jai_on_gpu().start, camera, radiance, nir, seed).result()

    def _jai_on_gpu(self):
        from .hw.jai_gpu import JaiGpu
        if "_jai_gpu" not in self.__dict__:
            self._jai_gpu = JaiGpu(self.mi, static_cache)
        return self._jai_gpu

    def _flir_behind(self, view: dict) -> dict | None:
        """How a mosaic view's polarization camera takes it, as _camera_image reads the same options, when its picture can be made right
        behind the denoiser (hw.flir_gpu); None: there, from the finished reply."""
        import dataclasses
        from .hw.flir_gpu import FlirGpu
        cam = view.get("camera")
        cam = {"model": cam} if isinstance(cam, str) else cam
        if not (FLIR_GPU and self.freeze and isinstance(cam, dict)) or not str(view.get("polar_paths", "")).startswith("mosaic") \
                or cam.get("isp_exposure", "fixed") == "auto":
            return None
        spec = self.camera_spec(cam)
        cfg = spec.processing() if getattr(spec, "polarized", False) else None
        if cfg is None or cfg.tone != "srgb":
            return None
        cfg = dataclasses.replace(cfg, exposure=float(cam.get("isp_gain", 1.0)))
        if not FlirGpu.supports(spec, cfg):
            return None
        seconds, options = cam.get("exposure_s"), {}
        if seconds and cam.get("auto_gain"):
            options["limits"] = {"exposure_limits": (float(seconds), float(seconds))}
        elif seconds:
            options["setting"] = (float(seconds), 0.0)
        return {"spec": spec, "cfg": cfg, "gain_db": float(cam.get("gain_db", 0.0)), "noise": bool(cam.get("noise", True)),
                "seed": int(cam.get("seed", view.get("seed", 0))), "binning": float(cam.get("binning", 1.0)), **options}

    def _develop_flir(self, plan: dict, planes, h: int, w: int, hfov_deg: float) -> tuple:
        """Queue a polarization camera's picture of a denoised mosaic still on the GPU (``planes``: R, G, B one after the other)."""
        import drjit as dr
        from .hw import sensor
        from .hw.flir_gpu import FlirGpu
        from .hw.optics import Intrinsics
        mi = self.mi
        if "_flir_gpu" not in self.__dict__:
            self._flir_gpu, self._flir_tables = FlirGpu(mi, static_cache), {}
        options = dict(plan)
        spec, cfg = options.pop("spec"), options.pop("cfg")
        key = (h, w, round(hfov_deg, 6), float(spec.lens.falloff), spec.sensor.cfa)
        if key not in self._flir_tables:
            fx = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
            fall = sensor.vignetting(Intrinsics(w, h, fx, fx, (w - 1) / 2, (h - 1) / 2), spec.lens.falloff)
            colour = sensor.mosaic(spec.sensor.cfa, h, w, spec.sensor.polarizer_deg)[0]
            if len(self._flir_tables) > 8:
                self._flir_tables.clear()
            self._flir_tables[key] = (mi.Float(np.ascontiguousarray(fall, np.float32).ravel()),
                                      mi.UInt32((colour * (h * w) + np.arange(h * w).reshape(h, w)).astype(np.uint32).ravel()))
        fall, at = self._flir_tables[key]
        got, unpack = self._flir_gpu.queue(spec, cfg, dr.gather(mi.Float, planes, at), fall, h, w, **options)
        return (got if self.readback is None else self.readback.start(got, (dr.width(got),))), unpack

    @staticmethod
    def _half_reply(view: dict, dtype) -> bool:
        """Whether a view's images go from the render to the reply as they are, in float16: no preview, camera or scaling reads them."""
        return dtype == np.float16 and not view.get("preview", True) and not view.get("camera") and not view.get("temporal") \
            and not view.get("upscale") and float(view.get("render_scale", 1.0)) == 1.0

    def _jai_behind(self, view: dict):
        """(JaiPictures, seed) when a view's "camera" is a JAI Fusion whose picture can be made right behind its render, light and picture
        read back together; None: as _camera_image does it, from the finished reply."""
        from .hw import config
        from .hw.jai_gpu import JaiGpu
        cam = view.get("camera")
        cam = {"model": cam} if isinstance(cam, str) else cam
        if not (JAI_GPU and self.freeze and isinstance(cam, dict) and str(cam.get("model", "")).startswith("jai_")) or cam.get("lens") \
                or cam["model"] not in config.CAMERAS or view.get("bands") != "both" or view.get("temporal") or view.get("upscale") \
                or float(view.get("render_scale", 1.0)) != 1.0:
            return None
        camera, seed = self._prism_camera(view, cam)
        return (camera, seed, self._prism_lens(view, cam)) if JaiGpu.supports(camera) else None

    # the outputs _finish handles itself (converted, left out on request, or internal); everything else passes through
    FINISHED_KEYS = frozenset({"rgb_src", "s0", "s1", "s2", "s3", "radiance", "nir", "nir_s0", "nir_s1", "nir_s2", "nir_s3",
                               "depth", "lidar", "albedo", "normal", "instance", "material"})

    @staticmethod
    def _finish(mode: str, out: dict, dtype, preview: bool | str = True, s3: bool = True) -> dict[str, np.ndarray]:
        """``preview=False`` skips the dataset preview recipe (about 40 ms at 512x384); the client then
        tonemaps the radiance itself (MatterSim.setPreviewEnabled). ``preview="quick"`` (rgb mode) is stokes.quick_preview. ``s3=False`` leaves S3 (circular
        polarization, which a viewer does not show) out of the reply: a quarter less to encode and send."""
        stokes_keys = ("s0", "s1", "s2", "s3") if s3 else ("s0", "s1", "s2")
        result = {k: v.astype(dtype) for k, v in out.items()
                  if k == "nir" or (k.startswith("nir_s") and (s3 or k != "nir_s3"))}
        if "depth" in out:  # metres, float32 whatever the Stokes dtype (float16 steps 8 mm at 10 m)
            result["depth"] = out["depth"]
        for k in ("albedo", "normal", "instance", "material"):   # a view's "aov": float32 / int32 whatever the dtype
            if k in out:
                result[k] = out[k]
        # any other output a render path adds (a new sensor's: a ToF phasor, a transient histogram ...) goes out as it is:
        # a new modality does not have to be listed here
        for k, v in out.items():
            if k not in Renderer.FINISHED_KEYS and k not in result and isinstance(v, np.ndarray):
                result[k] = v
        if "lidar" in out:  # H x W x 6 (Resident.LIDAR_CHANNELS), float32
            result["lidar"] = out["lidar"]
        if mode == "rgb":
            if "radiance" in out:
                rad = out["radiance"]
                result["radiance"] = rad.astype(dtype)
                if preview == "quick":   # the percentile exposure and sRGB alone: no hole filling or despeckle (a third of the time)
                    result["rgb"] = stokes.quick_preview(rad, percentile=0.995)
                elif preview:
                    result["rgb"] = stokes.rgb_preview(rad, rad, np.zeros_like(rad), np.zeros_like(rad),
                                                       percentile=0.995, blur=0.0)
            return result
        if "s0" in out:
            result.update({k: out[k].astype(dtype) for k in stokes_keys if k in out})   # (S0 alone: the Solid preview)
            if preview:
                result["rgb"] = stokes.rgb_preview(out["rgb_src"], out["s0"], out["s1"], out["s2"])
        return result

    def _recordings(self) -> tuple:
        """Each resident scene with its frozen functions' recordings counted: a change means a load or a new recording."""
        try:
            return tuple((id(r), sum(getattr(f, "n_recordings", 0) for d in list(vars(r).values()) if isinstance(d, dict)
                                     for f in list(d.values()))) for r in list(self.cache.values()))
        except RuntimeError:   # changed while counted (the GPU thread): count it as a change
            return (None,)

    def _give_back(self) -> None:
        """Dr.Jit's cached GPU buffers handed back (GIVE_BACK), on the GPU thread once its work is done."""
        # (nvidia-smi shows it by the next request: the buffers of the frame just made are let go after this)
        self.dr.sync_thread()
        self.dr.flush_malloc_cache()
        print("[memory] cached GPU buffers given back after a load or a new recording", flush=True)

    def render_views(self, views: list[dict], dtype) -> tuple[list[dict[str, np.ndarray]], dict[str, float]]:
        """Consecutive views with the same scan, variant, mode, size, spp, seed and denoiser share one
        render call (see Resident.render_many). Timing sums over calls."""
        if GIVE_BACK:
            grew = self._recordings()
            try:
                return self._render_views(views, dtype)
            finally:
                if self._recordings() != grew:
                    self.executor.submit(self._give_back).result()
        return self._render_views(views, dtype)

    def _render_views(self, views: list[dict], dtype) -> tuple[list[dict[str, np.ndarray]], dict[str, float]]:
        temporal = {}   # a view's "temporal": {"stream"}: rendered raw with its depth, denoised against its stream (_temporal)
        for n, v in enumerate(views):
            if v.get("temporal") is not None:
                temporal[n] = self._temporal_check(v)
                views[n] = dict(v, denoise=False, depth=True, cap_passes=v.get("cap_passes", False))   # (denoised after: see _check)
        blur = {}   # a moving camera's motion blur (its "camera": {"motion"}), unless the view brings its own shutter_path
        lens = {}   # "camera": {"lens": true}: the pinhole that holds the lens's rays is rendered, then resampled into its picture
        scaled = {}  # "render_scale" s < 1 (and/or "upscale"): rendered at s of the size, then brought to the size asked for
        for n, v in enumerate(views):
            s = float(v.get("render_scale", 1.0))
            if s != 1.0 or v.get("upscale"):
                if not 0.2 <= s <= 1.0:
                    raise ValueError("render_scale is 0.2..1")
                if isinstance(v.get("camera"), dict) and v["camera"].get("lens"):
                    raise ValueError('"render_scale"/"upscale" and "camera": {"lens"} are not combined yet')
                w0, h0 = int(v["width"]), int(v["height"])
                up = bool(v.get("upscale"))
                scaled[n] = (w0, h0, up, bool(v.get("denoise")))
                # the upscaling denoiser takes the raw image: the server's own denoise is off for it
                views[n] = v = dict(v, width=max(2, 2 * round(s * w0 / 2)), height=max(2, 2 * round(s * h0 / 2)),
                                    denoise=bool(v.get("denoise")) and not up,
                                    **({"cap_passes": False} if up and v.get("denoise") and "cap_passes" not in v else {}))
            if isinstance(v.get("camera"), dict) and v["camera"].get("lens"):
                k, plan = self.camera_lens_plan(v)
                lens[n] = (k, plan)
                views[n] = v = dict(v, width=plan.width, height=plan.height, hfov_deg=plan.hfov_deg)
            if isinstance(v.get("camera"), dict) and v["camera"].get("motion") and not v.get("shutter_path"):
                path, t_exp = self.camera_motion_path(v)
                blur[n] = (t_exp, len(path) if path else 1)
                if path:
                    views[n] = v = dict(v, shutter_path=path)
                if not v["camera"].get("exposure_s"):   # the sensor's exposure is the one the blur was made with
                    views[n] = dict(v, camera=dict(v["camera"], exposure_s=t_exp, auto_gain=True))
        checked = [self._check(v) for v in views]
        results, total = [], {}

        def batchable(key):   # the key without the field of view: path-traced views of different lenses share a call
            return key[:5] + (None,) + key[6:] if key[9][18] == "path" else key
        i = 0
        while i < len(checked):
            key = checked[i][0]
            j = i + 1
            while j < len(checked) and batchable(checked[j][0]) == batchable(key) and not str(key[9][-1]).startswith("mosaic"):
                j += 1
            hfovs = [k[5] for k, _ in checked[i:j]]
            done = self.executor.submit_pipelined(self._start, key, [c for _, c in checked[i:j]],
                                                  time.perf_counter(),
                                                  any(bool(v.get("depth")) for v in views[i:j]), hfovs,
                                                  any(bool(v.get("resident_only")) for v in views[i:j]),
                                                  any(bool(v.get("aov")) for v in views[i:j]),
                                                  self._jai_behind(views[i]) if j == i + 1 else None,
                                                  j == i + 1 and self._half_reply(views[i], dtype),
                                                  self._flir_behind(views[i]) if j == i + 1 else None).result()
            outs, kernels, render_s, denoise_s = done() if callable(done) else done  # (see _start: assemble)
            self._keep_last(key, checked[i][1], outs[0] if outs else None, views[i])
            t0 = time.perf_counter()
            for n, out in enumerate(outs):
                if i + n in temporal:
                    out = self._temporal(key[2], temporal[i + n], views[i + n], checked[i + n][1], out)
                result = self._finish(key[2], out, dtype, self._preview_of(views[i + n]), bool(views[i + n].get("s3", True)))
                if "temporal" in out:
                    result["temporal"] = out["temporal"]
                if i + n in scaled:   # the size asked for: the 2x upscaling denoiser (then Lanczos), or Lanczos alone
                    w0, h0, up, dn = scaled[i + n]
                    out = self._rescale(key[2], dict(out), w0, h0, up and dn)
                    for k_ in ("radiance", "s0", "s1", "s2", "s3", "depth", "albedo", "normal", "instance", "material"):
                        if k_ in out and k_ in result:
                            result[k_] = np.asarray(out[k_]).astype(result[k_].dtype)
                    if "radiance" in out and views[i + n].get("preview", True) and not views[i + n].get("camera"):
                        result.update({k_: v_ for k_, v_ in self._finish(key[2], {"radiance": out["radiance"]}, np.float32,
                                                                       self._preview_of(views[i + n])).items() if k_ == "rgb"})
                if i + n in lens:   # the lens's picture of the wider pinhole render: radiance, and the camera image from it
                    k, plan = lens[i + n]
                    from .hw import optics
                    for key_ in ("radiance", "s0", "s1", "s2", "s3", "depth", "albedo", "normal"):
                        if key_ in out:
                            out = dict(out, **{key_: optics.remap(np.ascontiguousarray(out[key_], np.float32), plan.map_x, plan.map_y)})
                    result.update({k_: out[k_].astype(np.float32) for k_ in ("depth", "albedo", "normal") if k_ in out})
                    for k_ in ("instance", "material"):   # labels: the nearest render pixel, never a blend of two
                        if k_ in out:
                            yi = np.clip(np.rint(plan.map_y), 0, out[k_].shape[0] - 1).astype(np.int64)
                            xi = np.clip(np.rint(plan.map_x), 0, out[k_].shape[1] - 1).astype(np.int64)
                            result[k_] = out[k_][yi, xi]
                    for k_ in ("radiance", "s0", "s1", "s2", "s3"):
                        if k_ in result:
                            result[k_] = out[k_].astype(result[k_].dtype)
                if views[i + n].get("camera"):
                    result.update(self._camera_image(views[i + n], out, lens[i + n][0] if i + n in lens else None, self._develop_jai))
                if i + n in blur:   # [exposure seconds the blur spans, poses rendered (1: under a pixel, a still frame)]
                    result["motion_blur"] = np.array(blur[i + n], np.float32)
                results.append(result)
            timing = {"render_s": render_s, "denoise_s": denoise_s if key[8] else 0.0,
                      "post_s": time.perf_counter() - t0, **kernels, "calls": 1,
                      # what is left of the render call once kernels are accounted for: tracing the scene
                      # into JIT IR, plus readback. dr.freeze removes the tracing, codegen and compile parts.
                      "trace_s": (max(0.0, render_s - kernels["codegen_s"] - kernels["compile_s"] - kernels["gpu_s"])
                                  if self.kernel_history else 0.0)}
            for k, v in timing.items():
                total[k] = total.get(k, 0.0) + v
            i = j
        total["views"] = len(views)
        return results, total

    def _keep_last(self, key: tuple, c2w, out: dict | None, view: dict) -> None:
        """The last view rendered (whoever asked), for a viewer that only watches (GET /v1/last, /v1/last.jpg): a small
        tone-mapped JPEG and what it shows. Depth and LiDAR requests are not pictures and are left out."""
        try:
            if out is None or view.get("renderer", "path") not in ("path", "cycles", "raster", "solid"):
                return
            img = out.get("radiance") if out.get("radiance") is not None else out.get("s0")
            if img is None:
                return
            self.last_view = {"image": img, "meta": {
                "scan": key[0], "mode": key[2], "width": key[3], "height": key[4], "hfov_deg": key[5], "spp": key[6],
                "denoise": bool(key[8]), "camera_to_world": np.asarray(c2w, float).reshape(4, 4).round(4).tolist(),
                "time": time.time(), "seq": getattr(self, "last_view", {}).get("meta", {}).get("seq", 0) + 1}}
        except Exception as exc:  # noqa: BLE001 - a watcher's picture never fails a render
            print(f"[last] {type(exc).__name__}: {exc}", flush=True)

    @staticmethod
    def last_jpeg(last: dict) -> bytes:
        """A ``last_view`` as a JPEG, made when it is first asked for (made with every frame it took 6 ms of each)."""
        if "jpeg" not in last:
            from PIL import Image
            import io
            a = np.nan_to_num(np.asarray(last["image"], np.float32)[..., :3])
            a = a / max(float(np.percentile(a, 99)), 1e-6) * 0.9            # its own exposure: what it shows, not how bright
            a = np.clip(a, 0, 1) ** (1 / 2.2)
            buf = io.BytesIO()
            Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(buf, "JPEG", quality=85)
            last["jpeg"] = buf.getvalue()
        return last["jpeg"]

    def render(self, view: dict, dtype) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        results, timing = self.render_views([view], dtype)
        return results[0], timing


class SceneNotResident(RuntimeError):
    """A render asked ``resident_only`` for a scene the server does not hold (HTTP 409): nothing was loaded."""

    def __init__(self, scan: str, resident: list):
        super().__init__(f"scene {scan!r} is not resident (resident: {resident}); not loaded because resident_only was set")
        self.scan, self.resident = scan, resident


def sample_main_thread(period: float = 0.0005, every: float = 5.0) -> None:
    """OPTICALNAV_SAMPLER=1: where the render thread is, sampled, into the log every few seconds: the lines of this package it stood in, by
    their share (a measurement: where a frame's CPU goes and what waits for the GPU)."""
    import collections
    import sys
    main, here = threading.main_thread().ident, str(Path(__file__).parent)

    def run() -> None:
        count, last = collections.Counter(), time.monotonic()
        while True:
            f, stack = sys._current_frames().get(main), []
            while f is not None:
                if f.f_code.co_filename.startswith(here):
                    stack.append(f"{f.f_code.co_name}:{f.f_lineno}")
                f = f.f_back
            count[" < ".join(stack[:4])] += 1
            time.sleep(period)
            if time.monotonic() - last > every:
                n = sum(count.values())
                print(f"[sampler] {n} samples\n" + "\n".join(f"  {100 * c / n:5.1f} %  {k}" for k, c in count.most_common(22)), flush=True)
                count, last = collections.Counter(), time.monotonic()
    threading.Thread(target=run, name="sampler", daemon=True).start()
    # a wait inside Dr.Jit holds the GIL and is not sampled: the steps of a frame, timed
    spent, frames = collections.OrderedDict(), [0]

    def timed(owner, name: str) -> None:
        inner = getattr(owner, name)

        def outer(*args, **kw):
            t = time.perf_counter()
            try:
                return inner(*args, **kw)
            finally:
                if threading.get_ident() == main:
                    had = spent.get(name, (0.0, 0.0))
                    dt = 1000 * (time.perf_counter() - t)
                    spent[name] = (had[0] + dt, max(had[1], dt))
                    if name == "_start":
                        frames[0] += 1
                        if frames[0] % 50 == 0:
                            print("[steps] ms a frame (longest): " + "  ".join(f"{k} {v / 50:.1f} ({m:.0f})" for k, (v, m) in spent.items()), flush=True)
                            spent.clear()
        setattr(owner, name, outer if not isinstance(owner.__dict__.get(name), staticmethod) else staticmethod(outer))
    for owner, names in ((Resident, ("set_bodies", "set_objects", "_set_camera", "_write_assist", "_shutter_camera", "_restore_sensor", "pass_integrators",
                                     "launch", "guide_images", "finish")),
                         (Renderer, ("_denoise_gpu", "_jai_queue", "_jai_light", "_start", "object_shapes", "plan"))):
        for name in names:
            if hasattr(owner, name):
                timed(owner, name)
    from . import fireflies, readback
    timed(readback.AsyncReadback, "start")


def make_handler(renderer: Renderer, token: str | None = None, robot=None):
    """``robot``: a robot_host.RobotHost, the one robot of this server (None: no /v1/robot routes)."""
    session = SessionRecord()   # the viewer's scene, pose and settings (session_state.py)
    renderer.on_scene_loaded = lambda scan, variant: session.note_loaded(scan, variant)   # the scene the server holds is the session's

    def open_scene(view: dict) -> None:
        """Load a scene a viewer opened, by rendering the view it will ask for first (so its recording is made too)."""
        view.pop("resident_only", None)
        if session.get()["scene"] != view["scan"]:   # another was opened meanwhile
            return
        try:
            renderer.render_views([view], np.float32)
        except Exception as exc:  # noqa: BLE001 - told through the record
            print(f"[session] opening {view['scan']} failed: {type(exc).__name__}: {exc}", flush=True)
            session.note_load_error(view["scan"], f"{type(exc).__name__}: {exc}")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True   # a reply goes out in pieces: its last small one waited for the client's delayed ACK, 40 ms a frame

        def _authorized(self) -> bool:
            if not token:
                return True
            sent = self.headers.get("Authorization", "")
            if hmac.compare_digest(sent.encode(), f"Bearer {token}".encode()):
                return True
            self._json(401, {"error": "missing or wrong bearer token"})
            return False

        def log_message(self, fmt, *args):  # quieter than the default per-request stderr line
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json", headers: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_parts(self, code: int, parts: list, ctype: str, headers: dict | None = None):
            """A reply written piece by piece (each array's own buffer), never joined into one bytes object."""
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(sum(len(p) for p in parts)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            for part in parts:
                self.wfile.write(part)

        def _json(self, code: int, payload) -> None:
            self._send(code, json.dumps(payload).encode())

        def do_GET(self):
            if not self._authorized():
                return
            parts = [p for p in self.path.split("?")[0].split("/") if p]
            try:
                if parts == ["v1", "last"]:   # the last view rendered: what it shows (a watching viewer)
                    lv = getattr(renderer, "last_view", None)
                    return self._json(200, {"last": lv["meta"] if lv else None, "activity": ACTIVITY.snapshot()})
                if parts == ["v1", "session"]:   # ?since=<version>&wait=<s>: the record, once newer than ``since`` (long-poll)
                    q = dict(urllib.parse.parse_qsl(self.path.partition("?")[2]))
                    rec = session.get(int(q["since"]) if "since" in q else None, min(float(q.get("wait", "0")), 55.0))
                    resident = sorted({k[0] for k, _, _ in renderer.served()})
                    rec["resident"] = resident
                    # the scene is in the record and the server holds another (or none): a viewer renders nothing then, it
                    # shows /v1/last and offers to open the scene again
                    rec["diverged"] = bool(rec["scene"]) and rec["scene"] not in resident
                    return self._json(200, rec)
                if parts == ["v1", "last.jpg"]:
                    lv = getattr(renderer, "last_view", None)
                    if not lv:
                        return self._json(404, {"error": "nothing rendered yet"})
                    body = renderer.last_jpeg(lv)
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if parts == ["v1", "status"]:  # cheap; answers while a render, load or recording runs
                    served = renderer.served()
                    from . import blend_scenes
                    return self._json(200, {
                        "nir_materials": NIR_MATERIALS, "activity": ACTIVITY.snapshot(), "freeze": renderer.freeze, "freeze_spp": renderer.freeze_spp,
                        "converting": {k: dict(x) for k, x in list(blend_scenes.PROGRESS.items())},  # .blend conversions: fraction, stage
                        # every variant a resident scene renders (an active variant and its flash-off twin share one)
                        "resident": [list(k) for k, _, _ in served],
                        "preloading": list(getattr(renderer, "preloading", [])),  # --preload scenes still loading
                        # freeze recordings per variant: [spp, width, height] recorded for all its passes
                        "recorded": {"|".join(k): renderer.recorded(r, passes) for k, r, passes in served},
                        # freeze recordings made so far by the resident scenes (one per new spp, size and pass);
                        # a change that should replay leaves it unchanged
                        "recordings": sum(getattr(f, "n_recordings", 0) for r in list(renderer.cache.values())
                                          for f in list(r.frozen.values())),
                        # the memory guard's last exit (start_memory_guard), while that scene is refused
                        "memory_abort": last_abort(), "memory_used": round(machine_memory()[0], 3),
                        "server_rss_gb": round(host_rss_gb(), 2)})
                if parts == ["v1", "lights"]:  # ?scan=&x=&y=&z=&r=: the lights near a point of the scene (Resident.lights_near)
                    q = dict(urllib.parse.parse_qsl(self.path.partition("?")[2]))
                    res = next((r for k, r in reversed(list(renderer.cache.items())) if k[0] == q.get("scan")), None)
                    if res is None:
                        return self._json(404, {"error": "that scene is not loaded"})
                    pt = [float(q["x"]), float(q["y"]), float(q["z"])]
                    return self._json(200, {"lights": res.lights_near(pt, float(q.get("r", 1.5)))})
                if parts == ["v1", "instances"]:  # ?scan=: the names behind a view's "aov" instance and material indices
                    q = dict(urllib.parse.parse_qsl(self.path.partition("?")[2]))
                    res = next((r for k, r in reversed(list(renderer.cache.items())) if k[0] == q.get("scan")), None)
                    tab = getattr(res, "_instances", None)   # made on the render thread by the first view with "aov"
                    if tab is None:
                        return self._json(404, {"error": "no view with \"aov\" rendered of that scene since it loaded"})
                    return self._json(200, {"instances": ["(none)"] + tab["names"], "materials": ["(none)"] + tab["materials"],
                                            "note": "index 0: no surface; merged_<material> shapes are static geometry "
                                                    "merged by material, dyn_<name> one movable object each"})
                if parts == ["v1", "pick"]:  # ?x=&y=: what the last Solid frame shows at that pixel (raster.RasterScene.pick)
                    q = dict(urllib.parse.parse_qsl(self.path.partition("?")[2]))
                    scene = getattr(renderer, "last_solid", None)
                    if scene is None:
                        return self._json(404, {"error": "no Solid frame yet"})
                    return self._json(200, scene.pick(int(q["x"]), int(q["y"])))
                if parts[:2] == ["v1", "robot"] and robot is not None:   # the robot this server owns (robot_host.py)
                    q = dict(urllib.parse.parse_qsl(self.path.partition("?")[2]))
                    try:
                        return robot.get(self, parts[2:], q)
                    except (KeyError, ValueError, TypeError) as exc:
                        return self._json(400, {"error": f"{type(exc).__name__}: {exc}"})
                    except Exception as exc:  # noqa: BLE001
                        return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
                if parts == ["v1", "info"]:
                    return self._json(200, {
                        "robot": robot is not None,
                        "server": "opticalnav_sim", "mitsuba_variant": renderer.variant, "nir_materials": NIR_MATERIALS,
                        "mitsuba_version": getattr(getattr(renderer, "mi", None), "__version__", None),
                        "modes": renderer.variant_of, "path_nocaustics": renderer.has_nocaustics,
                        "mode_bands": {m: mode_bands(v, bool(renderer.has_rgb2nir)) for m, v in renderer.variant_of.items()},
                        "shared_rgb": getattr(renderer, "shared_rgb", False),   # the rgb mode renders the polarized scene unpolarized
                        "envmaps": sorted(renderer.envmaps), "nir": renderer.has_rgb2nir,
                        "active_split": getattr(renderer, "has_split", False),
                        "nir_defaults": NIR_DEFAULTS,
                        "drjit_freeze": renderer.freeze, "spp_chunk": SPP_CHUNK,
                        # scenes the Cycles backend can render (their .blend travels in the pack), what Blender holds
                        "cycles": {"scans": sorted(s for s in renderer.meta if getattr(renderer, "blend_of", lambda _: None)(s)),
                                   "gpu": getattr(renderer, "cycles_gpu", None), "device": getattr(renderer, "cycles_device", None),
                                   "loaded": (getattr(renderer, "cycles", None) or [None])[0]},
                        "scans": {s: renderer.variants(s) for s in renderer.meta},
                        "resident": [list(k) + [round(r.load_s, 1)] for k, r, _ in renderer.served()],
                        "preloading": list(getattr(renderer, "preloading", [])),
                    })
                if parts == ["v1", "scans"]:
                    return self._json(200, sorted(renderer.meta))
                if parts == ["v1", "blends"]:
                    return self._json(200, renderer.blend_list() if hasattr(renderer, "blend_list") else [])
                if len(parts) == 4 and parts[:2] == ["v1", "scans"] and parts[2] in renderer.meta:
                    scan = parts[2]
                    if parts[3] == "meta":
                        meta = dict(renderer.meta[scan])
                        meta["variants_available"] = renderer.variants(scan)
                        if hasattr(renderer, "scene_dir"):  # where a viewer on this machine finds tone frames, room map
                            meta["scene_dir"] = str(renderer.scene_dir(scan).resolve())
                        pool = renderer.pool(scan)
                        if pool:  # what a view's "mirrors" can show, and the R2R edges each glass wall blocks
                            meta["perturbation_pool"] = {
                                "density_max": pool["density_max"], "mirrors": len(pool["mirrors"]),
                                "wall_source": pool["wall_source"],
                                "glass": [{k: g[k] for k in ("id", "rank", "splits_r2r", "blocked_edges")}
                                          for g in pool["glass"]]}
                        return self._json(200, meta)
                    if parts[3] == "stats":  # the resident scene that renders this scan, if loaded
                        served = [(k, r, passes) for k, r, passes in renderer.served() if k[0] == scan]
                        if not served:
                            return self._json(200, {"scan": scan, "resident": False, "gpu": gpu_memory()})
                        r = served[0][1]
                        groups: dict[str, int] = {}
                        for g in r.groups.values():
                            groups[g] = groups.get(g, 0) + 1
                        weights = list(r.emitter_weights.values())
                        return self._json(200, {
                            "scan": scan, "resident": True, "name": r.name, "load_s": round(r.load_s, 1), **r.stats,
                            "light_groups": groups, "lamps_lit_from_parts": len(r.lamp_lights),
                            "emitter_weights": [round(min(weights), 3), round(max(weights), 3)] if weights else None,
                            "pool": {"mirrors": len(r.pool["mirrors"]), "glass": len(r.pool["glass"])} if r.pool else None,
                            "variants": sorted(k[1] for k, _, _ in served),
                            "recordings": sum(getattr(f, "n_recordings", 0) for f in list(r.frozen.values())),
                            "mitsuba_variant": renderer.variant, "gpu": gpu_memory()})
                    if parts[3] == "connectivity":
                        pack = getattr(renderer, "pack_of", {}).get(scan, renderer.pack)
                        path = pack / "connectivity" / f"{scan}_connectivity.json"
                        if not path.is_file():  # packed without a navigation graph (scene.json "spawn")
                            return self._json(404, {"error": f"{scan} has no navigation graph"})
                        return self._send(200, path.read_bytes())
                self._json(404, {"error": f"no route {self.path}"})
            except Exception as exc:  # noqa: BLE001 - report, keep serving
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

        def _denoise_post(self):
            """NPZ in (s0, s1, s2 or radiance, float16/32 HxWx3; nir_s0..2 HxW), the same arrays denoised out
            (float16 when every input is, else float32)."""
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_DENOISE_BODY:
                    raise ValueError(f"request body must be 1..{MAX_DENOISE_BODY} bytes")
                npz = np.load(io.BytesIO(self.rfile.read(length)))
                started = time.perf_counter()
                arrays = {k: npz[k] for k in npz.files}
                out = renderer.denoise_images(arrays)
                dtype = np.float16 if all(v.dtype == np.float16 for v in arrays.values()) else np.float32
                buf = io.BytesIO()
                np.savez(buf, **{k: np.asarray(v, dtype=dtype) for k, v in out.items()})
                self._send(200, buf.getvalue(), "application/octet-stream",
                           {"X-Render-Seconds": f"{time.perf_counter() - started:.4f}"})
            except (KeyError, ValueError, TypeError, OSError) as exc:
                self._json(400, {"error": f"{type(exc).__name__}: {exc}"})
            except Exception as exc:  # noqa: BLE001 - report, keep serving
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

        def _develop_post(self):
            """NPZ in (``radiance``, ``nir``, ``camera``: a view's "camera" as JSON text): Renderer.develop_images' pictures out, NPZ."""
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_DENOISE_BODY:
                    raise ValueError(f"request body must be 1..{MAX_DENOISE_BODY} bytes")
                npz = np.load(io.BytesIO(self.rfile.read(length)))
                out = renderer.develop_images(json.loads(str(npz["camera"])), npz["radiance"].astype(np.float32), npz["nir"].astype(np.float32))
                buf = io.BytesIO()
                np.savez(buf, **out)
                self._send(200, buf.getvalue(), "application/octet-stream", {})
            except (KeyError, ValueError, TypeError, OSError) as exc:
                self._json(400, {"error": f"{type(exc).__name__}: {exc}"})
            except Exception as exc:  # noqa: BLE001 - report, keep serving
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

        def do_POST(self):
            if not self._authorized():
                return
            route = self.path.split("?")[0].rstrip("/")
            if route == "/v1/develop":
                return self._develop_post()
            if route == "/v1/denoise":
                return self._denoise_post()
            if route.startswith("/v1/robot/") and robot is not None:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length) or b"{}")
                    return robot.post(self, [p for p in route.split("/") if p][2:], body, renderer.meta)
                except (KeyError, ValueError, TypeError) as exc:   # (json errors are ValueErrors)
                    return self._json(400, {"error": f"{type(exc).__name__}: {exc}"})
                except Exception as exc:  # noqa: BLE001
                    return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
            if route == "/v1/session":   # {"cmd": "open" | "set" | "close", ...}: an explicit command of a viewer (never a render)
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                    if body.get("load") is not None and (body.get("cmd") != "open" or not isinstance(body["load"], dict)
                                                         or body["load"].get("scan") != body.get("scene") or body["scene"] not in renderer.meta):
                        raise ValueError('"load" is the view an "open" loads its own scene with')
                    said = session.apply(body)
                    if body.get("load") is not None:
                        threading.Thread(target=open_scene, args=(dict(body["load"]),), name="session-open", daemon=True).start()
                    return self._json(200, said)
                except (SessionError, ValueError) as exc:
                    return self._json(400, {"error": str(exc)})
            if route == "/v1/lighting":  # {"scan", "scenario"}: what a lighting scenario does to that scene (lighting.py)
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                    from . import lighting as lighting_mod
                    scan = str(body["scan"])
                    if body.get("scenario") is None:   # the scene's lights by role, and the scenarios there are
                        roles, notes = renderer.lighting_roles(scan)
                        return self._json(200, {"scan": scan, "roles": roles, "summary": lighting_mod.summary(roles),
                                                "scenarios": {k: v.note for k, v in lighting_mod.SCENARIOS.items()},
                                                "random_mix": lighting_mod.DEFAULT_MIX})
                    return self._json(200, dict(renderer.lighting(scan, body["scenario"]), scan=scan))
                except (KeyError, ValueError, OSError) as exc:
                    return self._json(400, {"error": f"{type(exc).__name__}: {exc}"})
            if route == "/v1/blend":  # {"id": listed id | "path": file}: convert once, serve, answer the scene id
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                    scan = renderer.open_blend(str(body.get("id") or body["path"]))
                    return self._json(200, {"scan": scan, "variants": renderer.variants(scan)})
                except (KeyError, ValueError) as exc:
                    return self._json(400, {"error": f"{type(exc).__name__}: {exc}"})
                except SystemExit as exc:
                    return self._json(500, {"error": str(exc)})
                except Exception as exc:  # noqa: BLE001
                    return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
            if route == "/v1/bodies":  # {"name", "links": {...}} (bodies.py): a model views may then place
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                    return self._json(200, renderer.register_body(body["name"], body))
                except (KeyError, ValueError, TypeError) as exc:
                    return self._json(400, {"error": f"{type(exc).__name__}: {exc}"})
            if route == "/v1/gpu/free":  # {"backend": "cycles" | "mitsuba" | "all"}: hand that renderer's GPU memory back
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                    which = body.get("backend", "all")
                    if which not in ("cycles", "mitsuba", "all"):
                        raise ValueError("backend must be 'cycles', 'mitsuba' or 'all'")
                    freed = {"cycles": renderer.free_cycles() if which in ("cycles", "all") else False,
                             "mitsuba": renderer.free_mitsuba() if which in ("mitsuba", "all") else False}
                    return self._json(200, {"freed": freed, "gpu": gpu_memory()})
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
                except Exception as exc:  # noqa: BLE001
                    return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
            if route == "/v1/physics/refresh":   # {"scan"}: decisions set by hand changed (Renderer.refresh_physics)
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length) or b"{}")
                    out = renderer.refresh_physics(str(body["scan"]))
                    if robot is not None:   # the robot standing in it builds its push world again
                        robot.rebuild_physics(str(body["scan"]))
                    return self._json(200, out)
                except Exception as exc:  # noqa: BLE001
                    return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
            if route != "/v1/render":
                return self._json(404, {"error": f"no route {self.path}"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    raise ValueError(f"request body must be 1..{MAX_BODY} bytes")
                req = json.loads(self.rfile.read(length))
                views = req["views"]
                if not 0 < len(views) <= MAX_VIEWS:
                    raise ValueError(f"1..{MAX_VIEWS} views per request")
                dtype = {"float16": np.float16, "float32": np.float32}[req.get("stokes_dtype", "float16")]
                started = time.monotonic()
                results, total = renderer.render_views(views, dtype)
                arrays = {f"{k}_{i}": v for i, result in enumerate(results) for k, v in result.items()}
                t_enc = time.perf_counter()
                if req.get("format") == "raw":  # header + raw bytes: no zip to build here or to unpack there
                    arrays = {k: np.ascontiguousarray(v) for k, v in arrays.items()}
                    header, offset = [], 0
                    for k, v in arrays.items():
                        header.append([k, v.dtype.str, list(v.shape), offset, v.nbytes])
                        offset += v.nbytes
                    head = json.dumps(header).encode()
                    total["encode_s"] = time.perf_counter() - t_enc
                    self._send_parts(200, [len(head).to_bytes(8, "little"), head] + [memoryview(v).cast("B")
                                                                                     for v in arrays.values()],
                                     RAW_ARRAYS_TYPE,
                                     {"X-Render-Seconds": f"{time.monotonic() - started:.4f}",
                                      "X-Render-Timing": json.dumps({k: round(v, 4) for k, v in total.items()})})
                    return
                buf = io.BytesIO()
                np.savez(buf, **arrays)
                total["encode_s"] = time.perf_counter() - t_enc
                self._send(200, buf.getvalue(), "application/octet-stream",
                           {"X-Render-Seconds": f"{time.monotonic() - started:.4f}",
                            "X-Render-Timing": json.dumps({k: round(v, 4) for k, v in total.items()})})
            except SceneNotResident as exc:   # a viewer asked for a scene another client's request has since replaced
                self._json(409, {"error": str(exc), "scan": exc.scan, "resident": exc.resident})
            except (KeyError, ValueError, TypeError) as exc:
                self._json(400, {"error": f"{type(exc).__name__}: {exc}"})
            except (BrokenPipeError, ConnectionResetError):  # the client left mid-reply (a viewer restarted)
                return
            except Exception as exc:  # noqa: BLE001
                # the whole chain in the log: a frozen recording's own error is the cause, its message only "see above"
                import traceback
                print("[render] failed:\n" + "".join(traceback.format_exception(exc)), flush=True)
                cause = f" (cause: {type(exc.__cause__).__name__}: {exc.__cause__})" if exc.__cause__ is not None else ""
                self._json(500, {"error": f"{type(exc).__name__}: {exc}{cause}"})

    return Handler


def compact_on_start(renderer: Renderer, skip=()) -> None:
    """Compact every served scene that still needs it (tools/compact_assets.py), one subprocess per scene: its
    Mitsuba runs scalar_rgb, which must not switch this process's variant. Listed in /v1/status as the activity
    ``compacting <scan>`` meanwhile; renders wait in the queue."""
    import importlib.util
    import subprocess
    import sys

    tool = Path(__file__).resolve().parents[1] / "tools" / "compact_assets.py"
    if not tool.is_file():
        print("[compact] tools/compact_assets.py not found: scenes are served as they are", flush=True)
        return
    spec = importlib.util.spec_from_file_location("compact_assets", tool)
    compact = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compact)  # needs_compaction is a text scan; nothing of Mitsuba is imported
    todo = [s for s in sorted(renderer.meta) if s not in skip and not renderer.direct_scene(s)  # a converted .blend is served as it is
            and compact.needs_compaction(renderer.scene_dir(s))]
    print(f"[compact] {len(todo)} of {len(renderer.meta)} scenes need compacting: {todo}", flush=True)
    for scan in todo:
        started = time.monotonic()
        with ACTIVITY.doing(f"compacting {scan}"):
            done = subprocess.run([sys.executable, str(tool), "--pack", str(renderer.pack_of[scan]), "--scene", scan,
                                   "--if-needed"], check=False)
        if done.returncode == 0:
            renderer.reload_meta(scan)
            print(f"[compact] {scan} in {time.monotonic() - started:.0f} s", flush=True)
        else:
            print(f"[compact] {scan} failed (exit {done.returncode}): served as it is", flush=True)


def ser_lock(gpu: str, folder: str | None = None):
    """The right to run polarized kernels with shader execution reordering (SER) on a GPU: an open, locked file, or
    None when another server has it.

    With SER on (Dr.Jit's default on RTX 40 / 50), polarized OptiX kernels die of CUDA_ERROR_ILLEGAL_ADDRESS (700) when
    another process keeps the GPU busy, whatever that process runs, and not when they have it to themselves. Measured on
    driver 580.97 under WSL2 (2026-11-25), 1024 spp frames: next to another busy process 21 crashes in 159 frames; the
    same with SER off, none in 95; one server alone with SER on, none in 1005. Stock Mitsuba does it too (tools/ser_crash_repro.py), so it is not this server's doing.
    Another job on the GPU that is not one of ours cannot be seen here: --ser off is for that."""
    import fcntl
    import tempfile

    path = Path(folder or tempfile.gettempdir()) / f"opticalnav_ser_gpu{re.sub(r'[^0-9A-Za-z]+', '_', str(gpu))}.lock"
    f = open(path, "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", action="append", default=[],
                    help="scene pack directory (tools/build_pack.py output); repeat to serve several (a scene name "
                         "in two packs comes from the first)")
    ap.add_argument("--blend", action="append", default=[], metavar="[ID=]FILE",
                    help="serve a scene straight from its .blend (repeatable): converted once by tools/blend_to_pack.py into the blend "
                         "pack (seconds to minutes the first time, then cached until the file changes), the id blend_<file name>; "
                         "the Cycles renderer renders the same file")
    ap.add_argument("--blend-dir", action="append", default=[], metavar="DIR",
                    help="offer every *.blend directly in DIR in the viewer's scene list (converted when chosen, not at start)")
    ap.add_argument("--blend-library", action="append", default=[], metavar="DIR",
                    help="a scene library (<series>/<id>/<file>.blend with MANIFEST*.json, as /bean/infinigen_invers3r): its scenes are "
                         "listed too; a file is opened only as a copy (opticalnav_sim/blend_paths.py). Also $OPTICALNAV_BLEND_LIBRARY")
    ap.add_argument("--blend-tsv", action="append", default=[], metavar="FILE",
                    help="offer the .blend files of a promoted_ref_scenes tsv (columns id, passed_blend) the same way")
    ap.add_argument("--blend-pack", type=Path, default=None,
                    help="where converted .blend scenes are kept (default packs/blend-cache); scenes already in it are served too")
    ap.add_argument("--no-compact", action="store_true",
                    help="serve scenes as they are: by default a scene not yet compacted (tools/compact_assets.py: "
                         "OBJ meshes, textures not named by content) is compacted once at start, before it loads")
    ap.add_argument("--compact-skip", action="append", default=[], metavar="SCAN",
                    help="leave this scene out of the start-up compaction (another process is writing it)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18770)
    ap.add_argument("--variant", default=None,
                    help="polar-mode Mitsuba variant (default: cuda_rgb_polarized, else cuda_ad_rgb_polarized)")
    ap.add_argument("--rgb-variant", default=None, help="rgb-mode variant (default: cuda_rgb, else cuda_ad_rgb)")
    ap.add_argument("--modes", default="polar",
                    help="render modes this process serves: polar, rgb or polar,rgb. Two Mitsuba variants in one "
                         "process crashed on the OptiX 7 build, so run one server per mode there")
    ap.add_argument("--max-resident", type=int, default=1,
                    help="scenes kept loaded (1: the one shown; a frozen replay walks every loaded scene's shapes, so a "
                         "second one made every CS02 frame 74 ms of CPU instead of 6)")
    ap.add_argument("--preload", action="append", default=[], help="SCAN[:VARIANT[:MODE]] to load at start (repeatable)")
    ap.add_argument("--ser", choices=["on", "off"], default="on",
                    help="shader execution reordering. On: the fast way, for a GPU no other CUDA job is busy on. Off: for a "
                         "GPU shared with other work (a second server, training): with it on, polarized kernels die of "
                         "CUDA error 700 about once a minute there; off they do not, and take 2.8 times as long")
    ap.add_argument("--freeze", choices=["auto", "on", "off"], default="auto",
                    help="replay renders with dr.freeze (auto: when this Dr.Jit has it)")
    ap.add_argument("--freeze-spp", type=int, default=16,
                    help="record frozen renders at this spp only: a request for a multiple of it replays that "
                         "recording several times (new seeds, averaged) instead of recording again; 0 records each spp")
    ap.add_argument("--sun-deg", type=float, default=8.0,
                    help="spread an environment map's sun over a Gaussian of this many degrees, keeping its power: "
                         "sunlight through window glass otherwise renders as fireflies (0: as the file has it)")
    ap.add_argument("--default-sky", default="urban_street_01", metavar="MAP",
                    help="an --envmaps map (file stem) used as the sky of the simulator's own scenes (staged without "
                         "a render) when a view asks for the scene's own environment; scaled to the constant sky's "
                         "mean radiance. Default urban_street_01: a street behind the windows (kloofendal_48d_partly_cloudy_puresky "
                         "was a white sheet). The dataset's scenes keep theirs")
    ap.add_argument("--default-sky-rotate", type=float, default=0.0, help="turn that sky about the vertical (degrees)")
    ap.add_argument("--lamp-power", choices=("importer", "blender"), default="blender",
                    help="'blender': the lights of the simulator's own scenes that carry metadata.light.energy glow at "
                         "Blender's power (flux energy / pi) instead of the importer's box radiance, which is 3 to 10 "
                         "times weaker. The dataset's scenes keep theirs")
    ap.add_argument("--alpha-power", type=float, default=2.0,
                    help="raise the microfacet alpha of the simulator's own scenes (the importer wrote Blender's "
                         "roughness r as alpha) to this power; 2 is Blender's r**2 (a glossy floor reflects the "
                         "windows instead of smearing them). Roughness textures are copied once to "
                         "~/.cache/opticalnav_sim/alpha_power. The dataset's scenes keep theirs")
    ap.add_argument("--fill-gain", type=float, default=2.0,
                    help="scale the radiance of the room softboxes (light_softbox_*, the importer's fill) of the "
                         "simulator's own scenes (default 2: against Cycles at AgX exposure 1, floorG, lphigh and stillroom come "
                         "within 1.15-1.85x of its brightness; at 1.0 within 1.4-2.3x, at 0 the fill's share "
                         "of the light and the noise it keeps down are gone). 1: the importer's own. The dataset's "
                         "scenes keep theirs")
    ap.add_argument("--default-depth", type=int, default=10,
                    help="path length of the simulator's own scenes when a view asks for the scene's own (0: its "
                         "own, 6): a pane of glass is two bounces now, a window and a room three more")
    ap.add_argument("--cycles-gpu", choices=("share", "exclusive"), default="share",
                    help="the Cycles backend (a view's renderer 'cycles', the scene's .blend in Blender) and the Mitsuba scenes "
                         "on one GPU. 'share': both stay loaded, and one that runs out of GPU memory takes it from the other "
                         "(Blender is stopped, or the resident scenes dropped) and retries. 'exclusive': using one frees the "
                         "other at once. POST /v1/gpu/free frees either by hand")
    ap.add_argument("--cycles-device", choices=("OPTIX", "CUDA"), default="OPTIX", help="Cycles' compute device")
    ap.add_argument("--envmaps", type=Path, default=None,
                    help="folder of .exr/.hdr environment maps a view may name (default: <pack>/envmaps)")
    ap.add_argument("--kernel-history", action="store_true",
                    help="record per-kernel codegen/compile/GPU times (X-Render-Timing gpu_s etc.). Reading them "
                         "synchronises the GPU every view, so views no longer overlap; use it for measurements")
    ap.add_argument("--token", default=os.environ.get("OPTICALNAV_SIM_TOKEN"),
                    help="require 'Authorization: Bearer <token>' (default $OPTICALNAV_SIM_TOKEN)")
    ap.add_argument("--robot", default=None,
                    help="the robot of /v1/robot/*: a registered configuration's name or the path of its robot.yaml (default: "
                         "$OPTICALNAV_ROBOT or ranger_mini)")
    ap.add_argument("--rig-calibration", default=os.environ.get("OPTICALNAV_RIG_CALIBRATION"),
                    help="an OpenCV multi-camera YAML: the robot's cameras' measured intrinsics and mounts "
                         "(default $OPTICALNAV_RIG_CALIBRATION; without it the datasheet mounts)")
    ap.add_argument("--no-robot", action="store_true", help="serve no /v1/robot routes")
    ap.add_argument("--allow-no-token", action="store_true",
                    default=os.environ.get("OPTICALNAV_SIM_ALLOW_NO_TOKEN") == "1",
                    help="listen beyond localhost without a token: anyone who can reach the port can render, convert a .blend "
                         "by path and free the GPU. Only on a network you trust (default $OPTICALNAV_SIM_ALLOW_NO_TOKEN=1)")
    args = ap.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.token:
        if not args.allow_no_token:
            raise SystemExit("refusing to listen beyond localhost without --token (HTTP has no other access control); "
                             "--allow-no-token on a network you trust")
        print(f"[server] WARNING: listening on {args.host} with no token: every host that reaches the port may use the server", flush=True)
    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    if not modes or any(m not in MODE_VARIANTS for m in modes):
        raise SystemExit(f"--modes must name polar and/or rgb, got {args.modes!r}")
    held = None   # kept open (and so locked) as long as the process lives
    if "polar" in modes and args.ser == "on":
        held = ser_lock(os.environ.get("CUDA_VISIBLE_DEVICES") or "0")
        if held is None:
            raise SystemExit("another render server with shader execution reordering on runs on this GPU: two of them kill each other "
                             "(CUDA error 700, about once a minute). Use that one, or start both with --ser off (2.8 times slower).")
    from . import blend_scenes
    packs = [Path(p).resolve() for p in args.pack]
    args.blend_dir = list(args.blend_dir) + [d for d in os.environ.get("OPTICALNAV_BLEND_DIRS", "").split(":") if d]
    args.blend_tsv = list(args.blend_tsv) + [f for f in os.environ.get("OPTICALNAV_BLEND_TSV", "").split(":") if f]
    blend_pack = Path(args.blend_pack or blend_scenes.DEFAULT_PACK).resolve()
    if args.blend:
        blend_scenes.prepare(args.blend, blend_pack)
    if (blend_pack / "scenes").is_dir() and blend_pack not in packs:
        packs.append(blend_pack)  # scenes converted earlier stay available
    if not packs and not (args.blend_dir or args.blend_tsv):
        raise SystemExit("nothing to serve: --blend FILE, --blend-dir DIR, --blend-tsv FILE or --pack DIR")
    if not packs:  # only a list of .blend files: the blend pack, empty until one is chosen
        (blend_pack / "scenes").mkdir(parents=True, exist_ok=True)
        packs.append(blend_pack)
    renderer = Renderer(packs, args.variant, args.max_resident, args.freeze, args.rgb_variant, modes,
                        kernel_history=args.kernel_history, envmap_dir=args.envmaps, sun_deg=args.sun_deg, default_sky=args.default_sky, default_sky_rotate=args.default_sky_rotate,
                        fill_gain=args.fill_gain, default_depth=args.default_depth, lamp_power=args.lamp_power, alpha_power=args.alpha_power,
                        freeze_spp=args.freeze_spp, cycles_gpu=args.cycles_gpu, cycles_device=args.cycles_device, ser=args.ser == "on")
    renderer.blend_pack = blend_pack
    start_memory_guard()
    start_host_trimmer()
    held = last_abort()
    if held:
        print(f"[memory] the last run exited at {100 * held['used']:.0f}% memory loading {held.get('scan')}: refused "
              f"for {ABORT_HOLD_S:.0f} s from then", flush=True)
    libraries = list(args.blend_library) + [p for p in os.environ.get("OPTICALNAV_BLEND_LIBRARY", "").split(os.pathsep) if p]
    renderer.blend_files = blend_scenes.listed(args.blend_dir, args.blend_tsv, libraries)
    renderer.blend_moves = {}
    for root in libraries:
        from . import blend_paths
        renderer.blend_moves.update(blend_paths.moves(root))
    # listen first: while --preload loads, /v1/status reports the load's progress and renders wait in the queue
    robot = None
    if not args.no_robot:
        from .robot_host import RobotHost
        host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host   # the robot asks this server as a script would
        robot = RobotHost(f"http://{host}:{args.port}", args.token, args.rig_calibration, args.robot, modes=sorted(renderer.variant_of))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(renderer, args.token, robot))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if os.environ.get("OPTICALNAV_SAMPLER"):
        sample_main_thread()
    print(f"[serve] http://{args.host}:{args.port}  modes={renderer.variant_of}  shared_rgb={renderer.shared_rgb}  scans={len(renderer.meta)}  "
          f"path_nocaustics={renderer.has_nocaustics}  freeze={renderer.freeze}  "
          f"kernel_history={renderer.kernel_history}  ser={renderer.ser}", flush=True)
    if not args.no_compact:
        compact_on_start(renderer, set(args.compact_skip))
    for item in args.preload:
        parts = item.split(":")
        renderer.preloading.append([parts[0], (parts[1:2] or ["base"])[0], (parts[2:3] or [modes[0]])[0]])
    while renderer.preloading:
        scan, variant, mode = renderer.preloading[0]
        print(f"[preload] {scan}:{variant}:{mode} in {renderer.preload(scan, variant, mode):.1f}s", flush=True)
        renderer.preloading.pop(0)
    try:
        renderer.executor.run_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
