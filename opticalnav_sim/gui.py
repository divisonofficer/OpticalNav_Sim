"""Browser GUI for driving the simulator by hand.

    python -m opticalnav_sim.gui --pack packs/opticalnav-v0.2 --server http://127.0.0.1:18770 [--port 18780]

Open http://127.0.0.1:18780. The page talks to this process, which holds one
MatterSim session and turns its Stokes frames into JPEGs (RGB preview, DoLP,
AoLP, S1/S0, S2/S0) and per-pixel readouts.

Rendering runs on its own, like a game loop: inputs (moves, turns, settings)
only change the simulator state and return at once, while a background loop
keeps ``--depth`` passes of the newest camera in flight on the render server.
Each pass is ``--pass-spp`` samples with its own seed; while the camera stays
put, passes accumulate into a running mean up to ``--target-spp``, and the next
input starts over. With two passes in flight the render server queues the next
view's kernels before reading back the last one, so its CPU work hides behind
the GPU. The page long-polls /api/state for new frames. Needs numpy and Pillow.
"""
from __future__ import annotations

import argparse
import contextlib
import hmac
import io
import json
import math
import os
import re
import statistics
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

from . import MatterSim, frames, stokes, tonemap
from .client import RenderClient

PAGE = Path(__file__).with_name("gui.html")
ACCUMULATED = ("s0", "s1", "s2", "nir_s0", "nir_s1", "nir_s2")  # summed over passes, shown as their mean
FIREFLY_BUCKETS = 8   # passes are dealt into this many sums; their per-pixel median tells a firefly from light
FIREFLY_K = 4.0       # a bucket brighter than this many times the median bucket is scaled down to it
FIREFLY_FLOOR = 1e-3  # radiance a dark pixel's buckets may reach before they count as one


def depth_edges(depth: np.ndarray, rel: float = 0.05, grow: int = 1) -> np.ndarray:
    """Pixels within ``grow`` pixels of a depth step of more than ``rel`` (or of a pixel with no surface): their colour
    mixes two surfaces while their depth is one of them, so a reprojection puts it in the wrong place."""
    z = np.asarray(depth, np.float64)
    H, W = z.shape
    e = np.zeros((H, W), bool)
    for dz, a, b in ((np.abs(np.diff(z, axis=0)), (slice(0, -1), slice(None)), (slice(1, None), slice(None))),
                     (np.abs(np.diff(z, axis=1)), (slice(None), slice(0, -1)), (slice(None), slice(1, None)))):
        ref = np.minimum(z[a], z[b])
        step = (dz > rel * np.maximum(ref, 1e-6)) | (z[a] <= 0) != (z[b] <= 0)
        e[a] |= step
        e[b] |= step
    for _ in range(grow):
        g = e.copy()
        g[1:] |= e[:-1]; g[:-1] |= e[1:]; g[:, 1:] |= e[:, :-1]; g[:, :-1] |= e[:, 1:]
        e = g
    return e


def reproject(prev_mean: dict, prev_depth: np.ndarray, prev_view: dict, depth: np.ndarray, view: dict,
              tol: float | None = None, bilinear: bool = True, edges: int = -1,
              cubic: bool = True) -> tuple[np.ndarray, dict]:
    """The previous camera's picture seen from the current one: (valid mask H x W, {key: H x W x C}). A pixel takes the
    previous picture's value where its surface (the current depth, m along the view axis) lands inside the previous
    camera and at the depth the previous camera saw there (within ``tol``); elsewhere it is invalid. Nearest pixel.
    Cameras as the render server's (frames.camera_at_position: columns right, up, -forward; pixel centres at
    u = (2 (x + .5) / W - 1) tan(hfov / 2), v = (1 - 2 (y + .5) / H) tan(hfov / 2) H / W)."""
    tol = TEMPORAL_DEPTH_TOL if tol is None else tol
    H, W = depth.shape[:2]
    M = np.asarray(view["camera_to_world"], np.float64).reshape(4, 4)
    t = math.tan(math.radians(float(view["hfov_deg"])) / 2.0)
    u = (2.0 * (np.arange(W) + 0.5) / W - 1.0) * t
    v = (1.0 - 2.0 * (np.arange(H) + 0.5) / H) * t * H / W
    uu, vv = np.meshgrid(u, v)
    z = np.asarray(depth, np.float64).reshape(H, W)
    right, up, fwd, eye = M[:3, 0], M[:3, 1], -M[:3, 2], M[:3, 3]
    P = eye + z[..., None] * (fwd + uu[..., None] * right + vv[..., None] * up)
    Mp = np.asarray(prev_view["camera_to_world"], np.float64).reshape(4, 4)
    Hp, Wp = prev_depth.shape[:2]
    tp = math.tan(math.radians(float(prev_view["hfov_deg"])) / 2.0)
    d = P - Mp[:3, 3]
    zp = d @ (-Mp[:3, 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        up_ = (d @ Mp[:3, 0]) / (zp * tp)
        vp_ = (d @ Mp[:3, 1]) / (zp * tp * Hp / Wp)
        xp = np.floor((up_ + 1.0) * Wp / 2.0).astype(np.int64, copy=False)
        yp = np.floor((1.0 - vp_) * Hp / 2.0).astype(np.int64, copy=False)
    inside = (z > 0) & (zp > 0) & (xp >= 0) & (xp < Wp) & (yp >= 0) & (yp < Hp) & np.isfinite(up_) & np.isfinite(vp_)
    xs, ys = np.clip(xp, 0, Wp - 1), np.clip(yp, 0, Hp - 1)
    pd = np.asarray(prev_depth, np.float64).reshape(Hp, Wp)
    seen = pd[ys, xs]
    valid = inside & (seen > 0) & (np.abs(seen - zp) <= tol * zp + 1e-3)
    if edges >= 0:   # pixels at a depth edge, in either camera, start from the new pass alone
        valid &= ~depth_edges(z, grow=edges) & ~depth_edges(pd, grow=edges)[ys, xs]
    if not bilinear:
        return valid, {k: a[ys, xs] for k, a in prev_mean.items()}
    # bilinear among the four nearest previous pixels whose depth agrees (nearest-pixel picking left about 0.1 relative
    # MSE of its own per step on PH56 at 1 degree a frame, and a moving camera reprojects every frame)
    with np.errstate(invalid="ignore"):
        fx = (up_ + 1.0) * Wp / 2.0 - 0.5
        fy = (1.0 - vp_) * Hp / 2.0 - 0.5
    x0, y0 = np.floor(np.nan_to_num(fx)).astype(np.int64), np.floor(np.nan_to_num(fy)).astype(np.int64)
    ax, ay = np.nan_to_num(fx) - x0, np.nan_to_num(fy) - y0
    wsum = np.zeros(z.shape)
    out = {k: np.zeros(a.shape[:2] and (H, W) + a.shape[2:], np.float64) for k, a in prev_mean.items()}
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        xi, yi = np.clip(x0 + dx, 0, Wp - 1), np.clip(y0 + dy, 0, Hp - 1)
        w = (ax if dx else 1 - ax) * (ay if dy else 1 - ay)
        dn = pd[yi, xi]
        ok = valid & (x0 + dx >= 0) & (x0 + dx < Wp) & (y0 + dy >= 0) & (y0 + dy < Hp) & (dn > 0) \
            & (np.abs(dn - zp) <= tol * zp + 1e-3)
        w = np.where(ok, w, 0.0)
        wsum += w
        for k, a in prev_mean.items():
            out[k] += (w[..., None] if a.ndim == 3 else w) * a[yi, xi]
    good = wsum > 1e-6
    for k, a in prev_mean.items():
        nearest = a[ys, xs]
        out[k] = np.where(good[..., None] if a.ndim == 3 else good,
                          out[k] / np.maximum(wsum, 1e-6)[..., None] if a.ndim == 3 else out[k] / np.maximum(wsum, 1e-6),
                          nearest).astype(np.float32)
    if not cubic:
        return valid, out
    # Catmull-Rom over the 4 x 4 previous pixels where all sixteen are this surface (bilinear elsewhere), held within the
    # inner 2 x 2's range (no ringing): resampled every frame, bilinear blurs the history a little more each time
    def cr(t):
        t2, t3 = t * t, t * t * t
        return ((-t3 + 2 * t2 - t) / 2, (3 * t3 - 5 * t2 + 2) / 2, (-3 * t3 + 4 * t2 + t) / 2, (t3 - t2) / 2)
    wx, wy = cr(ax), cr(ay)
    all_ok = valid.copy()
    taps = []
    for j in range(4):
        for i in range(4):
            xi, yi = x0 + i - 1, y0 + j - 1
            inside = (xi >= 0) & (xi < Wp) & (yi >= 0) & (yi < Hp)
            xc, yc = np.clip(xi, 0, Wp - 1), np.clip(yi, 0, Hp - 1)
            dn = pd[yc, xc]
            all_ok &= inside & (dn > 0) & (np.abs(dn - zp) <= tol * zp + 1e-3)
            taps.append((wx[i] * wy[j], xc, yc))
    for k, a in prev_mean.items():
        c = np.zeros((H, W) + a.shape[2:], np.float64)
        lo = np.full((H, W) + a.shape[2:], np.inf)
        hi = np.full((H, W) + a.shape[2:], -np.inf)
        for n, (w, xc, yc) in enumerate(taps):
            v = a[yc, xc]
            c += (w[..., None] if a.ndim == 3 else w) * v
            if n in (5, 6, 9, 10):   # the inner 2 x 2
                lo, hi = np.minimum(lo, v), np.maximum(hi, v)
        c = np.clip(c, lo, hi)
        keep = all_ok[..., None] if a.ndim == 3 else all_ok
        out[k] = np.where(keep, c, out[k]).astype(np.float32)
    return valid, out


def box_mean(a: np.ndarray, r: int) -> np.ndarray:
    """The mean over each pixel's (2r+1) x (2r+1) window (edges: the window inside the picture), by summed-area tables."""
    a = np.asarray(a, np.float64)
    H, W = a.shape[:2]
    c = np.zeros((H + 1, W + 1) + a.shape[2:])
    c[1:, 1:] = a.cumsum(0).cumsum(1)
    y0, y1 = np.clip(np.arange(H) - r, 0, H), np.clip(np.arange(H) + r + 1, 0, H)
    x0, x1 = np.clip(np.arange(W) - r, 0, W), np.clip(np.arange(W) + r + 1, 0, W)
    s = c[y1][:, x1] - c[y0][:, x1] - c[y1][:, x0] + c[y0][:, x0]
    n = ((y1 - y0)[:, None] * (x1 - x0)[None, :]).astype(np.float64)
    return s / (n[..., None] if a.ndim == 3 else n)


def clip_history(history: np.ndarray, current: np.ndarray, gamma: float, r: int = 2) -> np.ndarray:
    """``history`` held within the current pass's local mean +- ``gamma`` local standard deviations, per channel
    (variance clipping, as temporal antialiasing does): light that changed with the view (wet road, car paint) and a
    firefly the old picture kept are cut to what this pass's neighbourhood allows."""
    mu = box_mean(current, r)
    sd = np.sqrt(np.maximum(box_mean(np.asarray(current, np.float64) ** 2, r) - mu ** 2, 0.0))
    return np.clip(history, mu - gamma * sd, mu + gamma * sd).astype(np.float32)


def robust_mean(acc: dict[str, np.ndarray], counts) -> dict[str, np.ndarray]:
    """The mean of the accumulated passes, fireflies held back. ``acc[k]`` holds FIREFLY_BUCKETS sums of
    passes (dealt round-robin) and ``counts`` how many passes each holds. Per pixel and band, a bucket whose
    S0 (RGB luma, or the near-infrared S0) is above FIREFLY_K times the buckets' median (plus FIREFLY_FLOOR)
    is scaled down to that limit, all its Stokes components alike, so DoLP and AoLP keep. A firefly is one
    sample thousands of times the pixel's light: it lands in one bucket and lifts it far above the others,
    which light that is really there does not. The cost is a little of the light of rare, bright paths
    (caustics); the mean equals the plain one wherever no bucket stands out. Under three filled buckets
    there is no median to trust, and the plain mean is returned."""
    n = np.asarray(counts, dtype=np.float32)
    used = n > 0
    m, total = int(used.sum()), float(n[used].sum())
    # buckets fill from the first on: the filled ones are a slice (a view), not a copy of every sum
    pick = slice(0, m) if bool(used[:m].all()) else used
    out = {}
    for band, keys in (("s0", [k for k in acc if not k.startswith("nir_")]),
                       ("nir_s0", [k for k in acc if k.startswith("nir_")])):
        if not keys:
            continue
        # The plain mean first (the sums' sum over the samples), which is the answer wherever no bucket stands out:
        # nearly everywhere. Then only the pixels that can hold a bucket over the limit (its brightest bucket above
        # FIREFLY_K times its darkest: the median is no lower than the darkest) get their median, and those with a
        # bucket over K medians are summed again with that bucket scaled down. The same numbers as scaling every
        # bucket of every pixel, without the median and the products of the pixels that need neither.
        for k in keys:
            out[k] = (acc[k][pick].sum(axis=0) / total).astype(np.float32)
        if band not in acc or m < 3:
            continue
        sums = acc[band][pick]
        lum = (sums @ stokes.LUMA if sums.ndim == 4 else sums) / n[used].reshape(-1, 1, 1)
        maybe = np.nonzero(lum.max(axis=0) > FIREFLY_K * lum.min(axis=0) + FIREFLY_FLOOR)
        if not len(maybe[0]):
            continue
        some = lum[(slice(None),) + maybe]                                   # buckets x candidate pixels
        cap = FIREFLY_K * np.median(some, axis=0) + FIREFLY_FLOOR
        over = some > cap
        hit = over.any(axis=0)
        if not hit.any():
            continue
        at = tuple(a[hit] for a in maybe)
        scale = np.where(over[:, hit], cap[hit] / np.maximum(some[:, hit], 1e-12), 1.0)
        for k in keys:
            v = acc[k][pick][(slice(None),) + at]                            # buckets x pixels (x channels)
            out[k][at] = ((v * (scale[..., None] if v.ndim == 3 else scale)).sum(axis=0) / total).astype(np.float32)
    return out


CHANNELS = ("rgb", "dolp", "aolp", "s1", "s2", "nir", "nir_dolp", "nir_aolp")  # the older pane names
# the largest pass: a polarized path carries Mueller matrices (its wavefront memory, and a long pass delays a move);
# without polarization a pass of 256 samples is the server's own chunk (server.SPP_CHUNK)
MAX_PASS_SPP = {"polar": 64, "rgb": 256}
ONE_IMAGE = ("raster", "solid")   # renderers whose one image is the frame (no passes to add up)
SOLID_TONE = {"exposure": 0.8, "white": 1.0}   # the Solid preview's colours are display-referred (raster.render_solid)
# A camera's passes after its first wait until it has not moved for this long (s). A held key or a drag sends a move
# about every 20 ms, before a second pass of the camera could come back: sent at once, it was thrown away (two in five
# of the render server's passes, turning), and it held a slot the next camera's first pass then waited for.
STILL_S = 0.06
# The denoiser runs on a picture of at least this many samples. With the film's box filter (server.RFILTER) a 16 or 32 spp
# picture denoised into blotches (the noise left is coarse and the network smooths it into flat patches); from 64 spp
# on it is clean. Below, the raw mean is shown (fireflies held back).
DENOISE_MIN_SPP = int(os.environ.get("OPTICALNAV_DENOISE_MIN_SPP", "64"))
# Temporal reuse (live view, path tracer): a new camera's first pass starts from the last camera's mean reprojected
# through both depths (pixels whose surface the old camera saw at the same distance), counted as at most this many
# samples; pixels the old camera did not see start from the pass alone. A moving camera then shows ~16 spp of its own
# over up to TEMPORAL_SPP of the frames before (biased: light that changed with the view, a moving robot, lags a few
# frames). 0: off (each camera from nothing, as before). The history is held within TEMPORAL_GAMMA local standard
# deviations of the new pass (clip_history). PH56, a camera turning 1 degree a frame, 16 spp passes, relative MSE against
# 1024 spp (frames 3-11): the pass alone 0.91; with history capped at 16 / 32 / 48 / 64 / 112 / 240 spp 0.40 / 0.34 /
# 0.33 / 0.34 / 0.36 / 0.37 (gamma 1; unclipped at 112: 0.42). Longer histories carry each frame's reprojection error
# (about 0.06 to 0.09 a step: light that changes with the view, resampling) further. Resampling: Catmull-Rom where the
# 4 x 4 previous pixels are one surface (one step's error 0.105 nearest, 0.087 bilinear, 0.078 Catmull-Rom); in one run
# at 48 spp, bilinear 0.184, Catmull-Rom 0.165 (the pass alone 0.641). Two thirds of a step's error is in 1% of the
# pixels (wires, poles, rails, small lamps: a pixel's colour mixes two surfaces, its depth is one); leaving depth edges
# to the new pass alone was worse (0.33 -> 0.39 .. 0.45).
TEMPORAL_SPP = int(os.environ.get("OPTICALNAV_TEMPORAL_SPP", "48"))
TEMPORAL_GAMMA = float(os.environ.get("OPTICALNAV_TEMPORAL_GAMMA", "1.0"))
# A moving camera's denoised picture (one pass each, OPTICALNAV_DENOISE_MIN_SPP at or under the pass spp) mixed with
# the last picture shown, reprojected through both depths and held within 2 local standard deviations of the new one, at
# this share: each frame's denoiser leaves its own low-frequency blotches, which crawl ("wobble") as the camera moves.
# PH56 walk, guided denoise; crawl = how much the error against an exact 2048 spp render changes frame to frame (warped):
#   16 spp: crawl 0.060 -> 0.047 at 0.3 (error 0.067 -> 0.068); 0.5: 0.050, error 0.083 (detail smeared).
#   128 spp: crawl 0.024 -> 0.027, error 0.024 -> 0.031: the reprojection's own blur costs more than the little left to
#   hide, so pictures of DENOISED_TAA_MAX_SPP samples or more are shown as denoised. 0: off.
DENOISED_TAA = float(os.environ.get("OPTICALNAV_DENOISED_TAA", "0.3"))
DENOISED_TAA_MAX_SPP = int(os.environ.get("OPTICALNAV_DENOISED_TAA_MAX_SPP", "64"))
DENOISED_TAA_GAMMA = 2.0
TEMPORAL_DEPTH_TOL = 0.02   # relative depth difference of a pixel's surface in the two cameras still taken as the same
CYCLES_MAX_PASS_SPP = 512   # a Cycles call: ~38 ms of its own (session, scene sync, the EXR) + ~1.9 ms a sample at 512 x 384
PANE_BANDS = ("rgb", "r", "g", "b", "nir")  # rgb: colour image, luminance polarization (the dataset's)
PANE_VIEWS = ("img", "dolp", "aolp", "s1", "s2", "depth")  # depth: the same for every band
_OLD_PANES = {"rgb": ("rgb", "img"), "dolp": ("rgb", "dolp"), "aolp": ("rgb", "aolp"), "s1": ("rgb", "s1"),
              "s2": ("rgb", "s2"), "nir": ("nir", "img"), "nir_dolp": ("nir", "dolp"), "nir_aolp": ("nir", "aolp")}


def pane_channel(name: str) -> tuple[str, str]:
    """A pane's (band, view): ``"<band>.<view>"`` (PANE_BANDS x PANE_VIEWS, e.g. ``"g.aolp"``) or an older
    name (CHANNELS). KeyError for anything else."""
    if name in _OLD_PANES:
        return _OLD_PANES[name]
    band, _, view = str(name).partition(".")
    if band not in PANE_BANDS or view not in PANE_VIEWS:
        raise KeyError(name)
    return band, view


DEPTH_RANGE = (0.3, 12.0)  # metres shown from red (near) to blue (far), on a log scale


MAX_PANES = 12  # the editor's pane and its sub viewers, per page


def pane_byte(pane: str) -> int | None:
    """The byte that names a pane in a pushed image: 0 "a" (the editor's), 1 "b", 3 + n the sub viewer "s<n>" (2 is
    not used: it was the motion warp's depth grid)."""
    if pane in ("a", "b"):
        return "ab".index(pane)
    if pane[:1] == "s" and pane[1:].isdigit() and int(pane[1:]) < 250:
        return 3 + int(pane[1:])
    return None


def depth_rgb(z: np.ndarray) -> np.ndarray:
    """uint8 RGB of a depth map (m): turbo (Google's polynomial fit) from red at DEPTH_RANGE[0] to blue at
    DEPTH_RANGE[1], log scale; black where nothing was hit."""
    near, far = DEPTH_RANGE
    t = 1.0 - np.log(np.clip(z, near, far) / near) / math.log(far / near)
    r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))))
    g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))))
    b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))))
    rgb = np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0) * (z > 0)[..., None]
    return (255.0 * rgb + 0.5).astype(np.uint8)


def channel_image(frame: dict, channel: str, scale: float) -> np.ndarray:
    """uint8 RGB image of one channel; ``scale`` is the DoLP (and |S1/S0|, |S2/S0|) shown at full colour.
    ``rgb`` and ``nir`` are the tonemapped images Session.image puts in the frame."""
    if channel == "rgb":
        return frame["rgb"]
    if channel.startswith("nir"):
        if "nir_grey" not in frame:  # the near-infrared band is not being rendered: a dark pane
            return np.full(frame["s0_luma"].shape + (3,), 24, np.uint8)
        if channel == "nir":
            return frame["nir"]
        n = frame["nir_derived"]
        return stokes.dolp_rgb(n["dolp"], scale) if channel == "nir_dolp" else stokes.aolp_rgb(n["aolp_deg"], n["dolp"], scale)
    d = frame["derived"]
    if channel == "dolp":
        return stokes.dolp_rgb(d["dolp"], scale)
    if channel == "aolp":
        return stokes.aolp_rgb(d["aolp_deg"], d["dolp"], scale)
    if channel in ("s1", "s2"):
        return stokes.signed_rgb(d[f"{channel}_over_s0"] / scale)
    raise KeyError(channel)


THUMBS = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "opticalnav_sim" / "thumbs"  # the scene gallery's pictures


def thumb_file(scene: str) -> Path:
    return THUMBS / f"{re.sub(r'[^0-9A-Za-z._-]+', '_', scene)}.jpg"


def room_map_r2r(data: dict) -> dict:
    """A robomituba room_map.v1 (dataset x, y) in the R2R frame the map draws: (x, -y)."""
    def pt(p):
        return [round(float(p[0]), 3), round(-float(p[1]), 3)]

    rooms = [{"id": r.get("id"), "type": r.get("type") or "room", "area_m2": r.get("area_m2"),
              "centroid": pt(r["centroid"]) if r.get("centroid") else None,
              "polygons": [[pt(p) for p in poly] for poly in r.get("polygons") or ([r["polygon"]] if r.get("polygon") else [])]}
             for r in data.get("rooms", [])]
    links = [{"rooms": c.get("rooms"), "kind": c.get("kind"), "midpoint": pt(c["midpoint"]),
              "width_m": c.get("passage_width_m")} for c in data.get("connections", []) if c.get("midpoint")]
    return {"rooms": rooms, "connections": links}


def short_label(label: str, scene: str) -> str:
    """An object's label without the scene's prefix (``CS02_r008_round stool seat`` -> ``round stool seat``)."""
    tail = scene.split("_")[-1]
    return re.sub(rf"^{re.escape(tail)}_(r\d{{3}}_)?", "", str(label)).replace("_", " ")


def jpeg(img: np.ndarray, quality: int = 90) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(img)).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class Session:
    """One simulator episode driven by the page, rendered by a background loop.

    ``lock`` serialises changes to the MatterSim state (inputs). ``cv`` guards everything the page and the
    render loop share (current view, accumulation, frames, the published snapshot) and wakes the loop and
    long-polling pages. A change of camera or settings bumps ``gen``; passes still in flight for an older
    ``gen`` are dropped when they arrive.
    """

    FLY_KEYS = ("forward", "right", "up", "yaw_deg", "pitch_deg")

    def __init__(self, sim: MatterSim.Simulator, scans: dict[str, list[str]], pass_spp: int = 16,
                 target_spp: int = 1024, turn_deg: float = 15.0, pitch_deg: float = 10.0, depth: int = 2,
                 max_pass_spp: int = 128, tone_curve: str = "reinhard",
                 robust: bool = True):
        self.sim, self.scans = sim, scans
        self.pass_spp, self.target_spp = int(pass_spp), int(target_spp)
        self.opening: dict | None = None  # a .blend being converted and started (open_blend)
        self.max_pass_spp = max(self.pass_spp, int(max_pass_spp))
        self.tone_curve = tone_curve  # the display operator (tonemap.curve): 'reinhard' as the export pipeline, or 'filmic'
        self.turn, self.pitch = math.radians(turn_deg), math.radians(pitch_deg)
        self.depth = max(1, int(depth))
        sim.renderingEnabled = False  # MatterSim only tracks state; this session renders (see _view)
        sim.setPreviewEnabled(False)  # the page tonemaps the running mean itself
        self.tones: dict[tuple[str, str], dict] = {}  # fixed display exposure per (scene, variant)
        self.envmaps: list[str] = []  # environment maps the render server offers (main sets them)
        self.room_maps: dict[str, dict | None] = {}  # scene -> floor plan for the map (room_map)
        self.server_info: dict = {}  # the render server's Mitsuba version and variant (main sets them)
        self.nir_available = False  # the render server has the rgb2nir plugin (main sets it)
        self.lock = threading.Lock()
        self.cv = threading.Condition()
        self.version = 0
        self.gen = 0
        self.view: dict | None = None     # render request for the current camera
        self.gen_started = 0.0
        self.issued = self.inflight = self.passes = 0
        self.spp_issued = self.spp_done = 0  # samples in the passes sent / accumulated (a pass has 1, 1, 2, 4, ... pass_spp)
        self.published = 0                # passes in the newest published frame of this gen
        self.wasted = 0                   # passes that came back for a camera already left and were not shown
        self.sent = 0                     # passes sent to the render server (with wasted: the share thrown away)
        self.acc: dict[str, np.ndarray] = {}  # per key, FIREFLY_BUCKETS sums of passes (see robust_mean)
        self.acc_n = [0] * FIREFLY_BUCKETS     # passes in each of them
        self.robust = bool(robust)             # fireflies held back (robust_mean), else the plain mean
        self.temporal = TEMPORAL_SPP > 0       # a new camera starts from the last one's picture (reproject)
        self._history: dict | None = None      # the last camera's sums, depth and view (under _acc_lock)
        self._shown = None                     # the last denoised moving picture (DENOISED_TAA): images, depth, view
        self._depth_now = None                 # the current camera's depth, from its passes (under _acc_lock)
        self.auto = True                  # accumulate while the camera stays put
        self.error = ""
        self.started = False
        # The render server is the Model: it holds the scene, and its session record (/v1/session) the variant, the camera's pose and the
        # settings. This session reads them, and changes them by commands alone. A scene is loaded by one command ("open", _post_session);
        # no render of this viewer ever loads one (every pass is "resident_only"). ``asked``: this view's scene was asked for and the server
        # does not hold it yet: the passes wait. ``denied``: the scene the server refused to render, it holds another.
        self.asked = False
        self.opened_here = True        # this view's scene was opened by this viewer (not followed)
        self._held_then: set = set()   # what the server held when that was said (_keep_say)
        self.denied: str | None = None
        self.SESSION_CLIENT = f"viewer-{os.getpid()}-{id(self) & 0xffff:x}"   # who changed the record: this viewer or anyone else
        self.server_session: dict = {}   # the server's session record, mirrored (_watch_session)
        self._following = False          # a thread is opening the server's scene here (_follow_loop)
        self._posted: dict | None = None  # what this session last told the server
        self.pose: dict = {}
        self.frame_meta: dict = {}
        self.frame_id = 0
        self.frames: dict[int, dict] = {}  # the last four, so image requests that lag a frame or two still work
        self.arrivals: deque = deque(maxlen=64)
        self.timings: deque = deque(maxlen=64)  # (arrival, the pass's time split) of the frames shown
        self.screens: deque = deque(maxlen=64)  # (sent, ms) a page's panes took to make and send
        self.subs: dict[int, dict] = {}  # each page's panes, scale and exposure: the JPEGs a frame makes ahead
        self.trail: list[tuple[float, float]] = []
        self.robot = None                 # robot_view.RobotSession (attach_robot): its links are bodies of this view
        self.auto_tone = False            # the editor's auto exposure: the tone follows the frames (else fixed per scene)
        self.polarization = True          # False: the path tracer's plain RGB variant (no Stokes vectors: several times faster)
        # with polarization on, the robot's cameras: "split" each by its model (a polarization camera polarized, any other
        # unpolarized: two scenes on the GPU), "unified" all polarized (one scene); off, every camera unpolarized
        self.polar_cameras = "unified"
        self.render_on = True             # False: the editor's own view is not rendered (configure "editor_render"): its last picture stays
        # the editor camera's view: "render" (the render engine's: Mitsuba, Cycles or the raster preview) or "solid" (drawn
        # in this process from the scene's files on a thread of its own: never queued behind the render server's work)
        self.editor_view = "render"
        self.pages_seen = False           # a page has connected: from then on, a view nobody watches is not rendered again
        self.cam_now = (0.0, 0.0, 1.5, 0.0, 0.0)  # the editor camera: x, y, height, heading, elevation (set by every move)
        self.rec_busy = False             # a recording renders (robot_record): it moves the camera itself
        self.modes: list[str] = ["polar"]  # the render server's modes (main sets them): "rgb" is the unpolarized one
        self.mode_bands: dict = {"polar": ["rgb", "nir"], "rgb": ["rgb"]}  # the bands each mode renders (the server says)
        self.follow: tuple | None = None  # the camera rides with the robot: its place in the robot's frame (set_follow)
        self._local = threading.local()
        self._pool = ThreadPoolExecutor(self.depth, thread_name_prefix="pass")
        self._acc_lock = threading.Lock()  # the running sums: pass threads add to them, the publisher reads them
        self._jpeg_pool = ThreadPoolExecutor(4, thread_name_prefix="jpeg")  # a frame's panes, encoded side by side
        self._job: dict | None = None      # the newest state the publisher has not shown yet (_pass, _publisher)
        threading.Thread(target=self._publisher, name="publisher", daemon=True).start()
        self._loop_thread = threading.Thread(target=self._loop, name="render-loop", daemon=True)
        self._loop_thread.start()
        self.renderer: dict = {}          # the render server's /v1/status, refreshed every second
        threading.Thread(target=self._watch_renderer, name="renderer-watch", daemon=True).start()
        self._outbox: dict | None = None  # the newest thing to tell the server's session record (_post_session)
        self._outbox_cv = threading.Condition()
        threading.Thread(target=self._watch_session, name="session-watch", daemon=True).start()
        threading.Thread(target=self._session_poster, name="session-post", daemon=True).start()
        # the Solid preview drawn here from the scene's files while the engine has nothing to show (_previewer)
        self.engine_live: tuple | None = None   # (scene, renderer) the engine has shown a frame of
        self.preview_gen = -1                    # the camera last previewed
        self.preview_note = ""                   # why the preview could not be drawn (once)
        threading.Thread(target=self._previewer, name="solid-preview", daemon=True).start()

    # --- inputs: change the simulator state, never wait for a render ---
    def run(self, what: str, fn, *args) -> dict:
        with self.lock:
            fn(*args)
        return self.status()

    def maybe_thumb(self, scene: str, frame_id: int) -> None:
        """The gallery's picture of a scene: its first finished frame, kept in the thumbnail cache (once per scene, until the file is removed)."""
        done = getattr(self, "_thumbed", None)
        if done is None:
            done = self._thumbed = set()
        path = thumb_file(scene)
        if scene in done or path.is_file():
            done.add(scene)
            return
        try:
            from PIL import Image
            im = Image.open(io.BytesIO(self.image(frame_id, "rgb", 1.0)))
            im.thumbnail((320, 240))
            THUMBS.mkdir(parents=True, exist_ok=True)
            im.save(path, quality=85)
            done.add(scene)
        except Exception:  # noqa: BLE001 - a missing thumbnail is only a missing picture
            pass

    def thumb(self, scene: str) -> tuple[bytes, str] | None:
        """(bytes, type) of the scene's gallery picture: its first frame, else (a scene converted from a .blend) its bird's-eye map."""
        path = thumb_file(scene)
        if path.is_file():
            return path.read_bytes(), "image/jpeg"
        bird = self.birdeye(scene)
        if bird:
            small = path.with_suffix(".map.jpg")
            if not small.is_file():
                from PIL import Image
                im = Image.open(bird["path"]).convert("RGB")
                im.thumbnail((320, 320))
                THUMBS.mkdir(parents=True, exist_ok=True)
                im.save(small, quality=85)
            return small.read_bytes(), "image/jpeg"
        return None

    def refresh_blends(self) -> None:
        """The .blend files the render server offers (--blend-dir / --blend-tsv); none from an older server."""
        try:
            self.blends = self.sim._client.blends()
        except Exception:  # noqa: BLE001
            self.blends = []

    def open_blend(self, ident: str) -> dict:
        """Have the render server convert (once; seconds to minutes) and serve a .blend, then start its scene: in a thread, the page
        polls ``opening`` in the state (a long request would end with the browser's patience, and a reload would lose it)."""
        with self.cv:
            if self.opening and not self.opening.get("error"):
                return self.status()  # one at a time
            self.opening = {"id": ident, "t0": time.monotonic(), "error": ""}
            self.version += 1
            self.cv.notify_all()
        threading.Thread(target=self._open_blend_job, args=(ident,), name="open-blend", daemon=True).start()
        return self.status()

    def _open_blend_job(self, ident: str) -> None:
        try:
            info = self.sim._client.open_blend(ident)
            self.scans[info["scan"]] = info["variants"]
            self.refresh_blends()
            self.run("start", self.start, info["scan"])
            result = None
        except Exception as exc:  # noqa: BLE001 - shown on the page
            result = {"id": ident, "t0": self.opening["t0"] if self.opening else time.monotonic(), "error": f"{type(exc).__name__}: {exc}"}
        with self.cv:
            self.opening = result
            self.version += 1
            self.cv.notify_all()

    def start(self, scene: str, viewpoint: str | None = None, heading: float | None = None, follow: bool = False) -> None:
        """Open ``scene`` here. ``follow``: the server holds it already (its session record names it): this view only reads it,
        asks no load of the server and tells the record nothing."""
        graph = self.sim._graph(scene)
        if viewpoint is None:
            viewpoint = next(v for v, ok in zip(graph.ids, graph.included) if ok)
        if heading is None and getattr(graph, "headings", None):  # a spawn point's own heading
            heading = graph.headings[graph.index(viewpoint)]
        h = self.sim.getState()[0].heading if heading is None and self.started else (heading or 0.0)
        have = self.scans.get(scene, [])
        if have and self.sim.variant not in have:  # e.g. the light was on and this scene has no active variant
            nearer = {"active_polar": ["perturbed", "base"], "perturbed": ["base", "active_polar"],
                      "base": ["perturbed", "active_polar"]}.get(self.sim.variant, [])
            self.sim.setVariant(next((v for v in nearer if v in have), have[0]))
        self.trail = []
        self._held_then, self.opened_here = self._held(), not follow
        self.asked, self.denied = not follow and self._loads(scene), None   # the user's choice: told to the server, which loads it
        self.sim.newEpisode([scene], [viewpoint], [h], [0.0])
        self._moved()
        if not follow:
            self._post_session("open")

    def resume(self) -> None:
        """The user asked for this view's scene again (the server holds another): the command that opens it."""
        if self.view is None:
            return
        self._held_then, self.opened_here = self._held(), True
        self.asked, self.denied = self._loads(self.view["scan"]), None
        self._moved()
        self._post_session("open")

    def _loads(self, scene: str) -> bool:
        """Does the server have to load something before this view can render ``scene``? (Cycles renders from the .blend.)"""
        return isinstance(self.sim._client, RenderClient) and scene not in self._held() and self.sim.renderer != "cycles"

    def _held(self, info: dict | None = None) -> set:
        """The scenes the render server holds."""
        return {k[0] for k in ((self.renderer if info is None else info) or {}).get("resident", [])}

    def _keep_say(self, info: dict, before: dict) -> bool:
        """Is this view's scene, asked for, still on its way? Not once the server went away since (it came back for someone else's
        reason), nor when it took up a scene it did not hold then: another client's. The view follows the server from there on."""
        return info.get("reachable", False) and before.get("reachable", True) and self._held(info) <= self._held_then

    def _diverged_locked(self) -> bool:
        """The render server does not hold this view's scene, nor was it asked for here (under ``cv``)."""
        view, info = self.view, self.renderer or {}
        if view is None or self.asked or view.get("renderer", "path") == "cycles" or not info.get("reachable"):
            return False
        if self.denied == view["scan"]:
            return True
        return not any(k[0] == view["scan"] for k in info.get("resident", []))

    def goto(self, x: float, y: float) -> None:
        """Jump to the graph viewpoint nearest to (x, y), keeping heading."""
        st = self.sim.getState()[0]
        graph = self.sim._graph(st.scanId)
        near = min((i for i, ok in enumerate(graph.included) if ok),
                   key=lambda i: math.hypot(graph.pos[i][0] - x, graph.pos[i][1] - y))
        self.sim.newEpisode([st.scanId], [graph.ids[near]], [st.heading], [st.elevation])
        self._moved()

    def free_pose(self) -> list[float]:
        """The camera's optical centre [x, y, height] in the connectivity (R2R) frame."""
        st = self.sim.getState()[0]
        if st._free_position is not None:
            return [float(v) for v in st._free_position]
        c = self._camera(st)  # dataset convention: (x, height, y_dataset), and y_r2r = -y_dataset
        return [float(c[0, 3]), -float(c[2, 3]), float(c[1, 3])]

    def height_range(self, scene: str) -> tuple[float, float]:
        """Lowest and highest camera height of free flight. Scenes from a .blend keep Blender's heights (the ground of
        PH46 is at 6.0 m), so the range hangs on the lowest spawn (eye height above the ground there), not on 0 to 3 m."""
        zs = []
        with contextlib.suppress(Exception):
            zs = [float(s["position"][2]) for s in self.sim._scene_meta(scene).get("spawn") or []]
        if not zs:
            return 0.2, 3.0
        return min(zs) - 1.2, max(3.0, min(zs) + 40.0)

    def fly(self, forward: float = 0.0, right: float = 0.0, up: float = 0.0, yaw_deg: float = 0.0,
            pitch_deg: float = 0.0) -> None:
        """Turn by ``yaw_deg`` / ``pitch_deg``, then move ``forward`` / ``right`` / ``up`` metres along the new
        heading, off the graph (MatterSim.teleport). No collision check: the camera can pass through walls."""
        st = self.sim.getState()[0]
        x, y, z = self.free_pose()
        h = st.heading + math.radians(yaw_deg)
        x += forward * math.sin(h) + right * math.cos(h)  # heading 0 looks along +y; positive turns right
        y += forward * math.cos(h) - right * math.sin(h)
        lo, hi = self.height_range(st.scanId)
        z = min(max(z + up, lo), hi)
        e = min(max(st.elevation + math.radians(pitch_deg), -0.9), 0.9)
        self.sim.teleport([st.scanId], [[x, y, z]], [h], [e])
        if self.follow is not None:  # flown while riding with the robot: ride from here
            self._keep_follow()
        self._moved()

    # --- the robot (robot_view.RobotSession): a body in the scene this camera renders ---
    FOLLOW = (-2.4, 0.0, 1.5, 0.0, -0.33)  # behind, to the left, above the robot's base (m); heading off its own, elevation (rad)

    def attach_robot(self, robot) -> None:
        """``robot``'s links are drawn in this session's view, its sensors take this view's lighting, and the view is
        rendered again whenever the robot has moved."""
        self.robot = robot
        robot.modes = list(self.modes)    # the robot's cameras render polarized or not as polar_policy says
        robot.polar_policy = self.polar_policy()
        robot.view_source = self._view_now
        robot.viewers = self.viewed_sensors
        robot.editor_pose = lambda: (self.cam_now, self.follow)
        if getattr(robot, "remote", False):
            robot.start()   # the server's robot: its pose by long poll, and what this viewer shows sent to it
        threading.Thread(target=self._watch_robot, name="robot-watch", daemon=True).start()

    def viewed_sensors(self) -> set:
        """The robot's sensors some connected page shows in a sub viewer (its subscription names them): the only
        ones rendered. A page that closes takes its sensors with it."""
        with self.cv:
            return {name for sub in self.subs.values() for name in sub.get("sensors", ())}

    def _view_now(self) -> dict | None:
        with self.cv:
            return dict(self.view) if self.view is not None else None

    def spawn_robot(self) -> None:
        """The robot on the floor in front of the camera, in the scene shown."""
        if self.robot is None:
            raise ValueError("this viewer has no robot")
        st = self.sim.getState()[0]
        self.follow = None
        self.robot.spawn(self.sim._split(st.scanId)[0], self.free_pose(), st.heading, st.elevation)

    def despawn_robot(self) -> None:
        self.follow = None
        if self.robot is not None:
            self.robot.despawn()
            self._moved()

    def set_follow(self, on: bool, mode: str = "ride") -> None:
        """The camera follows the robot, or stays where it is. ``mode`` "ride": it rides with the robot (behind and
        above it at first; flying moves it to another place on the robot, kept from then on). "track": it stays where
        it stands and turns to keep the robot in the middle of its view (a camera on a tripod, panned)."""
        if mode not in ("ride", "track"):
            raise ValueError("follow mode is 'ride' or 'track'")
        there = on and self.robot is not None and self.robot.pose2d() is not None
        self.follow = None if not there else self.FOLLOW if mode == "ride" else "track"
        if self.follow is not None:
            self._ride()
            self._moved()

    @staticmethod
    def follow_camera(follow, at: tuple, cam: tuple) -> tuple:
        """(x, y, height, heading, elevation) of a camera following a robot at ``at`` (x, y, z, yaw in radians).
        ``follow``: a ride's place on the robot (behind, left, above, heading off the robot's, elevation), or "track":
        the camera stays at ``cam``'s place and looks at the robot (half a metre above its base)."""
        rx, ry, rz, yaw = at
        if follow == "track":
            x, y, z = cam[:3]
            dx, dy, dz = rx - x, ry - y, rz + 0.5 - z
            return x, y, z, math.atan2(dx, dy), min(max(math.atan2(dz, math.hypot(dx, dy)), -0.9), 0.9)
        back, left, above, dh, e = follow
        return (rx + back * math.cos(yaw) - left * math.sin(yaw), ry + back * math.sin(yaw) + left * math.cos(yaw),
                rz + above, math.pi / 2 - yaw + dh, e)

    def record(self, action: str, options: dict | None = None) -> None:
        """A recording of the robot's drive. "start": log every tick from now on. "stop": render what was logged,
        frame by frame at full quality, and write an MP4 (robot_record.render; ``options``: fps, spp, sensor_spp,
        sensors, name); the robot's real time holds meanwhile and ``robot.recording`` tells the progress. "cancel":
        drop the log, or stop the rendering."""
        from . import robot_record
        robot, options = self.robot, dict(options or {})
        if robot is None:
            raise ValueError("this viewer has no robot")
        if getattr(robot, "remote", False):
            raise ValueError(robot.NO_RECORDING)
        if action == "start":
            return robot.log_start()
        if action == "cancel":
            robot.log_stop()
            if robot.replaying:
                robot.recording["cancel"] = True
            else:
                robot.recording = {"phase": "idle"}
            return None
        if action != "stop":
            raise ValueError("record action is 'start', 'stop' or 'cancel'")
        if robot.replaying:
            raise ValueError("a recording is being rendered")
        log = robot.log_stop()
        if len(log) < 2:
            robot.recording = {"phase": "idle"}
            raise ValueError("nothing was logged: start the recording, drive, then stop it")
        kw = {"fps": float(options.get("fps", 20.0)), "spp": int(options.get("spp", 1024)), "sensor_spp": int(options.get("sensor_spp", 512)),
              "sensors": options.get("sensors"), "name": re.sub(r"[^A-Za-z0-9_.-]+", "_", str(options["name"])) if options.get("name") else None}
        if not (1.0 <= kw["fps"] <= 60.0 and 16 <= kw["spp"] <= 4096 and 8 <= kw["sensor_spp"] <= 4096):
            raise ValueError("fps is 1..60, spp 16..4096, sensor_spp 8..4096")
        robot.recording = {"phase": "rendering", "done": 0, "frames": int(len(log) * robot.world.dt * kw["fps"]) + 1, "seconds": 0.0}
        dataset = str(options.get("format") or "mp4") == "npz"   # robot_dataset: ground truth, odometry, IMU, sensor data

        def work() -> None:
            try:
                if dataset:
                    from . import robot_dataset
                    out = robot_dataset.collect(self, robot, log, name=kw["name"], camera_hz=float(options.get("camera_hz", 10.0)),
                                                spp=kw["sensor_spp"], imu_hz=float(options.get("imu_hz", 100.0)),
                                                images=bool(options.get("images", True)), sensors=kw["sensors"],
                                                seed=int(options.get("seed", 0)))
                else:
                    out = robot_record.render(self, robot, log, **kw)
                robot.recording = {"phase": "done", "file": out.name, "path": str(out), "frames": robot.recording.get("frames"),
                                   "seconds": robot.recording.get("seconds"), "size_mb": round(out.stat().st_size / 1e6, 2)}
            except Exception as exc:  # noqa: BLE001 - shown on the page
                robot.recording = {"phase": "error", "error": f"{type(exc).__name__}: {exc}"}
        threading.Thread(target=work, name="recording", daemon=True).start()

    def _keep_follow(self) -> None:
        at = self.robot.pose2d() if self.robot is not None else None
        if at is None:
            self.follow = None
            return
        if self.follow == "track":   # flown while tracking: it tracks from the new place
            return
        st = self.sim.getState()[0]
        x, y, z = self.free_pose()
        rx, ry, rz, yaw = at
        dx, dy = x - rx, y - ry
        self.follow = (dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw), z - rz,
                       st.heading - (math.pi / 2 - yaw), st.elevation)

    def _ride(self) -> None:
        """Move the camera to its place on the robot."""
        at = self.robot.pose2d() if self.robot is not None else None
        if at is None or self.follow is None:
            self.follow = None
            return
        st = self.sim.getState()[0]
        x, y, z, h, e = self.follow_camera(self.follow, at, (*self.free_pose(), st.heading, st.elevation))
        lo, hi = self.height_range(st.scanId)
        self.sim.teleport([st.scanId], [[x, y, min(max(z, lo), hi)]], [h], [e])

    def _watch_robot(self) -> None:
        """The robot moved (or came, or went): this view holds it, so render it again (as a flown camera does: the
        render loop takes the newest view when a pass can start, and shows each first pass that finishes)."""
        seen = -1
        while True:
            time.sleep(0.04)
            robot = self.robot
            if robot.pose_seq == seen or not self.started:
                continue
            if self.rec_busy:                       # a recording renders: it places the camera for each of its frames
                seen = robot.pose_seq
                continue
            if self.pages_seen and not self.subs:   # every page has gone: nobody watches the editor's view, leave it
                continue                            # (the next page finds the robot moved, and the view follows then)
            with self.lock:
                seen = robot.pose_seq
                if self.follow is not None:
                    self._ride()
                self._moved()

    def act(self, op: str, value=0.0) -> None:
        st = self.sim.getState()[0]
        if op == "fly":
            return self.fly(**{k: float(v) for k, v in dict(value or {}).items() if k in self.FLY_KEYS})
        if op == "free_off":  # back onto the graph at the viewpoint nearest the camera
            x, y, _ = self.free_pose()
            return self.goto(x, y)
        if op == "forward":  # the candidate nearest the image centre, resolved now
            op, value = "move", 1
        if op == "move":
            index = int(value)
            if not 0 < index < len(st.navigableLocations):
                raise ValueError(f"no candidate {index} here ({len(st.navigableLocations) - 1} visible)")
            self.sim.makeAction([index], [0.0], [0.0])
        elif op == "turn":
            self.sim.makeAction([0], [self.turn * float(value)], [0.0])
        elif op == "about":
            self.sim.makeAction([0], [math.pi], [0.0])
        elif op == "pitch":
            self.sim.makeAction([0], [0.0], [self.pitch * float(value)])
        else:
            raise ValueError(f"unknown action {op!r}")
        self._moved()

    def configure(self, settings: dict) -> None:
        """Variant, lights, environment, pass spp, denoiser restart accumulation; target spp and auto only
        change when it stops."""
        restart = False
        if "variant" in settings:
            scene = self.sim.getState()[0].scanId
            if settings["variant"] not in self.scans.get(scene, []):
                raise ValueError(f"variant {settings['variant']!r} is not available for {scene}")
            self.sim.setVariant(settings["variant"])
            restart = True
        if "lights" in settings:
            self.sim.setIndoorLights(float(settings["lights"]))
            restart = True
        if "mirrors" in settings:  # None: the variant's own; else {"density", "glass", "glass_blocking"}
            m = settings["mirrors"]
            self.sim.setMirrors(None if m is None else m.get("density", 1.0), int((m or {}).get("glass", 0)),
                                bool((m or {}).get("glass_blocking", False)))
            restart = True
        if "lighting" in settings:
            self.sim.setLighting(str(settings["lighting"]))
            restart = True
        if "lamps" in settings:
            self.sim.setLamps(bool(settings["lamps"]))
            restart = True
        if "flash_scale" in settings:
            self.sim.setFlashScale(float(settings["flash_scale"]))
            restart = True
        if "light_scale" in settings:  # {"scene"?, "id", "factor"}: one light dimmed, brightened or off (a click on a lamp)
            ls = dict(settings["light_scale"])
            self.sim.setLightScale(str(ls.get("scene") or self.sim._split(self.sim.getState()[0].scanId)[0]), str(ls["id"]),
                                   None if ls.get("factor") is None else float(ls["factor"]))
            restart = True
        if "flash_offset" in settings:  # [right, up(, forward)] m from the dataset's flash (MatterSim.setFlashOffset)
            self.sim.setFlashOffset(*(float(v) for v in settings["flash_offset"]))
            restart = True
        if "max_depth" in settings:  # 0: the scene's own (MatterSim.setMaxDepth)
            self.sim.setMaxDepth(int(settings["max_depth"]))
            restart = True
        if "rr_depth" in settings:  # 0: Mitsuba's 5 (MatterSim.setRussianRouletteDepth)
            self.sim.setRussianRouletteDepth(int(settings["rr_depth"]))
            restart = True
        if "renderer" in settings:  # "path", "raster" or "cycles" (MatterSim.setRenderer); "solid": the editor's Solid view
            if str(settings["renderer"]) == "solid":
                self.editor_view = "solid"
            else:
                self.sim.setRenderer(str(settings["renderer"]))
                self.editor_view = "render" if "editor_view" not in settings else self.editor_view
            restart = True
        if "editor_view" in settings:   # "render" or "solid": what the editor camera shows (not a render engine)
            if settings["editor_view"] not in ("render", "solid"):
                raise ValueError("editor_view is 'render' or 'solid'")
            self.editor_view = str(settings["editor_view"])
            if self.sim.renderer == "solid":   # an old setting: the engine back to Mitsuba
                self.sim.setRenderer("path")
            restart = True
        if "solid_filter" in settings:  # the view filter (MatterSim.setSolidFilter; None: none): laid over the editor's
            self.sim.setSolidFilter(settings["solid_filter"])   # picture (filter_png), whatever draws it
            restart = True
        if "filter_opacity" in settings:   # how strongly the filter is laid over another renderer's picture
            self.filter_opacity = min(max(float(settings["filter_opacity"]), 0.0), 1.0)
        if "show_selection" in settings:   # the selection's outline over the view (off: the selection tab still reads)
            self.show_selection = bool(settings["show_selection"])
        if "raster_aa" in settings:  # MatterSim.setRasterAntialiasing
            self.sim.setRasterAntialiasing(str(settings["raster_aa"]))
            restart = True
        if "resolution" in settings:  # [width, height]; the vertical field of view stays
            w, h = (int(v) for v in settings["resolution"])
            if not (64 <= w <= 2048 and 48 <= h <= 2048):
                raise ValueError(f"resolution {w}x{h} out of range")
            self.sim.setCameraResolution(w, h)
            restart = True
        if "nir_range" in settings:  # [low, high] (MatterSim.setNirRange)
            self.sim.setNirRange(*(float(v) for v in settings["nir_range"]))
            restart = True
        if "active_split" in settings:  # MatterSim.setActiveSplit
            self.sim.setActiveSplit(bool(settings["active_split"]))
            restart = True
        if "editor_render" in settings:  # False: stop rendering the editor's view (its last picture stays; the GPU is the sensors')
            with self.cv:
                self.render_on = bool(settings["editor_render"])
                self.version += 1
                self.cv.notify_all()   # switched on: the render loop takes the view as it is now
        if "polarization" in settings:  # False: render without polarization (the server's rgb mode), for speed
            want = bool(settings["polarization"])
            if not want and "rgb" not in self.modes:
                raise ValueError("the render server has no unpolarized mode: start it with --modes polar,rgb")
            if want and "polar" not in self.modes:
                raise ValueError("the render server has no polarized mode: start it with --modes polar,rgb")
            self.polarization = want
            if self.robot is not None:
                self.robot.polar_policy = self.polar_policy()
            self.pass_spp = min(self.pass_spp, MAX_PASS_SPP["polar" if want else "rgb"])   # a polarized pass carries Mueller matrices
            restart = True
        if "caustics" in settings:  # MatterSim.setCaustics
            self.sim.setCaustics(bool(settings["caustics"]))
            restart = True
        if "nir_materials" in settings:  # MatterSim.setNirMaterials
            if settings["nir_materials"] and not self.server_info.get("nir_materials"):
                raise ValueError("NIR 재질: 렌더 서버가 OPTICALNAV_NIR_MATERIALS=0으로 시작됐습니다")
            self.sim.setNirMaterials(bool(settings["nir_materials"]))
            restart = True
        if "camera_offset" in settings:  # [right, up(, forward)] m from the scene's mount (MatterSim.setCameraOffset)
            self.sim.setCameraOffset(*(float(v) for v in settings["camera_offset"]))
            restart = True
        if "bands" in settings:
            want = str(settings["bands"])
            if want != "rgb" and "nir" not in self.bands_here():
                raise ValueError("this render mode has no near-infrared band" + ("" if self.polarization else ": switch polarization on"))
            self.sim.setBands(want)
            restart = True
        if "flash_band" in settings:
            self.sim.setFlashBand(str(settings["flash_band"]))
            restart = True
        if "nir" not in self.bands_here() and (self.sim.bands != "rgb" or self.sim.flash_band != "rgb"):
            self.sim.setBands("rgb")         # a mode without the near-infrared band (cuda_rgb): RGB alone
            self.sim.setFlashBand("rgb")
            restart = True
        if {"env", "env_scale", "env_rotate_deg"} & set(settings):
            env = dict(self.sim.env)
            name = str(settings.get("env", env["map"]))
            if name != "original" and name not in self.envmaps:
                raise ValueError(f"unknown environment map {name!r}")
            self.sim.setEnvironment(name, float(settings.get("env_scale", env["scale"])),
                                    float(settings.get("env_rotate_deg", env["rotate_deg"])))
            restart = True
        if "polar_cameras" in settings:  # with polarization on: "split" (each camera by its model) or "unified" (all polarized)
            want = str(settings["polar_cameras"])
            if want not in ("split", "unified"):
                raise ValueError("polar_cameras: 'split' or 'unified'")
            self.polar_cameras = want
            if self.robot is not None:
                self.robot.polar_policy = self.polar_policy()
        if "pass_spp" in settings:
            want = int(settings["pass_spp"])
            top = MAX_PASS_SPP["polar" if self.polarization else "rgb"]
            if not 1 <= want <= top:
                raise ValueError(f"pass_spp {want}: 1 to {top} {'with' if self.polarization else 'without'} polarization")
            self.pass_spp = want
            restart = True
        if settings.get("refit_tone"):  # display only: nothing renders again
            self.refit_tone()
        if "auto_exposure" in settings:  # the editor camera's auto exposure (display only): the tone follows the frames
            self.auto_tone = bool(settings["auto_exposure"])
            if self.auto_tone and self.frame_meta:
                self.refit_tone()
        if "denoise" in settings:
            self.sim.setDenoiser(bool(settings["denoise"]))
            restart = True
        with self.cv:
            if "target_spp" in settings:
                self.target_spp = int(settings["target_spp"])
            if "auto" in settings:
                self.auto = bool(settings["auto"])
            self.version += 1
            self.cv.notify_all()
        if restart and self.started:
            self._moved()

    def refine(self, frame_id: int) -> None:
        """Kept for older pages: the render loop accumulates on its own."""

    # --- the render loop ---
    def _camera(self, st) -> np.ndarray:
        """The camera MatterSim would render for this state (MatterSim._render)."""
        return self.sim._camera(st)

    PROBE_DEPTH_S = 30.0   # after a pixel probe, frames bring their depth this long (the probe reads it)

    def wants_depth(self) -> bool:
        """Whether frames should bring the render server's depth (an extra ray a pixel and 0.8 MB at 512 x 384): only
        while a page shows a depth pane, or probed a pixel lately."""
        with self.cv:
            panes = [ch for sub in self.subs.values() for ch in sub.get("panes", {}).values() if ch]
        return any(str(ch).endswith(".depth") for ch in panes) or time.monotonic() < getattr(self, "probe_until", 0.0)

    def _moved(self) -> None:
        """The state changed: describe it, and point the render loop at the new camera."""
        sim = self.sim
        st = sim.getState()[0]
        c2w = self._camera(st)
        st.camera_to_world = c2w
        scene, variant = sim._split(st.scanId)
        mode = self.render_mode_now()
        view = {"scan": scene, "variant": variant, "camera_to_world": c2w, "width": sim.width, "height": sim.height,
                "hfov_deg": sim._hfov_deg(sim.width, sim.height), "spp": self.pass_spp, "mode": mode,
                "denoise": False, "preview": False, "s3": False,
                "depth": self.wants_depth() or ((self.temporal or DENOISED_TAA > 0) and sim.renderer == "path"), "lights": sim.lights, "env": dict(sim.env),
                "bands": sim.bands, "flash_band": sim.flash_band, "nir": dict(sim.nir), "lighting": sim.lighting, "lamps": sim.lamps,
                "flash_scale": sim.flash_scale, "flash_offset": list(sim.flash_offset), "max_depth": sim.max_depth, "rr_depth": sim.rr_depth,
                "renderer": sim.renderer, "raster_aa": sim.raster_aa, "caustics": sim.caustics, "nir_range": list(sim.nir_range), "active_split": sim.active_split,
                "mirrors": dict(sim.mirrors) if sim.mirrors is not None else None,
                "light_scale": dict(getattr(sim, "light_scales", {}).get(scene, {})), **({"nir_materials": sim.nir_materials} if sim.nir_materials is not None else {}),
                **({"nir_nm": sim.nir_nm} if getattr(sim, "nir_nm", 850) != 850 else {})}
        if sim.renderer == "solid" and getattr(sim, "solid_filter", None):
            view["solid_filter"] = sim.solid_filter
        if self.robot is not None:
            if self.robot.scene and self.robot.running and self.robot.scene != scene:  # another scene: the robot stays behind
                if getattr(self.robot, "remote", False):
                    self.follow = None   # the server's robot is everyone's: it stays in its scene, this view does not draw it
                else:
                    self.robot.despawn()
                    self.follow = None
            drawn = sim.renderer in ("path", "raster", "solid")   # Cycles draws no robot
            bodies = self.robot.bodies(scene) if drawn else []
            # (a scene someone else had loaded is shown as they have it: with the bodies it would be loaded once more)
            if drawn and not bodies and self.opened_here and hasattr(self.robot, "parked_bodies"):   # not placed here (yet): its bodies parked
                bodies = self.robot.parked_bodies(scene)   # under the scene, so placing it later finds that scene loaded
            if bodies:
                view["bodies"] = bodies
            pushed = self.robot.objects(scene) if drawn and hasattr(self.robot, "objects") else {}   # hw.physics
            if pushed:
                view["objects"] = pushed
        pos = st._free_position or (st.location.x, st.location.y)
        self.cam_now = (*self.free_pose(), float(st.heading), float(st.elevation))
        if not self.trail or self.trail[-1] != (pos[0], pos[1]):
            self.trail.append((pos[0], pos[1]))
        height = float(c2w[1, 3])
        pose = {
            "scene": st.scanId, "viewpoint": st.location.viewpointId, "step": st.step,
            "heading_deg": round(math.degrees(st.heading), 2), "elevation_deg": round(math.degrees(st.elevation), 2),
            "position": [round(pos[0], 3), round(pos[1], 3)], "free": st._free_position is not None,
            "height_m": round(float(height), 3),
            "camera_to_world": [round(float(v), 5) for v in np.asarray(c2w).ravel()],  # row-major 4x4
            "candidates": [{"index": i, "viewpoint": c.viewpointId, "x": round(c.x, 3), "y": round(c.y, 3),
                            "rel_heading_deg": round(math.degrees(c.rel_heading), 2),
                            "rel_elevation_deg": round(math.degrees(c.rel_elevation), 2),
                            "distance_m": round(c.rel_distance, 3)}
                           for i, c in enumerate(st.navigableLocations) if i > 0],
            "trail": [[round(x, 3), round(y, 3)] for x, y in self.trail[-400:]],
            "rig": sim.rig(scene),  # the rig editor's camera mount, flash and offsets
            "pack": self.scene_dir(scene).parent.parent.name,  # the scene's pack (several may be served)
        }
        with self.cv:
            self.gen += 1
            left = self.view   # the camera being left: its sums and depth become the next camera's history
            self.view, self.gen_started = view, time.monotonic()
            self.issued = self.published = 0
            self.spp_issued = 0
            with self._acc_lock:
                if self.acc and self._depth_now is not None and left is not None:   # the camera left: its picture
                    self._history = {"acc": self.acc, "spp": self.spp_done, "depth": self._depth_now, "view": left}
                self._depth_now = None
                self.passes = self.spp_done = 0
                self.acc, self.acc_n = {}, [0] * FIREFLY_BUCKETS
            self.error = ""
            self.started = True
            self.pose = pose
            self.version += 1
            self.cv.notify_all()
        self._post_session("set")

    def render_mode_now(self) -> str:
        """The render server mode a frame asks for: polarization off is the path tracer's unpolarized variant (the preview
        rasteriser and Cycles have their own modes)."""
        return "polar" if self.polarization or self.sim.renderer != "path" or "rgb" not in self.modes else "rgb"

    def polar_policy(self) -> str:
        """How the robot's cameras choose their mode: "off" (polarization off: all unpolarized), "split" or "unified"."""
        return self.polar_cameras if self.polarization else "off"

    def bands_here(self) -> list:
        """The bands the current mode renders ("rgb", and "nir" where it can)."""
        if not self.nir_available:
            return ["rgb"]
        return list(self.mode_bands.get(self.render_mode_now(), ["rgb"]))

    def _next_pass_spp(self) -> int:
        """Samples of the next pass: the first is ``pass_spp``, each later one doubles what has been issued (the
        running total goes 16, 32, 64, 128 ...: halves the noise at every pass instead of every other pass
        late on), at most ``max_pass_spp`` so a move is never behind a long pass, and not past ``target_spp``.
        A multiple of ``pass_spp`` (the server replays its 16 spp recording)."""
        base = self.pass_spp
        # Cycles: up to CYCLES_MAX_PASS_SPP a pass (each call costs ~38 ms besides its samples: fewer, larger calls)
        top = max(self.max_pass_spp, CYCLES_MAX_PASS_SPP) if (getattr(self, "view", None) or {}).get("renderer") == "cycles" else self.max_pass_spp
        want = base if self.spp_issued == 0 else min(top, self.spp_issued)
        want = max(base, want - want % base)
        left = self.target_spp - self.spp_issued
        return int(max(base, min(want, left - left % base))) if left >= base else int(base)

    def _wants_pass(self) -> bool:
        if self.view is None or self.error or self.inflight >= self.depth or not self.render_on or self.editor_view == "solid":
            return False
        if self._diverged_locked() or self.asked:   # the server holds another scene, or loads this one: nothing to render yet
            return False
        if self.issued == 0:
            return True
        if self.view.get("renderer") in ONE_IMAGE:  # noiseless: one image is the frame
            return False
        if time.monotonic() - self.gen_started < STILL_S:   # still moving, maybe: the slot waits for the next camera (_loop)
            return False
        return self.auto and self.spp_issued < self.target_spp

    def _loop(self) -> None:
        while True:
            with self.cv:
                while not self._wants_pass():
                    # a camera that has not moved for STILL_S gets its next passes then: wake for it
                    still = STILL_S - (time.monotonic() - self.gen_started)
                    self.cv.wait(still + 0.002 if self.view is not None and self.issued and 0 < still <= STILL_S else None)
                gen, seed = self.gen, self.issued
                spp = self._next_pass_spp()
                view = dict(self.view, spp=spp)
                # with the denoiser on, a new camera's first pass comes back denoised by the server in the same
                # request (one denoiser run beside the render, no second trip queued behind the next passes): what a
                # moving camera shows. It is for the screen only; the passes after it are accumulated raw, as before.
                # Cycles: its own OptiX denoiser at any spp (16 spp denoised measured as clean as 256 raw on PH33: 0.29 s)
                engine = view.get("renderer", "path")
                display = seed == 0 and self.sim.denoise and ((engine == "path" and spp >= DENOISE_MIN_SPP) or engine == "cycles")
                if display and engine == "path" and self._history_for(view) is not None:
                    display = False   # accumulated over the reprojected history and denoised with it (_publish)
                if display:
                    view["denoise"] = True
                self.sent += 1
                self.issued += 1
                self.spp_issued += 0 if display else spp
                self.inflight += 1
            self._pool.submit(self._pass, gen, view, seed, display)

    def _client(self) -> RenderClient:
        client = getattr(self._local, "client", None)
        if client is None:  # one connection per worker, so passes travel side by side
            main = self.sim._client
            client = self._local.client = (RenderClient(main.url, token=main.token)
                                          if isinstance(main, RenderClient) else main)
        return client

    def _pass(self, gen: int, view: dict, seed: int, display: bool = False) -> None:
        """A pass thread: ask the render server for one pass and add it to the running sums. Nothing else: the mean,
        the denoiser, the polarization images and the JPEGs are the publisher's (_publisher), so a pass that comes
        back never waits for a picture to be made, and the next one is already on its way."""
        started = time.perf_counter()
        try:
            client = self._client()
            # float32: numpy's float32 -> float16 conversion on the server took 20-29 ms a pass (on the HTTP thread,
            # holding the GIL against the render thread); the bytes it saved cost ~3 ms to send on one machine
            out = client.render([dict(view, seed=int(seed), resident_only=True)], "float32")[0]
            timing = dict(getattr(client, "last_timing", {}) or {})
            server_s = float(getattr(client, "last_render_seconds", 0.0) or 0.0)  # the request, on the server
        except Exception as exc:  # noqa: BLE001 - shown on the page; the next input retries
            if "render server 409" in str(exc):   # resident_only: the server holds another scene now, nothing was loaded
                with self.cv:
                    self.inflight -= 1
                    self.denied = view["scan"]
                    self.version += 1
                    self.cv.notify_all()
                return
            with self.cv:
                self.inflight -= 1
                if gen == self.gen:
                    self.error = f"{type(exc).__name__}: {exc}"
                    self.version += 1
                self.cv.notify_all()
            if view.get("bodies") and "body model" in str(exc) and self.robot is not None:
                self.robot.reregister()  # a restarted render server lost the robot's models: sent again, the view follows
            return
        if view.get("bodies") and self.robot is not None:
            self.robot.loaded()
        if "s0" not in out and "radiance" in out:  # rendered without polarization: S0 alone (S1 = S2 = 0, made when shown)
            out = dict(out, s0=np.asarray(out["radiance"], dtype=np.float32))
        if "nir" in out and "nir_s0" not in out:
            out = dict(out, nir_s0=np.asarray(out["nir"], dtype=np.float32))
        wall = time.perf_counter() - started  # the render request's round trip
        job = {"gen": gen, "view": view, "depth": out.get("depth"), "started": started, "wall": wall, "timing": timing,
               "server_s": server_s, "one": None, "denoised": False}
        if display:   # denoised by the server: shown as it is, never added to the sums
            job.update(one={k: np.asarray(out[k], dtype=np.float32) for k in ACCUMULATED if k in out}, denoised=True)
            with self.cv:
                self.inflight -= 1
                if gen >= self.frame_meta.get("frame_gen", -1) and (self._job is None or self._job["gen"] <= gen):
                    self._job = job
                self.cv.notify_all()
            return
        with self.cv:
            self.inflight -= 1
            self.cv.notify_all()   # the render loop sends the next pass now
            current = gen == self.gen
            # the camera moved on while this pass rendered: while moving, still show it if it is newer than what the
            # page has (a game shows the last finished frame), but never accumulate it
            if not current and (seed != 0 or gen <= self.frame_meta.get("frame_gen", -1)):
                self.wasted += 1
                return
        added = False
        if current:
            spp = int(view["spp"])
            with self._acc_lock:   # the sums: the publisher reads them under it, a move empties them under it
                if gen == self.gen and self.passes == 0 and out.get("depth") is not None:
                    self._seed_history(view, out, spp)
                if gen == self.gen and out.get("depth") is not None:
                    self._depth_now = np.asarray(out["depth"], np.float32)
                if gen == self.gen:
                    b = int(np.argmin(self.acc_n))  # the lightest bucket: passes differ in size, so not round-robin
                    for k in ACCUMULATED:
                        if k in out:
                            a = np.asarray(out[k], dtype=np.float32)
                            if k not in self.acc:
                                self.acc[k] = np.zeros((FIREFLY_BUCKETS,) + a.shape, np.float32)
                            self.acc[k][b] += a * spp  # a pass is the mean of its samples: weight it by them
                    self.acc_n[b] += spp
                    self.passes += 1
                    self.spp_done += spp
                    added = True
        if not added:
            if seed != 0:
                return
            job["one"] = {k: np.asarray(out[k], dtype=np.float32) for k in ACCUMULATED if k in out}
        with self.cv:
            if self._job is None or self._job["gen"] <= gen:
                self._job = job   # the newest state to show: one not yet taken is replaced (several passes, one picture)
            self.cv.notify_all()

    def _history_for(self, view: dict) -> dict | None:
        """The last camera's picture when it can start ``view``'s (TEMPORAL_SPP): the path tracer, the same scene and look
        (everything of the view but the camera, the samples and the robot's place), the same size."""
        h = self._history
        if not self.temporal or h is None or view.get("renderer", "path") != "path":
            return None
        skip = ("camera_to_world", "spp", "seed", "denoise", "bodies", "objects", "depth")
        same = all(h["view"].get(k) == view.get(k) for k in set(h["view"]) | set(view) if k not in skip)
        return h if same else None

    def _seed_history(self, view: dict, out: dict, spp: int) -> None:
        """Under _acc_lock, before a new camera's first pass is added: its sums start as the last camera's mean
        reprojected (reproject), weighted as up to TEMPORAL_SPP samples, the pixels it did not see filled with this pass
        itself (their mean is then the pass alone)."""
        h = self._history_for(view)
        if h is None or not h["acc"]:
            return
        weight = int(min(h["spp"], TEMPORAL_SPP)) // FIREFLY_BUCKETS * FIREFLY_BUCKETS
        if weight <= 0:
            return
        keys = [k for k in ACCUMULATED if k in out and k in h["acc"]]
        prev_mean = {k: h["acc"][k].sum(axis=0) / max(h["spp"], 1) for k in keys}
        current = {k: np.asarray(out[k], np.float32) for k in keys}
        if any(prev_mean[k].shape != current[k].shape for k in keys):
            return
        try:
            from . import temporal
            if temporal.available():   # on the GPU: a few ms (the CPU path: ~230 ms at 640 x 480 for S0, S1, S2)
                starts, frac = temporal.start(prev_mean, h["depth"], h["view"], np.asarray(out["depth"]), view, current,
                                              TEMPORAL_DEPTH_TOL, TEMPORAL_GAMMA)
            else:
                valid, warped = reproject(prev_mean, h["depth"], h["view"], np.asarray(out["depth"]), view)
                starts = {}
                for k in keys:
                    a = current[k]
                    held = clip_history(warped[k], a, TEMPORAL_GAMMA) if TEMPORAL_GAMMA > 0 else warped[k]
                    starts[k] = np.where(valid[..., None] if a.ndim == 3 else valid, held, a).astype(np.float32)
                frac = float(valid.mean())
        except Exception as exc:  # noqa: BLE001 - this camera from nothing rather than no picture
            print(f"[temporal] {type(exc).__name__}: {exc}", flush=True)
            return
        share = weight / FIREFLY_BUCKETS
        for k in keys:
            self.acc[k] = np.repeat((starts[k] * share)[None], FIREFLY_BUCKETS, axis=0)
        self.acc_n = [share] * FIREFLY_BUCKETS
        self.spp_done = weight
        self.temporal_valid = frac

    def _publisher(self) -> None:
        """Make the picture of the newest state and publish it: the mean of the passes so far (fireflies held back),
        denoised when asked, its polarization images, each page's JPEGs. One thread, always on the newest job: when
        passes arrive faster than pictures are made, a picture shows several passes at once and none is waited for."""
        while True:
            with self.cv:
                while self._job is None:
                    self.cv.wait()
                job, self._job = self._job, None
            try:
                self._publish(job)
            except Exception as exc:  # noqa: BLE001 - shown on the page; the next pass tries again
                with self.cv:
                    if job["gen"] == self.gen:
                        self.error = f"{type(exc).__name__}: {exc}"
                        self.version += 1
                    self.cv.notify_all()

    # --- the Solid preview while the engine prepares ---
    PREVIEW_AFTER_S = 1.0   # a camera the engine has not shown this long gets the preview meanwhile

    def _preview_due(self) -> float | None:
        """Under ``cv``: 0 when the current camera should be previewed now, else seconds until it may be (None: not)."""
        v = self.view
        if v is None or not self.render_on or self.preview_gen == self.gen:
            return None
        if self.editor_view == "solid":   # the Solid view: every camera, drawn here at once
            return 0.0
        if self.frame_meta.get("frame_gen") == self.gen and not self.frame_meta.get("preview"):
            return None   # the engine showed this camera
        if self.engine_live != (v["scan"], v.get("renderer", "path")):
            return 0.0    # a scene (or engine) not shown yet: converting, merging, loading, recording
        return max(0.0, self.PREVIEW_AFTER_S - (time.monotonic() - self.gen_started))

    def _previewer(self) -> None:
        """While the render engine has nothing to show for the current camera (a scene's first start: merging, finding its
        movable objects, loading, recording its frozen render, minutes; a robot loaded into it; a slow first pass), draw
        the camera in Solid from the scene's files here (pack_solid: this process's own GPU context, so the render
        server's long recording, which holds its Python lock, does not hold it up) and show that. The engine's first
        frame of the camera takes the screen back."""
        if not isinstance(self.sim._client, RenderClient):
            return   # a test double: no scene files to read
        while True:
            with self.cv:
                while True:
                    due = self._preview_due()
                    if due == 0.0:
                        break
                    self.cv.wait(due + 0.01 if due else None)
                gen, view = self.gen, dict(self.view)
                self.preview_gen = gen
            started = time.perf_counter()
            solid_view = self.editor_view == "solid"
            try:
                from . import pack_solid
                solid = pack_solid.for_scene(self.scene_dir(view["scan"]))
                film, z = solid.render(np.asarray(view["camera_to_world"], dtype=np.float64), view["width"], view["height"],
                                       view["hfov_deg"], extra=self._robot_meshes(view))
            except Exception as exc:  # noqa: BLE001 - no preview (no GPU here, a scene file not written yet): the engine's frame comes
                note = f"{type(exc).__name__}: {exc}"
                if note != self.preview_note:
                    self.preview_note = note
                    print(f"[preview] {note}", flush=True)
                continue
            wall = time.perf_counter() - started
            one = {"s0": np.ascontiguousarray(film[..., :3]), "nir_s0": np.ascontiguousarray(film[..., 3])}
            # the Solid view's frames are the editor's own (final), the preview's stand in until the engine's
            self._publish({"gen": gen, "view": dict(view, renderer="solid", spp=1), "one": one, "depth": z, "started": started,
                           "wall": wall, "timing": {"render_s": wall, "wait_s": wall}, "server_s": wall, "denoised": True,
                           "preview": not solid_view, "solid_view": solid_view})

    def _robot_meshes(self, view: dict) -> list:
        """The robot's links as placed in ``view`` (its ``bodies``), for the Solid drawing: [] without a robot or for
        parked bodies (1000 m under the scene)."""
        bodies = [b for b in (view.get("bodies") or ()) if all(np.asarray(m).reshape(4, 4)[1, 3] > -500.0
                                                                for m in b["links"].values())]
        world = getattr(self.robot, "world", None) if self.robot is not None else None
        if not bodies or world is None:
            return []
        try:
            from . import pack_solid
            # the model as registered with the render server (client.register_body: origins as lists), so the same files
            plain = lambda v: {k: (np.asarray(x).tolist() if k == "origin" else list(x) if isinstance(x, tuple) else x)
                               for k, x in v.items()}
            descriptors = {name: {"links": {link: [plain(v) for v in vs] for link, vs in links.items()}}
                           for name, links in getattr(world, "_models", {}).values() if links}
            return pack_solid.placed_meshes(bodies, descriptors)
        except Exception as exc:  # noqa: BLE001 - the scene without the robot rather than nothing
            print(f"[preview] robot meshes: {type(exc).__name__}: {exc}", flush=True)
            return []

    def _mix_shown(self, mean: dict, nir: list, depth, view: dict) -> None:
        """DENOISED_TAA: mix this denoised moving picture (``mean`` s0..s2 and ``nir``, in place) with the last one
        shown, reprojected into this camera; then keep it as the last one."""
        images = {k: mean[k] for k in ("s0", "s1", "s2") if k in mean}
        images.update({f"nir{k}": a for k, a in enumerate(nir) if a is not None})
        depth = np.asarray(depth, np.float32)
        prev = self._shown
        same = (prev is not None and prev["scan"] == view["scan"] and prev["depth"].shape == depth.shape
                and set(prev["images"]) == set(images))
        if same:
            try:
                from . import temporal
                if temporal.available():
                    starts, _ = temporal.start(prev["images"], prev["depth"], prev["view"], depth, view, images,
                                               TEMPORAL_DEPTH_TOL, DENOISED_TAA_GAMMA)
                    a = DENOISED_TAA
                    images = {k: (a * starts[k] + (1.0 - a) * images[k]).astype(np.float32) for k in images}
                    for k in ("s0", "s1", "s2"):
                        if k in images:
                            mean[k] = images[k]
                    for k in range(len(nir)):
                        if f"nir{k}" in images:
                            nir[k] = images[f"nir{k}"]
            except Exception as exc:  # noqa: BLE001 - the picture unmixed rather than none
                print(f"[taa] {type(exc).__name__}: {exc}", flush=True)
        self._shown = {"images": images, "depth": depth, "scan": view["scan"],
                       "view": {"camera_to_world": view["camera_to_world"], "hfov_deg": view["hfov_deg"]}}

    def _publish(self, job: dict) -> None:
        made = time.perf_counter()
        gen, view = job["gen"], job["view"]
        preview = bool(job.get("preview"))   # the Solid preview (_previewer): shown until the engine's frame of the camera
        if job["one"] is not None:   # a pass of a camera already left: shown as it is
            mean, passes, spp_shown = job["one"], 1, int(view["spp"])
        else:
            with self._acc_lock:     # the sums as they stand now (a later pass than the job's may be in: all the better)
                if gen != self.gen or not self.acc:
                    return
                passes, spp_shown = self.passes, self.spp_done
                if self.robust:
                    mean = robust_mean(self.acc, self.acc_n)
                else:
                    mean = {k: self.acc[k].sum(axis=0) / self.spp_done for k in ACCUMULATED if k in self.acc}
        unpolarized = "s1" not in mean and "nir_s1" not in mean
        if "s0" in mean and "s1" not in mean:   # an unpolarized render
            mean["s1"] = mean["s2"] = np.zeros_like(mean["s0"])
        if "nir_s0" in mean and "nir_s1" not in mean:
            mean["nir_s1"] = mean["nir_s2"] = np.zeros_like(mean["nir_s0"])
        nir = [mean.get(f"nir_s{k}") for k in range(3)]
        if self.sim.denoise and not job.get("denoised") and spp_shown >= DENOISE_MIN_SPP:
            # passes are rendered and accumulated raw; only the mean on screen is denoised (averaging
            # denoised 16 spp passes keeps just what every pass's denoiser agreed on, and smears detail).
            # Both bands in one request: one trip, queued once behind the render server's passes.
            # Unpolarized (S1 = S2 = 0): the intensities alone, one denoiser run a band, not the four polarizer
            # images a Stokes triple needs (eight runs with the near-infrared band: ~80 ms of a 512 x 384 frame)
            if unpolarized:
                images = {"radiance": mean["s0"]} if "s0" in mean else {}
                if nir[0] is not None:
                    images["nir"] = nir[0]
            else:
                images = {k: mean[k] for k in ("s0", "s1", "s2") if k in mean}
                if nir[0] is not None:
                    images.update({f"nir_s{k}": nir[k] for k in range(3)})
            try:
                den = self._client().denoise(images)
                if "radiance" in den:
                    mean["s0"] = den["radiance"]
                mean.update({k: den[k] for k in ("s0", "s1", "s2") if k in den})
                if "nir" in den:
                    nir = [den["nir"], nir[1], nir[2]]
                elif nir[0] is not None and "nir_s0" in den:
                    nir = [den[f"nir_s{k}"] for k in range(3)]
            except (ConnectionError, OSError, RuntimeError):
                pass  # show the raw mean rather than nothing
        if (DENOISED_TAA > 0 and job.get("denoised") and not preview and job.get("depth") is not None
                and spp_shown < DENOISED_TAA_MAX_SPP
                and view.get("renderer", "path") == "path"):
            self._mix_shown(mean, nir, job["depth"], view)
        elif not preview:
            self._shown = None
        if "s0" not in mean:  # near-infrared only: show it in the RGB pane too, grey
            mean.update({f"s{k}": np.repeat(nir[k][..., None], 3, axis=2) for k in range(3)})
        s0, s1, s2 = mean["s0"], mean["s1"], mean["s2"]
        extra = {}
        if nir[0] is not None:
            extra = {"nir_grey": nir[0], "nir_derived": stokes.derived_mono(nir[0], nir[1], nir[2])}
        # the radiance itself: the page's exposure and the tone fit apply when a pane is sent (Session.image)
        frame = {"s0": s0, "scan": view["scan"], "s0_luma": s0 @ stokes.LUMA, **extra,
                 "derived": stokes.derived(s0, s1, s2), "s1": s1, "s2": s2, "spp": spp_shown, "passes": passes,
                 "variant": view["variant"], "depth": job["depth"], "renderer": view.get("renderer", "path"), "preview": preview,
                 "c2w": [round(float(v), 5) for v in np.asarray(view["camera_to_world"]).ravel()]}
        # Where a pass's time went (ms), for the pass this picture was made after. gpu: the server waiting for the GPU
        # after queuing the pass's kernels, the GPU time no CPU work hid (exact kernel times would need a sync per
        # kernel); server_cpu: the rest of its render call plus splitting and encoding; queue: waiting behind other
        # passes on the server's one render thread; transfer: the round trip minus the server's time (network,
        # decoding); viewer: the publisher's mean, denoising and deriving (beside the next pass, not before it);
        # wall: from the pass's request to its picture.
        timing = job["timing"]
        g = lambda k: 1000.0 * float(timing.get(k, 0.0))  # noqa: E731
        frame["timing"] = {
            "round_trip_ms": 1000.0 * job["wall"], "queue_ms": g("queue_s"), "gpu_ms": g("wait_s"),
            "server_cpu_ms": g("render_s") - g("wait_s") + g("split_s") + g("post_s") + g("encode_s"),
            "transfer_ms": max(0.0, 1000.0 * (job["wall"] - job["server_s"])), "viewer_ms": 1000.0 * (time.perf_counter() - made)}
        if self.auto_tone and not preview and frame["renderer"] != "solid":
            self._follow_tone(frame)
        jpeg_from = time.perf_counter()
        self._prepare(frame)
        frame["timing"]["jpeg_ms"] = 1000.0 * (time.perf_counter() - jpeg_from)
        frame["timing"]["wall_ms"] = 1000.0 * (time.perf_counter() - job["started"])
        with self.cv:
            if preview:
                if gen != self.gen or (self.frame_meta.get("frame_gen") == gen and not self.frame_meta.get("preview")):
                    return    # moved on, or the engine showed this camera meanwhile
            elif gen == self.gen:
                if passes <= self.published:  # nothing new since the last picture of this camera
                    return
                self.published = passes
            elif gen <= self.frame_meta.get("frame_gen", -1):  # an older camera, and something newer is shown
                return
            self.frame_id += 1
            self.frames[self.frame_id] = frame
            for old in [k for k in self.frames if k < self.frame_id - 3]:
                del self.frames[old]
            self.arrivals.append(time.monotonic())
            self.timings.append((time.monotonic(), frame["timing"]))
            self.frame_meta = {"frame_id": self.frame_id, "frame_gen": gen, "frame_spp": 0 if preview else frame["spp"],
                               "frame_variant": frame["variant"], "passes": 0 if preview else passes,
                               "frame_c2w": frame["c2w"],  # the camera the frame was rendered from
                               "preview": preview}         # the Solid preview, the engine still preparing
            if not preview:
                self.engine_live = (view["scan"], view.get("renderer", "path"))
            self.version += 1
            self.cv.notify_all()

    def _tone(self, scene: str, variant: str, radiance: np.ndarray, own_frame: bool = False) -> dict:
        """Fixed display exposure for a scene and variant: robomituba's scene-global extended Reinhard,
        from the pack's 1024 spp dataset frames, so brightness never jumps from frame to frame (a lamp or
        window entering the view). Without stored frames, the first frame rendered decides."""
        key = (scene, variant)
        if key not in self.tones and own_frame:  # no dataset frames for this band: its first frame decides
            self.tones[key] = tonemap.global_params([radiance])
        if key not in self.tones:
            try:
                self.tones[key] = tonemap.scene_params(self.scene_dir(scene), variant)
            except (OSError, ValueError, KeyError):
                self.tones[key] = tonemap.global_params([radiance])
        return self.tones[key]

    # --- what the page reads ---
    def wait(self, after: int, timeout: float) -> None:
        """Block until something changed after ``version`` ``after`` (long poll), or ``timeout``."""
        with self.cv:
            self.cv.wait_for(lambda: self.version > after, timeout=max(0.0, min(timeout, 30.0)))

    def status(self) -> dict:
        sim = self.sim
        with self.cv:
            now = time.monotonic()
            arrivals, timings, screens = list(self.arrivals), list(self.timings), list(self.screens)
            waiting = (self.frame_meta.get("frame_gen") != self.gen or bool(self.frame_meta.get("preview"))) \
                and self.view is not None and not self.error and self.render_on
            spp_now = self.frame_meta.get("frame_spp", 0) if self.frame_meta.get("frame_gen") == self.gen else 0
            conv = ((self.renderer or {}).get("converting") or {}).get(self.opening["id"]) if self.opening else None  # the converter's own progress
            out = {"opening": ({**self.opening, "elapsed_s": round(time.monotonic() - self.opening["t0"], 1),
                                "fraction": conv.get("fraction") if conv else None, "stage": conv.get("stage") if conv else None}
                               if self.opening else None),
                   "scans": self.scans, "blends": [b for b in getattr(self, "blends", []) if not b["ready"]], "pass_spp": self.pass_spp, "max_pass_spp": MAX_PASS_SPP, "target_spp": self.target_spp, "auto": self.auto,
                   "denoise": sim.denoise, "variant": sim.variant, "started": self.started,
                   "lights": sim.lights, "env": sim.env, "envmaps": self.envmaps,
                   "bands": sim.bands, "flash_band": sim.flash_band, "nir_available": self.nir_available, "bands_here": self.bands_here(),
                   "lighting": sim.lighting, "lamps": sim.lamps, "flash_scale": sim.flash_scale,
                   "flash_offset": list(sim.flash_offset), "mirrors": sim.mirrors, "light_scales": getattr(sim, "light_scales", {}), "max_depth": sim.max_depth, "rr_depth": sim.rr_depth,
                   "render_mode": sim.renderer, "raster_aa": sim.raster_aa, "solid_filter": getattr(sim, "solid_filter", None), "filter_opacity": getattr(self, "filter_opacity", 0.45),
                   "show_selection": getattr(self, "show_selection", True), "editor_view": self.editor_view, "caustics": sim.caustics, "nir_materials": self._nir_materials(), "nir_range": list(sim.nir_range), "server_info": self.server_info,
                   "active_split": sim.active_split, "polarization": self.polarization, "polar_cameras": self.polar_cameras, "modes": self.modes,
                   "editor_render": self.render_on, "auto_exposure": self.auto_tone, "physics_applying": getattr(self, "physics_applying", None),
                   "has_frame": bool(self.frame_meta), "diverged": self._diverged_locked(), "server_session": self.server_session,
                   "error": self.error, "version": self.version,
                   "turn_deg": round(math.degrees(self.turn), 3), "pitch_deg": round(math.degrees(self.pitch), 3),
                   "hfov_deg": sim._hfov_deg(sim.width, sim.height), "vfov_deg": math.degrees(sim.vfov),
                   "width": sim.width, "height": sim.height, **self.pose, **self.frame_meta,
                   "done": spp_now >= self.target_spp or (not self.auto and spp_now > 0)
                           or (sim.renderer in ONE_IMAGE and spp_now > 0),
                   "stale": waiting, "in_flight": self.inflight,
                   "passes_sent": self.sent, "passes_wasted": self.wasted}
            waited = now - self.gen_started if waiting else 0.0
            info = self.renderer or {}
            out["renderer"] = {"reachable": info.get("reachable"), "activity": self._renderer_status(),
                               "resident": info.get("resident", []), "freeze_available": info.get("freeze"),
                               "ready": self.readiness()}
            # the scene the render server holds, or is still preloading (a page opened during --preload waits for it)
            resident = info.get("resident") or info.get("preloading") or []
            out["default_scene"] = resident[0][0] if resident else None
        # frames shown in the last 5 s (2 s jumped with every slow pass); the time split as medians over them. Outside
        # the lock, without numpy: a page is sent this on every input and every frame (numpy's median on these few
        # numbers, under the lock the passes and the publisher take, was a tenth of the viewer's time while moving)
        recent = [t for t in arrivals if now - t <= 5.0]
        out["fps"] = round((len(recent) - 1) / (recent[-1] - recent[0]), 1) if len(recent) > 2 and recent[-1] > recent[0] else 0.0
        split = [sp for t, sp in timings if now - t <= 5.0] or [sp for _, sp in timings[-1:]]
        timing = {k: round(float(statistics.median([sp[k] for sp in split])), 1) for k in (split[0] if split else {})}
        shown = [ms for t, ms in screens if now - t <= 5.0]
        if shown:  # per page: JPEGs (polarization, tone), the socket writes
            timing["screen_ms"] = round(float(statistics.median(shown)), 1)
        out["timing"] = timing
        server = {"busy": waiting, "what": "render", "waiting": 0, "elapsed_s": round(waited, 1)}
        if waiting and waited > 1.0:
            server["renderer"] = out["renderer"]["activity"]
        out["server"] = server
        return out

    def _watch_renderer(self, period: float = 1.0) -> None:
        """Poll the render server's status (reachable, loaded scenes, freeze recordings, activity) and publish
        it to the page whenever it changes."""
        client = None
        while True:
            try:
                if client is None:
                    main = self.sim._client
                    if not isinstance(main, RenderClient):
                        return  # a test double: nothing to watch
                    client = RenderClient(main.url, timeout=2.0, token=main.token)
                info = {"reachable": True, **client.status()}
            except Exception as exc:  # noqa: BLE001 - down, restarting, or an older server without /v1/status
                client = None
                info = {"reachable": False, "error": f"{type(exc).__name__}"}
            elapsed = (info.get("activity") or {}).pop("elapsed_s", None)
            with self.cv:
                view = self.view
                if view is not None and any(k[0] == view["scan"] for k in info.get("resident", [])):
                    self.denied = None
                    if self.asked:   # it is there: the passes start
                        self.asked = False
                        self.cv.notify_all()
                elif self.asked and not self._keep_say(info, self.renderer or {}):
                    self.asked = False
                changed = info != self.renderer
                self.renderer = info
                self.renderer_elapsed = elapsed
                if changed:
                    self.version += 1
                    self.cv.notify_all()
            if changed:
                self._follow_server()   # the server's resident scenes moved: this view shows what it holds
            time.sleep(period)

    # --- the render server's session record (Model): read here, written only for what the user did here ---

    def _session_client(self, timeout: float):
        main = self.sim._client
        if not isinstance(main, RenderClient):
            return None   # a test double: no server to tell
        return RenderClient(main.url, timeout=timeout, token=main.token)

    def _session_state(self) -> dict:
        """This view's camera and settings as the record holds them; the settings in ``configure``'s words, so that another viewer's
        are put to use by it (_apply_record)."""
        pose = {k: self.pose.get(k) for k in ("viewpoint", "heading_deg", "elevation_deg", "position", "height_m", "free")
                if k in self.pose}
        if self.started:
            pose["eye"] = [round(float(v), 4) for v in self.free_pose()]
        sim, env = self.sim, dict(self.sim.env)
        settings = {"renderer": sim.renderer, "editor_view": self.editor_view, "denoise": sim.denoise, "lights": sim.lights,
                    "lighting": sim.lighting, "lamps": sim.lamps, "mirrors": dict(sim.mirrors) if sim.mirrors is not None else None,
                    "env": env.get("map", "original"), "env_scale": env.get("scale", 1.0), "env_rotate_deg": env.get("rotate_deg", 0.0),
                    "polarization": self.polarization, "bands": sim.bands, "flash_band": sim.flash_band, "flash_scale": sim.flash_scale,
                    "flash_offset": list(sim.flash_offset), "max_depth": sim.max_depth, "rr_depth": sim.rr_depth, "caustics": sim.caustics,
                    "active_split": sim.active_split, "nir_range": list(sim.nir_range), "nir_materials": self._nir_materials(),
                    "resolution": [sim.width, sim.height], "pass_spp": self.pass_spp, "target_spp": self.target_spp, "auto": self.auto}
        return json.loads(json.dumps({"pose": pose, "settings": settings}))

    def _nir_materials(self) -> bool:
        """What the near-infrared picture shows: the set value, or the render server's default."""
        on = self.sim.nir_materials
        return bool(self.server_info.get("nir_materials")) if on is None else on

    def _apply_record(self, rec: dict) -> None:
        """The record's variant, camera and settings, set by someone else, shown here: this view is a reader of them. Only what differs is
        touched, and telling the record the same again changes nothing there, so two viewers do not answer each other."""
        with self.cv:
            here = self.view["scan"] if self.started and self.view is not None else None
            variant = self.view["variant"] if here else None
        if rec.get("client") == self.SESSION_CLIENT or here is None or rec.get("scene") != here:
            return
        mine = self._session_state()
        change = {k: v for k, v in (rec.get("settings") or {}).items() if k in mine["settings"] and v != mine["settings"][k]}
        if rec.get("variant") and rec["variant"] != variant and rec["variant"] in self.scans.get(here, []):
            change["variant"] = rec["variant"]
        for k in {"env", "env_scale", "env_rotate_deg"} & set(change):   # they go together
            change.update({q: rec["settings"][q] for q in ("env", "env_scale", "env_rotate_deg") if q in rec["settings"]})
            break
        pose = rec.get("pose") or {}
        moved = pose.get("eye") and pose.get("heading_deg") is not None and any(
            pose.get(k) != mine["pose"].get(k) for k in ("eye", "heading_deg", "elevation_deg", "viewpoint", "free"))
        if moved:
            h, e = math.radians(pose["heading_deg"]), math.radians(pose.get("elevation_deg") or 0.0)
            if pose.get("viewpoint") and not pose.get("free"):
                self.sim.newEpisode([here], [pose["viewpoint"]], [h], [e])
            else:
                self.sim.teleport([here], [[float(v) for v in pose["eye"]]], [h], [e])
        if change:
            self.configure(change)   # (renders the new view)
        elif moved:
            self._moved()

    def _post_session(self, cmd: str) -> None:
        """Queue a record update: "open" (the user chose this scene) or "set" (the camera or a setting changed). The newest
        wins; a "set" never replaces an "open" not yet sent (its state is merged into it)."""
        if self.view is None:
            return
        body = {"cmd": cmd, "client": self.SESSION_CLIENT, "scene": self.view["scan"], "variant": self.view["variant"],
                **self._session_state()}
        if cmd == "open" and self.asked:   # what the server loads the scene with (its variant, the robot's models)
            body["load"] = json.loads(json.dumps(self.view, default=lambda o: np.asarray(o).tolist()))
            body["at"] = time.time()       # asked again is another command
        with self._outbox_cv:
            if cmd == "set" and self._outbox and self._outbox["cmd"] == "open" and self._outbox["scene"] == body["scene"]:
                body["cmd"] = "open"
                body.update({k: self._outbox[k] for k in ("load", "at") if k in self._outbox})
            self._outbox = body
            self._outbox_cv.notify_all()

    def _session_poster(self) -> None:
        client = None
        while True:
            with self._outbox_cv:
                while self._outbox is None:
                    self._outbox_cv.wait()
                body, self._outbox = self._outbox, None
            if body == self._posted:
                continue
            try:
                client = client or self._session_client(5.0)
                if client is None:
                    return
                client._request("POST", "/v1/session", json.dumps(body).encode())
                self._posted = body
            except Exception as exc:  # noqa: BLE001 - an older server, or down: the record is only a record; the next change retries
                if "render server 400" in str(exc):   # refused (a "set" for a scene the record does not hold): nothing to retry
                    continue
                client = None
                if body["cmd"] == "open" and self.asked:   # the user's choice is not lost with one connection
                    with self._outbox_cv:
                        self._outbox = self._outbox or body
                time.sleep(1.0)

    def _watch_session(self) -> None:
        """Mirror the server's session record (long poll on its version): what the page shows of the Model's scene."""
        client, since = None, None
        while True:
            try:
                client = client or self._session_client(40.0)
                if client is None:
                    return
                path = "/v1/session" + (f"?since={since}&wait=25" if since is not None else "")
                rec = client._json(path)
            except Exception:  # noqa: BLE001 - down, restarting or an older server: try again
                client, since = None, None
                with self.cv:
                    if self.server_session:
                        self.server_session = {}
                        self.version += 1
                        self.cv.notify_all()
                time.sleep(2.0)
                continue
            since = rec.get("version")
            with self.cv:
                if rec != self.server_session:
                    self.server_session = rec
                    self.version += 1
                    self.cv.notify_all()
            if rec.get("load_error") and rec.get("scene") == (self.view or {}).get("scan") and self.asked:
                with self.cv:
                    self.asked, self.error = False, rec["load_error"]
                    self.version += 1
                    self.cv.notify_all()
            self._follow_server()

    def _follow_server(self) -> None:
        """The scene the server holds (its session record) is the scene shown here: when it changes, open it. A viewer
        that follows asks the server for no load: the scene is the server's already, a render for any other is refused."""
        if os.environ.get("OPTICALNAV_FOLLOW", "1") == "0":   # a big scene opened here beside the server's own use of the memory
            return
        with self.cv:
            if self._following:
                return
            self._following = True
        threading.Thread(target=self._follow_loop, name="session-follow", daemon=True).start()

    def _learn_scans(self) -> None:
        """The server's scene list again when it holds a scene this viewer has not heard of (converted or added since it started)."""
        if self._held() <= set(self.scans):
            return
        client = self._session_client(10.0)
        if client is not None:
            self.scans.update(client.info().get("scans") or {})

    def _follow_loop(self) -> None:
        try:
            for _ in range(3):   # the record may move again while the scene opens
                self._learn_scans()
                with self.cv:
                    rec = dict(self.server_session or {})
                    scene = rec.get("scene")
                    here = self.view["scan"] if self.started and self.view is not None else None
                    held = [k[0] for k in (self.renderer or {}).get("resident", []) if k[0] in self.scans]
                    if held and here not in held:   # the server holds a scene (whoever loaded it): that one is shown here
                        scene, rec = held[0], {**rec, "client": "server", "pose": rec.get("pose") if rec.get("scene") == held[0] else {}}
                    wanted = scene if scene and scene in self.scans and scene != here and rec.get("client") != self.SESSION_CLIENT \
                        and not (self.opening and not self.opening.get("error")) else None
                if wanted is None:
                    if here is not None and scene == here:
                        self._apply_record(rec)
                    return
                pose = rec.get("pose") or {}
                self.start(wanted, pose.get("viewpoint"),
                           math.radians(pose["heading_deg"]) if pose.get("heading_deg") is not None else None, follow=True)
        except Exception as exc:  # noqa: BLE001 - the banner still offers the scene
            print(f"[viewer] following the server's scene failed: {type(exc).__name__}: {exc}", flush=True)
        finally:
            with self.cv:
                self._following = False

    def adopt_session(self) -> None:
        """Open the scene the server's session record holds (the user asked: a viewer started after it, or another
        viewer's choice), at its pose."""
        rec = dict(self.server_session or {})
        scene = rec.get("scene")
        if not scene or scene not in self.scans:
            raise ValueError("the server has no session scene this viewer can open")
        pose = rec.get("pose") or {}
        self.start(scene, pose.get("viewpoint"), math.radians(pose["heading_deg"]) if pose.get("heading_deg") is not None else None)

    def _renderer_status(self) -> dict:
        info = self.renderer or {}
        if not info.get("reachable", True):
            return {"error": "unreachable"}
        return {**(info.get("activity") or {}), "elapsed_s": getattr(self, "renderer_elapsed", 0.0) or 0.0}

    def readiness(self) -> dict:
        """Is the current view's scene loaded on the render server, and is its freeze recorded?"""
        info, view = self.renderer or {}, self.view
        if not info.get("reachable") or view is None:
            return {"scene": None, "freeze": None}
        key = f"{view['scan']}|{view['variant']}|{view['mode']}"
        resident = any("|".join(k) == key for k in info.get("resident", []))
        if "recorded" not in info or not info.get("freeze"):  # an older render server does not report recordings
            return {"scene": resident, "freeze": None}
        have, base = info["recorded"].get(key, []), int(info.get("freeze_spp") or 0)
        recorded = [view["spp"], view["width"], view["height"]] in have or (
            base > 0 and view["spp"] % base == 0 and [base, view["width"], view["height"]] in have)  # replayed repeatedly
        return {"scene": resident, "freeze": recorded}

    def _frame(self, frame_id: int) -> dict:
        with self.cv:
            return self.frames[frame_id]

    def wait_frame(self, after_frame: int = 0, timeout: float = 10.0) -> dict:
        """Wait for a frame of the current camera newer than ``after_frame`` (for scripts and tests)."""
        end = time.monotonic() + timeout
        with self.cv:
            while not (self.frame_meta.get("frame_gen") == self.gen and self.frame_id > after_frame
                       and not self.frame_meta.get("preview")) and not self.error:
                left = end - time.monotonic()
                if left <= 0:
                    raise TimeoutError("no frame")
                self.cv.wait(left)
        return self.status()

    def wait_idle(self, timeout: float = 30.0) -> dict:
        """Wait until the current camera reached its target spp (or accumulation is off)."""
        end = time.monotonic() + timeout
        while True:
            st = self.status()
            if st.get("done") or st.get("error"):
                return st
            if time.monotonic() > end:
                raise TimeoutError("not idle")
            self.wait(st["version"], end - time.monotonic())

    POL_CHANNELS = ("luma", "r", "g", "b", "nir")  # probe channels (luma: the dataset's luminance Stokes)

    def _polarization(self, frame: dict, pol: str) -> dict | None:
        """DoLP, AoLP, S1/S0, S2/S0 of one channel: "luma" (the dataset's definition, from luminance Stokes),
        "r", "g", "b" (that channel's own Stokes vector) or "nir". None when the frame has no such band."""
        if pol in ("luma", None, ""):
            return frame["derived"]
        if pol == "nir":
            return frame.get("nir_derived")
        k = "rgb".index(pol)
        return stokes.derived_mono(frame["s0"][..., k], frame["s1"][..., k], frame["s2"][..., k])

    @staticmethod
    def _image_key(channel: str, scale: float, ev: dict | None) -> tuple:
        return str(channel), round(float(scale), 4), tuple(sorted((ev or {}).items()))

    def _prepare(self, frame: dict) -> None:
        """Make a new frame's pane JPEGs (every page's subscribed channels) before it is published,
        on the publisher's thread, several panes side by side (the encoder releases the interpreter): a page's
        sender only writes them out (Session.image falls back to making one, for a page that changed)."""
        with self.cv:
            wanted = {self._image_key(ch, sub["scale"], sub["ev"]) for sub in self.subs.values()
                      for ch in sub["panes"].values() if ch}

        def make(key):
            with contextlib.suppress(KeyError, ValueError):
                return key, self._image_of(frame, key[0], key[1], dict(key[2]))
            return key, None
        made = self._jpeg_pool.map(make, wanted) if len(wanted) > 1 else map(make, wanted)
        frame["jpegs"] = {key: img for key, img in made if img is not None}

    def image(self, frame_id: int, channel: str, scale: float, ev: dict | None = None) -> bytes:
        """A pane's JPEG. ``channel``: a band and a view (pane_channel), e.g. ``"g.aolp"``: the image (the colour
        image for ``rgb``, the band's own S0 in grey for ``r``, ``g``, ``b``, the near-infrared image) or that
        band's DoLP, AoLP, S1/S0, S2/S0 (``rgb``: from luminance Stokes, as the dataset defines them). ``ev``:
        the page's exposure offset per band ({"rgb": stops, "nir": stops}) on top of the scene's tone fit, and its display "gamma" (tonemap.GAMMA).
        Nothing renders again."""
        frame = self._frame(frame_id)
        key = self._image_key(channel, scale, ev)
        cached = frame.get("jpegs", {}).get(key)
        if cached is None:
            cached = frame.setdefault("jpegs", {})[key] = self._image_of(frame, channel, scale, ev)
        return cached

    def _image_of(self, frame: dict, channel: str, scale: float, ev: dict | None = None) -> bytes:
        """A pane's JPEG of ``frame`` (see image)."""
        band, view = pane_channel(channel)
        ev = ev or {}
        gamma = min(max(float(ev.get("gamma", tonemap.GAMMA)), 1.0), 4.0)
        if view == "depth":  # the render server's depth through each pixel, every band alike
            if frame.get("depth") is None:
                return jpeg(np.full(frame["s0_luma"].shape + (3,), 24, np.uint8))
            return jpeg(depth_rgb(frame["depth"]))
        if band == "nir" and "nir_grey" not in frame:  # the near-infrared band is not being rendered
            return jpeg(np.full(frame["s0_luma"].shape + (3,), 24, np.uint8))
        if view == "img":
            if band in ("rgb", "nir"):
                return jpeg(self._tonemapped(frame, band, float(ev.get(band, 0.0)), gamma))
            grey = np.repeat(frame["s0"][..., "rgb".index(band), None], 3, axis=2)
            tone = self._tone(frame["scan"], frame["variant"], frame["s0"])
            return jpeg(tonemap.fast(self.tone_curve, grey, tone["exposure"] * 2.0 ** float(ev.get("rgb", 0.0)), tone["white"], gamma))
        derived = self._polarization(frame, "luma" if band == "rgb" else band)
        return jpeg(channel_image(dict(frame, derived=derived), view, scale))

    def _tonemapped(self, frame: dict, band: str, ev: float, gamma: float = tonemap.GAMMA) -> np.ndarray:
        """Extended Reinhard at the band's tone fit (see _tone), its exposure shifted by ``ev`` stops."""
        if frame.get("renderer") == "solid":   # display-referred already: one fixed tone, whatever the scene's light
            radiance = frame["s0"] if band == "rgb" else np.repeat(frame["nir_grey"][..., None], 3, axis=2)
            return tonemap.fast(self.tone_curve, radiance, SOLID_TONE["exposure"] * 2.0 ** ev, SOLID_TONE["white"], gamma)
        if band == "rgb":
            radiance, key = frame["s0"], (frame["scan"], frame["variant"])
        else:
            radiance, key = np.repeat(frame["nir_grey"][..., None], 3, axis=2), (frame["scan"], frame["variant"] + "|nir")
        tone = self._tone(key[0], key[1], radiance, own_frame=band == "nir")
        return tonemap.fast(self.tone_curve, radiance, tone["exposure"] * 2.0 ** ev, tone["white"], gamma)

    AUTO_TONE_STEP = 0.35   # the editor's auto exposure: this share of the way (in stops) to the new frame's tone a frame

    def _follow_tone(self, frame: dict) -> None:
        """The editor's auto exposure: the scene's tone moved towards the one this frame's own highlights give
        (tonemap.global_params), a share of the way in stops each frame, so a turn into a dark corner brightens over a few
        frames and nothing flickers."""
        for key, img in (((frame["scan"], frame["variant"]), frame["s0"]),
                         ((frame["scan"], frame["variant"] + "|nir"),
                          np.repeat(frame["nir_grey"][..., None], 3, axis=2) if "nir_grey" in frame else None)):
            if img is None:
                continue
            now = tonemap.global_params([img])
            last = self.tones.get(key)
            k = self.AUTO_TONE_STEP
            self.tones[key] = now if last is None else {
                n: math.exp((1 - k) * math.log(last[n]) + k * math.log(now[n])) for n in ("exposure", "white")}

    def refit_tone(self) -> None:
        """Fit both bands' tone to the frame on screen now (instead of the dataset frames, or the band's first
        frame): its exposure puts that frame's own bright percentile at white."""
        with self.cv:
            if not self.frame_meta:
                raise ValueError("no frame to fit the exposure to yet")
            frame = self.frames[self.frame_meta["frame_id"]]
            self.tones[(frame["scan"], frame["variant"])] = tonemap.global_params([frame["s0"]])
            if "nir_grey" in frame:
                grey = np.repeat(frame["nir_grey"][..., None], 3, axis=2)
                self.tones[(frame["scan"], frame["variant"] + "|nir")] = tonemap.global_params([grey])
            self.version += 1
            self.cv.notify_all()

    def probe(self, frame_id: int, x: int, y: int, pol: str = "luma") -> dict:
        f = self._frame(frame_id)
        h, w = f["s0_luma"].shape
        x, y = min(max(int(x), 0), w - 1), min(max(int(y), 0), h - 1)
        d = self._polarization(f, pol) if pol in self.POL_CHANNELS else None
        if d is None:  # an unknown channel, or the near-infrared band not rendered: luminance
            pol, d = "luma", f["derived"]
        s0 = (f["s0_luma"] if pol == "luma" else f["nir_grey"] if pol == "nir" else f["s0"][..., "rgb".index(pol)])[y, x]
        depth = f.get("depth")
        return {"x": x, "y": y, "channel": pol, "s0": float(s0), "dolp": float(d["dolp"][y, x]),
                "depth_m": None if depth is None or depth[y, x] <= 0 else round(float(depth[y, x]), 3),
                "aolp_deg": float(d["aolp_deg"][y, x]), "s1_over_s0": float(d["s1_over_s0"][y, x]),
                "s2_over_s0": float(d["s2_over_s0"][y, x])}

    # --- picking (Isaac's way): what a click on the editor view is on, and the robot put where a click says ---------------
    # From the scene's own files (pack_solid: triangles and depth for the camera the shown frame was made from), so it
    # works whatever renders the view (Mitsuba, Cycles, raster) and while the render server still prepares the scene.
    # Coordinates: the scene files' frame (Mitsuba, Y up) -> the simulator's (x = X, y = -Z, z = Y).
    @staticmethod
    def sim_from_scene(p) -> list:
        return [float(p[0]), -float(p[2]), float(p[1])]

    @staticmethod
    def scene_from_sim(p) -> np.ndarray:
        return np.array([p[0], p[2], -p[1]], dtype=np.float64)

    def _shown_camera(self, frame_id: int | None = None) -> tuple:
        """(scene, camera to world 4 x 4, width, height, hfov) of a frame shown (the newest when None)."""
        with self.cv:
            fid = self.frame_id if frame_id is None else int(frame_id)
            f = self.frames.get(fid) or (self.frames.get(self.frame_id) if self.frames else None)
            if f is None:
                raise KeyError("no frame shown yet")
        h, w = f["s0_luma"].shape
        return f["scan"], np.asarray(f["c2w"], dtype=np.float64).reshape(4, 4), w, h, self.sim._hfov_deg(w, h)

    def _pick_ray(self, frame_id, x: int, y: int) -> dict:
        """What pixel (x, y) of a shown frame is on: its triangle (-1: nothing), depth, the point (scene frame), and the
        camera's ray."""
        from . import pack_solid
        scene, c2w, w, h, hfov = self._shown_camera(frame_id)
        solid = pack_solid.for_scene(self.scene_dir(scene))
        ids, depth = solid.ids(c2w, w, h, hfov)
        x, y = min(max(int(x), 0), w - 1), min(max(int(y), 0), h - 1)
        t = math.tan(math.radians(hfov) / 2.0)
        d_cam = np.array([(2.0 * (x + 0.5) / w - 1.0) * t, (1.0 - 2.0 * (y + 0.5) / h) * t * h / w, -1.0])
        eye, ray = c2w[:3, 3], c2w[:3, :3] @ d_cam            # ray: one metre along the view axis per unit
        tri, z = int(ids[y, x]), float(depth[y, x])
        return {"scene": scene, "solid": solid, "tri": tri, "depth": z, "eye": eye, "ray": ray,
                "point": eye + ray * z if tri >= 0 else None, "c2w": c2w, "size": (w, h, hfov)}

    def _object_index(self, scene: str, solid) -> tuple:
        """physics.json's parts and objects of the scene (solid_filters.scene_index), and each of the PackSolid's
        triangles' part (matched once by centroid)."""
        from . import solid_filters
        phys = self.scene_dir(scene) / "physics.json"
        key = (scene, id(solid), phys.stat().st_mtime_ns if phys.is_file() else 0)
        if getattr(self, "_obj_index_key", None) != key:
            index = solid_filters.scene_index(self.scene_dir(scene))
            cen = (solid.v[solid.f[:, 0]] + solid.v[solid.f[:, 1]] + solid.v[solid.f[:, 2]]) / 3.0
            self._obj_index = (index, solid_filters.match(index, cen.astype(np.float32)))
            self._obj_index_key = key
        return self._obj_index

    def _robot_box(self) -> dict | None:
        """The robot standing in the scene as a box (simulator frame): its place, yaw, footprint and height."""
        robot = self.robot
        pose = robot.pose2d() if robot is not None else None
        if pose is None:
            return None
        spec = robot.robot.spec if getattr(robot, "robot", None) is not None else None
        foot = np.asarray(spec.footprint(), dtype=np.float64)[:, :2] if spec is not None and hasattr(spec, "footprint") else None
        if foot is None:
            return None
        return {"x": pose[0], "y": pose[1], "z": pose[2], "yaw": pose[3], "foot": foot, "height": self._robot_height()}

    def _robot_height(self) -> float:
        from .hw import config as robot_config
        cfg = getattr(self.robot, "config", None)
        if getattr(self, "_height_of", (None, 0.0))[0] != cfg:
            try:
                self._height_of = (cfg, float(robot_config.height(cfg)))
            except Exception:  # noqa: BLE001 - a robot's height unknown: a metre
                self._height_of = (cfg, 1.0)
        return self._height_of[1]

    def _box_edges(self, box: dict, c2w: np.ndarray, size: tuple) -> list:
        """The robot box's edges as the camera sees them (pixel segments [x0, y0, x1, y1], clipped at the near plane),
        and an arrow on the floor for its heading."""
        w, h, hfov = size
        c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
        foot = box["foot"]
        ring = np.c_[box["x"] + c * foot[:, 0] - s * foot[:, 1], box["y"] + s * foot[:, 0] + c * foot[:, 1]]
        lo = [(px, py, box["z"] + 0.01) for px, py in ring]
        hi = [(px, py, box["z"] + box["height"]) for px, py in ring]
        n = len(ring)
        segs = [(lo[i], lo[(i + 1) % n]) for i in range(n)] + [(hi[i], hi[(i + 1) % n]) for i in range(n)] + \
               [(lo[i], hi[i]) for i in range(n)]
        reach = float(np.abs(foot[:, 0]).max()) + 0.25
        tip = (box["x"] + c * reach, box["y"] + s * reach, box["z"] + 0.01)
        base = (box["x"], box["y"], box["z"] + 0.01)
        segs += [(base, tip), (tip, (tip[0] - c * 0.15 - s * 0.1, tip[1] - s * 0.15 + c * 0.1, tip[2])),
                 (tip, (tip[0] - c * 0.15 + s * 0.1, tip[1] - s * 0.15 - c * 0.1, tip[2]))]
        w2c = np.linalg.inv(c2w)
        t = math.tan(math.radians(hfov) / 2.0)
        out = []
        for a, b in segs:
            pa, pb = ((w2c @ np.r_[self.scene_from_sim(q), 1.0])[:3] for q in (a, b))
            near = -0.05
            if pa[2] > near and pb[2] > near:
                continue
            if pa[2] > near or pb[2] > near:   # clip the part behind the camera
                k = (near - pa[2]) / (pb[2] - pa[2])
                q = pa + k * (pb - pa)
                pa, pb = (q, pb) if pa[2] > near else (pa, q)
            px = lambda q: [round(float((q[0] / -q[2] / t + 1.0) * 0.5 * w), 1),
                            round(float((1.0 - q[1] / -q[2] / (t * h / w)) * 0.5 * h), 1)]
            out.append(px(pa) + px(pb))
        return out

    def select(self, frame_id, x: int, y: int) -> dict:
        """What a click on the editor view is on (Isaac's selection): the robot, else the scene's shape there, its
        material, the object physics.json makes it part of; kept to be outlined on the next frames (selection_png)."""
        r = self._pick_ray(frame_id, x, y)
        box = self._robot_box()
        if box is not None:   # the robot first, when the ray meets its box nearer than the scene
            hit = _ray_box(r["eye"], r["ray"], box, self.scene_from_sim)
            if hit is not None and (r["tri"] < 0 or hit < r["depth"]):
                rb = self.robot
                self.selected = {"kind": "robot"}
                st = rb.state() if hasattr(rb, "state") else {}
                return {"hit": True, "kind": "robot", "label": (st.get("config") or {}).get("label") or "로봇",
                        "config": (st.get("config") or {}).get("name"),
                        "position": [round(box["x"], 3), round(box["y"], 3), round(box["z"], 3)],
                        "yaw_deg": round(math.degrees(box["yaw"]), 1), "height_m": round(box["height"], 2),
                        "sensors": [sn.get("label") or sn.get("name") for sn in st.get("sensors") or []]}
        if r["tri"] < 0:
            self.selected = None
            return {"hit": False}
        solid = r["solid"]
        tri = solid.triangle(r["tri"])
        sh = solid.shapes[tri["shape"]]
        lo, hi = solid.shape_box(tri["shape"])
        index, parts = self._object_index(r["scene"], solid)
        part = int(parts[r["tri"]])
        out = {"hit": True, "kind": "shape", "shape": sh["id"], "mesh": sh["file"], "instance": sh["instance"],
               "material": sh["material"], "colour": sh["colour"], "emitter": sh["emitter"],
               "point": [round(v, 3) for v in self.sim_from_scene(r["point"])], "distance_m": round(r["depth"], 3),
               "normal": [round(v, 3) for v in self.sim_from_scene(tri["normal"])],
               "shape_size_m": [round(float(v), 3) for v in np.abs(np.array(self.sim_from_scene(hi - lo)))],
               "shape_triangles": int((solid.tri_shape == tri["shape"]).sum())}
        self.selected = {"kind": "shape", "scene": r["scene"], "shape": tri["shape"]}
        # the lights there (a lamp's glowing part, its housing, a spot light inside it): each can be switched or dimmed
        with contextlib.suppress(Exception):
            own = getattr(self.sim, "light_scales", {}).get(r["scene"], {})
            lights = self.sim._client.lights(r["scene"], [float(v) for v in r["point"]], 1.5 if sh["emitter"] else 1.0)
            if lights:
                out["lights"] = [{**lt, "factor": float(own.get(lt["id"], 1.0))} for lt in lights]
        if part >= 0:
            pr = index["parts"][part]
            out["part"] = {"id": pr["id"], "label": pr["label"], "material": pr["material"]}
            if pr["object"] >= 0:
                out["object"] = dict(index["objects"][pr["object"]])
                out["kind"] = "object"
                out["flags"] = self.object_flags(r["scene"])
                self.selected = {"kind": "object", "scene": r["scene"], "object": int(pr["object"]), "shape": tri["shape"]}
        return out

    def filter_png(self, frame_id) -> bytes | None:
        """The view filter (solid_filters) over a shown frame of another renderer (the path tracer, Cycles, the raster
        preview): RGBA PNG of its size, the filter's colours where it marks something at ``filter_opacity``, their
        edges drawn solid. None: no filter, or the Solid preview draws it in its own picture."""
        name = getattr(self.sim, "solid_filter", None)
        view = self._view_now()
        if not name or view is None or self.sim.renderer == "solid":
            return None
        from PIL import Image
        scene, c2w, w, h, hfov = self._shown_camera(frame_id)
        v = dict(view, renderer="solid", solid_filter=name, solid_overlay=True, camera_to_world=c2w.tolist(), width=w,
                 height=h, hfov_deg=hfov, spp=1, seed=0, denoise=False, preview=False, mode="polar", raster_aa="off",
                 bands="rgb")
        out = self._client().render([v], "float32")[0]
        lin = np.asarray(out.get("s0", out.get("radiance")), np.float32)[..., :3]
        on = lin.max(axis=-1) > 0.0
        srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.clip(lin, 0, 1), 1 / 2.4) - 0.055)
        # edges: where what is marked (or its colour) changes, at full strength; inside, the opacity asked
        q = np.round(srgb * 31).astype(np.int32) * on[..., None]
        key = q[..., 0] * 1024 + q[..., 1] * 32 + q[..., 2]
        edge = np.zeros_like(on)
        edge[:, 1:] |= key[:, 1:] != key[:, :-1]
        edge[1:, :] |= key[1:, :] != key[:-1, :]
        edge &= on | np.roll(on, 1, 0) | np.roll(on, 1, 1)
        a = np.where(on, float(getattr(self, "filter_opacity", 0.45)), 0.0)
        a = np.where(edge, 0.95, a)
        rgba = np.concatenate([np.clip(srgb, 0, 1), a[..., None]], -1)
        rgba[edge & ~on] = [1.0, 1.0, 1.0, 0.95]
        buf = io.BytesIO()
        Image.fromarray(np.rint(rgba * 255).astype(np.uint8), "RGBA").save(buf, "PNG", compress_level=1)
        return buf.getvalue()

    def selection_png(self, frame_id) -> bytes | None:
        """The selection outlined over a shown frame (RGBA PNG of its size): an object's or shape's pixels edged and
        lightly filled; the robot as its box's edges are drawn by the page. None: nothing selected here."""
        sel = getattr(self, "selected", None)
        if not sel:
            return None
        from . import pack_solid
        from PIL import Image, ImageDraw
        scene, c2w, w, h, hfov = self._shown_camera(frame_id)
        if sel["kind"] == "robot":   # its box's edges
            box = self._robot_box()
            if box is None:
                return None
            im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(im)
            for x0, y0, x1, y1 in self._box_edges(box, c2w, (w, h, hfov)):
                draw.line((x0, y0, x1, y1), fill=(255, 170, 40, 255), width=2)
            buf = io.BytesIO()
            im.save(buf, "PNG", compress_level=1)
            return buf.getvalue()
        if scene != sel["scene"]:
            return None
        solid = pack_solid.for_scene(self.scene_dir(scene))
        ids, _ = solid.ids(c2w, w, h, hfov)
        ok = ids >= 0
        tri = np.where(ok, ids, 0)
        if sel["kind"] == "object":
            index, parts = self._object_index(scene, solid)
            part_obj = np.array([p["object"] for p in index["parts"]] + [-1], np.int64)
            mask = ok & (part_obj[parts[tri]] == sel["object"])
        else:
            mask = ok & (solid.tri_shape[tri] == sel["shape"])
        if not mask.any():
            return None
        edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
        edge = edge | np.roll(edge, 1, 0) | np.roll(edge, 1, 1)      # two pixels wide
        img = np.zeros((h, w, 4), np.uint8)
        img[mask] = (255, 170, 40, 46)
        img[edge] = (255, 170, 40, 255)
        buf = io.BytesIO()
        Image.fromarray(img, "RGBA").save(buf, "PNG", compress_level=1)
        return buf.getvalue()

    def place_preview(self, frame_id, x: int, y: int, yaw_deg: float | None = None) -> dict:
        """The robot's box where a click at (x, y) would put it (on the floor that pixel shows), as the shown frame's
        pixel segments; ``ok`` False on what is not a floor (a wall, nothing). ``yaw_deg`` (simulator frame) default:
        facing the way the camera looks."""
        r = self._pick_ray(frame_id, x, y)
        yaw = math.radians(yaw_deg) if yaw_deg is not None else self._camera_yaw(r["c2w"])
        out = {"ok": False, "yaw_deg": round(math.degrees(yaw), 1), "edges": []}
        if r["tri"] < 0:
            out["why"] = "바닥이 아닙니다 (아무것도 없음)"
            return out
        n = r["solid"].triangle(r["tri"])["normal"]
        n = n if np.dot(n, r["ray"]) < 0 else -n
        p = self.sim_from_scene(r["point"])
        out["point"] = [round(v, 3) for v in p]
        out["ok"] = bool(n[1] > 0.8)   # facing up (scene frame Y): a floor, a step, a ramp
        if not out["ok"]:
            out["why"] = "바닥이 아닙니다 (벽이나 기울어진 면)"
        from .hw import config as robot_config
        try:
            spec = robot_config.base_spec(self.robot.config)
            foot = np.asarray(spec.footprint(), dtype=np.float64)[:, :2]
        except Exception:  # noqa: BLE001 - a base with no footprint: a 0.6 m square
            foot = np.array([[0.3, 0.3], [-0.3, 0.3], [-0.3, -0.3], [0.3, -0.3]])
        box = {"x": p[0], "y": p[1], "z": p[2], "yaw": yaw, "foot": foot, "height": self._robot_height()}
        out["edges"] = self._box_edges(box, r["c2w"], r["size"])
        return out

    @staticmethod
    def _camera_yaw(c2w: np.ndarray) -> float:
        """The way a camera looks, as a yaw in the simulator's frame (radians from +x)."""
        f = -c2w[:3, 2]                        # its forward, scene frame
        return math.atan2(-f[2], f[0])          # simulator (x, y) = (X, -Z)

    def place_robot(self, frame_id, x: int, y: int, yaw_deg: float | None = None) -> dict:
        """Put the robot (spawned there, or moved there) on the floor a click at (x, y) shows."""
        if self.robot is None:
            raise ValueError("this viewer has no robot")
        pre = self.place_preview(frame_id, x, y, yaw_deg)
        if not pre["ok"]:
            raise ValueError(pre.get("why") or "바닥이 아닙니다")
        scene = self._pick_ray(frame_id, x, y)["scene"]
        px, py, pz = pre["point"]
        self.follow = None
        self.robot.place(scene, px, py, pz, pre["yaw_deg"])
        return pre

    # --- movable or fixed, set by hand: a selected object's flag (physics_objects.OVERRIDES), logged (LABELS) ----------
    FLAGS = {"fixed": (False, None), "push": (True, True), "movable": (True, False)}   # flag -> (movable, robot_reachable)

    def object_flags(self, scene: str) -> dict:
        """The scene's decisions set by hand, and whether they wait to be applied (physics.json not made with them)."""
        from . import physics_objects
        folder = self.scene_dir(scene)
        try:
            made = json.loads((folder / "physics.json").read_text()).get("overrides_sha1")
        except (OSError, ValueError):
            made = None
        return {"scene": scene, "objects": physics_objects.read_overrides(folder),
                "pending": made != physics_objects.overrides_sha1(folder), "applying": getattr(self, "physics_applying", None)}

    def set_object_flag(self, scene: str, object_id: str, flag: str) -> dict:
        """Mark an object of physics.json fixed ("fixed"), pushed by a robot ("push"), movable but out of its reach
        ("movable"), or back to what the rules say ("rule"); kept for the scene (applied by apply_physics), and logged with
        the object's features and the rules' verdict, one line in the pack's physics_labels.jsonl."""
        from . import physics_objects
        if flag not in (*self.FLAGS, "rule"):
            raise ValueError(f"flag is one of {[*self.FLAGS, 'rule']}")
        folder = self.scene_dir(scene)
        phys = json.loads((folder / "physics.json").read_text())
        obj = next((o for o in phys.get("objects") or () if o["id"] == object_id), None)
        if obj is None:
            raise ValueError(f"no object {object_id!r} in {scene}'s physics.json")
        path = folder / physics_objects.OVERRIDES
        try:
            data = json.loads(path.read_text()) if path.is_file() else {}
        except ValueError:
            data = {}
        objects = dict(data.get("objects") or {})
        now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if flag == "rule":
            objects.pop(object_id, None)
        else:
            movable, reach = self.FLAGS[flag]
            objects[object_id] = {"movable": movable, "robot_reachable": reach, "label": obj["label"], "at": now}
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps({"version": 1, "about": "decisions set by hand in the viewer, over physics_objects' rules",
                                   "objects": objects}, indent=1, ensure_ascii=False))
        os.replace(tmp, path)
        said = obj.get("rules_said") or {k: obj.get(k) for k in ("movable", "robot_reachable", "confidence", "reason")}
        line = {"at": now, "scene": scene, "object": object_id, "set": flag,
                "label": obj["label"], "labels": obj.get("labels"), "class": obj.get("class"), "keyword": obj.get("keyword"),
                "size_m": obj.get("size_m"), "footprint_m2": obj.get("footprint_m2"), "mass_kg": obj.get("mass_kg"),
                "volume_method": obj.get("volume_method"), "material": obj.get("material"), "support": obj.get("support"),
                "touches": obj.get("touches"), "holds_up": obj.get("holds_up"), "parts": len(obj.get("parts") or ()),
                "rules": said, "rules_sha1": phys.get("rules_sha1")}
        with open(folder.parent.parent / physics_objects.LABELS, "a") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        with self.cv:
            self.version += 1
            self.cv.notify_all()
        return self.object_flags(scene)

    def apply_physics(self, scene: str) -> dict:
        """The decisions set by hand put to use: the render server finds the movable objects and merges the scene again
        and drops it when that changed it (POST /v1/physics/refresh; the editor's view shows the Solid preview while
        it loads again), then the robot's push world is built anew. In a thread; ``physics_applying`` says how far."""
        if getattr(self, "physics_applying", None) and self.physics_applying.get("state") == "running":
            return self.object_flags(scene)
        self.physics_applying = {"scene": scene, "state": "running", "t0": time.monotonic()}

        def job():
            try:
                main = self.sim._client
                client = RenderClient(main.url, timeout=3600.0, token=main.token) if isinstance(main, RenderClient) else main
                out = client.refresh_physics(scene)
                rb = self.robot
                if rb is not None and not getattr(rb, "remote", False) and getattr(rb, "scene", None) == scene \
                        and getattr(rb, "world", None) is not None:   # (the server's robot is rebuilt by the server)
                    with rb.lock:
                        rb.pushed, rb.push = {}, None
                    threading.Thread(target=rb._physics, args=(rb.run_id, rb.world), name="robot-physics-build", daemon=True).start()
                self.physics_applying = {"scene": scene, "state": "done", "changed": out.get("changed"),
                                         "seconds": round(time.monotonic() - self.physics_applying["t0"], 1)}
                with self.lock:
                    self._moved()   # rendered again (the scene loads anew when it changed)
            except Exception as exc:  # noqa: BLE001 - said on the page
                self.physics_applying = {"scene": scene, "state": "error", "error": f"{type(exc).__name__}: {exc}"[:300]}
            with self.cv:
                self.version += 1
                self.cv.notify_all()
        threading.Thread(target=job, name="physics-apply", daemon=True).start()
        return self.object_flags(scene)

    def pick_later(self, frame_id: int, x: int, y: int, reply) -> None:
        """What the render server's last Solid frame shows at (x, y) (GET /v1/pick: shape, material, object), handed to
        ``reply`` from a thread of its own: the first pick of a scene matches its triangles to its objects (seconds),
        and the socket must not wait for it. Only the newest request is answered."""
        with self.cv:
            self._pick_req = (frame_id, x, y, reply)
            if getattr(self, "_pick_thread", None) is None:
                self._pick_thread = threading.Thread(target=self._picker, name="pick", daemon=True)
                self._pick_thread.start()
            self.cv.notify_all()

    def _picker(self) -> None:
        client = None
        while True:
            with self.cv:
                while getattr(self, "_pick_req", None) is None:
                    self.cv.wait()
                frame_id, x, y, reply = self._pick_req
                self._pick_req = None
            try:
                if client is None:
                    main = self.sim._client
                    client = RenderClient(main.url, timeout=60.0, token=main.token)
                out = {"type": "pick", "frame": frame_id, "x": x, "y": y, **client.pick(x, y)}
            except Exception as exc:  # noqa: BLE001 - an older server, none yet: say so on the page
                client = None
                out = {"type": "pick", "frame": frame_id, "x": x, "y": y, "error": f"{type(exc).__name__}: {exc}"[:300]}
            with contextlib.suppress(Exception):
                reply(out)

    def graph(self, scene: str) -> dict:
        if scene not in self.scans:
            raise KeyError(f"scene {scene!r}")
        with self.lock:
            g = self.sim._graph(scene)
        keep = [i for i, ok in enumerate(g.included) if ok]
        out = {"scene": scene, "x": [round(g.pos[i][0], 3) for i in keep], "y": [round(g.pos[i][1], 3) for i in keep],
               "rooms": self.room_map(scene)}
        bird = self.birdeye(scene)
        if bird:  # a scene converted from its .blend: the scene from above, the map's backdrop
            out["image"] = {"url": f"/api/mapimage?scene={scene}", "bounds": bird["bounds"]}
        return out

    def physics(self, scene: str) -> dict:
        """What tools/physics_tag.py decided for a scene (physics.json), as the page shows it: counts, the scope kept
        apart for the physics step, and each movable object (label, mass, reachable by the robot, kept apart, reason,
        its footprint on the map). ``{"available": False}`` before the scene was first opened."""
        path = self.scene_dir(scene) / "physics.json"
        try:
            stamp = path.stat().st_mtime_ns
        except OSError:
            return {"available": False}
        cache = getattr(self, "_physics_cache", {})
        if cache.get(scene, (None,))[0] != stamp:
            data = json.loads(path.read_text())
            merge = data.get("merge") or {}
            kept = {k for k, v in (merge.get("objects") or {}).items() if v.get("kept")}
            objects = []
            for o in data.get("objects", []):
                if not o.get("movable"):
                    continue
                (x0, y0, _), (x1, y1, _) = o["bbox"]
                objects.append({"id": o["id"], "label": short_label(o.get("label") or o["id"], scene),
                                "keyword": o.get("keyword"), "mass_kg": o.get("mass_kg"),
                                "reachable": bool(o.get("robot_reachable")), "kept": o["id"] in kept,
                                "confidence": o.get("confidence"), "reason": o.get("reason"),
                                "footprint": [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)]})
            objects.sort(key=lambda o: (not o["reachable"], -(o["mass_kg"] or 0.0)))
            cache[scene] = (stamp, {"available": True, "counts": data.get("counts", {}), "keep": merge.get("keep"),
                                    "kept": len(kept), "objects": objects})
            self._physics_cache = cache
        return cache[scene][1]

    def birdeye(self, scene: str) -> dict | None:
        """scene.json's ``map`` (tools/blend_to_pack.py): the bird's-eye image and its bounds [x0, y0, x1, y1] in the map's R2R frame."""
        with contextlib.suppress(Exception):
            meta = self.sim._scene_meta(scene)
            if meta.get("map"):
                path = self.scene_dir(scene) / meta["map"]["file"]
                if path.is_file():
                    return {"path": path, "bounds": meta["map"]["bounds"]}
        return None

    def scene_dir(self, scene: str) -> Path:
        """The scene's pack directory on this machine: as the render server reports it (it may serve several
        packs), else under the first --pack."""
        with contextlib.suppress(Exception):
            reported = Path(self.sim._scene_meta(scene)["scene_dir"])
            if reported.is_dir():
                return reported
        return Path(self.sim.navGraphPath).parent / "scenes" / scene

    def room_map(self, scene: str) -> dict | None:
        """The scene's floor plan for the map (robomituba tools/infinigen/export_room_map.py, schema
        robomituba.room_map.v1), in the R2R frame the map draws: rooms with type, polygons and centroid, and the
        passages between them. Read from the pack, else from the project the pack was built from; None when
        neither has one."""
        if scene not in self.room_maps:
            scene_dir = self.scene_dir(scene)
            pack = scene_dir.parent.parent
            places = [scene_dir / "room_map.json"]
            try:
                places.append(Path(json.loads((pack / "pack.json").read_text())["project"]) / "scenes" / scene / "room_map.json")
            except (OSError, KeyError, ValueError):
                pass
            path = next((p for p in places if p.is_file()), None)
            self.room_maps[scene] = room_map_r2r(json.loads(path.read_text())) if path else None
        return self.room_maps[scene]


COOKIE = "opticalnav_gui"
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class WebSocket:
    """Just enough RFC 6455 for one browser page: text and binary messages, ping, close (no extensions)."""

    def __init__(self, rfile, wfile):
        self.rfile, self.wfile = rfile, wfile
        self.write_lock = threading.Lock()

    def _read(self, n: int) -> bytes:
        data = self.rfile.read(n)
        if len(data) < n:
            raise ConnectionError("socket closed")
        return data

    def recv(self) -> tuple[int, bytes]:
        """(opcode, payload) of the next message; client frames are always masked."""
        b0, b1 = self._read(2)
        opcode, length = b0 & 0x0F, b1 & 0x7F
        if length == 126:
            length = int.from_bytes(self._read(2), "big")
        elif length == 127:
            length = int.from_bytes(self._read(8), "big")
        mask = self._read(4) if b1 & 0x80 else b"\0\0\0\0"
        data = bytearray(self._read(length))
        for i in range(len(data)):
            data[i] ^= mask[i % 4]
        return opcode, bytes(data)

    def send(self, payload: bytes, opcode: int = 0x1) -> None:
        n = len(payload)
        head = bytes([0x80 | opcode]) + (bytes([n]) if n < 126 else bytes([126]) + n.to_bytes(2, "big") if n < 1 << 16
                                         else bytes([127]) + n.to_bytes(8, "big"))
        with self.write_lock:
            self.wfile.write(head + payload)
            self.wfile.flush()

    def send_json(self, obj) -> None:
        self.send(json.dumps(obj).encode())


def dispatch(session: Session, path: str, body: dict) -> dict:
    """One input, from POST /api/<path> or a socket message: changes the state and returns at once."""
    if path == "start":
        return session.run("start", session.start, body["scene"], body.get("viewpoint"), body.get("heading"))
    if path == "resume":   # take the GPU back for this view's scene (the server held another one)
        return session.run("resume", session.resume)
    if path == "adopt_session":   # open the scene the server's session record holds
        return session.run("adopt_session", session.adopt_session)
    if path == "action":
        return session.run(str(body["op"]), session.act, body["op"], body.get("value", 0.0))
    if path == "goto":
        return session.run("goto", session.goto, float(body["x"]), float(body["y"]))
    if path == "configure":
        return session.run("configure", session.configure, body)
    if path == "open_blend":
        return session.open_blend(str(body["id"]))
    if path == "refine":
        return session.run("pass", session.refine, int(body["frame_id"]))
    if path == "physics/flag":   # {"scene", "object", "flag": "fixed" | "push" | "movable" | "rule"}: a decision by hand
        return session.set_object_flag(str(body["scene"]), str(body["object"]), str(body["flag"]))
    if path == "physics/apply":  # {"scene"}: the decisions by hand put to use (the scene found and merged again, reloaded)
        return session.apply_physics(str(body["scene"]))
    raise KeyError(f"no route /api/{path}")


def _remote_state(handler, robot) -> dict:
    out = robot.state()
    session = getattr(handler, "viewer_session", None)
    if session is not None:
        out["follow"] = session.follow is not None
        out["follow_mode"] = None if session.follow is None else "track" if session.follow == "track" else "ride"
    return out


def remote_robot_get(handler, robot, parts: list, query: dict) -> None:
    """GET /api/robot/*, with the robot the render server's: its answer as it is (the state with this viewer's follow)."""
    tail = parts[2:]
    if tail == ["state"]:
        return handler._json(200, _remote_state(handler, robot))
    status, ctype, data = robot.forward("GET", tail, query)
    handler._send(status, data, ctype, {"Cache-Control": "no-store"} if tail[:1] in (["frame"], ["points"], ["overlay"]) else None)


def remote_robot_post(handler, session: Session, robot, parts: list, body: dict) -> None:
    """POST /api/robot/*, with the robot the render server's. What needs this viewer's camera is done here (spawning in front
    of it, placing by a click on its view, following: the session asks the server for the place it works out); the rest is
    the server's own."""
    tail = parts[2:]
    if tail == ["spawn"]:
        if body.get("config") or body.get("rig") is not None:
            status, _, data = robot.forward("POST", ["config"], None, {"config": body.get("config"), "rig": body.get("rig")})
            if status != 200:
                return handler._send(status, data, "application/json")
        session.run("robot", session.spawn_robot)
    elif tail == ["place"]:
        if body.get("config") or body.get("rig") is not None:
            status, _, data = robot.forward("POST", ["config"], None, {"config": body.get("config"), "rig": body.get("rig")})
            if status != 200:
                return handler._send(status, data, "application/json")
        yaw = body.get("yaw_deg")
        session.run("robot", session.place_robot, body.get("frame"), int(body["x"]), int(body["y"]), None if yaw is None else float(yaw))
    elif tail == ["despawn"]:
        session.run("robot", session.despawn_robot)
    elif tail == ["follow"]:
        session.run("robot", session.set_follow, bool(body.get("on")), str(body.get("mode") or "ride"))
    elif tail == ["record"]:
        session.record(str(body.get("action") or "start"), body)   # (raises: not while the robot is the server's)
    else:
        status, ctype, data = robot.forward("POST", tail, None, body)
        if status == 200 and ctype.startswith("application/json"):
            out = json.loads(data)
            if isinstance(out, dict) and "spawned" in out:   # the robot's state: with this viewer's follow, as the page reads it
                follow = getattr(session, "follow", None)
                out["follow"] = follow is not None
                out["follow_mode"] = None if follow is None else "track" if follow == "track" else "ride"
                return handler._json(200, out)
        return handler._send(status, data, ctype)
    handler._json(200, _remote_state(handler, robot))


def make_handler(session: Session, token: str | None = None, robot=None):
    from . import robot_view

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True   # small pieces of a reply go out at once (as the render server's)
        viewer_session = session

        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str, headers: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self, query: dict) -> bool:
            """With a token, a browser opens /?token=<token> once; that sets a cookie the page's own
            requests carry. Scripts may send 'Authorization: Bearer <token>' instead."""
            if not token:
                return True
            jar = SimpleCookie(self.headers.get("Cookie", ""))
            bearer = self.headers.get("Authorization", "")
            sent = [jar[COOKIE].value if COOKIE in jar else "", query.get("token", ""),
                    bearer[7:] if bearer.startswith("Bearer ") else ""]
            if any(hmac.compare_digest(v.encode(), token.encode()) for v in sent):
                return True
            self._json(401, {"error": "open the viewer as /?token=<token> (or send Authorization: Bearer <token>)"})
            return False

        def _json(self, code: int, payload) -> None:
            self._send(code, json.dumps(payload).encode(), "application/json")

        def do_GET(self):
            url = urlsplit(self.path)
            q = {k: v[-1] for k, v in parse_qs(url.query).items()}
            parts = [p for p in url.path.split("/") if p]
            if not self._authorized(q):
                return
            if parts == ["ws"] and self.headers.get("Upgrade", "").lower() == "websocket":
                return self._websocket()
            if robot is not None and robot_view.handles(parts):  # the robot in the scene: its state and sensors (robot_view.py)
                try:
                    if getattr(robot, "remote", False):
                        return remote_robot_get(self, robot, parts, q)
                    return robot_view.get(self, robot, parts, q)
                except Exception as exc:  # noqa: BLE001 - to the page
                    return self._json(502, {"error": f"{type(exc).__name__}: {exc}"})
            try:
                if not parts:
                    if token and q.get("token"):  # remember the token, then drop it from the address bar
                        return self._send(303, b"", "text/plain", {
                            "Set-Cookie": f"{COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/", "Location": "/"})
                    return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if parts == ["api", "state"]:  # ?after=<version>&wait=<s>: long poll until something changes
                    if "after" in q:
                        session.wait(int(q["after"]), float(q.get("wait", 2.0)))
                    st = session.status()
                    if st.get("done") and st.get("has_frame") and st.get("frame_id") is not None and st.get("render_mode") not in ONE_IMAGE:
                        session.maybe_thumb(st["scene"], st["frame_id"])
                    return self._json(200, st)
                if parts == ["api", "server_last"]:   # the render server's last view (Model state, read only): what and its doing
                    out = session._client()._json("/v1/last")
                    try:   # what the server holds now, and how far its current job is (a recording's percent)
                        st = session._client().status()
                        out["resident"] = st.get("resident")
                        out["converting"] = st.get("converting")
                        out["activity"] = st.get("activity") or out.get("activity")
                    except Exception:  # noqa: BLE001 - the last view alone
                        pass
                    return self._json(200, out)
                if parts == ["api", "server_last.jpg"]:
                    body, _ = session._client()._request("GET", "/v1/last.jpg")
                    return self._send(200, body, "image/jpeg", {"Cache-Control": "no-store"})
                if parts == ["api", "thumb"]:  # the gallery's picture of a scene (404: the page draws initials)
                    pic = session.thumb(q["scene"])
                    if pic is None:
                        return self._json(404, {"error": "no picture yet"})
                    return self._send(200, pic[0], pic[1], {"Cache-Control": "max-age=60"})
                if parts == ["api", "solid_filters"]:  # the Solid preview's filters: labels, colours (solid_filters.legend)
                    from . import solid_filters
                    return self._json(200, solid_filters.legend())
                if parts == ["api", "physics"]:  # the scene's movable objects (tools/physics_tag.py physics.json), for the page
                    return self._json(200, session.physics(q["scene"]))
                if parts == ["api", "scene_stats"]:  # the scene tab: asks the render server each time
                    return self._json(200, session.sim._client.stats(q["scene"]))
                if parts == ["api", "graph"]:
                    return self._json(200, session.graph(q["scene"]))
                if parts == ["api", "mapimage"]:
                    bird = session.birdeye(q["scene"])
                    if bird is None:
                        return self._json(404, {"error": "no bird's-eye map"})
                    return self._send(200, Path(bird["path"]).read_bytes(), "image/png")
                if parts == ["api", "physics", "flags"]:   # ?scene=: decisions set by hand, and whether they wait
                    return self._json(200, session.object_flags(q["scene"]))
                if parts == ["api", "filter.png"]:   # ?frame=: the view filter laid over that frame (204: none)
                    png = session.filter_png(q.get("frame"))
                    if png is None:
                        return self._send(204, b"", "image/png")
                    return self._send(200, png, "image/png", {"Cache-Control": "no-store"})
                if parts == ["api", "selection.png"]:   # ?frame=: the selected object outlined over that frame (204: none)
                    png = session.selection_png(q.get("frame"))
                    if png is None:
                        return self._send(204, b"", "image/png")
                    return self._send(200, png, "image/png", {"Cache-Control": "no-store"})
                if parts == ["api", "probe"]:
                    return self._json(200, session.probe(int(q["frame"]), int(q["x"]), int(q["y"]), q.get("pol", "luma")))
                if len(parts) == 4 and parts[:2] == ["api", "frame"] and parts[3].endswith(".jpg"):
                    channel = parts[3][:-4]
                    pane_channel(channel)  # KeyError (404) for an unknown pane
                    body = session.image(int(parts[2]), channel, float(q.get("scale", 0.2)),
                                         {"rgb": float(q.get("ev_rgb", 0.0)), "nir": float(q.get("ev_nir", 0.0)),
                                          "gamma": float(q.get("gamma", tonemap.GAMMA))})
                    return self._send(200, body, "image/jpeg")
                self._json(404, {"error": f"no route {url.path}"})
            except KeyError as exc:
                self._json(404, {"error": f"not found: {exc}"})
            except (ValueError, TypeError) as exc:
                self._json(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 - report to the page instead of a server traceback
                self._json(502, {"error": f"{type(exc).__name__}: {exc}"})

        def do_POST(self):
            url = urlsplit(self.path)
            if not self._authorized({}):
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                parts = [p for p in url.path.split("/") if p]
                if robot is not None and robot_view.handles(parts):
                    if getattr(robot, "remote", False):
                        return remote_robot_post(self, session, robot, parts, body)
                    return robot_view.post(self, robot, parts, body)
                if not url.path.startswith("/api/"):
                    return self._json(404, {"error": f"no route {url.path}"})
                try:
                    out = dispatch(session, url.path[len("/api/"):], body)
                except KeyError as exc:
                    if "no route" in str(exc):
                        return self._json(404, {"error": str(exc).strip("'\"")})
                    raise
                self._json(200, out)
            except (KeyError, ValueError, TypeError) as exc:
                self._json(400, {"error": f"{type(exc).__name__}: {exc}"})
            except Exception as exc:  # noqa: BLE001 - render server failures go to the page
                self._json(502, {"error": f"{type(exc).__name__}: {exc}"})

        def _websocket(self) -> None:
            """GET /ws: the page's one connection. The server pushes {"type": "state"} whenever anything
            changes and, for each new frame, the JPEGs of the panes the page subscribed to as binary messages
            (4-byte frame id, 1-byte pane, JPEG; pane_byte: 0 the editor's pane "a", 1 "b", 3 + n the sub viewer
            "s<n>"). The page sends {"type": "input", "id", "path", "body"} (answered by
            {"type": "ack"}), {"type": "subscribe", "panes": {"a": "rgb.img", "s0": "rgb.dolp", ...}, "scale",
            "sensors": ["hdr", ...]} (any number of panes, each a channel of the editor's view; the robot's sensors
            the page shows, which are rendered while it shows them) and {"type": "probe", "frame", "x", "y"}."""
            import base64
            import hashlib

            key = self.headers.get("Sec-WebSocket-Key", "")
            accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
            self.send_response(101)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", accept)
            self.end_headers()
            self.close_connection = True
            ws = WebSocket(self.rfile, self.wfile)
            sub = {"panes": {"a": "rgb.img", "b": "rgb.dolp"}, "scale": 0.2, "ev": {}, "dirty": True, "sensors": set()}
            with session.cv:
                session.subs[id(sub)] = sub
                session.pages_seen = True
            alive = threading.Event()
            alive.set()

            def push() -> None:  # sender: state on every change, pane JPEGs on every new frame
                version, sent_frame = -1, None
                try:
                    while alive.is_set():
                        session.wait(version, 5.0)
                        st = session.status()
                        if st["version"] != version:
                            version = st["version"]
                            ws.send_json({"type": "state", "state": st})
                        frame_id = st.get("frame_id") if st.get("has_frame") else None
                        if frame_id is not None and (frame_id != sent_frame or sub["dirty"]):
                            sub["dirty"] = False
                            sent_frame = frame_id
                            shown = time.perf_counter()
                            for pane, ch in list(sub["panes"].items()):
                                code = pane_byte(pane)
                                try:
                                    pane_channel(ch)
                                except KeyError:  # no pane (a phone shows one), or an unknown name
                                    ch = None
                                if ch is not None and code is not None:
                                    try:
                                        img = session.image(frame_id, ch, float(sub["scale"]), sub["ev"])
                                    except KeyError:  # already replaced by a newer frame
                                        break
                                    ws.send(frame_id.to_bytes(4, "big") + bytes([code]) + img, opcode=0x2)
                            with session.cv:
                                session.screens.append((time.monotonic(), 1000.0 * (time.perf_counter() - shown)))
                except (ConnectionError, OSError, ValueError):
                    alive.clear()

            sender = threading.Thread(target=push, name="ws-push", daemon=True)
            sender.start()
            try:
                while alive.is_set():
                    opcode, data = ws.recv()
                    if opcode == 0x8:  # close
                        break
                    if opcode == 0x9:  # ping
                        ws.send(data, opcode=0xA)
                        continue
                    if opcode != 0x1:
                        continue
                    msg = json.loads(data)
                    kind = msg.get("type")
                    if kind == "input":
                        try:
                            dispatch(session, msg["path"], msg.get("body") or {})
                            ws.send_json({"type": "ack", "id": msg.get("id")})
                        except Exception as exc:  # noqa: BLE001 - shown on the page
                            ws.send_json({"type": "ack", "id": msg.get("id"), "error": f"{type(exc).__name__}: {exc}"})
                    elif kind == "subscribe":
                        had_depth = session.wants_depth()
                        with session.cv:  # wake the sender to resend this frame's panes
                            sub["panes"] = {str(k): v for k, v in list(dict(msg.get("panes") or sub["panes"]).items())[:MAX_PANES]}
                            sub["scale"] = float(msg.get("scale", sub["scale"]))
                            sub["ev"] = {k: float(v) for k, v in dict(msg.get("ev") or {}).items() if k in ("rgb", "nir", "gamma")}
                            if "sensors" in msg:  # the robot's sensors this page shows: rendered while it does
                                sub["sensors"] = {str(n) for n in list(msg.get("sensors") or [])[:32]}
                            sub["dirty"] = True
                            session.version += 1
                            session.cv.notify_all()
                        if session.wants_depth() and not had_depth and session.started:   # a depth pane opened: render it
                            with session.lock:
                                session._moved()
                    elif kind == "probe":
                        if time.monotonic() >= getattr(session, "probe_until", 0.0) and session.started:   # depth from now on
                            session.probe_until = time.monotonic() + session.PROBE_DEPTH_S
                            with session.lock:
                                session._moved()
                        session.probe_until = time.monotonic() + session.PROBE_DEPTH_S
                        try:
                            ws.send_json({"type": "probe", **session.probe(int(msg["frame"]), int(msg["x"]), int(msg["y"]),
                                                                           str(msg.get("pol", "luma")))})
                            shown = session._frame(int(msg["frame"]))
                            if shown.get("renderer") == "solid" and not shown.get("preview"):   # and what it is (not the preview's)
                                session.pick_later(int(msg["frame"]), int(msg["x"]), int(msg["y"]), ws.send_json)
                        except KeyError:
                            pass
                    elif kind in ("select", "place_hover"):   # a click's selection; the robot's box under the mouse
                        try:
                            if kind == "select":
                                out = {"type": "selection", **session.select(msg.get("frame"), int(msg["x"]), int(msg["y"]))}
                            else:
                                yaw = msg.get("yaw_deg")
                                out = {"type": "place_preview", "seq": msg.get("seq"),
                                       **session.place_preview(msg.get("frame"), int(msg["x"]), int(msg["y"]),
                                                               None if yaw is None else float(yaw))}
                        except Exception as exc:  # noqa: BLE001 - said on the page
                            out = {"type": "selection" if kind == "select" else "place_preview", "error": f"{type(exc).__name__}: {exc}"[:300]}
                        ws.send_json(out)
            except (ConnectionError, OSError, ValueError):
                pass
            finally:
                alive.clear()
                with session.cv:
                    session.subs.pop(id(sub), None)
                    session.cv.notify_all()

    return Handler


def _ray_box(eye: np.ndarray, ray: np.ndarray, box: dict, to_scene) -> float | None:
    """Where a camera ray (scene frame; ``ray``: a metre along the view axis per unit) first meets the robot's box (its
    footprint's bounding rectangle, its height), as depth along the view; None: it misses."""
    c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
    lo, hi = box["foot"].min(0), box["foot"].max(0)
    # into the box's frame: simulator frame about its origin, turned by -yaw
    def local(p):
        q = np.array([p[0], -p[2], p[1]]) - np.array([box["x"], box["y"], box["z"]])
        return np.array([c * q[0] + s * q[1], -s * q[0] + c * q[1], q[2]])
    o = local(eye)
    d = local(eye + ray) - o
    t0, t1 = 0.0, math.inf
    for a, b0, b1 in zip(range(3), (lo[0], lo[1], 0.0), (hi[0], hi[1], box["height"])):
        if abs(d[a]) < 1e-12:
            if not b0 <= o[a] <= b1:
                return None
            continue
        u, v = (b0 - o[a]) / d[a], (b1 - o[a]) / d[a]
        t0, t1 = max(t0, min(u, v)), min(t1, max(u, v))
    return t0 if t0 <= t1 and t0 > 0 else None


def main() -> int:
    # The Solid view's drawing is ~50 small GPU steps launched from Python; with the robot's sensor workers busy in this
    # process (their readings, JPEGs, point clouds) each step waited up to the interpreter's 5 ms switch interval for the
    # GIL (a 22 ms frame took ~100 ms). A shorter interval hands it over sooner.
    import sys
    sys.setswitchinterval(float(os.environ.get("OPTICALNAV_SWITCH_INTERVAL_S", "0.0005")))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", type=Path, action="append", default=[],
                    help="scene pack (repeatable, as the render server's): graphs are read from the first one's "
                         "connectivity/, the other packs' from the render server")
    ap.add_argument("--server", default=None, help="render server URL (default $OPTICALNAV_SIM_URL)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18780)
    ap.add_argument("--pass-spp", type=int, default=16, help="samples per render pass (moves show one pass)")
    ap.add_argument("--target-spp", type=int, default=1024, help="stop accumulating at this many samples")
    ap.add_argument("--tone-curve", choices=["reinhard", "filmic"], default="filmic",
                    help="display curve: filmic (default; shadows deeper, highlights roll off later) or the export "
                         "pipeline's extended Reinhard")
    ap.add_argument("--max-pass-spp", type=int, default=128,
                    help="longest pass: the passes double (16, 16, 32, 64, 128 samples, totals 16 ... 256 ...) up to this")
    ap.add_argument("--resolution", default="512x384", help="render size WIDTHxHEIGHT (the viewer can change it)")
    ap.add_argument("--rr-depth", type=int, default=2,
                    help="Russian roulette from this path depth (0: Mitsuba's 5). 2 measured on vanilla_r2, 512x384, "
                         "16 spp: GPU 95 -> 68 ms, means unchanged, noise +3%% RGB / +9%% NIR")
    ap.add_argument("--turn-deg", type=float, default=15.0)
    ap.add_argument("--pitch-deg", type=float, default=10.0)
    ap.add_argument("--plain-mean", action="store_true",
                    help="accumulate passes as a plain mean (default: fireflies held back, see robust_mean)")
    ap.add_argument("--depth", type=int, default=2, help="passes in flight on the render server (2 overlaps CPU and GPU)")
    ap.add_argument("--rig-calibration", default=os.environ.get("OPTICALNAV_RIG_CALIBRATION"),
                    help="a multi-camera calibration (OpenCV YAML) for the cameras of a robot whose configuration names "
                         "entries of it; without it they stand at the configuration's mounts with their datasheet lens")
    ap.add_argument("--robot", default=os.environ.get("OPTICALNAV_ROBOT"),
                    help="the robot a page spawns: a registered configuration's name or the path of its robot.yaml "
                         "(hw/config.py; default ranger_mini). The page lists the registered ones")
    ap.add_argument("--local-robot", action="store_true",
                    help="keep the robot in this process (a render server without /v1/robot, or to work on the robot code); "
                         "by default the render server's robot is used")
    ap.add_argument("--token", default=os.environ.get("OPTICALNAV_GUI_TOKEN"),
                    help="required to listen beyond localhost (default $OPTICALNAV_GUI_TOKEN); open /?token=<token>")
    args = ap.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.token:
        raise SystemExit("refusing to listen beyond localhost without --token (anyone could drive the simulator)")

    sim = MatterSim.Simulator()
    if args.server:
        sim.setDatasetPath(args.server)
    if not args.pack:  # no pack given: the blend pack (scenes the render server converted from .blend files)
        from . import blend_scenes
        args.pack = [blend_scenes.DEFAULT_PACK]
    sim.setNavGraphPath(str(args.pack[0] / "connectivity"))
    sim.setCameraResolution(*(int(v) for v in args.resolution.lower().split("x")))
    sim.setRussianRouletteDepth(args.rr_depth)
    sim.initialize()
    waited = 0
    while True:  # the render server may still be loading its --preload scene (it listens only after that)
        try:
            info = sim._client.info()
            break
        except (ConnectionError, OSError, RuntimeError) as exc:
            if waited % 30 == 0:
                print(f"[gui] waiting for the render server at {sim._client.url} ({type(exc).__name__})", flush=True)
            time.sleep(2)
            waited += 2
    # start on what the render server has loaded, or is preloading (pages start its first scene)
    if info.get("resident") or info.get("preloading"):
        sim.setVariant((info.get("resident") or info["preloading"])[0][1])
    session = Session(sim, info["scans"], args.pass_spp, args.target_spp, args.turn_deg, args.pitch_deg, args.depth,
                      max_pass_spp=args.max_pass_spp, tone_curve=args.tone_curve,
                      robust=not args.plain_mean)
    session.envmaps = list(info.get("envmaps", []))
    session.refresh_blends()
    session.server_info = {k: info.get(k) for k in ("mitsuba_version", "mitsuba_variant", "cycles", "nir_materials")}
    session.nir_available = bool(info.get("nir"))
    session.modes = list(info.get("modes") or ["polar"])
    session.mode_bands = dict(info.get("mode_bands") or {m: (["rgb", "nir"] if m == "polar" else ["rgb"]) for m in session.modes})
    session.polarization = "rgb" not in session.modes   # off by default: unpolarized RGB+NIR, one scene, fast
    if info.get("robot") and not args.local_robot:
        # one robot, the render server's: this viewer is a client of it, as a script is (robot_host.py, robot_remote.py)
        from .robot_remote import RemoteRobot
        robot = RemoteRobot(sim._client.url, token=sim._client.token)
        print("[gui] the robot is the render server's (/v1/robot); --local-robot keeps one in this process", flush=True)
    else:
        from .robot_view import RobotSession
        robot = RobotSession(sim._client.url, args.rig_calibration, config=args.robot, remember=True, token=sim._client.token)
    session.attach_robot(robot)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(session, args.token, robot))
    resident = [r[0] for r in info.get("resident", [])]
    print(f"[gui] http://{args.host}:{args.port}{'/?token=<token>' if args.token else ''}  render server {sim._client.url}  freeze={info.get('drjit_freeze')}  "
          f"resident={resident}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
