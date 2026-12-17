"""An event camera's pixels: what a sequence of images of linear intensity becomes (a DVS emulator in the manner of
v2e and ESIM). A pure function of its images, their times, the pixels' state and a random generator:

    state = events.start(image0, t0, events.IMX636, seed=7)             # the reference levels, each pixel's thresholds
    ev, state = events.emulate([image1, image2], [t1, t2], state, events.IMX636, rng)
    ev["t"], ev["x"], ev["y"], ev["p"]                                   # seconds, column, row, +1 ON / -1 OFF; time sorted

Each pixel compares the log of its intensity, ``log(I + eps)``, with a reference: the level of its last event.
Between two images the log intensity goes linearly in time; every time it has risen ``contrast_on`` over the
reference (or fallen ``contrast_off`` under it) the pixel emits an event at the moment of the crossing and the reference
moves one threshold, so a large change is several events in one interval, spread over it. Besides:

* thresholds differ from pixel to pixel (``mismatch``: a fixed pattern, drawn once in ``start`` from its seed);
* after an event a pixel is blind for ``refractory_s``; the change during that time is lost (its reference still
  follows the light, as a DVS pixel's whose reset is held; v2e keeps it instead and fires when the time is over);
* the reference leaks down (``leak_hz``): a pixel under constant light makes ON events at that rate, each pixel at a
  phase of its own;
* shot noise (``shot_noise_hz``): events of either sign at random, at that rate in the dark and a quarter of it at
  ``white``, linear in between (v2e's rule), or, given ``shot_noise_white_hz``, falling as a power of the light from
  ``shot_noise_hz`` at ``eps`` (and under it) to ``shot_noise_white_hz`` at ``white`` (a line in log-log through a
  sensor's two published figures); they do not move the reference;
* ``latency_s`` is added to every timestamp (an event is reported after the change that made it).

* the photoreceptor's bandwidth (``cutoff_hz``, off by default): the log intensity goes through a first-order low-pass whose
  3 dB frequency falls with the light, from ``cutoff_hz`` at ``white`` to ``cutoff_dark_hz`` at ``eps`` (a line in log
  intensity, in log frequency): a fast change reaches the comparator late and smaller, in the dark later than in the light
  (the filter's step: 1 / (2 pi f)); written in closed form for the linear ramp between two images, in ``cutoff_steps`` pieces.

Not modelled: the readout's arbiter and its limit on
the event rate, flicker, temperature. An image is luminance in the render's own units (no physical unit): ``white`` and
``eps`` are in those units.

``reproject`` makes the images between two renders from the renders themselves (``warp``: each pixel moved by its
depth to where another pose sees it), so a render's noise stays on the surfaces it was drawn on instead of being
drawn anew for every image (hw.sensing.EventCamera, ``subframes="reproject"``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

EVENT = np.dtype([("t", "<f8"), ("x", "<u2"), ("y", "<u2"), ("p", "i1")])


@dataclass(frozen=True)
class EventSpec:
    """An event sensor's pixel. ``contrast_on`` / ``contrast_off``: the change of log intensity (natural log) that makes
    an event. ``mismatch``: the standard deviation of a pixel's thresholds, as a share of them. ``refractory_s``: dead
    time after an event. ``latency_s``: added to each timestamp. ``leak_hz``: ON events a second of a pixel under
    constant light. ``shot_noise_hz``: noise events a second of a pixel in the dark (a quarter of it at ``white``;
    or ``shot_noise_white_hz`` there, when given, and a power law down to ``eps``, ``shot_noise_hz`` under it). ``eps``: added to the intensity before
    the log (the darkest light the pixel tells from none)."""
    name: str = "event pixel"
    contrast_on: float = 0.25
    contrast_off: float = 0.25
    mismatch: float = 0.0
    refractory_s: float = 0.0
    latency_s: float = 0.0
    leak_hz: float = 0.0
    shot_noise_hz: float = 0.0
    white: float = 1.0
    eps: float = 1e-4
    note: str = ""
    shot_noise_white_hz: float | None = None
    cutoff_hz: float = 0.0              # the photoreceptor's 3 dB bandwidth at ``white`` (0: none, the pixel follows the light at once)
    cutoff_dark_hz: float | None = None  # ... at ``eps`` (and under): None, the same as ``cutoff_hz``
    cutoff_steps: int = 8               # pieces of an interval the filtered log intensity is cut into (the crossings are found per piece)

    def shot_noise(self, light: np.ndarray) -> np.ndarray:
        """Shot noise events a second of pixels under ``light`` (linear intensity)."""
        light = np.maximum(np.asarray(light, dtype=np.float64), 0.0)
        if self.shot_noise_white_hz is None:
            return self.shot_noise_hz * (1.0 - 0.75 * np.clip(light / self.white, 0.0, 1.0))
        slope = np.log(self.shot_noise_hz / self.shot_noise_white_hz) / np.log(self.white / self.eps)
        return self.shot_noise_hz * (np.maximum(light, self.eps) / self.eps) ** -slope


# Sony IMX636 in the Prophesee EVK4 HD (its camera manual, rev 1.1,
# https://prophesee.ai/wp-content/uploads/2023/01/EVK4-HD-Prophesee-Evaluation-Kit-Camera-Manual-1.1.pdf: "nominal
# contrast threshold 25%(ln)", read here as 0.25 in natural log (as a 25 % change of intensity it would be ln 1.25 =
# 0.223); typical pixel latency 220 us; dynamic range > 86 dB, 5 lux being "the minimum light condition that
# guarantees imaging", 0.08 lux the low light cutoff). Sony's EVS page
# (https://www.sony-semicon.com/en/products/is/industry/evs.html): 86 dB over 5-100,000 lux, background event rate
# "0.1Hz@1klux/10Hz@5lux". The render's units have no lux (hw.sensor.RESPONSIVITY), so one assumption ties them:
# ``white`` (1.0, a white surface) is 1 klux, Sony's condition for its 0.1 Hz. Then ``eps`` is 5 lux (5e-3 of white:
# under it imaging is not guaranteed; until 2026-12-15 the 86 dB were counted down from white: 5e-5), and the shot
# noise runs through Sony's two points: 10 Hz at eps (and under), 0.1 Hz at white (a still EVK4 in PH64, whose median
# pixel is 0.07 of white, made 1.1-1.4 events a pixel a second with the leak). Not published: the threshold mismatch,
# the dead time (the sensor has a "dead time adjustment", Sony's product brief), the leak. Assumptions: mismatch 0.15
# of the threshold (v2e's defaults, sigma 0.03 on thresholds of 0.2:
# https://github.com/SensorsINI/v2e/blob/master/v2ecore/emulator.py), leak 0.1 Hz (v2e's default), refractory 0.5 ms.
IMX636 = EventSpec("Sony IMX636", 0.25, 0.25, 0.15, 5e-4, 220e-6, 0.1, 10.0, 1.0, 5.0 / 1000.0, shot_noise_white_hz=0.1,
                   note="threshold, latency, dynamic range and background rate from the EVK4 manual and Sony; white = 1 klux "
                        "(so eps = 5 lux), mismatch, dead time and leak are assumptions")


@dataclass
class EventState:
    """The pixels between two calls: ``ref`` (the reference log intensity), ``last`` (the time of each pixel's last
    event, -inf: none), ``log`` and ``time`` (the last image's log intensity and its time), ``c_on`` / ``c_off`` (each
    pixel's thresholds). H x W each."""
    ref: np.ndarray
    last: np.ndarray
    log: np.ndarray
    time: float
    c_on: np.ndarray
    c_off: np.ndarray
    raw: np.ndarray | None = None       # the last image's log intensity before the photoreceptor's filter (``log`` is after it); cutoff_hz > 0 only

    @property
    def shape(self) -> tuple:
        return self.ref.shape

    def copy(self) -> "EventState":
        return EventState(self.ref.copy(), self.last.copy(), self.log.copy(), float(self.time), self.c_on.copy(), self.c_off.copy(),
                          None if self.raw is None else self.raw.copy())


def log_intensity(image, spec: EventSpec) -> np.ndarray:
    return np.log(np.maximum(np.asarray(image, dtype=np.float64) + spec.eps, 1e-300))


def start(image, time: float, spec: EventSpec, seed: int = 0) -> EventState:
    """The pixels looking at their first image: no event; the reference is the image itself (less a random share of a
    threshold when the reference leaks: each pixel's leak events at a phase of its own). The thresholds' fixed pattern is
    drawn from ``seed``: the same sensor has the same pattern."""
    log = log_intensity(image, spec)
    rng = np.random.default_rng(seed)
    c_on = spec.contrast_on * np.maximum(1.0 + spec.mismatch * rng.standard_normal(log.shape), 0.2)
    c_off = spec.contrast_off * np.maximum(1.0 + spec.mismatch * rng.standard_normal(log.shape), 0.2)
    phase = rng.random(log.shape) if spec.leak_hz > 0.0 else np.zeros(log.shape)
    return EventState(log - phase * c_on, np.full(log.shape, -np.inf), log, float(time), c_on, c_off)


def lowpass_log(raw0: np.ndarray, raw1: np.ndarray, y0: np.ndarray, dt: float, spec: EventSpec, n: int | None = None) -> np.ndarray:
    """The photoreceptor's filtered log intensity at ``n`` equal steps of an interval of ``dt`` s (K x H x W, the last at its end):
    a first-order low-pass of time constant 1 / (2 pi f), f from ``cutoff_hz`` (at ``spec.white``) down to ``cutoff_dark_hz`` (at
    ``eps``) by the interval's mean light, fed by the log intensity going linearly from ``raw0`` to ``raw1``, starting at ``y0``:
    y(s) = x(s) - a tau + (y0 - x0 + a tau) exp(-s / tau), a = (x1 - x0) / dt."""
    n = int(n or spec.cutoff_steps)
    hi = spec.cutoff_hz
    lo = hi if spec.cutoff_dark_hz is None else spec.cutoff_dark_hz
    u = np.clip((0.5 * (raw0 + raw1) - math.log(spec.eps)) / (math.log(spec.white + spec.eps) - math.log(spec.eps)), 0.0, 1.0)
    tau = 1.0 / (2.0 * math.pi * lo * (hi / lo) ** u)
    a = (raw1 - raw0) / dt
    s = (np.arange(1, n + 1) / n * dt)[:, None, None]
    return raw0 + a * s - a * tau + (y0 - raw0 + a * tau) * np.exp(-s / tau)


def _crossings(d0: np.ndarray, d1: np.ndarray, c: np.ndarray, n: np.ndarray, sign: float) -> tuple[np.ndarray, np.ndarray]:
    """(pixel, share of the interval) of every crossing: the k-th of a pixel where d reaches sign * k * c."""
    pix = np.flatnonzero(n)
    counts = n.ravel()[pix]
    if not len(pix):
        return pix, np.zeros(0)
    at = np.repeat(pix, counts)
    k = np.arange(len(at)) - np.repeat(np.cumsum(counts) - counts, counts) + 1
    d0, d1, c = d0.ravel()[at], d1.ravel()[at], c.ravel()[at]
    return at, np.clip((sign * k * c - d0) / (d1 - d0), 0.0, 1.0)


def emulate(images, times, state: EventState, spec: EventSpec, rng: np.random.Generator | None = None) -> tuple[np.ndarray, EventState]:
    """The events of the pixels in ``state`` seeing ``images`` (H x W, linear intensity) at ``times`` (s, increasing):
    ``(events, new state)``; ``events`` is a structured array of EVENT (t float64 s, x uint16, y uint16, p int8), sorted
    by time. The first interval runs from the state's last image to the first of these; an image not after the one
    before it is skipped. ``state`` is not changed. ``rng``: the noise (shot noise; the rest is deterministic)."""
    st = state.copy()
    rng = rng if rng is not None else np.random.default_rng(0)
    h, w = st.shape
    pix, ts, ps = [], [], []
    seq = []   # (log intensity the comparator sees, time) in order
    for image, t in zip(images, times):
        t = float(t)
        t_prev = seq[-1][1] if seq else st.time
        if t <= t_prev:
            continue
        log = log_intensity(image, spec)
        if log.shape != st.shape:
            raise ValueError(f"an image of {log.shape[1]} x {log.shape[0]} for pixels of {w} x {h}")
        if spec.cutoff_hz > 0.0:   # the photoreceptor's low-pass: the interval in pieces of the filtered log intensity
            raw0, y0 = (st.raw if st.raw is not None else st.log) if not seq else seq[-1][2], seq[-1][0] if seq else st.log
            ys = lowpass_log(raw0, log, y0, t - t_prev, spec)
            seq += [(ys[k], t_prev + (k + 1) / len(ys) * (t - t_prev), log) for k in range(len(ys))]
        else:
            seq.append((log, t, log))
    for log, t, raw in seq:
        if spec.cutoff_hz > 0.0:
            st.raw = raw
        dt = t - st.time
        drift = spec.leak_hz * st.c_on * dt           # the reference leaks down by this over the interval
        d0, d1 = st.log - st.ref, log - st.ref + drift  # linear in between: the change since the reference
        n_on = np.where(d1 >= st.c_on, np.floor(d1 / st.c_on + 1e-9), 0.0).astype(np.int64)
        n_off = np.where(d1 <= -st.c_off, np.floor(-d1 / st.c_off + 1e-9), 0.0).astype(np.int64)
        for n, c, sign in ((n_on, st.c_on, 1.0), (n_off, st.c_off, -1.0)):
            at, s = _crossings(d0, d1, c, n, sign)
            pix.append(at)
            ts.append(st.time + s * dt)
            ps.append(np.full(len(at), int(sign), np.int8))
        if spec.shot_noise_hz > 0.0:
            n = rng.poisson(spec.shot_noise(0.5 * (np.exp(st.log) + np.exp(log)) - spec.eps) * dt).ravel()
            at = np.repeat(np.arange(h * w), n)
            pix.append(at)
            ts.append(st.time + rng.random(len(at)) * dt)
            ps.append(np.where(rng.random(len(at)) < 0.5, 1, -1).astype(np.int8))
        st.ref = st.ref - drift + n_on * st.c_on - n_off * st.c_off
        st.log, st.time = log, t
    if not pix:
        return np.zeros(0, EVENT), st
    pix, ts, ps = np.concatenate(pix), np.concatenate(ts), np.concatenate(ps)
    # the dead time: each pixel's events in order, one rank at a time over every pixel at once
    order = np.lexsort((ts, pix))
    pix, ts, ps = pix[order], ts[order], ps[order]
    keep = np.ones(len(pix), bool)
    if len(pix):
        first = np.r_[True, pix[1:] != pix[:-1]]
        rank = np.arange(len(pix)) - np.maximum.accumulate(np.where(first, np.arange(len(pix)), 0))
        last = st.last.ravel()
        for r in range(int(rank.max()) + 1):
            i = np.flatnonzero(rank == r)
            ok = ts[i] - last[pix[i]] >= spec.refractory_s
            keep[i] = ok
            last[pix[i[ok]]] = ts[i[ok]]
        st.last = last.reshape(h, w)
    pix, ts, ps = pix[keep], ts[keep], ps[keep]
    out = np.zeros(len(pix), EVENT)
    out["t"], out["x"], out["y"], out["p"] = ts + spec.latency_s, pix % w, pix // w, ps
    return out[np.argsort(out["t"], kind="stable")], st


# --- the moments between two renders, by reprojection -----------------------------------------------------------------
def rays(width: int, height: int, hfov_deg: float) -> np.ndarray:
    """Each pixel centre's ray in a camera's frame (the render server's: x right, y up, looking along -z), per metre
    of depth along the axis: (u, v, -1), H x W x 3. Square pixels, ``hfov_deg`` across the width."""
    t = np.tan(np.radians(hfov_deg) / 2.0)
    u = (2.0 * (np.arange(width) + 0.5) / width - 1.0) * t
    v = (1.0 - 2.0 * (np.arange(height) + 0.5) / height) * t * height / width
    uu, vv = np.meshgrid(u, v)
    return np.stack([uu, vv, -np.ones_like(uu)], -1)


def inverse_depth(depth) -> np.ndarray:
    """1 / depth; 0 where the depth is 0 or not finite (nothing there: as far as can be)."""
    z = np.asarray(depth, dtype=np.float64)
    return np.where(np.isfinite(z) & (z > 0.0), 1.0 / np.where(z > 0.0, z, 1.0), 0.0)


def warp(image, depth, source, target, hfov_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """``image`` (H x W) and its ``depth`` (m along the axis, 0: nothing there), seen from the pose ``source``, as a
    camera at ``target`` sees them (poses: 4x4 camera-to-world of the render server's convention), by forward
    splatting: every pixel goes to the pixel centre nearest to where it lands, and where several land on one, the
    nearest of them is seen (a z-buffer). ``(image, inverse depth)`` at ``target``; NaN where none landed (a crack
    between pixels spread apart, or what ``source`` did not see). No resampling: a pixel's value moves whole, so the
    image's noise stays on the surfaces it was rendered on."""
    image = np.asarray(image, dtype=np.float64)
    h, w = image.shape
    q = inverse_depth(depth)
    a = np.linalg.solve(np.asarray(target, dtype=np.float64), np.asarray(source, dtype=np.float64))
    # a point at depth z along ray r: (r z, 1) in the source's frame; divided by z: (r, q), so far points need no z
    p = rays(w, h, hfov_deg) @ a[:3, :3].T + q[..., None] * a[:3, 3]
    s = -p[..., 2]                                         # depth at the target, over the depth at the source
    ok = s > 1e-9
    s = np.where(ok, s, 1.0)
    t = np.tan(np.radians(hfov_deg) / 2.0)
    x = np.rint((p[..., 0] / s / t + 1.0) * w / 2.0 - 0.5)
    y = np.rint((1.0 - p[..., 1] / s / (t * h / w)) * h / 2.0 - 0.5)
    ok &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
    at = (y * w + x)[ok].astype(np.int64)
    if not at.size:   # nothing of the source is in the target's view (the pose jumped): all holes
        return np.full((h, w), np.nan), np.full((h, w), np.nan)
    inv = (q / s)[ok]
    order = np.lexsort((-inv, at))                         # by target pixel, the nearest first
    at, first = at[order], order[np.r_[True, at[order][1:] != at[order][:-1]]]
    at = np.unique(at)
    out, out_inv = np.full(h * w, np.nan), np.full(h * w, np.nan)
    out[at], out_inv[at] = image[ok][first], inv[first]
    return out.reshape(h, w), out_inv.reshape(h, w)


def fill(image) -> np.ndarray:
    """``image`` with each NaN pixel given the value of the nearest pixel that has one."""
    from scipy import ndimage
    image = np.asarray(image, dtype=np.float64)
    hole = np.isnan(image)
    if not hole.any() or hole.all():
        return np.where(hole, 0.0, image)
    return image[tuple(ndimage.distance_transform_edt(hole, return_distances=False, return_indices=True))]


def reproject(before, now, poses, shares, hfov_deg: float, history: float = 0.5, tolerance: float = 0.05,
              change: float = np.inf, eps: float = 0.0) -> tuple[list, np.ndarray]:
    """What a camera sees at ``poses`` (4x4 camera-to-world) between two rendered views, each ``(image, depth, pose)``:
    ``before`` (the last call's kept image, None: there is none) and ``now`` (one render at the last pose).
    ``shares``: how far along the interval each pose is (0..1, the last 1). Returns ``(images, kept)``: an image for
    each pose and the image to give the next call as ``before`` (the last of ``images``).

    ``kept`` is ``now``'s image with ``before``'s carried over where they see the same surface (``before`` warped to
    the new pose; its inverse depth within ``tolerance`` of ``now``'s), ``history`` of it: a render's noise is a new
    draw at every render, so a surface's level would step by the noise from one reading to the next; carried over,
    the step is (1 - history) of that, and a change of light is followed over a few readings (all of it in the
    end). Elsewhere (a surface just uncovered, a body that moved, and where log(I + ``eps``) differs by more than
    ``change``: a light switched, a reflection that moved): ``now`` alone. An image between: ``before`` and
    ``kept``, both warped to its pose, mixed by its share where they see the same surface, the nearer where they do
    not, the one that covers it where the other does not, and the nearest covered pixel where neither does. The
    noise of an interval is thus fixed to the surfaces, and a still camera's images are ``kept`` itself."""
    image1, depth1, pose1 = now
    image1 = np.asarray(image1, dtype=np.float64)
    inv1 = inverse_depth(depth1)

    def same(i0, i1):
        return np.abs(i0 - i1) <= tolerance * np.maximum(i0, i1)

    kept = image1
    if before is not None:
        back, back_inv = warp(*before, pose1, hfov_deg)
        carry = np.isfinite(back) & same(back_inv, inv1)
        if np.isfinite(change):
            carry &= np.abs(np.log(np.where(carry, back, 1.0) + eps + 1e-300) - np.log(image1 + eps + 1e-300)) <= change
        kept = np.where(carry, history * np.where(carry, back, 0.0) + (1.0 - history) * image1, image1)
    images = []
    for pose, a in zip(poses, shares):
        if a >= 1.0 or before is None and np.allclose(pose, pose1):
            images.append(kept)
            continue
        f1, i1 = warp(kept, depth1, pose1, pose, hfov_deg)
        if before is None:
            images.append(fill(f1))
            continue
        f0, i0 = warp(*before, pose, hfov_deg)
        both = np.isfinite(f0) & np.isfinite(f1)
        mix = np.where(np.isfinite(f1), f1, f0)
        near0 = both & ~same(i0, i1) & (i0 > i1)
        mix = np.where(both & same(i0, i1), (1.0 - a) * f0 + a * f1, np.where(near0, f0, mix))
        images.append(fill(mix))
    return images, kept


def picture(ev: np.ndarray, width: int, height: int) -> np.ndarray:
    """The events of an interval on white: red where a pixel's ON events are more, blue where its OFF events are, the
    stronger the more (H x W x 3 uint8)."""
    net = np.zeros(height * width)
    np.add.at(net, ev["y"].astype(np.int64) * width + ev["x"], ev["p"])
    a = np.clip(np.abs(net) / 2.0, 0.0, 1.0).reshape(height, width, 1) * 0.5 + 0.5 * (net != 0).reshape(height, width, 1)
    on, off = np.array([215.0, 25.0, 30.0]), np.array([30.0, 70.0, 220.0])
    color = np.where((net > 0).reshape(height, width, 1), on, off)
    return np.clip(np.rint(255.0 * (1.0 - a) + color * a), 0, 255).astype(np.uint8)
