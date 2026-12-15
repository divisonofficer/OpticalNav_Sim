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
  ``white``, linear in between (v2e's rule); they do not move the reference;
* ``latency_s`` is added to every timestamp (an event is reported after the change that made it).

Not modelled: the photoreceptor's bandwidth at low light (v2e's ``cutoff_hz``), the readout's arbiter and its limit on
the event rate, flicker, temperature. An image is luminance in the render's own units (no physical unit): ``white`` and
``eps`` are in those units.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EVENT = np.dtype([("t", "<f8"), ("x", "<u2"), ("y", "<u2"), ("p", "i1")])


@dataclass(frozen=True)
class EventSpec:
    """An event sensor's pixel. ``contrast_on`` / ``contrast_off``: the change of log intensity (natural log) that makes
    an event. ``mismatch``: the standard deviation of a pixel's thresholds, as a share of them. ``refractory_s``: dead
    time after an event. ``latency_s``: added to each timestamp. ``leak_hz``: ON events a second of a pixel under
    constant light. ``shot_noise_hz``: noise events a second of a pixel in the dark (a quarter of it at ``white``).
    ``eps``: added to the intensity before the log (the darkest light the pixel tells from none)."""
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


# Sony IMX636 in the Prophesee EVK4 HD (its camera manual, rev 1.1,
# https://prophesee.ai/wp-content/uploads/2023/01/EVK4-HD-Prophesee-Evaluation-Kit-Camera-Manual-1.1.pdf: "nominal
# contrast threshold 25%(ln)", read here as 0.25 in natural log (as a 25 % change of intensity it would be ln 1.25 =
# 0.223); typical pixel latency 220 us; dynamic range > 86 dB from 5 lux). ``eps`` puts the darkest light the pixel
# resolves 86 dB under ``white``. Not published: the threshold mismatch, the dead time (the sensor has a "dead time
# adjustment", Sony's product brief), the leak and shot noise rates. Assumptions: mismatch 0.15 of the threshold (v2e's
# defaults, sigma 0.03 on thresholds of 0.2: https://github.com/SensorsINI/v2e/blob/master/v2ecore/emulator.py), leak
# 0.1 Hz (v2e's default), refractory 0.5 ms, shot noise 0.1 Hz in the dark; and ``white`` (1.0, a white surface in
# the render's units: they have no physical unit, as hw.sensor.RESPONSIVITY says), so ``eps`` too.
IMX636 = EventSpec("Sony IMX636", 0.25, 0.25, 0.15, 5e-4, 220e-6, 0.1, 0.1, 1.0, 10.0 ** (-86.0 / 20.0),
                   note="threshold, latency and dynamic range from the EVK4 manual; mismatch, dead time, leak, shot noise and white (so eps) are assumptions")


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

    @property
    def shape(self) -> tuple:
        return self.ref.shape

    def copy(self) -> "EventState":
        return EventState(self.ref.copy(), self.last.copy(), self.log.copy(), float(self.time), self.c_on.copy(), self.c_off.copy())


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
    for image, t in zip(images, times):
        t = float(t)
        if t <= st.time:
            continue
        log = log_intensity(image, spec)
        if log.shape != st.shape:
            raise ValueError(f"an image of {log.shape[1]} x {log.shape[0]} for pixels of {w} x {h}")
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
            light = 0.5 * (np.exp(st.log) + np.exp(log)) - spec.eps
            bright = np.clip(light / spec.white, 0.0, 1.0)
            n = rng.poisson(spec.shot_noise_hz * dt * (1.0 - 0.75 * bright)).ravel()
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


def picture(ev: np.ndarray, width: int, height: int) -> np.ndarray:
    """The events of an interval on white: red where a pixel's ON events are more, blue where its OFF events are, the
    stronger the more (H x W x 3 uint8)."""
    net = np.zeros(height * width)
    np.add.at(net, ev["y"].astype(np.int64) * width + ev["x"], ev["p"])
    a = np.clip(np.abs(net) / 2.0, 0.0, 1.0).reshape(height, width, 1) * 0.5 + 0.5 * (net != 0).reshape(height, width, 1)
    on, off = np.array([215.0, 25.0, 30.0]), np.array([30.0, 70.0, 220.0])
    color = np.where((net > 0).reshape(height, width, 1), on, off)
    return np.clip(np.rint(255.0 * (1.0 - a) + color * a), 0, 255).astype(np.uint8)
