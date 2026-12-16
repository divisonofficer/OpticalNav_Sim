"""Indirect time-of-flight (iToF, continuous-wave) camera: direct light only.

    part = {"name": "tof", "type": "tof", "params": {"model": "Helios2", "mode": "8.3m"}}

The render server gives two pictures (renderer "lidar", server.Resident.lidar_image, ``subpixels`` x ``subpixels``
rays a sensor pixel; and, if ``ambient``, a near-infrared path render, bands "nir"). Each ray's light comes back with
the phase of its path length (through glass and off mirrors, as the LiDAR renderer traces it: a mirror gives a
phantom behind it) and an amplitude of its surface's near-infrared return over the distance squared. A pixel sums its
rays as phasors, so one that straddles an edge reads a distance between the two (flying pixels) and a far surface
seen past the modulation's range folds back (phase wrapping). Per frequency, ``taps`` correlation samples at phase
offsets 2 pi k / K: shot noise (Poisson), read noise, the full well (a saturated pixel is marked), an ADC. Several
frequencies are unwrapped together (the distance that agrees with all, up to c / (2 gcd(f))).

Not modelled: light that comes back after more than one bounce (multipath; the integrator's phasor output, J3),
lens scatter, the illuminator's falloff over the field, motion within the exposure, the 865 nm NIR lane standing in
for 940 nm.

Models and sources:
* LUCID Helios2 (Sony IMX556PLR, 640 x 480, 10 um pixels): its distance modes and their modulation frequencies (1.25 m
  120 MHz; 3 m 50 MHz; 4 m 37 MHz; 5 m 120 + 90 MHz; 6 m 25 MHz; 8.3 m 90 + 72 MHz), depth at 30 fps:
  https://1stvision.com/cameras/Lucid-Vision-Labs/Helio2-Technical-Reference/html/camera_features_helios2.html ,
  https://thinklucid.com/product/helios2-time-of-flight-imx556/ ; field of view 69 x 51 deg (LUCID datasheet).
* Analog Devices ADTF3175 (ADSD3100, 1024 x 1024, 3.5 um pixels, 75 x 75 deg, 0.4-4 m, 940 nm, depth noise <= 15 mm
  1 sigma): https://www.analog.com/en/products/adtf3175.html . Its modulation frequencies are not public: the mode here
  (a 4 m range, 2 frequencies) is an assumption.
* The measurement model follows VisionSIM's iToF emulator (GPL-3.0; not copied, written from its documented model:
  m_k = (T/T_period)(beta C_k(d) + P_ambient kappa_k alpha), beta = albedo / d^2) and its paper's noise settings
  (full well 50 ke-, read noise 10 e-, 12-bit ADC: arXiv 2611.08368 S.5.3), which stand in for the sensors' own
  (unpublished) values. ``signal_e_1m`` and ``ambient_e`` are calibration knobs, estimates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .emitter import Emitter
from .sensing import DepthCamera, Reading, _ramp, _rng

C = 299_792_458.0

# distance mode -> modulation frequencies (Hz)
HELIOS2_MODES = {"1.25m": (120e6,), "3m": (50e6,), "4m": (37e6,), "5m": (120e6, 90e6), "6m": (25e6,), "8.3m": (90e6, 72e6)}


def unambiguous_m(freqs) -> float:
    """c / (2 gcd(f)): the distance every frequency's phase repeats at (1 Hz resolution)."""
    g = 0
    for f in freqs:
        g = math.gcd(g, int(round(f)))
    return C / (2.0 * g)


def taps(range_m: np.ndarray, amp_e: np.ndarray, ambient_e: np.ndarray, freq: float, k: int, contrast: float) -> np.ndarray:
    """Noise-free tap means (K x H x W, electrons) of a pixel whose rays (the last axis, S of them) come back from
    ``range_m`` (one way, path length / 2 is not taken: range_m is the one-way distance) with ``amp_e`` electrons each.
    m_k = sum_j amp_j / 2 (1 + contrast cos(phi_j - theta_k)) + ambient / 2."""
    phi = 4.0 * math.pi * freq * range_m / C                       # H x W x S
    th = 2.0 * math.pi * np.arange(k) / k
    re, im = (amp_e * np.cos(phi)).sum(-1), (amp_e * np.sin(phi)).sum(-1)   # the pixel's phasor
    total = amp_e.sum(-1)
    return np.stack([0.5 * (total + contrast * (re * math.cos(t) + im * math.sin(t))) + 0.5 * ambient_e for t in th])


def taps_from_phasor(re, im, total, ambient_e, k: int, contrast: float) -> np.ndarray:
    """Tap means (K x H x W) of a pixel whose light's phasor (re, im at the modulation frequency) and total are given
    (electrons): what taps sums per ray, for a pixel that has gathered its paths already (multipath included)."""
    th = 2.0 * math.pi * np.arange(k) / k
    return np.stack([0.5 * (total + contrast * (re * math.cos(t) + im * math.sin(t))) + 0.5 * ambient_e for t in th])


def decode(m: np.ndarray, freq: float) -> tuple[np.ndarray, np.ndarray]:
    """(wrapped distance in [0, c/2f), amplitude in electrons) from K x H x W taps."""
    k = m.shape[0]
    th = 2.0 * math.pi * np.arange(k) / k
    i = np.tensordot(np.cos(th), m, 1)
    q = np.tensordot(np.sin(th), m, 1)
    phi = np.mod(np.arctan2(q, i), 2.0 * math.pi)
    return phi * C / (4.0 * math.pi * freq), 2.0 / k * np.hypot(i, q)


def unwrap(wrapped: list, freqs, max_m: float) -> np.ndarray:
    """The distance (<= max_m) closest to agreeing with every frequency's wrapped distance (brute force over the first
    frequency's wraps; each other's nearest wrap is taken)."""
    u = [C / (2.0 * f) for f in freqs]
    if len(freqs) == 1:
        return wrapped[0]
    best_d, best_e = None, None
    for n in range(int(math.ceil(max_m / u[0])) + 1):
        d = wrapped[0] + n * u[0]
        err = np.zeros_like(d)
        for w, ui in zip(wrapped[1:], u[1:]):
            r = np.mod(d - w + ui / 2.0, ui) - ui / 2.0
            err += r * r
        if best_d is None:
            best_d, best_e = d.copy(), err
        else:
            take = err < best_e
            best_d[take], best_e[take] = d[take], err[take]
    return best_d


@dataclass
class ToFCamera(DepthCamera):
    """An iToF depth camera (see the module). ``mode``: a key of ``modes`` (frequencies); ``freqs_hz`` overrides it.
    ``data``: ``range`` (m, along each pixel's ray; 0 invalid), ``depth`` (along the axis), ``amplitude`` (e-),
    ``valid``, ``saturated``, ``taps`` (F x K x H x W, digital numbers)."""
    modality = "tof"
    lit = True                         # the ambient render
    accumulates = False                # a measurement is one exposure: passes of other seeds would be noise changes
    denoisable = False                 # its ambient view is denoised by itself (its own "denoise"); taps never are
    pool = "geometry"
    width: int = 640
    height: int = 480
    hfov_deg: float = 69.0
    range_m: tuple = (0.3, 8.3)
    render_scale: float = 1.0
    mode: str = "8.3m"
    freqs_hz: tuple = ()
    taps_k: int = 4
    contrast: float = 0.8              # demodulation contrast
    signal_e_1m: float = 60000.0       # e- a white Lambertian surface head-on at 1 m gives (all taps; estimate: a grey 0.1
                                       # wall at 8 m still reads, as a Helios2 in its 8.3 m mode does; white saturates under ~1 m)
    ambient: bool = True               # near-infrared ambient light rendered (bands "nir")
    ambient_e: float = 4000.0          # e- per unit of rendered near-infrared radiance (estimate; band-pass filtered)
    ambient_spp: int = 16
    full_well_e: float = 50000.0
    read_noise_e: float = 10.0
    adc_bits: int = 12
    min_amplitude_e: float = 15.0      # the confidence threshold: dimmer pixels are invalid
    subpixels: int = 2                 # rays a pixel side (flying pixels at edges)
    emitter: Emitter = Emitter()       # its illumination: a ring of VCSELs round the lens (Helios2) lights from the optical centre; a module
                                       # beside the lens (ADTF3175's evaluation board) is off it: give offset_m (not published: left at 0)
    multipath: bool = False            # the path tracer's phasors of the flash (bounces: corners, glass, translucency) instead of
                                       # the lidar's first returns; the server's "phasor" view (needs a variant with a flash: asks for active_polar)
    # mirror_composite: a pixel through a mirror or glass reads what a real sensor does, the sum of what comes back from the
    # object behind it (the lidar's range, return) and from the surface itself (first_m, first_kind, first_cos). Off: the
    # object alone, as the lidar has it. Every figure below is an ESTIMATE (no datasheet gives them):
    mirror_composite: bool = False
    mirror_second_pass: float = 0.90   # the way back through a mirror: the same share the lidar takes for the way in (a smooth
                                       # conductor gives back 0.90 of the light, server LIDAR_MIRROR_R)
    glass_second_pass: float = 0.92    # ... through a glass surface: Fresnel at normal incidence, n = 1.5 (server LIDAR_GLASS_T)
    mirror_diffuse: float = 0.02       # a mirror's own diffuse return (its surface, dust and silvering scatter ~1-3 %)
    glass_diffuse: float = 0.01        # glass: its surface's scatter, under a mirror's (a clean pane scatters less)
    mirror_glint: bool = True          # a mirror seen square on gives the sensor its own light back (the specular term below)
    cos_glint: float = 0.995           # "square on": the angle of incidence under about 5.7 degrees
    mirror_glint_r: float = 0.90       # what it gives back: the mirror's reflectance (estimate: the lidar's; saturates the
                                       # taps at short range, as a real sensor's does, but how a Helios2 clips it is not known)
    phasor_k: float = 6.0              # the server's synthetic flash: phasor total x range^2 / lidar "return" (0.3 to 9 m: 6.0)
    body_mm: tuple = (60.0, 60.0, 77.0)
    model: str = "LUCID Helios2 (Sony IMX556)"

    def freqs(self) -> tuple:
        return tuple(self.freqs_hz) or HELIOS2_MODES[self.mode]

    def request(self, world, actor, spp=None, **options) -> dict:
        req = super().request(world, actor, spp, **options)
        v = req["views"][0]
        w, h = v["width"], v["height"]
        if self.multipath:
            ph = dict(v, renderer="path", mode="polar", bands="nir", spp=int(spp or 256), denoise=False,
                      phasor={"freqs_hz": list(self.freqs())}, **self.emitter.view_fields())
            ph.pop("depth", None)
            views = [ph]
        else:
            lid = dict(v, renderer="lidar", width=w * self.subpixels, height=h * self.subpixels)
            lid.pop("depth", None)
            views = [lid]
        if self.ambient:
            amb = dict(v, renderer="path", mode="rgb", bands="nir", spp=int(spp or self.ambient_spp), denoise=True)
            amb.pop("depth", None)
            views.append(amb)
        req["views"] = views
        return req

    def _composite(self, r, amp, first_m, kind, cos, n):
        """Each sub-ray's returns as three components along the last axis (``taps`` adds their phasors): the object seen
        through the mirror or glass (the lidar's: its way back through the surface once more), the surface itself (its
        diffuse return at ``first_m``) and, for a mirror seen square on, its specular glint. A sub-ray that met neither has
        zero amplitude in the last two, and its first is the lidar's own."""
        mirror, glass = kind == 1.0, kind == 2.0
        through = np.where(mirror, self.mirror_second_pass, np.where(glass, self.glass_second_pass, 1.0))
        fm = np.maximum(first_m, 1e-3)
        diffuse = np.where(mirror, self.mirror_diffuse, np.where(glass, self.glass_diffuse, 0.0))
        surface = self.signal_e_1m * diffuse * np.clip(cos, 0.0, 1.0) / fm ** 2 / n
        glint = np.where(mirror & (cos > self.cos_glint) & self.mirror_glint, self.signal_e_1m * self.mirror_glint_r / fm ** 2 / n, 0.0)
        return np.concatenate([r, first_m, first_m], axis=-1), np.concatenate([amp * through, surface, glint], axis=-1)

    def simulate(self, lidar: np.ndarray | None, ambient: np.ndarray | None, rng: np.random.Generator,
                 phasor: tuple | None = None) -> dict:
        """lidar: (H*s) x (W*s) x channels (server LIDAR_CHANNELS: range_m, return, ...); ambient: H x W radiance.
        ``phasor`` = (phasor (F x 2 x H x W, the server's "phasor" at self.freqs()), total (H x W)) replaces the lidar."""
        s = self.subpixels
        if phasor is not None:
            h, w = phasor[1].shape
        else:
            hs, ws = lidar.shape[:2]
            h, w = hs // s, ws // s
            sub = lambda a: a[: h * s, : w * s].reshape(h, s, w, s).transpose(0, 2, 1, 3).reshape(h, w, s * s)
            r, ret = sub(lidar[..., 0].astype(np.float64)), sub(lidar[..., 1].astype(np.float64))
            hit = r > 0.0
            amp = np.where(hit, self.signal_e_1m * np.clip(ret, 0.0, None) / np.maximum(r, 1e-3) ** 2, 0.0) / (s * s)
            if self.mirror_composite and lidar.shape[2] >= 6:
                r, amp = self._composite(r, amp, sub(lidar[..., 3].astype(np.float64)), sub(lidar[..., 4].astype(np.float64)),
                                         sub(lidar[..., 5].astype(np.float64)), s * s)
        amb = np.zeros((h, w))
        if ambient is not None:
            # a median over 5 x 5: the near-infrared render's fireflies (its light comes from paths of 4+ bounces, a long
            # tail at a few spp) would be shot noise of thousands of electrons, salt on a wall; ambient light is smooth
            from scipy import ndimage
            amb = self.ambient_e * ndimage.median_filter(np.clip(np.nan_to_num(np.asarray(ambient, np.float64)[:h, :w]), 0.0, None), 5)
        full = self.full_well_e
        dn = (2 ** self.adc_bits - 1) / full
        wrapped, amps, raw, sat = [], [], [], np.zeros((h, w), bool)
        for i, f in enumerate(self.freqs()):
            if phasor is not None:
                g = self.signal_e_1m / self.phasor_k
                m = taps_from_phasor(g * phasor[0][i, 0], g * phasor[0][i, 1], g * phasor[1], amb, self.taps_k, self.contrast)
            else:
                m = taps(r, amp, amb, f, self.taps_k, self.contrast)
            m = rng.poisson(m).astype(np.float64) + rng.normal(0.0, self.read_noise_e, m.shape)
            sat |= (m >= full).any(0)
            q = np.clip(np.rint(m * dn), 0, 2 ** self.adc_bits - 1)
            raw.append(q.astype(np.uint16))
            d, a = decode(q / dn, f)
            wrapped.append(d)
            amps.append(a)
        rng_m = unwrap(wrapped, self.freqs(), unambiguous_m(self.freqs()))
        amplitude = np.mean(amps, 0)
        valid = (amplitude >= self.min_amplitude_e) & ~sat & (rng_m >= self.range_m[0]) & (rng_m <= self.range_m[1])
        rng_m = np.where(valid, rng_m, 0.0)
        # range along the ray -> depth along the axis
        f_px = self.focal_px(w)
        x = (np.arange(w) + 0.5 - w / 2.0) / f_px
        y = (np.arange(h) + 0.5 - h / 2.0) / f_px
        depth = rng_m / np.sqrt(1.0 + x[None, :] ** 2 + y[:, None] ** 2)
        return {"range": rng_m.astype(np.float32), "depth": depth.astype(np.float32), "amplitude": amplitude.astype(np.float32),
                "valid": valid, "saturated": sat, "taps": np.stack(raw), "focal_px": f_px}

    def read(self, world, actor, request, outs) -> Reading:
        from .sim import nir_as_stokes   # (sim imports the sensors)
        ambient = nir_as_stokes(outs[1])["s0"][..., 0] if self.ambient and len(outs) > 1 else None   # the NIR lane, as every NIR camera reads it
        if self.multipath:
            d = self.simulate(None, ambient, _rng(actor, request), (np.asarray(outs[0]["phasor"], np.float64), np.asarray(outs[0]["phasor_total"], np.float64)))
        else:
            d = self.simulate(np.asarray(outs[0]["lidar"], np.float32), ambient, _rng(actor, request))
        z, ok = d["depth"], d["valid"]
        lo, hi = math.log(max(self.range_m[0], 0.05)), math.log(self.range_m[1])
        picture = _ramp((np.log(np.maximum(z, 1e-3)) - lo) / (hi - lo))
        picture[~ok] = 0
        fs = "+".join(f"{f / 1e6:g}" for f in self.freqs())
        return Reading(actor.name, self.modality, request["time"], request["pose"], d, picture,
                       {"model": self.model, "size": f"{z.shape[1]}x{z.shape[0]}", "modulation": f"{fs} MHz",
                        "unambiguous": f"{unambiguous_m(self.freqs()):.2f} m", "valid": f"{100 * float(ok.mean()):.0f}%",
                        "saturated": f"{100 * float(d['saturated'].mean()):.1f}%"})


def LucidHelios2(**kw) -> ToFCamera:
    return ToFCamera(**kw)


def AnalogADTF3175(**kw) -> ToFCamera:
    base = dict(width=1024, height=1024, hfov_deg=75.0, range_m=(0.4, 4.0), mode="", freqs_hz=(200e6, 150e6),
                render_scale=0.5, body_mm=(42.0, 31.0, 30.0), model="Analog Devices ADTF3175 (ADSD3100)")
    base.update(kw)
    return ToFCamera(**base)


TOF_MODELS = {"Helios2": LucidHelios2, "ADTF3175": AnalogADTF3175}


def build(cfg, entry: dict) -> ToFCamera:
    """A configuration's ``type: tof`` part: ``model`` (TOF_MODELS, default Helios2) with its ``params``."""
    from .config import _params
    where = f"{cfg.name}.{entry.get('name')}"
    model = str(entry.get("model") or "Helios2")
    if model not in TOF_MODELS:
        raise ValueError(f"{where}: no ToF camera model {model!r} (have: {', '.join(sorted(TOF_MODELS))})")
    return TOF_MODELS[model](**_params(ToFCamera, entry, where))


def _selfcheck() -> None:
    """Noise off: a flat wall reads its distance; past the range it wraps; two frequencies unwrap it; an edge between
    two depths gives a flying pixel between them."""
    cam = ToFCamera(read_noise_e=0.0, subpixels=1, ambient=False, width=8, height=8, hfov_deg=10.0, range_m=(0.1, 20.0),
                    full_well_e=1e6, adc_bits=32)   # an ADC finer than an electron

    class Exact:   # no shot noise
        def poisson(self, m):
            return m

        def normal(self, a, b, shape):
            return np.zeros(shape)

    def wall(dist, c):
        lid = np.zeros((8, 8, 6), np.float32)
        lid[..., 0], lid[..., 1] = dist, 1.0
        return c.simulate(lid, None, Exact())["range"]

    single = ToFCamera(**{**cam.__dict__, "freqs_hz": (50e6,)})
    assert abs(float(wall(2.0, single).mean()) - 2.0) < 1e-3
    assert abs(float(wall(3.5, single).mean()) - (3.5 - C / 1e8)) < 1e-3          # wraps at c/2f = 2.998 m
    two = ToFCamera(**{**cam.__dict__, "freqs_hz": (90e6, 72e6)})
    assert abs(unambiguous_m((90e6, 72e6)) - 8.3275) < 1e-3
    assert abs(float(wall(7.0, two).mean()) - 7.0) < 1e-3
    edge = ToFCamera(**{**cam.__dict__, "freqs_hz": (20e6,), "subpixels": 2})
    lid = np.zeros((16, 16, 6), np.float32)
    lid[..., 1] = 1.0
    lid[:, :7, 0], lid[:, 7:, 0] = 1.0, 3.0     # pixel column 3 holds ray columns 6 (near) and 7 (far)
    r = edge.simulate(lid, None, Exact())["range"]
    assert 1.0 < float(r[0, 3]) < 3.0 and abs(float(r[0, 0]) - 1.0) < 1e-3   # the straddling pixel is in between
    print("tof selfcheck ok")


if __name__ == "__main__":
    _selfcheck()
