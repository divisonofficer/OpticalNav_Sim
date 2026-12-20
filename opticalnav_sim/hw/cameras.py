"""Cameras as hardware: an image sensor and a lens. The numbers are the makers' (see docs/hardware_platform_plan.md for
the sources and for what is still an estimate); a calibration replaces the lens model with measured intrinsics.

A camera renders at ``render_scale`` of its sensor's resolution by default (0.25: a 5 MP sensor as 0.3 MP). Its
intrinsics, and the mosaic the sensor model lays over the image, are those of the reduced image.

Another camera is a ``SensorSpec`` and a ``LensSpec`` (or a calibration) in a ``CameraSpec``: nothing else knows the models.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, replace

import numpy as np

from .sensing import Reading, Sensor
from .optics import Intrinsics
from .robots import Visual
from .transform import BODY_TO_OPTICAL, Transform


@dataclass(frozen=True)
class SensorSpec:
    """An image sensor: its geometry, its mosaic, and its electrical model in EMVA 1288 terms (hw.sensor turns
    radiance into its raw values).

    ``full_well_e`` / ``read_noise_e``: saturation capacity and temporal dark noise of a pixel. ``readouts``: an HDR
    sensor's readouts of one exposure, most sensitive first, each (relative sensitivity, full well, read noise); the
    camera combines them into one linear value of ``bit_depth`` bits. ``sensitivity``: the pixel's response relative
    to a plain 3.45 um pixel behind the same lens (a polarizer halves it, at best)."""
    name: str
    width: int
    height: int
    pixel_um: float
    bit_depth: int
    cfa: str = "RGGB"            # "mono", a Bayer pattern, or "polar_RGGB" (2x2 polarizers under each colour of a quad Bayer)
    shutter: str = "global"
    polarizer_deg: tuple = ()    # polar sensors: the angles of a 2x2 polarizer block, row by row
    extinction_ratio: float = 0.0
    full_well_e: float = 10000.0
    read_noise_e: float = 2.5
    dark_current_e_s: float = 0.0
    black_level: float = 0.0     # the raw value of no light, as a share of the raw range
    sensitivity: float = 1.0
    readouts: tuple = ()
    note: str = ""
    k_dn_per_e: float = 0.0      # EMVA 1288's system gain K at 0 dB (DN per electron); 0: the full well at the top of the range
    prnu: float = 0.0            # photo-response non-uniformity: spatial std of a pixel's gain, a share (EMVA 1288)
    dsnu_e: float = 0.0          # dark-signal non-uniformity: spatial std of a pixel's dark signal, electrons (EMVA 1288)
    band: str = "rgb"            # the light it sees: "rgb" (through its colour filters) or "nir" (a near-infrared band-pass:
    #                              the render's near-infrared lane, server view "bands": "nir")

    def size_mm(self) -> tuple[float, float]:
        return self.width * self.pixel_um / 1000.0, self.height * self.pixel_um / 1000.0


@dataclass(frozen=True)
class LensSpec:
    name: str
    focal_mm: float
    f_number: float
    image_circle_mm: float
    dist: tuple = ()             # k1, k2, p1, p2, k3 in normalized coordinates
    barrel_mm: tuple = (39.0, 50.0)  # diameter, length (drawn; the optical centre is at its front)
    falloff: float = 4.0         # light towards the corners: cos^falloff of the angle off the axis (4: a thin lens)
    note: str = ""


def tv_distortion_k1(tv_percent: float, focal_mm: float, format_mm: tuple) -> float:
    """k1 of a one-term radial model that bends the long edge of ``format_mm`` (width, height) by a datasheet's TV
    distortion (the bow of that edge as a share of the image height, in percent; negative: barrel). A stand-in until
    the lens is calibrated: a datasheet gives one number, a real lens needs k1..k3."""
    x0 = format_mm[0] / 2.0 / focal_mm
    return 2.0 * tv_percent / 100.0 / (x0 * x0)


def fujinon_falloff(f_number: float) -> float:
    """The cos^p fall-off that gives the Fujinon HF6XA-5M's relative illumination at the 2/3" corner (5.5 mm image
    height, 41.4 degrees off the axis at its 6.23 mm design focal length): 42 % at F1.9 and 84 % at F4.0 (spec sheet
    v2.2, https://asset.fujifilm.com/www/my/files/2022-11/3b9d836f3bab9c91a290d142229195f0/hf6xa-5m.pdf). p = 3.01 and
    0.61; between the two by log F; beyond F4 it stays at F4's (stopping down further removes no more vignetting). A
    thin lens's natural cos^4 (p = 4) is far darker than this lens: 31 % at that corner."""
    c = math.cos(math.atan(5.5 / 6.23))
    p19, p40 = math.log(0.42) / math.log(c), math.log(0.84) / math.log(c)
    f = min(max(float(f_number), 1.9), 4.0)
    t = (math.log(f) - math.log(1.9)) / (math.log(4.0) - math.log(1.9))
    return p19 + (p40 - p19) * t


def FujinonHF6XA5M(f_number: float = 4.0, datasheet_falloff: bool = False) -> LensSpec:
    """Fujinon HF6XA-5M: 6 mm, F1.9 to F16, 2/3" (Sony IMX250, 11.1 mm), TV distortion -2.85 %.

    The datasheet's angle of view on 2/3" (74.7 x 58.1 degrees over 8.8 x 6.6 mm) fixes a one-term radial model: an
    effective focal length of 6.14 mm and k1 = -0.104. Its TV distortion alone gives k1 = -0.106 (tv_distortion_k1):
    the two agree. A calibration of the lens in hand replaces both (CameraSpec.calibration)."""
    return LensSpec("Fujinon HF6XA-5M", 6.14, float(f_number), 11.1, (-0.104, 0.0, 0.0, 0.0, 0.0),
                    falloff=fujinon_falloff(f_number) if datasheet_falloff else 4.0,
                    note="effective focal length and k1 fitted to the datasheet's angle of view: calibrate")


def EdmundC35(f_number: float = 2.0) -> LensSpec:
    """Edmund Optics 3.5 mm C Series (#89-410, sold by LUCID as "C-Mount 1/1.8in 3.5mm f/2"): F2 to F16, up to 1/1.8",
    maximum distortion -20.95 %, 102.4 degrees horizontal at the maximum format (datasheet,
    https://cse.sc.edu/~adowney2/resources/data_sheets/edmundoptics_spec_89410.pdf; https://thinklucid.com/?p=169870).
    A one-term radial model fitted to both numbers over 1/1.8" (7.2 x 5.4 mm): an effective focal length of 3.23 mm and
    k1 = -0.0675 (on the IMX265's 7.07 mm width: 101 degrees). A strong barrel lens: one term is a rough stand-in, its
    calibration replaces it (CameraSpec.calibration). Relative illumination not published: cos^4."""
    return LensSpec("Edmund Optics 3.5 mm C Series", 3.23, float(f_number), 9.0, (-0.0675, 0.0, 0.0, 0.0, 0.0),
                    barrel_mm=(30.0, 31.0), note="effective focal length and k1 fitted to the datasheet: calibrate")


# Sony IMX490 (LUCID's EMVA 1288 brief for the TRI054S: temporal dark noise 0.54 e-, dynamic range 123.6 dB, maximum SNR
# 50.8 dB, combined saturation capacity 120 000 e-). Each pixel has a large and a small photodiode, each read at a high
# and a low conversion gain: four 12-bit readouts of one exposure. How sensitivity and capacity split over the four is
# not published: the split below reproduces the brief's three numbers (noise floor of the first readout, 123.6 dB to
# the last one's saturation, 50.8 dB at 120 000 e-) and is otherwise an assumption.
IMX490 = SensorSpec("Sony IMX490", 2880, 1860, 3.0, 24, "RGGB", "rolling", full_well_e=120000.0, read_noise_e=0.54,
                    black_level=0.0, sensitivity=0.76,
                    readouts=((1.0, 3000.0, 0.54), (1.0, 20000.0, 4.0), (0.147, 12000.0, 4.0), (0.147, 120000.0, 30.0)),
                    note="24-bit linear HDR from four readouts; the readouts' split and the shutter type are assumptions")
# Sony IMX265 (LUCID's EMVA 1288 data for the TRI032S-C: saturation capacity 10 565 e-, temporal dark noise 2.11 e-).
# The rig's recordings go down to 7 of 4095 in a short exposure: the black level is at most that, taken as 0.
IMX265 = SensorSpec("Sony IMX265", 2048, 1536, 3.45, 12, "RGGB", "global", full_well_e=10565.0, read_noise_e=2.11)
# The same sensor with all of LUCID's EMVA 1288 numbers for the TRI032S-C (https://thinklucid.com/product/triton-32-mp-imx265/):
# K 0.37 DN/e-, dark current 2.79 e-/s, DSNU 0.61 e-, PRNU 0.63 %. The rig's own frames (BayerRG12, 1024 x 768, 0-1 dB)
# give a noise slope of the same size (README, "The noise model"). Not published: QE per channel, black level, readout.
IMX265_EMVA = replace(IMX265, dark_current_e_s=2.79, k_dn_per_e=0.37, prnu=0.0063, dsnu_e=0.61,
                      note="LUCID TRI032S-C EMVA 1288 data")
# The monochrome IMX265 behind an 850 nm band-pass filter: a near-infrared camera (LUCID TRI032S-M, EMVA 1288 for the
# mono model: saturation 10 521 e-, temporal dark noise 2.07 e-, https://thinklucid.com/product/triton-32-mp-imx265/).
# Its response at 850 nm against its visible peak is not published (LUCID shows a curve without numbers): sensitivity
# 0.3 is an assumption, as is the filter passing the render's near-infrared lane as it is (the lane is a pseudo NIR
# made from RGB: README, "Near-infrared band").
IMX265_NIR = SensorSpec("Sony IMX265 (mono) + 850 nm band-pass", 2048, 1536, 3.45, 12, "mono", "global",
                        full_well_e=10521.0, read_noise_e=2.07, sensitivity=0.3, band="nir",
                        note="NIR response (sensitivity 0.3) and the band-pass are assumptions")
# Sony IMX250MYR (FLIR's EMVA page for the BFS-U3-51S5PC: 0.17 e- per 16-bit count, 11.88 bits of dynamic range: about
# 11 100 e- and 2.9 e-). Polarizer angles row by row and the extinction ratio are Sony's published layout and typical
# value, not checked against a camera.
IMX250MYR = SensorSpec("Sony IMX250MYR", 2448, 2048, 3.45, 12, "polar_RGGB", "global", (90.0, 45.0, 135.0, 0.0), 300.0,
                       full_well_e=11100.0, read_noise_e=2.9, sensitivity=0.45,
                       note="polarizer layout, extinction ratio and sensitivity are typical values, not measured")


@dataclass
class CameraState:
    exposure: object


@dataclass
class CameraSpec(Sensor):
    """A camera. ``isp``: how its picture is made from its raw (hw.isp.Isp; None: Reinhard's operator for more than 16
    bits, the sRGB curve otherwise). ``exposure``: settings of its ``hw.sensor.ExposureControl`` (auto exposure on,
    unless it says otherwise)."""
    kind = "camera"
    modality = "image"
    sensor: SensorSpec = IMX265
    lens: LensSpec = field(default_factory=FujinonHF6XA5M)
    model: str = "camera"
    nir_spp: int = 256                   # least samples a pixel for a camera that sees the NIR lane (0: the world's)
    nir_depth: int = 10                  # least path length for it (0: the scene's own): NIR keeps arriving to bounce 12
    emitter: object = None               # hw.emitter.Emitter: the camera's own light (an 850 nm LED ring), on in its views; None: none
    readout_s: float = 0.0               # a rolling shutter's readout: first row to last (0: every row at once, as before; hw.rolling)
    render_scale: float = 0.25
    body_mm: tuple = (29.0, 29.0, 45.0)      # width, height, length of the housing (drawn behind the lens)
    calibration: Intrinsics | None = None    # measured intrinsics, at the size they were measured: replaces the lens model
    drawn: bool = True                       # False: no housing in the scene (an observer's eye, not a piece of hardware)
    isp: object = None
    exposure: dict = field(default_factory=dict)

    @property
    def polarized(self) -> bool:
        return self.sensor.cfa.startswith("polar_")

    def processing(self):
        from .isp import Isp
        return self.isp if self.isp is not None else Isp(tone="reinhard" if self.sensor.bit_depth > 16 else "srgb")

    def request(self, world, actor, spp=None, **options) -> dict:
        if self.readout_s > 0.0:   # the rows' depth, to move the render to each row's pose (hw.rolling)
            options = {"depth": True, **options}
        r = world.request(actor, spp=self.samples(world, spp), **self.depth_option(self.light_option(options)))
        return dict(r, views=[r["view"]])

    def rolling_out(self, world, actor, request, out: dict) -> dict:
        """``out`` as a rolling shutter makes it: row bands from the poses the camera had while it was read out (hw.rolling), or ``out``
        itself when the camera is still, has no frame before, or the readout is off."""
        if self.readout_s <= 0.0 or "depth" not in out:
            return out
        from . import motion, rolling
        v = request["view"]
        track = world._tracks.get(actor.name, [])
        if len(track) < 2:
            return out
        (t0, M0), (t1, M1) = track[-2], track[-1]
        dt = t1 - t0
        turn, move = motion.turn_and_move(M0, M1)
        share = min(self.readout_s / dt, 1.0) if dt > 0 else 0.0
        f_px = v["width"] / (2.0 * math.tan(math.radians(v["hfov_deg"]) / 2.0))
        k = rolling.bands(motion.blur_px(f_px, turn * share, move * share), v["height"])
        if k == 1:
            return out
        h = v["height"]
        centres = (np.arange(k) + 0.5) * h / k                       # each band's middle row
        offsets = -self.readout_s * (1.0 - centres / h)                # its time against the last row's end
        poses = world.poses_before(actor, offsets)
        return out if poses is None else rolling.apply(out, np.asarray(v["camera_to_world"]), poses, v["hfov_deg"])

    def light_option(self, options: dict) -> dict:
        """``options`` with the camera's emitter's view fields (the call's own win): its flash lights the scene in the camera's views."""
        return {**self.emitter.view_fields(), **options} if self.emitter is not None else options

    def depth_option(self, options: dict) -> dict:
        """``options`` with ``max_depth`` at ``nir_depth`` for a camera that sees the NIR lane, when the call gives none:
        NIR is reflected by plants, walls and ground many times (PH64 wall, bounces 4 to 12 bring 94 % of it), and a scene
        file's depth of 6 reads 10 % low (BUNDANG11_08). The server's own scenes already default to 10."""
        if self.nir_depth and (self.sensor.band != "rgb" or isinstance(self, PrismCameraSpec)):
            # far_albedo off: the server's far-surface shortcut (the shape's albedo from the second bounce, 1-10 m) leaves out most of the
            # NIR, which comes by long indirect paths: PH64 wall, NIR 20 % low with it (mean 0.796 of the exact), 2 % low without
            # rr_depth 2: Russian roulette from the second bounce (the server's 5 otherwise), the same mean in about half the time for 2-6 %
            # more noise. GYEONGGI14_02, moving, 256 spp denoised, NIR error of 255 by day: 7.4 in 1.67 s, 7.8 in 0.91 s with it
            options = {"far_albedo": False, "rr_depth": 2, **options}
            if "max_depth" not in options:
                options = dict(options, max_depth=int(self.nir_depth))
        return options

    def samples(self, world, spp: int | None) -> int | None:
        """Samples a pixel for this camera's render: the caller's ``spp`` when given, else the world's, and at least
        ``nir_spp`` for a camera that sees the near-infrared lane (that lane's light comes by long indirect paths: 64 spp
        denoised leaves streaks and reads 14 % low, 256 spp is steady: PH64 wall, hw tests). Cameras of the visible band
        take the world's, as before."""
        if spp is None and self.nir_spp and (self.sensor.band != "rgb" or isinstance(self, PrismCameraSpec)):
            return max(int(world.spp), int(self.nir_spp))
        return spp

    def read(self, world, actor, request, outs, develop=None) -> Reading:
        """The render through the camera's sensor (SimWorld.expose) and its ISP. ``develop``: what runs the pure part
        of that, hw.offload.develop's arguments to its (raw, picture): a hw.offload.Pool's puts it in another process
        (the same result); None, here."""
        from . import offload
        frame, light, exposure_s, gain_db, covered = world.meter(actor, request, self.rolling_out(world, actor, request, outs[0]))   # the auto exposure: here
        # the unit of the sensor this camera is (its fixed pattern: two cameras of one model are two units)
        import zlib
        unit = zlib.crc32(actor.name.encode()) & 0xFFFF
        raw, picture = (develop or offload.develop)(self, light, exposure_s, gain_db, world.seed, covered, frame.intrinsics,
                                                    frame.pose, frame.time, unit=unit)
        return Reading(actor.name, self.modality, raw.time, raw.pose, {"raw": raw, "frame": frame}, picture,
                       {"model": self.model, "format": f"{raw.cfa} {raw.bit_depth}-bit", "size": f"{picture.shape[1]}x{picture.shape[0]}",
                        "exposure": f"{raw.exposure_s * 1e3:.2f} ms" + (f" +{raw.gain_db:.1f} dB" if raw.gain_db > 0.05 else "")})

    def snapshot(self, state):
        return copy.copy(state.exposure)

    def restore(self, state, snap) -> None:
        state.exposure = copy.copy(snap)

    def __post_init__(self):
        w, h = self.sensor.size_mm()
        if math.hypot(w, h) > self.lens.image_circle_mm + 1e-6:
            raise ValueError(f"{self.lens.name}'s image circle ({self.lens.image_circle_mm} mm) does not cover "
                             f"{self.sensor.name} ({math.hypot(w, h):.2f} mm diagonal)")
        if not 0.0 < self.render_scale <= 1.0:
            raise ValueError("render_scale is a share of the sensor's resolution: 0 < render_scale <= 1")

    def full_intrinsics(self) -> Intrinsics:
        """The camera's own intrinsics: its calibration at the size it was measured (a real camera is often read out
        binned: the rig's TDR054S at 1440 x 928, its TRI032S at 1024 x 768), else the lens model at full resolution."""
        if self.calibration is not None:
            return self.calibration
        f = self.lens.focal_mm * 1000.0 / self.sensor.pixel_um
        return Intrinsics(self.sensor.width, self.sensor.height, f, f, (self.sensor.width - 1) / 2.0,
                          (self.sensor.height - 1) / 2.0, tuple(self.lens.dist))

    def image_size(self, scale: float | None = None) -> tuple[int, int]:
        """Rendered image size: ``scale`` of the sensor's width, with the shape of the camera's own image, even in both
        directions (a mosaic's 2x2 blocks stay whole)."""
        s = self.render_scale if scale is None else float(scale)
        full = self.full_intrinsics()
        width = max(2, 2 * round(self.sensor.width * s / 2))
        return width, max(2, 2 * round(width * full.height / full.width / 2))

    def intrinsics(self, scale: float | None = None) -> Intrinsics:
        return self.full_intrinsics().scaled(*self.image_size(scale))

    def make_state(self):
        """A camera's settings that change while it runs: ``state.exposure`` (hw.sensor.ExposureControl: auto exposure
        on; set ``auto = False`` and ``exposure_s`` / ``gain_db`` for a fixed exposure)."""
        from .sensor import ExposureControl
        return CameraState(ExposureControl(**self.exposure))

    def link_frames(self, state) -> dict:
        """``camera``: x along the optical axis, origin at the optical centre. ``optical``: OpenCV's frame there."""
        return {"camera": np.eye(4), "optical": BODY_TO_OPTICAL.copy()}

    def visuals(self) -> dict:
        """The lens barrel and the housing, behind the optical centre (the camera does not see itself)."""
        if not self.drawn:
            return {}
        d, length = (v / 1000.0 for v in self.lens.barrel_mm)
        w, h, body = (v / 1000.0 for v in self.body_mm)
        black, grey = ("plastic", (0.02, 0.02, 0.02), 0.3), ("metal", (0.55, 0.55, 0.58), 0.35)
        return {"camera": [
            Visual("cylinder", (d / 2.0, length), Transform((-0.002 - length / 2.0, 0.0, 0.0), (0.0, 0.0, 90.0)), black),
            Visual("box", (body, w, h), Transform((-0.002 - length - body / 2.0, 0.0, 0.0)), grey)]}


def _machine_isp(exposure: float = 1.0):
    """A machine-vision camera's output: the exposure and gain its auto exposure set, the sRGB curve (their gamma 0.45 is close to
    it), no stretch of each frame to its brightest pixels. In the dark the picture is dark: the read noise, dark current and fixed
    pattern, not noise stretched to white. (A phone or a depth camera's own processing, the OAK-D's, does stretch.)"""
    from .isp import Isp
    return Isp(exposure=exposure, tone="srgb")


def LucidTDR054S(lens: LensSpec | None = None, **kw) -> CameraSpec:
    """LUCID Triton HDR TDR054S (Sony IMX490, 5.4 MP, 24-bit HDR)."""
    return CameraSpec(sensor=IMX490, lens=lens or FujinonHF6XA5M(), model="LUCID TDR054S", **kw)


def LucidTRI032S(lens: LensSpec | None = None, datasheet: bool = False, **kw) -> CameraSpec:
    """LUCID Triton TRI032S (Sony IMX265, 3.2 MP, 12-bit). ``datasheet``: the maker's EMVA 1288 numbers in full (K, dark
    current, DSNU, PRNU: IMX265_EMVA) and the lens's published relative illumination instead of cos^4."""
    kw.setdefault("isp", _machine_isp())
    return CameraSpec(sensor=IMX265_EMVA if datasheet else IMX265,
                      lens=lens or FujinonHF6XA5M(datasheet_falloff=datasheet), model="LUCID TRI032S", **kw)


def LucidTRI032S_NIR(lens: LensSpec | None = None, **kw) -> CameraSpec:
    """LUCID Triton TRI032S-M (Sony IMX265 mono, 3.2 MP, 12-bit) with an 850 nm band-pass filter: a near-infrared camera
    (IMX265_NIR: its EMVA numbers, its assumed NIR response)."""
    kw.setdefault("isp", _machine_isp())
    return CameraSpec(sensor=IMX265_NIR, lens=lens or FujinonHF6XA5M(), model="LUCID TRI032S-M (850 nm)", **kw)


def FlirBFS51S5PC(lens: LensSpec | None = None, **kw) -> CameraSpec:
    """Teledyne FLIR Blackfly S BFS-U3-51S5PC-C (Sony IMX250MYR, 5.0 MP, colour polarization)."""
    kw.setdefault("body_mm", (29.0, 29.0, 30.0))
    # a polarization sensor's picture is S0, the sum of two crossed polarizers' light: half of it is the level its pixels (and so
    # its auto exposure) are at, else the picture came out twice as bright as a plain camera's
    kw.setdefault("isp", _machine_isp(0.5))
    return CameraSpec(sensor=IMX250MYR, lens=lens or FujinonHF6XA5M(), model="FLIR BFS-U3-51S5PC-C", **kw)


# --- JAI Fusion: two sensors behind one lens (a dichroic prism) ----------------------------------------------------------
# JAI FS-3200D-10GE / FS-1600D-10GE: a Bayer and a monochrome Sony Pregius sensor behind a two-channel dichroic prism, one
# C-mount lens, "same optical path" (datasheets, https://www.jai.com/uploads/documents/English-Manual-Datasheet/Fusion-Series/
# Datasheet_FS-3200D-10GE.pdf; manual v1.5 pp.21-34, 82). Visible about 400-670 nm to the colour sensor, about 740-1000 nm
# to the NIR one. Each channel (GenICam SourceSelector: Source0 colour, Source1 NIR) has its own exposure (14.73 us .. 8 s),
# analogue gain (0 .. +24 dB), black level, gamma/LUT and auto exposure (ALC); white balance and de-Bayer are the colour
# channel's. JAI publishes no full EMVA 1288 report, only the maximum SNR and the absolute sensitivity threshold per
# channel; the numbers below are worked out from those:
#   saturation = 10^(2 SNRmax / 20): FS-3200D 39.45 dB -> 8 810 e- (colour), 39.02 dB -> 7 980 e- (NIR)
#   temporal dark noise = eta mu_p,min - 1/2 with the colour channel's eta = 0.62 at 525 nm (an assumption: LUCID's numbers
#     for the same Pregius pixel, IMX265, give 0.62): 0.62 x 4.30 - 0.5 = 2.17 e- (LUCID's IMX265: 2.11 e-)
#   NIR response at 810 nm, the same dark noise: eta = (2.17 + 0.5) / 8.86 = 0.301, i.e. 0.486 of the colour channel's
# The sensors digitise at 10 bits by default (12 only in the bypass mode). Not published: dark current, DSNU, PRNU, the
# pixel registration between the two sensors, whether the two exposures start or end together when their times differ.
# A pedestal under the signal (16 of 1023): the read noise below zero is kept in the raw, as a camera's black level
# keeps it, and the ISP takes it off. JAI's default black level is not published (the setting runs -133 .. 255, units not
# given): 16 DN is an assumption.
JAI_BLACK = 16.0 / 1023.0
IMX252_JAI_COLOUR = SensorSpec("Sony IMX252 (JAI Fusion, visible)", 2048, 1536, 3.45, 10, "RGGB", "global",
                               full_well_e=8810.0, read_noise_e=2.17,
                               black_level=JAI_BLACK, note="saturation and dark noise worked out from JAI's SNRmax and sensitivity threshold")
IMX252_JAI_NIR = SensorSpec("Sony IMX252 (JAI Fusion, NIR 740-1000 nm)", 2048, 1536, 3.45, 10, "mono", "global",
                            full_well_e=7980.0, read_noise_e=2.17, sensitivity=0.486, band="nir",
                            black_level=JAI_BLACK, note="NIR response 0.486 of the colour channel's, worked out from JAI's sensitivity thresholds")
IMX273_JAI_COLOUR = SensorSpec("Sony IMX273 (JAI Fusion, visible)", 1440, 1080, 3.45, 10, "RGGB", "global",
                               full_well_e=9226.0, read_noise_e=2.51,
                               black_level=JAI_BLACK, note="FS-1600D: SNRmax 39.65 dB, threshold 4.85 p (eta 0.62 assumed)")
IMX273_JAI_NIR = SensorSpec("Sony IMX273 (JAI Fusion, NIR 740-1000 nm)", 1440, 1080, 3.45, 10, "mono", "global",
                            full_well_e=8630.0, read_noise_e=2.51, sensitivity=0.45, band="nir",
                            black_level=JAI_BLACK, note="FS-1600D: SNRmax 39.36 dB, threshold 10.8 p at 810 nm")


@dataclass
class PrismState:
    exposure: object        # the colour channel's (ExposureControl)
    exposure_nir: object    # the NIR channel's: its own auto exposure, time and gain


@dataclass
class PrismCameraSpec(CameraSpec):
    """A camera of two sensors behind one lens and a dichroic prism (JAI Fusion): one pose, one field of view, one render
    (the server's RGB and near-infrared lanes together, "bands": "both"), two channels each with its own exposure time,
    gain, auto exposure, noise, fixed pattern and ISP. ``sensor``: the colour channel's, ``nir_sensor``: the NIR channel's;
    ``nir_isp`` and ``nir_exposure`` its settings (as ``isp`` and ``exposure`` are the colour channel's). A reading's data:
    ``raw`` and ``frame`` (colour), ``raw_nir``, ``frame_nir``, ``picture_nir``; its picture the two side by side. One render
    serves both: a moving camera's blur is the colour channel's exposure (a NIR exposure much longer than it is not
    blurred more)."""
    nir_sensor: SensorSpec = IMX252_JAI_NIR
    nir_isp: object = None
    nir_exposure: dict = field(default_factory=dict)

    def make_state(self):
        from .sensor import ExposureControl
        return PrismState(ExposureControl(**self.exposure), ExposureControl(**self.nir_exposure))

    def nir_spec(self) -> CameraSpec:
        """The NIR channel as a camera of its own (the same lens and picture)."""
        return CameraSpec(sensor=self.nir_sensor, lens=self.lens, model=f"{self.model} (NIR)", render_scale=self.render_scale,
                          calibration=self.calibration, drawn=False, isp=self.nir_isp, exposure=self.nir_exposure)

    def request(self, world, actor, spp=None, **options) -> dict:
        r = world.request(actor, spp=self.samples(world, spp), **self.depth_option(self.light_option(dict(options, bands="both"))))
        return dict(r, views=[r["view"]])

    def read(self, world, actor, request, outs, develop=None) -> Reading:
        import zlib
        from types import SimpleNamespace
        from . import offload, sensor as sensor_model
        out = outs[0]
        channels = []
        for name, spec, state_exposure, band in (("colour", self, actor.state.exposure, "rgb"),
                                                 ("nir", self.nir_spec(), actor.state.exposure_nir, "nir")):
            # the colour sensor's light from the render's RGB, the NIR sensor's from its near-infrared lane
            frame = world.frame(dict(request, band=band), out, ("s0",))
            light = sensor_model.irradiance(frame, spec)
            exposure_s, gain_db = state_exposure.next(frame, spec, light)
            unit = zlib.crc32(f"{actor.name}/{name}".encode()) & 0xFFFF
            raw, picture = (develop or offload.develop)(spec, light, exposure_s, gain_db, world.seed, 1.0, frame.intrinsics,
                                                        frame.pose, frame.time, unit=unit)
            channels.append((raw, np.asarray(picture), frame))
        (raw, pic, frame), (raw_nir, pic_nir, frame_nir) = channels
        picture = np.concatenate([pic, pic_nir if pic_nir.ndim == 3 else np.repeat(pic_nir[..., None], 3, axis=2)], axis=1)
        return Reading(actor.name, self.modality, raw.time, raw.pose,
                       {"raw": raw, "frame": frame, "raw_nir": raw_nir, "frame_nir": frame_nir, "picture_nir": pic_nir},
                       picture,
                       {"model": self.model, "size": f"{pic.shape[1]}x{pic.shape[0]} x2",
                        "exposure": f"RGB {raw.exposure_s * 1e3:.2f} ms +{raw.gain_db:.1f} dB, NIR {raw_nir.exposure_s * 1e3:.2f} ms "
                                    f"+{raw_nir.gain_db:.1f} dB"})

    def snapshot(self, state):
        return (copy.copy(state.exposure), copy.copy(state.exposure_nir))

    def restore(self, state, snap) -> None:
        state.exposure, state.exposure_nir = copy.copy(snap[0]), copy.copy(snap[1])


def _jai(sensor, nir_sensor, model, lens, kw) -> PrismCameraSpec:
    kw.setdefault("isp", _machine_isp())
    kw.setdefault("nir_isp", _machine_isp())
    # ALC per channel (manual: shutter from 100 us, gain 0 .. +24 dB); the longest time is the robot's, not the camera's
    # (8 s): 30 ms, about 17 px of blur on the full 2048 px picture at an 18 deg/s turn. Darker than 30 ms at +24 dB
    # reaches: the sensor's own dark noise, as a real one shows.
    for key in ("exposure", "nir_exposure"):
        kw.setdefault(key, {"exposure_limits": (1.0e-4, 0.03), "gain_limits": (0.0, 24.0)})
    return PrismCameraSpec(sensor=sensor, nir_sensor=nir_sensor, lens=lens or FujinonHF6XA5M(), model=model, **kw)


def JaiFS3200D(lens: LensSpec | None = None, **kw) -> PrismCameraSpec:
    """JAI FS-3200D-10GE: Fusion RGB-NIR, two IMX252 (2048 x 1536, 3.45 um, global shutter) behind one prism and lens."""
    return _jai(IMX252_JAI_COLOUR, IMX252_JAI_NIR, "JAI FS-3200D-10GE", lens, kw)


def JaiFS1600D(lens: LensSpec | None = None, **kw) -> PrismCameraSpec:
    """JAI FS-1600D-10GE: Fusion RGB-NIR, two IMX273 (1440 x 1080, 3.45 um, 1/2.9") behind one prism and lens."""
    return _jai(IMX273_JAI_COLOUR, IMX273_JAI_NIR, "JAI FS-1600D-10GE", lens, kw)
