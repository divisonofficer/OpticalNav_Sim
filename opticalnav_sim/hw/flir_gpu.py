"""A colour polarization camera's frame (hw.cameras.FlirBFS51S5PC and its like) on the GPU the renderer runs on: what Renderer._camera_image
does on the host with hw.sensor.expose and hw.isp, in a few milliseconds instead of 40.

    finish = FlirGpu(mi).start(spec, light, falloff, limits, noise, seed)     # queues the work, waits for nothing
    finish()   # {"rgb", "camera_raw", "camera_s0", "camera_s1", "camera_s2", "exposure"}

``light``: H x W, each pixel's light behind its own colour filter and polarizer. With the noise off the pictures are the host's; with it the
noise has the same distribution, not the same draws (hw.jai_gpu, whose meter and Poisson numbers these are)."""
from __future__ import annotations

import numpy as np

from . import sensor as sensor_model
from .isp import _G_AT_RB, _RB_AT_BR, _RB_AT_G_COL, _RB_AT_G_ROW
from .jai_gpu import JaiGpu, poisson


class FlirGpu:
    def __init__(self, mi, wrap=None):
        self.mi, self.wrap, self.frozen, self.meter = mi, wrap or (lambda f: f), {}, JaiGpu(mi)

    @staticmethod
    def supports(spec, cfg) -> bool:
        """A quad Bayer polarization sensor read once, and an ISP that is gains, a fixed exposure and the sRGB curve."""
        s = spec.sensor
        return s.cfa == "polar_RGGB" and len(s.polarizer_deg) == 4 and not (s.readouts or s.prnu or s.dsnu_e) and cfg.demosaic == "malvar" \
            and cfg.tone == "srgb" and not isinstance(cfg.exposure, str) and not isinstance(cfg.white_balance, str) and not cfg.shading \
            and np.array_equal(np.asarray(cfg.ccm), np.eye(3))

    def _develop(self, h: int, w: int, angles: tuple, noise: bool, auto: bool):
        import drjit as dr
        mi = self.mi
        hh, hw, n, half = h // 2, w // 2, h * w, h * w // 4
        t = np.radians(np.asarray(angles, float))
        # hw.isp.polarization: least squares for S0, S1, S2 of the four angles' pictures
        inverse = np.linalg.pinv(0.5 * np.stack([np.ones(4), np.cos(2 * t), np.sin(2 * t)], 1))

        def run(light, falloff, spec, setting, plus_db, seed, gains, exposure):
            resp, well, target, t_lo, t_hi, g_lo, g_hi, dark, per_e, read_noise, black, top, per_sample = spec
            light = dr.maximum(light * falloff, 0.0)
            dr.eval(light)
            seconds, gain = self.meter._meter(light, resp, well, target, t_lo, t_hi, g_lo, g_hi) if auto else setting
            gain = gain + plus_db
            mean = light * (resp * seconds) + dark * seconds
            if noise:
                rng = mi.PCG32(size=n, initstate=mi.UInt64(seed))
                u = rng.next_float32()
                z = mi.warp.square_to_std_normal(mi.Point2f(rng.next_float32(), rng.next_float32()))
                got = dr.minimum(poisson(mi, mean * per_sample, u, z.x) / per_sample, well) + z.y * (read_noise / dr.sqrt(per_sample))
            else:
                got = dr.minimum(mean, well)
            raw = dr.clip(dr.round(black + got * per_e * dr.power(10.0, gain / 20.0)), 0.0, top)
            v = (raw - black) / (top - black)
            dr.eval(raw, v)

            i = dr.arange(mi.UInt32, half)
            y, x = mi.Int32(i // hw), mi.Int32(i % hw)
            c = (y & 1) + (x & 1)                                              # RGGB: 0 R, 1 G, 2 B
            red, blue, red_row = c == 0, c == 2, (y & 1) == 0
            mirror = lambda a, m: dr.select(a < 0, -a, dr.select(a >= m, 2 * (m - 1) - a, a))
            kernels = (_G_AT_RB, _RB_AT_G_ROW, _RB_AT_G_COL, _RB_AT_BR)
            stokes = [[mi.Float(0.0) for _ in range(3)] for _ in range(3)]
            for p in range(4):                                                 # each angle's pixels: a Bayer mosaic of half the size (isp.demosaic)
                taps = {}
                for dy in range(5):
                    for dx in range(5):
                        if any(k[dy, dx] for k in kernels):
                            at = (mirror(y + dy - 2, hh) * 2 + (p >> 1)) * w + mirror(x + dx - 2, hw) * 2 + (p & 1)
                            taps[dy, dx] = dr.gather(mi.Float, v, mi.UInt32(at))
                g_rb, rb_row, rb_col, rb_br = (sum(float(k[a]) * q for a, q in taps.items() if k[a]) for k in kernels)
                own = taps[2, 2]
                colours = (dr.select(red, own, dr.select(blue, rb_br, dr.select(red_row, rb_row, rb_col))), dr.select(red | blue, g_rb, own),
                           dr.select(blue, own, dr.select(red, rb_br, dr.select(red_row, rb_col, rb_row))))
                for k in range(3):
                    for q in range(3):
                        stokes[k][q] += float(inverse[k, p]) * colours[q]
            least = dr.minimum(dr.minimum(gains[0], gains[1]), gains[2])       # isp.linear_rgb: saturation stays neutral
            out = dr.zeros(mi.Float, n + 12 * half + 2)
            dr.scatter(out, raw, dr.arange(mi.UInt32, n))
            for q in range(3):
                a = dr.clip(dr.minimum(stokes[0][q] * gains[q], least) * exposure, 0.0, 1.0)
                a = dr.select(a <= 0.0031308, 12.92 * a, 1.055 * dr.power(dr.maximum(a, 1e-8), 1.0 / 2.4) - 0.055)
                dr.scatter(out, dr.clip(dr.round(a * 255.0), 0.0, 255.0), i + (n + q * half))
                for k in range(3):
                    dr.scatter(out, stokes[k][q], i + (n + (3 + 3 * k + q) * half))
            dr.scatter(out, seconds, mi.UInt32(n + 12 * half))
            dr.scatter(out, gain, mi.UInt32(n + 12 * half + 1))
            return out
        return run

    def queue(self, spec, cfg, light, falloff, h: int, w: int, noise: bool = True, seed: int = 0, setting: tuple | None = None,
              limits: dict | None = None, gain_db: float = 0.0, binning: float = 1.0):
        """``light`` (h w) and ``falloff`` (the lens's, h w) flat GPU arrays. ``setting``: (seconds, dB), or None: the settled auto exposure
        within ``limits`` (ExposureControl's). ``gain_db`` is added to either. Returns (a GPU array, what makes the reply of it once read back)."""
        import drjit as dr
        mi, s = self.mi, spec.sensor
        key = (h, w, tuple(s.polarizer_deg), bool(noise), setting is None)
        if key not in self.frozen:
            self.frozen[key] = self.wrap(dr.freeze(self._develop(h, w, tuple(s.polarizer_deg), bool(noise), setting is None),
                                                   backend=dr.JitBackend.CUDA, auto_opaque=False))
        auto = sensor_model.ExposureControl(**(limits or {}))
        top = float(2 ** s.bit_depth - 1)
        black = float(round(s.black_level * top))
        o = lambda v: dr.opaque(mi.Float, float(v))
        values = [o(v) for v in (sensor_model.responsivity(spec), s.full_well_e, auto.target, *auto.exposure_limits, *auto.gain_limits,
                                 s.dark_current_e_s, s.k_dn_per_e or (top - black) / s.full_well_e, s.read_noise_e, black, top, binning)]
        out = self.frozen[key](light, falloff, values, [o(v) for v in (setting or (0.0, 0.0))], o(gain_db), dr.opaque(mi.UInt32, int(seed) & 0x7FFFFFFF),
                               [o(v) for v in cfg.white_balance], o(cfg.exposure))
        dr.eval(out)

        def unpack(a: np.ndarray) -> dict:
            n, half = h * w, h * w // 4
            p = a[n:n + 12 * half].reshape(12, h // 2, w // 2)
            cut = lambda k: np.ascontiguousarray(p[k:k + 3].transpose(1, 2, 0))
            return {"rgb": cut(0).astype(np.uint8), "camera_raw": a[:n].reshape(h, w).astype(np.uint16 if s.bit_depth <= 16 else np.uint32),
                    "camera_s0": cut(3), "camera_s1": cut(6), "camera_s2": cut(9), "exposure": np.array(a[-2:], np.float32)}
        return out, unpack

    def start(self, spec, cfg, light: np.ndarray, falloff: np.ndarray, **options):
        """``queue`` of light on the host. Returns what waits for the reply."""
        mi = self.mi
        flat = lambda a: mi.Float(np.ascontiguousarray(a, np.float32).ravel())
        out, unpack = self.queue(spec, cfg, flat(light), flat(falloff), *light.shape, **options)
        return lambda: unpack(np.array(out, dtype=np.float32))
