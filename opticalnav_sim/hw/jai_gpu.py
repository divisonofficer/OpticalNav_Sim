"""hw.jai_picture on the GPU the renderer runs on: the same camera, its sensor's every pixel, in a few milliseconds instead of 300.

    finish = JaiGpu(mi).start(JaiPictures("jai_fs1600d"), radiance, nir, seed)     # queues the work, waits for nothing
    picture = finish()                                                             # as JaiPictures()(radiance, nir, seed), without "rgb_linear"

With the noise off the pictures are the host's. With it the noise has the same distribution, not the same draws: shot noise is Poisson by
inversion under 30 electrons and above that a normal with the Poisson's skewness. The auto exposure meters a histogram of the light (0.7 %
wide bins) instead of every pixel at every step."""
from __future__ import annotations

import math

import numpy as np

from . import sensor as sensor_model
from .isp import _G_AT_RB, _RB_AT_BR, _RB_AT_G_COL, _RB_AT_G_ROW

BINS, LOG_LO, LOG_SPAN = 4096, -24.0, 40.0    # the meter's histogram: light 2^-24 .. 2^16
POISSON_NORMAL = 30.0


def box_taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """Pillow's BOX reduction along one axis: (n_out x K source indices, n_out x K weights)."""
    scale = n_in / n_out
    rows = []
    for i in range(n_out):
        centre = (i + 0.5) * scale
        lo, hi = max(int(centre - scale / 2 + 0.5), 0), min(int(centre + scale / 2 + 0.5), n_in)
        rows.append([j for j in range(lo, hi) if -0.5 < (j + 0.5 - centre) / scale <= 0.5])
    k = max(map(len, rows))
    index = np.array([r + [r[-1]] * (k - len(r)) for r in rows], np.uint32)
    return index, np.array([[1.0 / len(r)] * len(r) + [0.0] * (k - len(r)) for r in rows], np.float32)


def poisson(mi, mean, uniform, normal):
    """A Poisson draw for each ``mean`` from a uniform and a standard normal number."""
    import drjit as dr
    small = mean < POISSON_NORMAL
    p = dr.exp(-dr.minimum(mean, POISSON_NORMAL))

    def more(k, p, total):
        return small & (uniform > total) & (k < 120.0)

    def step(k, p, total):
        k = k + 1.0
        p = p * mean / k
        return k, p, total + p
    k, _, _ = dr.while_loop((mi.Float(0.0) + dr.zeros(mi.Float, dr.width(mean)), p, mi.Float(p)), more, step, label="poisson")
    large = dr.maximum(dr.round(mean + dr.sqrt(mean) * normal + (normal * normal - 1.0) / 6.0), 0.0)
    return dr.select(small, k, large)


class JaiGpu:
    def __init__(self, mi, wrap=None):
        """``wrap``: what to do to each frozen function (the render server's static cache)."""
        self.mi, self.wrap, self.frozen, self.tables, self.lenses, self.warps = mi, wrap or (lambda f: f), {}, {}, {}, {}

    @staticmethod
    def supports(camera) -> bool:
        return camera.full_sensor and all(not s.sensor.readouts and not s.sensor.prnu and not s.sensor.dsnu_e and not s.sensor.polarizer_deg
                                          and s.sensor.cfa == cfa for s, cfa in zip(camera.specs, ("RGGB", "mono")))

    def _meter(self, light, resp, well, target, t_lo, t_hi, g_lo, g_hi):
        """ExposureControl.settle: (seconds, dB), one-element arrays."""
        import drjit as dr
        mi, n = self.mi, dr.width(light)
        at = mi.UInt32(dr.clip((dr.log2(dr.maximum(light, 2.0 ** LOG_LO)) - LOG_LO) * (BINS / LOG_SPAN), 0.0, BINS - 1.0))
        count, total = dr.zeros(mi.Float, BINS), dr.zeros(mi.Float, BINS)
        dr.scatter_add(count, mi.Float(1.0), at)
        dr.scatter_add(total, light, at)
        dr.eval(count, total)
        cum_n, cum_s = dr.cumsum(count), dr.cumsum(total)
        dr.eval(cum_n, cum_s)
        t, g = mi.Float(0.005), mi.Float(0.0)
        db = lambda x: dr.power(10.0, x / 20.0)
        for _ in range(30):
            c = resp * t * db(g) / well
            b = mi.UInt32(dr.clip((-dr.log2(dr.maximum(c, 1e-30)) - LOG_LO) * (BINS / LOG_SPAN), 0.0, BINS - 1.0))   # light 1 / c: full
            here_n, here_s = dr.gather(mi.Float, count, b), dr.gather(mi.Float, total, b)
            level = c * (dr.gather(mi.Float, cum_s, b) - here_s) + (n - dr.gather(mi.Float, cum_n, b)) + dr.minimum(c * here_s, here_n)
            sensitivity = t * db(g) * target / dr.maximum(level / n, 1e-9)
            t = dr.clip(sensitivity / db(g_lo), t_lo, t_hi)
            g = dr.clip(20.0 * dr.log(dr.maximum(sensitivity / t, 1e-12)) / math.log(10.0), g_lo, g_hi)
        dr.eval(t, g)
        return t, g

    def _develop(self, h: int, w: int, H: int, W: int, noise: bool, kx: int, ky: int):
        import drjit as dr
        mi = self.mi

        def run(rgb, nir, ix, wx, iy, wy, seed, gamma, spec):
            i = dr.arange(mi.UInt32, H * W)
            y, x = i // W, i % W
            fx, fy = (mi.Float(x) + 0.5) * (w / W) - 0.5, (mi.Float(y) + 0.5) * (h / H) - 0.5    # Pillow's BILINEAR, enlarging
            x0, y0 = dr.floor(fx), dr.floor(fy)
            ax, ay = fx - x0, fy - y0
            col = [mi.UInt32(dr.clip(x0 + k, 0.0, w - 1.0)) for k in (0, 1)]
            row = [mi.UInt32(dr.clip(y0 + k, 0.0, h - 1.0)) for k in (0, 1)]
            planes, told = [], []
            for band, (flat, n, c) in enumerate(((rgb, 3, (y & 1) + (x & 1)), (nir, 1, mi.UInt32(0)))):    # RGGB: 0 R, 1 G, 2 B
                resp, well, target, t_lo, t_hi, g_lo, g_hi, dark, full_well, per_e, read_noise, black, top, veil = spec[band]
                at = lambda r, q: dr.gather(mi.Float, flat, (row[r] * w + col[q]) * n + c)
                light = dr.maximum(dr.lerp(dr.lerp(at(0, 0), at(0, 1), ax), dr.lerp(at(1, 0), at(1, 1), ax), ay), 0.0)
                dr.eval(light)
                sums, counts = dr.zeros(mi.Float, 3), dr.zeros(mi.Float, 3)   # stray light: a share of each colour's own mean, everywhere
                dr.scatter_add(sums, light, c)
                dr.scatter_add(counts, dr.ones(mi.Float, H * W), c)   # (the near-infrared's c is one value: count every pixel)
                light = light + veil * dr.gather(mi.Float, sums, c) / dr.gather(mi.Float, counts, c)
                dr.eval(light)
                t, g = self._meter(light, resp, well, target, t_lo, t_hi, g_lo, g_hi)
                level = dr.zeros(mi.Float, 1)   # ExposureControl.level. Added up by hand: a dr.mean in a frozen function waits for the GPU at
                dr.scatter_add(level, dr.minimum(light * (resp * t * dr.power(10.0, g / 20.0) / well), 1.0), mi.UInt32(0))   # every replay (the whole render before it)
                told += [t, g, level * (1.0 / (H * W))]
                electrons = light * (resp * t) + dark * t
                if noise:
                    rng = mi.PCG32(size=H * W, initstate=mi.UInt64(seed) * 2 + band)
                    u = rng.next_float32()
                    z = mi.warp.square_to_std_normal(mi.Point2f(rng.next_float32(), rng.next_float32()))
                    got = dr.minimum(poisson(mi, electrons, u, z.x), full_well) + z.y * read_noise
                else:
                    got = dr.minimum(electrons, full_well)
                v = dr.clip(dr.round(black + got * per_e * dr.power(10.0, g / 20.0)), 0.0, top) / top
                dr.eval(v)
                if band == 0:   # isp.demosaic, "malvar"
                    sx, sy, taps = mi.Int32(x), mi.Int32(y), {}
                    mirror = lambda a, m: dr.select(a < 0, -a, dr.select(a >= m, 2 * (m - 1) - a, a))
                    kernels = (_G_AT_RB, _RB_AT_G_ROW, _RB_AT_G_COL, _RB_AT_BR)
                    for dy in range(5):
                        for dx in range(5):
                            if any(k[dy, dx] for k in kernels):
                                taps[dy, dx] = dr.gather(mi.Float, v, mi.UInt32(mirror(sy + dy - 2, H) * W + mirror(sx + dx - 2, W)))
                    g_rb, rb_row, rb_col, rb_br = (sum(float(k[a]) * p for a, p in taps.items() if k[a]) for k in kernels)
                    red, blue, red_row = c == 0, c == 2, (y & 1) == 0
                    colours = (dr.select(red, v, dr.select(blue, rb_br, dr.select(red_row, rb_row, rb_col))),
                               dr.select(red | blue, g_rb, v),
                               dr.select(blue, v, dr.select(red, rb_br, dr.select(red_row, rb_col, rb_row))))
                else:
                    colours = (v,)
                planes += [dr.round(dr.power(dr.clip(q, 0.0, 1.0), gamma) * 255.0) for q in colours]
                if band == 1:
                    planes.append((v - black / top) / (1.0 - black / top))
            dr.eval(*planes)
            j = dr.arange(mi.UInt32, h * w)                                                     # Pillow's BOX, reducing
            oy, ox = j // w, j % w
            sums = [mi.Float(0.0) for _ in planes]
            for a in range(ky):
                r, wr = dr.gather(mi.UInt32, iy, oy * ky + a), dr.gather(mi.Float, wy, oy * ky + a)
                for b in range(kx):
                    s, ws = r * W + dr.gather(mi.UInt32, ix, ox * kx + b), wr * dr.gather(mi.Float, wx, ox * kx + b)
                    sums = [q + ws * dr.gather(mi.Float, p, s) for q, p in zip(sums, planes)]
            out = dr.zeros(mi.Float, 5 * h * w + 6)
            for k, q in enumerate(sums):
                dr.scatter(out, dr.clip(dr.round(q), 0.0, 255.0) if k < 4 else dr.clip(q, 0.0, 1.0), j + k * h * w)
            for k, q in enumerate(told):
                dr.scatter(out, q, mi.UInt32(5 * h * w + k))
            return out
        return run

    def start(self, camera, radiance, nir, seed: int = 0):
        """Queue one picture; ``radiance`` (H x W x 3) and ``nir`` (H x W) of a render. Returns what waits for it."""
        mi = self.mi
        radiance, nir = (np.ascontiguousarray(np.clip(np.nan_to_num(np.asarray(a, np.float32), nan=0.0, posinf=6e4), 0.0, None)) for a in (radiance, nir))
        if radiance.ndim != 3 or nir.ndim != 2 or radiance.shape[:2] != nir.shape:
            raise ValueError(f"radiance H x W x 3 and nir H x W of one render, got {radiance.shape} and {nir.shape}")
        out, unpack = self.queue(camera, mi.Float(radiance.ravel()), mi.Float(nir.ravel()), *nir.shape, seed)
        return lambda: unpack(np.array(out, dtype=np.float32))

    def through_lens(self, radiance, nir, h: int, w: int, lens: tuple):
        """Light still on the GPU (as ``queue`` takes it) as a lens images it: hw.optics.remap at ``lens`` = (map_x, map_y, falloff), H x W
        each, times the falloff. Returns (radiance, nir, H, W)."""
        import drjit as dr
        mi = self.mi
        H, W = lens[0].shape
        key = (h, w, id(lens[0]))
        if key not in self.lenses:
            x, y = np.clip(lens[0], 0.0, w - 1.0), np.clip(lens[1], 0.0, h - 1.0)
            x0, y0 = np.minimum(np.floor(x), w - 2), np.minimum(np.floor(y), h - 2)
            if len(self.lenses) > 8:
                self.lenses.clear()
            self.lenses[key] = (lens, mi.UInt32((y0 * w + x0).astype(np.uint32).ravel()), *(
                mi.Float(np.ascontiguousarray(a, np.float32).ravel()) for a in (x - x0, y - y0, lens[2])))   # (``lens`` kept: its id is the key)
        _, at, fx, fy, fall = self.lenses[key]
        if (h, w, H, W) not in self.warps:
            def warp(rgb, grey, at, fx, fy, fall):
                def pick(flat, n, c):
                    g = lambda d: dr.gather(mi.Float, flat, (at + d) * n + c)
                    return dr.lerp(dr.lerp(g(0), g(1), fx), dr.lerp(g(w), g(w + 1), fx), fy) * fall
                out, j = dr.zeros(mi.Float, 3 * H * W), dr.arange(mi.UInt32, H * W)
                for c in range(3):
                    dr.scatter(out, pick(rgb, 3, c), j * 3 + c)
                return out, pick(grey, 1, 0)
            self.warps[h, w, H, W] = self.wrap(dr.freeze(warp, backend=dr.JitBackend.CUDA, auto_opaque=False))
        return (*self.warps[h, w, H, W](radiance, nir, at, fx, fy, fall), H, W)

    def queue(self, camera, radiance, nir, h: int, w: int, seed: int = 0):
        """The same of light still on the GPU: ``radiance`` (h w 3) and ``nir`` (h w) flat arrays, finite and not negative. Returns (a GPU
        array, what makes the picture of it once read back)."""
        import drjit as dr
        mi = self.mi
        W = camera.specs[0].sensor.width
        H = 2 * round(W * h / w / 2)
        if (h, w, H, W) not in self.tables:
            (ix, wx), (iy, wy) = box_taps(W, w), box_taps(H, h)
            self.tables[h, w, H, W] = (ix.shape[1], iy.shape[1], mi.UInt32(ix.ravel()), mi.Float(wx.ravel()), mi.UInt32(iy.ravel()), mi.Float(wy.ravel()))
        kx, ky, *tables = self.tables[h, w, H, W]
        key = (h, w, H, W, camera.noise)
        if key not in self.frozen:
            self.frozen[key] = self.wrap(dr.freeze(self._develop(h, w, H, W, camera.noise, kx, ky), backend=dr.JitBackend.CUDA, auto_opaque=False))
        settings = []
        for spec, limits in zip(camera.specs, camera.limits):
            s, auto = spec.sensor, sensor_model.ExposureControl(**limits)
            top = float(2 ** s.bit_depth - 1)
            black = float(round(s.black_level * top))
            settings.append([dr.opaque(mi.Float, float(v)) for v in (
                sensor_model.responsivity(spec), s.full_well_e, auto.target, *auto.exposure_limits, *auto.gain_limits, s.dark_current_e_s,
                s.full_well_e, s.k_dn_per_e or (top - black) / s.full_well_e, s.read_noise_e, black, top, camera.veil)])
        out = self.frozen[key](radiance, nir, *tables, dr.opaque(mi.UInt32, (int(seed) * 31 + camera.unit) & 0x7FFFFFFF),
                               dr.opaque(mi.Float, camera.gamma), settings)
        dr.eval(out)

        def unpack(a: np.ndarray) -> dict:
            p = a[:5 * h * w].reshape(5, h, w)
            t = a[5 * h * w:].astype(float)
            return {"rgb": np.ascontiguousarray(p[:3].transpose(1, 2, 0)).astype(np.uint8), "nir": p[3].astype(np.uint8), "nir_linear": p[4].copy(),
                    "exposure": {n: {"exposure_ms": round(1e3 * t[3 * k], 3), "gain_db": round(t[3 * k + 1], 2), "level": float(t[3 * k + 2])} for k, n in enumerate(("rgb", "nir"))}}
        return out, unpack
