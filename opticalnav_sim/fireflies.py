"""Fireflies out of a frame without a denoiser: the passes of a frame compared before they are averaged.

A 256 spp frame is 16 replays of a 16 spp recording. Light that is there comes in every replay; a firefly (a path that met a lamp
by chance) in one. Each pixel keeps its RANK brightest passes; a pass counts as real up to the RANK-th brightest found in the 3x3
pixels around (9 K passes), above that it is scaled down to it, polarization state and colour kept. What was taken is light all the
same, so it goes back as a smooth gain over the neighbourhood (a wide blur of the plain mean over one of the capped mean): the level
stays, where a clamp darkens (Clamp Indirect 10: 11-18 % on GYEONGGI14_02). No pixel is mixed with its neighbours: edges and texture
are the samples' own, the ordinary grain stays.

GYEONGGI14_02, 512 x 384, 256 spp against 8192 spp, with RIS 16 (dots: 5x5-median outliers the reference has not): evening 510 -> 67,
dim 2219 -> 121, normal 10625 -> 4085 (mostly grain); the mean within 0.5 % of the reference's."""
from __future__ import annotations

import math

RANK = 4
GAIN_MAX = 2.0
SIGMA_SHARE = 12.0 / 512.0   # the gain's blur, of the image's width


def lane_groups(channels: int, intensity_only: bool = False) -> list[tuple[list[int], list[int]]] | None:
    """[(channels judged and scaled together, those whose mean is the level)]: the visible lanes and the near-infrared one apart (a
    flash or lamp may light one alone). None: a film this does not know, left as it is."""
    if channels in (19, 20):   # RGBN Stokes: R, G, B[, A], then S0..S3 as R, G, B, N (stokes.rgbn_band)
        off = channels - 16
        if intensity_only:     # an unpolarized frame reads R, G, B and S0's N (Resident.intensity_lanes)
            return [([0, 1, 2], [0, 1, 2]), ([off + 3], [off + 3])]
        stokes = range(off, off + 16, 4)
        return [([0, 1, 2] + [s + c for s in stokes for c in range(3)], [0, 1, 2]), ([s + 3 for s in stokes], [off + 3])]
    if channels in (3, 4):
        return [([0, 1, 2], [0, 1, 2])]
    return None


class PassCap:
    """``add`` each pass's film (a Dr.Jit tensor, H x W x C), then ``result``: their mean with the outliers capped. Memory: the sum
    and RANK - 1 passes, whatever the number of passes (above the pooled RANK-th value lie at most RANK - 1 of a pixel's own)."""

    def __init__(self, mi, intensity_only: bool = False):
        import drjit as dr
        self.mi, self.dr, self.intensity_only = mi, dr, intensity_only
        self.n, self.total, self.shape, self.groups = 0, None, None, None

    def _level(self, get, lanes):
        return sum((get(c) for c in lanes[1:]), get(lanes[0])) / float(len(lanes))

    def add(self, img) -> None:
        dr, mi = self.dr, self.mi
        self.n += 1
        if self.total is None:
            self.shape = tuple(int(v) for v in img.shape)
            self.total, self.groups = img, lane_groups(self.shape[2], self.intensity_only)
            self.base = dr.opaque(mi.UInt32, self.shape[2]) * dr.arange(mi.UInt32, self.shape[0] * self.shape[1])
            count = self.shape[0] * self.shape[1]
            self.top = [[dr.zeros(mi.Float, count) for _ in range(RANK)] for _ in self.groups or ()]
            self.kept = [[[dr.zeros(mi.Float, count) for _ in chans] for _ in range(RANK - 1)] for chans, _ in self.groups or ()]
        else:
            self.total = self.total + img
        for g, (chans, lanes) in enumerate(self.groups or ()):
            x = {c: dr.gather(mi.Float, img.array, self.base + c) for c in chans}
            level = self._level(x.__getitem__, lanes)
            top, kept = self.top[g], self.kept[g]
            above = [level > t for t in top]   # the list is sorted: insert where the first is True
            new_top, new_kept = [], []
            for i in range(RANK):
                first = above[i] & ~above[i - 1] if i else above[0]
                new_top.append(dr.select(first, level, dr.select(above[i], top[i - 1] if i else level, top[i])))
                if i < RANK - 1:
                    new_kept.append([dr.select(first, x[c], dr.select(above[i], kept[i - 1][j] if i else x[c], kept[i][j]))
                                     for j, c in enumerate(chans)])
            self.top[g], self.kept[g] = new_top, new_kept
        dr.eval(self.total, self.top, self.kept)

    def _blur(self, v, sigma: float):
        dr, mi = self.dr, self.mi
        H, W = self.shape[:2]
        reach = int(math.ceil(3.0 * sigma))
        weights = [math.exp(-0.5 * (k / sigma) ** 2) for k in range(-reach, reach + 1)]
        norm = sum(weights)
        index = dr.arange(mi.UInt32, H * W)
        x, y = mi.Int32(index % W), mi.Int32(index // W)
        for along_x in (True, False):
            out = dr.zeros(mi.Float, H * W)
            for k, w in zip(range(-reach, reach + 1), weights):
                at = (y * W + dr.clip(x + k, 0, W - 1)) if along_x else (dr.clip(y + k, 0, H - 1) * W + x)
                out = dr.fma(dr.gather(mi.Float, v, mi.UInt32(at)), w / norm, out)
            dr.eval(out)
            v = out
        return v

    def result(self):
        dr, mi = self.dr, self.mi
        if self.n < 2 or not self.groups:
            return self.total / float(max(self.n, 1))
        H, W, _ = self.shape
        index = dr.arange(mi.UInt32, H * W)
        x, y = mi.Int32(index % W), mi.Int32(index // W)
        out = dr.copy(self.total.array) / float(self.n)
        dr.eval(out)
        for g, (chans, lanes) in enumerate(self.groups):
            best = [dr.zeros(mi.Float, H * W) for _ in range(RANK)]   # the RANK brightest of the 9 pixels' passes
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    at = mi.UInt32(dr.clip(y + dy, 0, H - 1) * W + dr.clip(x + dx, 0, W - 1))
                    for t in self.top[g]:
                        v = dr.gather(mi.Float, t, at)
                        for i in range(RANK):
                            best[i], v = dr.maximum(best[i], v), dr.minimum(best[i], v)
            cap = best[RANK - 1]
            less = [1.0 - dr.select(t > cap, cap / dr.maximum(t, 1e-20), 1.0) for t in self.top[g][:RANK - 1]]
            plain = {c: dr.gather(mi.Float, self.total.array, self.base + c) / float(self.n) for c in chans}
            capped = {c: plain[c] - sum(l * k[j] for l, k in zip(less, self.kept[g])) / float(self.n) for j, c in enumerate(chans)}
            level, level_capped = self._level(plain.__getitem__, lanes), self._level(capped.__getitem__, lanes)
            dr.eval(capped, level, level_capped)
            sigma = max(1.0, SIGMA_SHARE * W)
            # a pixel that is not finite would spread over the blur
            ok = dr.isfinite(level) & dr.isfinite(level_capped)
            a, b = (self._blur(dr.select(ok, v, 0.0), sigma) for v in (level, level_capped))
            gain = dr.select(b > 0.0, dr.clip(a / dr.maximum(b, 1e-20), 1.0, GAIN_MAX), 1.0)
            for c in chans:
                dr.scatter(out, capped[c] * gain, self.base + c)
        dr.eval(out)
        return type(self.total)(out, self.shape)
