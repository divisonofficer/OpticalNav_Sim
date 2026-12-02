"""Temporal reuse for the live view on the GPU (torch): the last camera's picture reprojected into the new camera through
both depths, held to the new pass's neighbourhood (variance clipping), as gui.reproject + gui.clip_history do on the CPU
(those stay the reference and the fallback). 640 x 480, three Stokes images: about 230 ms on the CPU, a few ms here."""
from __future__ import annotations

import math

import numpy as np

_TORCH = None


def _torch():
    """torch with a CUDA device, or None (then the CPU path is used)."""
    global _TORCH
    if _TORCH is None:
        try:
            import torch
            _TORCH = torch if torch.cuda.is_available() else False
        except Exception:  # noqa: BLE001 - no torch: the CPU path
            _TORCH = False
    return _TORCH or None


def available() -> bool:
    return _torch() is not None


def _pixel_dirs(torch, view: dict, H: int, W: int, dev):
    t = math.tan(math.radians(float(view["hfov_deg"])) / 2.0)
    u = (2.0 * (torch.arange(W, device=dev, dtype=torch.float32) + 0.5) / W - 1.0) * t
    v = (1.0 - 2.0 * (torch.arange(H, device=dev, dtype=torch.float32) + 0.5) / H) * t * H / W
    return torch.meshgrid(v, u, indexing="ij")   # (vv, uu)


def start(prev_mean: dict, prev_depth: np.ndarray, prev_view: dict, depth: np.ndarray, view: dict, current: dict,
          tol: float, gamma: float, radius: int = 2, cubic: bool = True) -> tuple[dict, float]:
    """Each key's starting picture for the new camera: the previous mean reprojected (bilinear among depth-agreeing
    neighbours) and clipped to ``current``'s local mean +- ``gamma`` standard deviations where the surface was seen at
    the same depth, ``current`` itself elsewhere. Returns ({key: float32 H x W x C}, share of pixels reprojected)."""
    torch = _torch()
    dev = torch.device("cuda")
    f32 = torch.float32
    z = torch.as_tensor(np.asarray(depth, np.float32), device=dev)
    H, W = z.shape
    pd = torch.as_tensor(np.asarray(prev_depth, np.float32), device=dev)
    Hp, Wp = pd.shape
    M = torch.as_tensor(np.asarray(view["camera_to_world"], np.float64).reshape(4, 4), device=dev, dtype=f32)
    Mp = torch.as_tensor(np.asarray(prev_view["camera_to_world"], np.float64).reshape(4, 4), device=dev, dtype=f32)
    vv, uu = _pixel_dirs(torch, view, H, W, dev)
    dirs = -M[:3, 2] + uu[..., None] * M[:3, 0] + vv[..., None] * M[:3, 1]
    P = M[:3, 3] + z[..., None] * dirs
    d = P - Mp[:3, 3]
    zp = d @ (-Mp[:3, 2])
    tp = math.tan(math.radians(float(prev_view["hfov_deg"])) / 2.0)
    safe = torch.where(zp.abs() > 1e-6, zp, torch.ones_like(zp))
    fx = ((d @ Mp[:3, 0]) / (safe * tp) + 1.0) * Wp / 2.0 - 0.5
    fy = (1.0 - (d @ Mp[:3, 1]) / (safe * tp * Hp / Wp)) * Hp / 2.0 - 0.5
    x0, y0 = torch.floor(fx), torch.floor(fy)
    ax, ay = fx - x0, fy - y0
    x0, y0 = x0.long(), y0.long()
    base = (z > 0) & (zp > 0)
    # valid as the CPU path: the nearest previous pixel inside and seen at this surface's depth
    xn, yn = torch.floor(fx + 0.5).long(), torch.floor(fy + 0.5).long()
    inside_n = (xn >= 0) & (xn < Wp) & (yn >= 0) & (yn < Hp)
    dn0 = pd[yn.clamp(0, Hp - 1), xn.clamp(0, Wp - 1)]
    base = base & inside_n & (dn0 > 0) & ((dn0 - zp).abs() <= tol * zp + 1e-3)
    wsum = torch.zeros_like(z)
    keys = [k for k in prev_mean if k in current]
    prev = {k: torch.as_tensor(np.asarray(prev_mean[k], np.float32), device=dev) for k in keys}
    acc = {k: torch.zeros((H, W) + tuple(prev[k].shape[2:]), device=dev, dtype=f32) for k in keys}
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        xi, yi = x0 + dx, y0 + dy
        inside = (xi >= 0) & (xi < Wp) & (yi >= 0) & (yi < Hp)
        xc, yc = xi.clamp(0, Wp - 1), yi.clamp(0, Hp - 1)
        dn = pd[yc, xc]
        ok = base & inside & (dn > 0) & ((dn - zp).abs() <= tol * zp + 1e-3)
        w = torch.where(ok, (ax if dx else 1 - ax) * (ay if dy else 1 - ay), torch.zeros_like(ax))
        wsum += w
        for k in keys:
            a = prev[k][yc, xc]
            acc[k] += (w[..., None] if a.dim() == 3 else w) * a
    valid = wsum > 1e-3
    if cubic:   # Catmull-Rom where all 4 x 4 previous pixels are this surface, held to the inner 2 x 2 (as gui.reproject)
        def cr(t):
            t2, t3 = t * t, t * t * t
            return ((-t3 + 2 * t2 - t) / 2, (3 * t3 - 5 * t2 + 2) / 2, (-3 * t3 + 4 * t2 + t) / 2, (t3 - t2) / 2)
        wx, wy = cr(ax), cr(ay)
        all_ok = base.clone()
        taps = []
        for j in range(4):
            for i in range(4):
                xi, yi = x0 + i - 1, y0 + j - 1
                inside = (xi >= 0) & (xi < Wp) & (yi >= 0) & (yi < Hp)
                xc, yc = xi.clamp(0, Wp - 1), yi.clamp(0, Hp - 1)
                dn = pd[yc, xc]
                all_ok &= inside & (dn > 0) & ((dn - zp).abs() <= tol * zp + 1e-3)
                taps.append((wx[i] * wy[j], xc, yc, (i, j) in ((1, 1), (2, 1), (1, 2), (2, 2))))
    out = {}
    for k in keys:
        cur = torch.as_tensor(np.asarray(current[k], np.float32), device=dev)
        warped = acc[k] / (wsum[..., None] if cur.dim() == 3 else wsum).clamp_min(1e-6)
        if cubic:
            c = torch.zeros_like(warped)
            lo = torch.full_like(warped, float("inf"))
            hi = torch.full_like(warped, float("-inf"))
            for w, xc, yc, inner in taps:
                v = prev[k][yc, xc]
                c += (w[..., None] if v.dim() == 3 else w) * v
                if inner:
                    lo, hi = torch.minimum(lo, v), torch.maximum(hi, v)
            c = torch.minimum(torch.maximum(c, lo), hi)
            warped = torch.where(all_ok[..., None] if cur.dim() == 3 else all_ok, c, warped)
        if gamma > 0:
            mu, sd = _local_stats(torch, cur, radius)
            warped = torch.minimum(torch.maximum(warped, mu - gamma * sd), mu + gamma * sd)
        keep = valid[..., None] if cur.dim() == 3 else valid
        out[k] = torch.where(keep, warped, cur).cpu().numpy()
    return out, float(valid.float().mean())


def _local_stats(torch, a, r: int):
    """Mean and standard deviation over each pixel's (2r+1)^2 window (edges: the window inside the picture)."""
    x = a.permute(2, 0, 1)[None] if a.dim() == 3 else a[None, None]
    k = 2 * r + 1
    pool = torch.nn.functional.avg_pool2d
    ones = torch.ones_like(x[:, :1])
    n = pool(ones, k, stride=1, padding=r, count_include_pad=True)
    mu = pool(x, k, stride=1, padding=r, count_include_pad=True) / n
    m2 = pool(x * x, k, stride=1, padding=r, count_include_pad=True) / n
    sd = (m2 - mu * mu).clamp_min(0).sqrt()
    back = (lambda t: t[0].permute(1, 2, 0)) if a.dim() == 3 else (lambda t: t[0, 0])
    return back(mu), back(sd)
