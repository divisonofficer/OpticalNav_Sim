"""The lights' light in a room, kept as a small table: where a driving camera's paths end after a few rough bounces.

Three quarters of a moving frame's path tracing goes into bounces four to ten, light so mixed that it hardly changes from one
half metre to the next. ``path_nocaustics`` (light_cache) ends a path at its third rough surface and reads there what this module
filled: the box around the lights in cells, six sides a cell (which way a surface faces), each the mean irradiance / pi of the
surfaces there in R, G, B and near-infrared. Held in GPU memory alone (about a megabyte), filled anew, from the same random
numbers, whenever the lights change. The camera's own flash moves with it and is not in the table."""
from __future__ import annotations

import time

import numpy as np

CELL_M = 0.5          # a cell's edge (more in a large scene: at most MAX_CELLS)
MAX_CELLS = 131072    # x 6 sides x 4 lanes x 4 bytes: 12.6 MB
PAD_M = (8.0, 3.0, 8.0)   # the box reaches this far beyond the lights (x, y up, z): a courtyard behind a window
RAYS = 300_000        # paths traced for the table's places
FIND = 5              # bounces from the lamps to find where one can stand
STAND_M = (0.3, 1.6)  # a camera's height over what it stands on; as much and a little more must be clear above it
FIRST, LAST = 1, 5    # the rough surfaces of a path that count (0: what the camera sees): those the renderer reads the table at
ENOUGH = 16           # samples that make a side known; fewer: filled from its neighbours
ROUNDS = 6            # how many cells away those may be


def box(lo, hi, scene_lo, scene_hi) -> tuple[np.ndarray, float, np.ndarray]:
    """(corner, cell, cells along x, y, z) of the table around the lights' box ``lo`` .. ``hi``, inside the scene's."""
    pad = np.array(PAD_M)
    lo = np.maximum(np.asarray(lo, np.float64) - pad, np.asarray(scene_lo, np.float64) - 0.1)
    hi = np.minimum(np.asarray(hi, np.float64) + pad, np.asarray(scene_hi, np.float64) + 0.1)
    ext, cell = np.maximum(hi - lo, 1e-3), CELL_M
    while np.prod(np.ceil(ext / cell)) > MAX_CELLS:
        cell *= 1.1
    return lo, float(cell), np.maximum(1, np.ceil(ext / cell)).astype(np.int64)


def spread(total: np.ndarray, weight: np.ndarray, count: np.ndarray, dims) -> np.ndarray:
    """(cells x 6 x 4) weighted means: the sums ``total`` over ``weight`` (both sides x 4), ``count`` samples a side. A side with fewer
    than ENOUGH takes in its neighbours' (the same side of the cells around it, growing), what none reaches the scene's mean."""
    nx, ny, nz = (int(v) for v in dims)
    # sums, weights and counts together: the last axis is 4 + 4 + 1
    s = np.concatenate([np.asarray(v, np.float32).reshape(nz, ny, nx, 6, -1) for v in (total, weight, count)], -1)
    whole = s.sum((0, 1, 2, 3))
    scene = whole[:4] / np.maximum(whole[4:8], 1e-12)
    for _ in range(ROUNDS):   # (cells in the air stay unmet: no path ends there)
        poor = s[..., 8:] < ENOUGH
        if not poor.any() or poor.all():
            break
        s2 = s.copy()
        for axis in range(3):
            for way in (1, -1):
                a, b = [slice(None)] * 5, [slice(None)] * 5
                a[axis], b[axis] = (slice(1, None), slice(None, -1)) if way == 1 else (slice(None, -1), slice(1, None))
                s2[tuple(a)] += s[tuple(b)]
        s = np.where(poor, s2, s)
    out = np.where(s[..., 4:8] > 1e-9, s[..., :4] / np.maximum(s[..., 4:8], 1e-12), scene)
    return out.reshape(-1, 6, 4).astype(np.float32)


class LightCache:
    """One scene's table: ``meta`` and ``tab`` are path_nocaustics' cache_meta and cache_tab."""

    def __init__(self, mi, scene, lo, hi, albedo, avoid=()):
        """``lo``, ``hi``: the lights' box. ``albedo``: path_nocaustics' albedo_tab. ``avoid``: shape id prefixes whose light and surfaces do not count (the flash, hidden panels)."""
        self.mi, self.scene, self.albedo, self.key, self.sums = mi, scene, albedo, None, None
        bb = scene.bbox()
        self.lo, self.cell, self.dims = box(lo, hi, np.array(bb.min).ravel(), np.array(bb.max).ravel())
        self.sides = int(np.prod(self.dims)) * 6
        self.meta = mi.Float(np.array([*self.lo, self.cell, *self.dims], np.float32))
        self.tab = mi.Float(np.zeros(self.sides * 4, np.float32))
        self.seeds = self._seeds(avoid)

    def _seeds(self, avoid, each: int = 64) -> np.ndarray:
        """Points on the scene's lamps (a walk from there stays where light goes, not inside walls)."""
        mi, rng, out = self.mi, np.random.default_rng(5), []
        for s in self.scene.shapes():
            if s.emitter() is None or any(s.id().startswith(a) for a in avoid):
                continue
            b = s.bbox()
            size = np.array(b.max).ravel() - np.array(b.min).ravel()
            if not np.all(np.isfinite(size)) or np.linalg.norm(size) > 20.0:   # a sky dome
                continue
            ps = s.sample_position(0.0, mi.Point2f(rng.random((2, each)).astype(np.float32)))
            p, n = np.array(ps.p).reshape(3, -1), np.array(ps.n).reshape(3, -1)
            out.append((p + 0.01 * n).T)
        if not out:   # daylight alone: anywhere in the box
            return (self.lo + rng.random((4096, 3)) * self.dims * self.cell).astype(np.float32)
        return np.concatenate(out).astype(np.float32)

    def _step(self, ray, on, sampler):
        """One bounce of a walk: (surface, on, rough: it scatters, its facing side's normal, the next ray: off a rough surface
        anywhere, straight through glass and cut-outs)."""
        import drjit as dr
        mi = self.mi
        si = self.scene.ray_intersect(ray, on)
        on = on & si.is_valid()
        flags = si.bsdf().flags()
        rough = on & mi.has_flag(flags, mi.BSDFFlags.Smooth) & ~mi.has_flag(flags, mi.BSDFFlags.DeltaTransmission) \
            & ~mi.has_flag(flags, mi.BSDFFlags.Null)
        facing = dr.mulsign(mi.Float(1), si.wi.z)
        away = mi.warp.square_to_cosine_hemisphere(sampler.next_2d())
        away.z *= facing
        return si, on, rough, si.sh_frame.n * facing, si.spawn_ray(dr.select(rough, si.to_world(away), ray.d))

    def _cameras(self):
        """Points where a camera could stand: over a surface that light from the lamps reaches, faces up and has a person's height clear."""
        import drjit as dr
        mi = self.mi
        sampler = mi.load_dict({"type": "independent"})
        sampler.seed(1000, RAYS)
        seeds = mi.Float(self.seeds.ravel())
        i = mi.UInt32(sampler.next_1d() * len(self.seeds))
        o = mi.Point3f(*[dr.gather(mi.Float, seeds, i * 3 + a) for a in range(3)])
        ray, on, out = mi.Ray3f(o, mi.warp.square_to_uniform_sphere(sampler.next_2d())), mi.Bool(True), []
        for _ in range(FIND):
            si, on, rough, n, ray = self._step(ray, on, sampler)
            high = dr.lerp(STAND_M[0], STAND_M[1], sampler.next_1d())
            up = mi.Ray3f(si.p + mi.Vector3f(0, 0.02, 0), mi.Vector3f(0, 1, 0))
            up.maxt = mi.Float(STAND_M[1] + 0.2)
            stands = rough & (n.y > 0.8)
            stands &= ~self.scene.ray_test(up, stands)
            eye = si.p + mi.Vector3f(0, 1, 0) * high
            dr.eval(ray, on, stands, eye)
            at = dr.compress(stands)
            if not dr.width(at):
                continue
            out.append(np.stack([np.array(dr.gather(mi.Float, v, at)) for v in (eye.x, eye.y, eye.z)]))
        return np.concatenate(out, 1).T.astype(np.float32) if out else np.zeros((0, 3), np.float32)

    def _places(self):
        """The surfaces the table is averaged over, once per scene: those where paths from cameras all over the scene are at their second to
        fifth rough surface, each with the share of its light such a path takes to the camera (the albedos up to it, a lane each). Rays
        that see each from 2 cm away (origin, direction), its side of the table and its weights: 44 bytes a place, on the GPU."""
        import drjit as dr
        mi = self.mi
        eyes = self._cameras()
        if len(eyes) < 100:
            eyes = self.seeds
        lo, dims = mi.Vector3f(*[float(v) for v in self.lo]), [int(v) for v in self.dims]
        sampler = mi.load_dict({"type": "independent"})
        sampler.seed(1001, RAYS)
        flat = mi.Float(eyes.ravel())
        i = mi.UInt32(sampler.next_1d() * len(eyes))
        o = mi.Point3f(*[dr.gather(mi.Float, flat, i * 3 + a) for a in range(3)])
        ray, on = mi.Ray3f(o, mi.warp.square_to_uniform_sphere(sampler.next_2d())), mi.Bool(True)
        carried, met, out = [mi.Float(1) for _ in range(4)], mi.UInt32(0), []
        for _ in range(LAST + 5):   # (glass on the way takes steps of its own)
            si, on, rough, n, after = self._step(ray, on, sampler)
            shape = dr.reinterpret_array(mi.UInt32, si.shape)
            known = rough & (shape * 4 + 3 < dr.width(self.albedo))
            for lane in range(4):
                carried[lane] = dr.select(rough, carried[lane] * dr.select(known, dr.gather(mi.Float, self.albedo, shape * 4 + lane, known), 0.5), carried[lane])
            q = (si.p + n * (0.5 * self.cell) - lo) / self.cell
            inside = rough & (met >= FIRST) & (met < LAST) & dr.all((q >= 0) & (q < mi.Vector3f(*dims)))
            c, a = mi.Vector3u(dr.maximum(q, 0)), dr.abs(n)
            axis = dr.select((a.x >= a.y) & (a.x >= a.z), mi.UInt32(0), dr.select(a.y >= a.z, mi.UInt32(1), mi.UInt32(2)))
            along = dr.select(axis == 0, n.x, dr.select(axis == 1, n.y, n.z))
            side = ((c.z * dims[1] + c.y) * dims[0] + c.x) * 6 + axis * 2 + dr.select(along < 0, mi.UInt32(1), mi.UInt32(0))
            start = si.p - ray.d * dr.minimum(0.02, 0.5 * si.t)
            keep = [start.x, start.y, start.z, ray.d.x, ray.d.y, ray.d.z, *carried]
            met = met + dr.select(rough, mi.UInt32(1), mi.UInt32(0))
            ray, on = after, on & (met < LAST)
            dr.eval(keep, side, inside, ray, on, met)
            at = dr.compress(inside)
            if not dr.width(at):
                continue
            out.append(([dr.gather(mi.Float, v, at) for v in keep], dr.gather(mi.UInt32, side, at)))
        rays = [dr.concat([k[j] for k, _ in out]) for j in range(10)]
        side = dr.concat([s for _, s in out])
        dr.eval(rays, side)
        dr.make_opaque(rays, side)
        return rays[:6], rays[6:], side

    def _sums(self, scene, integrator, rays, weights, side, seed):
        """One pass over the places: (weighted light, weights) by side and lane, and samples by side."""
        import drjit as dr
        mi = self.mi
        total, weight, count = (dr.zeros(mi.Float, self.sides * w) for w in (4, 4, 1))
        sampler = mi.load_dict({"type": "independent"})
        sampler.seed(seed, dr.width(side))
        ray = mi.RayDifferential3f(mi.Point3f(*rays[:3]), mi.Vector3f(*rays[3:]))
        spec, valid, _ = integrator.sample(scene, sampler, ray, None, True)
        light = mi.unpolarized_spectrum(spec) if mi.is_polarized else spec
        for lane in range(4):
            v = light[min(lane, len(light) - 1)]
            dr.scatter_reduce(dr.ReduceOp.Add, total, dr.select(dr.isfinite(v), v, 0) * weights[lane], side * 4 + lane, valid)
            dr.scatter_reduce(dr.ReduceOp.Add, weight, weights[lane], side * 4 + lane, valid)
        dr.scatter_reduce(dr.ReduceOp.Add, count, mi.Float(1), side, valid)
        return total, weight, count

    def fill(self, integrator, passes: int = 2) -> float:
        """The table for the lights as the scene has them now, by ``integrator`` (path_nocaustics with cache_fill). Seconds."""
        import drjit as dr
        mi, t = self.mi, time.monotonic()
        if getattr(self, "places", None) is None:
            self.places = self._places()
            print(f"[light cache] {dr.width(self.places[2])} places in {time.monotonic() - t:.1f} s", flush=True)
        rays, weights, side = self.places
        if self.sums is None:   # recorded once: tracing the scene's materials takes 7 s, a replay a tenth of a second
            self.sums = dr.freeze(self._sums)
        total = weight = count = 0.0
        for k in range(passes):
            for v in (one := self.sums(self.scene, integrator, rays, weights, side, dr.opaque(mi.UInt32, 2000 + k))):
                dr.schedule(v)
            total, weight, count = total + np.array(one[0], np.float64), weight + np.array(one[1], np.float64), count + np.array(one[2], np.float64)
        self.tab = mi.Float(spread(total, weight, count, self.dims).ravel())
        self.known = float((count.reshape(-1, 6) >= ENOUGH).any(1).mean())
        self.samples = int(count.sum())
        return time.monotonic() - t
