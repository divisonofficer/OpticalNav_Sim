#!/usr/bin/env python3
"""Record a walk through a graph-less pack scene as an MP4: RGB, DoLP and AoLP of every frame, a map, the status.

    python3.10 tools/record_walk.py --pack packs/opticalnav-sim-v1 --scene SCENE --server URL \
        --project <robomituba>/out/opticalnav/opticalnav-sim-v1 [--spp 128] [--fps 15] [--speed 1.1] [--length 40] \
        [--mode polar|rgb] [--rr-depth N] [--denoise] [--plan-only] --out walk.mp4

The route is planned on the CPU against the scene itself (Mitsuba ``scalar_rgb``, no GPU), so glass, closed glass
doors, furniture and walls all block it: a floor grid of 0.2 m cells, a cell blocked when the floor is not
beneath it or a ray from it at four heights reaches a surface within the robot radius (0.3 m). From the first spawn
point the walk goes to the farthest reachable cell, then on to the farthest from there, until it is ``--length``
metres; the corners are cut by line of sight, rounded and sampled at a constant speed. The camera looks along the
path with a limited turn rate, at eye height, and every frame is rendered by the server (``--spp``, ``--mode``).
``--plan-only`` stops after the plan and writes the map. Needs ffmpeg.

Speed (PH56, 512 x 384, 138 frames, a 10 m walk): polar 128 spp 1.0 fps; with the viewer's options (``--rr-depth 2``,
the server's far-surface albedo on) polar 1.7 fps, ``--mode rgb`` 3.4 fps; rgb with ``--denoise`` at 64 / 32 / 16 spp
6.0 / 10.1 / 15.4 fps, at a relative MSE against an exact 2048 spp render of 0.033 / 0.046 / 0.078 (128 spp raw:
0.207). ``--mode rgb`` draws no DoLP / AoLP panels.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mitsuba as mi  # noqa: E402

from cpu_check import load_scene  # noqa: E402  (sets the scalar_rgb variant)
from opticalnav_sim import MatterSim, frames, stokes  # noqa: E402

CELL, RADIUS = 0.2, 0.3
HEIGHTS = (0.25, 0.6, 0.9, 1.3)
DIRS = [(math.cos(a), math.sin(a)) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
BG, PANEL, INK, MUTED, ACCENT = (15, 19, 21), (22, 28, 31), (228, 233, 235), (140, 153, 160), (63, 201, 212)


def font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf", size)
    except OSError:
        return ImageFont.load_default()


class Floor:
    """Free cells of a scene's floor, on a grid over Mitsuba's x and z (R2R y is -z)."""

    def __init__(self, scene, cell: float = CELL, radius: float = RADIUS):
        box = scene.bbox()
        self.cell, self.x0, self.z0 = cell, float(box.min.x), float(box.min.z)
        self.nx = int(math.ceil((float(box.max.x) - self.x0) / cell))
        self.nz = int(math.ceil((float(box.max.z) - self.z0) / cell))
        self.free = np.zeros((self.nz, self.nx), bool)
        t0 = time.perf_counter()
        for j in range(self.nz):
            for i in range(self.nx):
                x, z = self.world(i, j)
                self.free[j, i] = self._open(scene, x, z, radius)
        self.seconds = time.perf_counter() - t0

    def world(self, i: float, j: float) -> tuple[float, float]:
        return self.x0 + (i + 0.5) * self.cell, self.z0 + (j + 0.5) * self.cell

    def index(self, x: float, z: float) -> tuple[int, int]:
        return int((x - self.x0) / self.cell), int((z - self.z0) / self.cell)

    @staticmethod
    def _open(scene, x: float, z: float, radius: float) -> bool:
        down = scene.ray_intersect(mi.Ray3f(mi.Point3f(x, 1.6, z), mi.Vector3f(0, -1, 0)))
        if not down.is_valid() or float(down.t) > 2.2 or float(down.t) < 1.2:  # no floor, or a table top or a void
            return False
        floor = 1.6 - float(down.t)
        for h in HEIGHTS:
            for dx, dz in DIRS:
                ray = mi.Ray3f(mi.Point3f(x, floor + h, z), mi.Vector3f(dx, 0, dz))
                ray.maxt = radius
                if scene.ray_intersect(ray).is_valid():
                    return False
        return True

    def distances(self, start: tuple[int, int]):
        """Dijkstra over the 8-connected free cells: (distance map, parent map) from ``start``."""
        dist = np.full(self.free.shape, np.inf)
        parent = {}
        dist[start[1], start[0]] = 0.0
        heap = [(0.0, start)]
        while heap:
            d, (i, j) = heapq.heappop(heap)
            if d > dist[j, i]:
                continue
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    ni, nj = i + di, j + dj
                    if (di or dj) and 0 <= ni < self.nx and 0 <= nj < self.nz and self.free[nj, ni]:
                        nd = d + math.hypot(di, dj) * self.cell
                        if nd < dist[nj, ni]:
                            dist[nj, ni] = nd
                            parent[(ni, nj)] = (i, j)
                            heapq.heappush(heap, (nd, (ni, nj)))
        return dist, parent

    def clear_line(self, a, b) -> bool:
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) / self.cell * 2) + 1
        for k in range(n + 1):
            i, j = self.index(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)
            if not (0 <= i < self.nx and 0 <= j < self.nz and self.free[j, i]):
                return False
        return True


def largest_area(floor: Floor) -> None:
    """Keep only the largest connected free area: a spawn point can sit over a desk, on a small island among
    furniture, and a walk from there would stay in it. The rest stays blocked."""
    from scipy import ndimage

    labels, count = ndimage.label(floor.free, structure=np.ones((3, 3)))
    if count > 1:
        sizes = ndimage.sum(floor.free, labels, range(1, count + 1))
        floor.free = labels == (1 + int(np.argmax(sizes)))


def nearest_free(floor: Floor, x: float, z: float) -> tuple[int, int]:
    """The free cell closest to (x, z), however far."""
    js, is_ = np.nonzero(floor.free)
    i0, j0 = floor.index(x, z)
    k = int(np.argmin((is_ - i0) ** 2 + (js - j0) ** 2))
    return int(is_[k]), int(js[k])


def plan(floor: Floor, start_xz: tuple[float, float], length: float) -> list[tuple[float, float]]:
    """Waypoints in Mitsuba (x, z): the farthest cell from the start, then, while the walk is shorter than
    ``length`` m, the farthest cell from there that is at least 5 m from everywhere the walk has been, so it
    does not turn back. Each leg is straightened by line of sight on its own (a leg that came back near the
    start would be cut to nothing if the whole route were pulled tight at once)."""
    here = nearest_free(floor, *start_xz)
    visited = [floor.world(*here)]
    route = [floor.world(*here)]
    total = 0.0
    for _ in range(5):
        dist, parent = floor.distances(here)
        far = np.where(np.isfinite(dist), dist, -1.0)
        if len(visited) > 1 or total > 0:  # not back near where it has been
            ys, xs = np.mgrid[0:floor.nz, 0:floor.nx]
            wx, wz = floor.x0 + (xs + 0.5) * floor.cell, floor.z0 + (ys + 0.5) * floor.cell
            for vx, vz in visited:
                far = np.where((wx - vx) ** 2 + (wz - vz) ** 2 < 25.0, -1.0, far)
        j, i = np.unravel_index(int(np.argmax(far)), far.shape)
        if far[j, i] <= 1.0:
            break
        goal, leg, node = (int(i), int(j)), [], (int(i), int(j))
        while node != here:
            leg.append(node)
            node = parent[node]
        pts = [floor.world(*floor_cell) for floor_cell in [here] + leg[::-1]]
        k = 0
        while k < len(pts) - 1:  # string pulling within the leg
            n = len(pts) - 1
            while n > k + 1 and not floor.clear_line(pts[k], pts[n]):
                n -= 1
            route.append(pts[n])
            visited += pts[k:n + 1:3]
            k = n
        total += float(dist[j, i])
        here = goal
        if total >= length:
            break
    return route


def smooth(points: list[tuple[float, float]], step: float, floor: Floor) -> np.ndarray:
    """Round the corners (Chaikin) and sample every ``step`` m; the rounded path must stay on free cells, else the
    straight one is used."""
    p = np.array(points, float)
    q = p
    for _ in range(3):
        a, b = q[:-1], q[1:]
        q = np.concatenate([q[:1], np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], 1).reshape(-1, 2), q[-1:]])
    for cand in (q, p):
        seg = np.hypot(*np.diff(cand, axis=0).T)
        s = np.concatenate([[0], np.cumsum(seg)])
        t = np.arange(0, s[-1], step)
        xs, zs = np.interp(t, s, cand[:, 0]), np.interp(t, s, cand[:, 1])
        if all(floor.free[floor.index(x, z)[1], floor.index(x, z)[0]] for x, z in zip(xs, zs)) or cand is p:
            return np.stack([xs, zs], 1)


def headings(path: np.ndarray, max_turn_deg_per_step: float) -> np.ndarray:
    """The yaw at each sample: along the path 1.2 m ahead, with a limited turn rate (radians, Mitsuba x to z)."""
    ahead = 6
    yaw = []
    for k in range(len(path)):
        a, b = path[k], path[min(len(path) - 1, k + ahead)]
        yaw.append(math.atan2(b[0] - a[0], b[1] - a[1]) if np.hypot(*(b - a)) > 1e-6 else (yaw[-1] if yaw else 0.0))
    out = [yaw[0]]
    for y in yaw[1:]:
        d = (y - out[-1] + math.pi) % (2 * math.pi) - math.pi
        out.append(out[-1] + max(-math.radians(max_turn_deg_per_step), min(math.radians(max_turn_deg_per_step), d)))
    return np.array(out)


def map_image(floor: Floor, path: np.ndarray, size: tuple[int, int], upto: int | None = None, yaw: float | None = None):
    w, h = size
    scale = min((w - 16) / floor.nx, (h - 16) / floor.nz)
    img = Image.new("RGB", size, PANEL)
    arr = np.where(floor.free[..., None], np.array([46, 58, 64], np.uint8), np.array([86, 94, 98], np.uint8))
    tile = Image.fromarray(arr.astype(np.uint8)).resize((int(floor.nx * scale), int(floor.nz * scale)), Image.NEAREST)
    ox, oy = (w - tile.width) // 2, (h - tile.height) // 2
    img.paste(tile, (ox, oy))
    d = ImageDraw.Draw(img)

    def xy(p):
        return ox + (p[0] - floor.x0) / floor.cell * scale, oy + (p[1] - floor.z0) / floor.cell * scale

    d.line([xy(p) for p in path], fill=(70, 96, 110), width=1)
    if upto is not None and upto > 0:
        d.line([xy(p) for p in path[:upto + 1]], fill=ACCENT, width=3)
        x, y = xy(path[min(upto, len(path) - 1)])
        if yaw is not None:
            tip = (x + 11 * math.sin(yaw), y + 11 * math.cos(yaw))
            left = (x + 6 * math.sin(yaw + 2.5), y + 6 * math.cos(yaw + 2.5))
            right = (x + 6 * math.sin(yaw - 2.5), y + 6 * math.cos(yaw - 2.5))
            d.polygon([tip, left, right], fill=(240, 130, 80))
    return img


def blank_panel(size: tuple[int, int], text: str) -> Image.Image:
    img = Image.new("RGB", size, BG)
    ImageDraw.Draw(img).text((size[0] // 2 - 7 * len(text), size[1] // 2 - 10), text, fill=MUTED, font=font(20))
    return img


def panels(result: dict) -> tuple[Image.Image, Image.Image, Image.Image]:
    rgb = Image.fromarray(np.asarray(result["rgb"]))
    if "s1" not in result:   # --mode rgb: intensity alone
        return rgb, blank_panel(rgb.size, "polarization off"), blank_panel(rgb.size, "polarization off")
    s0, s1, s2 = (np.asarray(result[k], np.float32) for k in ("s0", "s1", "s2"))
    d = stokes.derived(s0, s1, s2)
    return (Image.fromarray(np.asarray(result["rgb"])), Image.fromarray(stokes.dolp_rgb(d["dolp"], 0.2)),
            Image.fromarray(stokes.aolp_rgb(d["aolp_deg"], d["dolp"], 0.2)))


def compose(frame: int, count: int, imgs, floor: Floor, path: np.ndarray, yaw: float, info: dict, fps: float) -> Image.Image:
    pw, ph = 480, 360
    canvas = Image.new("RGB", (pw * 3, ph * 2), BG)
    d = ImageDraw.Draw(canvas)
    for k, (img, title) in enumerate(zip(imgs, ("RGB", "DoLP  (0 - 0.2)", "AoLP  (hue 0 - 180 deg)"))):
        canvas.paste(img.resize((pw, ph), Image.LANCZOS), (k * pw, 0))
        d.rectangle([k * pw + 8, 8, k * pw + 8 + 14 * len(title) + 10, 34], fill=(0, 0, 0))
        d.text((k * pw + 14, 11), title, fill=INK, font=font(16, True))
    canvas.paste(map_image(floor, path, (pw, ph), frame, yaw), (0, ph))
    x = pw + 28
    d.text((x, ph + 22), info["title"], fill=INK, font=font(30, True))
    d.text((x, ph + 66), info["subtitle"], fill=MUTED, font=font(17))
    rows = [("walked", f"{frame / fps * info['speed']:.1f} m of {info['length']:.1f} m"),
            ("time", f"{frame / fps:4.1f} s"), ("render", info["render_line"]),
            ("scene", info["scene_line"]), ("dataset", info["dataset_line"])]
    for n, (k, v) in enumerate(rows):
        d.text((x, ph + 108 + n * 34), k, fill=MUTED, font=font(17))
        d.text((x + 110, ph + 108 + n * 34), v, fill=INK, font=font(17))
    bar_y = ph * 2 - 36
    d.rounded_rectangle([x, bar_y, x + 870, bar_y + 10], 5, fill=(40, 50, 56))
    d.rounded_rectangle([x, bar_y, x + max(10, 870 * frame / max(count - 1, 1)), bar_y + 10], 5, fill=ACCENT)
    return canvas


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True, type=Path)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--project", required=True, type=Path)
    ap.add_argument("--spp", type=int, default=128)
    ap.add_argument("--mode", choices=("polar", "rgb"), default="polar",
                    help="polar: RGB, DoLP and AoLP panels; rgb: intensity alone (about twice as fast)")
    ap.add_argument("--rr-depth", type=int, default=0,
                    help="Russian roulette from this depth (0: Mitsuba's 5; the viewer's 2 takes ~45%% off the GPU time)")
    ap.add_argument("--denoise", action="store_true", help="the OptiX denoiser on every frame (pair with a lower --spp)")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--speed", type=float, default=1.1, help="walking speed, m/s")
    ap.add_argument("--length", type=float, default=40.0, help="walk at least this far, m")
    ap.add_argument("--title", default=None)
    ap.add_argument("--dataset-line", default="OpticalNav: polarimetric RGB + NIR, Infinigen scenes")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    scene_dir = (args.pack / "scenes" / args.scene).resolve()
    meta = json.loads((scene_dir / "scene.json").read_text())
    mount, eye = meta["camera"]["mount"], float(meta["spawn"][0]["position"][2])
    scene = load_scene(scene_dir)
    floor = Floor(scene)
    largest_area(floor)
    sx, sy = meta["spawn"][0]["position"][:2]
    start = (float(sx), -float(sy))  # Mitsuba (x, z)
    waypoints = plan(floor, start, args.length)
    path = smooth(waypoints, args.speed / args.fps, floor)
    run = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    path = path[: int(np.searchsorted(run, args.length)) + 1]  # no longer than asked
    yaws = headings(path, 70.0 / args.fps)
    length = float(np.hypot(*np.diff(path, axis=0).T).sum())
    print(f"[walk] {args.scene}: floor {int(floor.free.sum()) * CELL * CELL:.0f} m2 free of "
          f"{floor.nx * floor.nz * CELL * CELL:.0f}, grid in {floor.seconds:.0f}s, {len(waypoints)} waypoints, "
          f"{length:.1f} m, {len(path)} frames", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    map_image(floor, path, (960, 720), len(path) - 1, float(yaws[-1])).save(args.out.with_suffix(".map.png"))
    if args.plan_only:
        return 0

    glass = sum(1 for _ in __import__("re").finditer(r'<bsdf type="(?:thin|rough)?dielectric"',
                                                       (scene_dir / "base.xml").read_text()))
    info = {"title": args.title or args.scene.replace("sim_v2a_", ""), "subtitle": "walking simulation, free camera 1.5 m",
            "speed": args.speed, "length": length, "spp": args.spp, "dataset_line": args.dataset_line,
            "render_line": f"{args.spp} spp, {'polarized' if args.mode == 'polar' else 'RGB'} path tracer"
                           + (", denoised" if args.denoise else "") + (f", RR from {args.rr_depth}" if args.rr_depth else ""),
            "scene_line": f"{floor.nx * floor.nz * CELL * CELL:.0f} m2 floor, {glass} glass surfaces"}
    sim = MatterSim.Simulator()
    sim.setDatasetPath(args.server)
    sim.setNavGraphPath(str(args.pack / "connectivity"))
    sim.setStokesDtype("float32")
    sim.setCameraResolution(512, 384)
    sim.setRenderSpp(args.spp)
    sim.setRenderMode(args.mode)
    if args.rr_depth:
        sim.setRussianRouletteDepth(args.rr_depth)
    sim.setDenoiser(args.denoise)
    sim.initialize()
    tmp = Path(tempfile.mkdtemp(prefix="walk_"))
    t0 = time.perf_counter()
    for k, ((x, z), yaw) in enumerate(zip(path, yaws)):
        heading = frames.wrap(math.pi - yaw)  # yaw_from_heading: yaw = pi - heading
        c2w = frames.camera_at_position((x, -z, eye), heading, 0.0, mount)
        result = sim.renderCamera(args.scene, c2w)
        compose(k, len(path), panels(result), floor, path, float(yaw), info, args.fps).save(tmp / f"{k:05d}.png")
        if k % 25 == 0:
            print(f"[walk] frame {k}/{len(path)}  {time.perf_counter() - t0:.0f}s", flush=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(tmp / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(args.out)], check=True)
    for f in tmp.glob("*.png"):
        f.unlink()
    tmp.rmdir()
    print(f"[walk] {args.out} ({args.out.stat().st_size / 1e6:.1f} MB, {len(path) / args.fps:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
