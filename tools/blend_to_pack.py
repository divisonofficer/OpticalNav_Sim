#!/usr/bin/env python3
"""Convert a scene's .blend straight into a pack scene for the Mitsuba render server.

    python3 tools/blend_to_pack.py --pack packs/opticalnav-sim-v1 --scene sim_v2a_REF_PH19 [--scene-id sim_v3_REF_PH19]
                                   [--blend FILE] [--origin-offset OX OY OZ] [--max-texture 4096]

robomituba's importer (Blender bake per object -> authoring map -> stage -> build_pack -> compact) takes hours on a large
scene (its own log comment: 976 objects in 13.6 h) because it bakes every object's albedo, coverage, normal, roughness and
metallic maps through Cycles. This converter reads the .blend's node graphs instead, in one Blender process:

* meshes: each object's evaluated, triangulated mesh, split by material slot, into the Mitsuba world
  (``Mitsuba = (bx + ox, bz + oz, oy - by)``, see opticalnav_sim/cycles_backend.py), welded, as binary PLY with normals and UVs;
* materials: a Principled BSDF becomes ``pplastic`` (dielectric base; alpha = roughness squared, written here, so the
  server's ``--alpha-power`` does not apply to these scenes), ``roughconductor`` (metallic: eta and k from the base colour,
  Gulbrandsen), ``blendbsdf`` between the two for a metallic map or a middle value, ``dielectric`` / ``roughdielectric``
  (transmission), under ``normalmap`` (the author's own normal image), ``mask`` (alpha) and ``twosided``. Colour, roughness and
  metallic that are a constant or an image (through a Mapping node and a channel split) are written as constants or
  bitmaps with the image's own bytes; what is not (a composite with noise: dirt, scuffs) is counted in the report and
  falls back to its image;
* Emission shaders and Principled emission become area emitters on their shapes; Blender lights become the same boxes
  with ``metadata.light`` the importer wrote, so the server's lamp and Blender-power logic reads them as before.

The scene goes to ``<pack>/scenes/<scene-id>/``: ``base.xml``, ``assets/``, ``scene.json`` (the template scene's, with the
new ids and ``variants.base.protocol = "blend_direct_v1"``) and the ``.blend`` itself (``blend/scene.blend``, packed). Run from
the repo; Blender starts like the render server starts it (OPTICALNAV_BLENDER, the WSL driver dirs).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INSIDE = os.environ.get("OPTICALNAV_B2M_INSIDE") == "1"  # set for the Blender process this script starts
IMPORTS = Path("/jarvis/project/robomituba/out/infinigen_imports")
ALPHA_MIN = 0.01  # a roughness under 0.1 (a puddle's 0.02: alpha 0.0004) is a near-delta lobe the path tracer cannot sample: black patches
IMPORTER_WATTS = 0.025  # the importer's light boxes glow at (1 + 0.025 W) x colour (server.IMPORTER_WATTS)


# ---------------------------------------------------------------- inside Blender
def write_asset(path: Path, data: bytes) -> None:
    """Write a content-addressed asset (its name is a hash of ``data``) so that the name only ever holds all of ``data``: the bytes go
    to a file of the process's own and are renamed over the name. A conversion killed mid-write (the OOM killer, a full disk) used to
    leave a half-written ``mesh_<hash>.ply`` under its final name, and the next run skipped it for existing; the server then failed
    on "incompatible contents -- is this a triangle mesh?" (BUNDANG11_07)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def run_inside(cfg: dict) -> None:
    import bpy
    import numpy as np

    t_start = time.perf_counter()
    out = Path(cfg["out"])
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    report = {"objects": 0, "shapes": 0, "triangles": 0, "materials": {}, "warnings": [], "lights": 0}
    bpy.ops.wm.open_mainfile(filepath=cfg["blend"])
    if cfg.get("origin"):   # a working copy (blend_paths): its relative and moved files read from where the original's are
        bp = __import__("importlib.util").util
        spec = bp.spec_from_file_location("opticalnav_blend_paths", str(REPO / "opticalnav_sim" / "blend_paths.py"))
        paths = bp.module_from_spec(spec)
        spec.loader.exec_module(paths)
        moved = json.loads(Path(cfg["moves"]).read_text()) if cfg.get("moves") else {}
        report["paths"] = paths.fix_paths(bpy, cfg["origin"], moved)
        print(f"[blend] file paths from {cfg['origin']}: {report['paths']}", flush=True)
    scene = bpy.context.scene
    if cfg["origin_offset"] is None:
        # no importer offset: the plan frame starts 5 m outside the place itself (its cameras and lamps), not the whole
        # bounding box. Mitsuba lifts a ray off a surface by (1 + largest |coordinate|) x 8.9e-5: with horizon scenery
        # pushing the rooms to z = 400 m that was 3.6 cm, so a ray entering a 2 cm pane skipped its far side and stayed
        # bent inside the glass (PH75's garden: warped and dark); at 10 km (floorO4) it was 0.9 m. Far scenery may go negative.
        from mathutils import Vector
        lo_all, hi_all = np.full(3, np.inf), np.full(3, -np.inf)
        for o in scene.objects:
            if o.type == "MESH" and not o.hide_render:
                corners = np.array([np.array(o.matrix_world @ Vector(c)) for c in o.bound_box])
                lo_all, hi_all = np.minimum(lo_all, corners.min(0)), np.maximum(hi_all, corners.max(0))
        core = [np.array(o.matrix_world)[:3, 3] for o in scene.objects
                if o.type == "CAMERA" or (o.type == "LIGHT" and o.data.type != "SUN" and not o.hide_render)]
        if core:
            core = np.array(core)
            core = core[np.linalg.norm(core - np.median(core, axis=0), axis=1) < 80.0]  # not an aerial camera or a far lamp
        if len(core):
            lo_c = np.maximum(lo_all, core.min(0) - [5.0, 5.0, 10.0])
            hi_c = np.minimum(hi_all, core.max(0) + 5.0)
        else:
            lo_c, hi_c = lo_all, hi_all
        cfg["origin_offset"] = [round(float(-lo_c[0]), 3), round(float(hi_c[1]), 3), round(float(-lo_c[2]), 3)]
    ox, oy, oz = cfg["origin_offset"]
    report["origin_offset"] = cfg["origin_offset"]
    # the author's colour management (AgX, Filmic, Standard ...): a comparison with the scene's own renders tone-maps by it
    vs_ = scene.view_settings
    report["view"] = {"view_transform": vs_.view_transform, "look": vs_.look, "exposure": round(float(vs_.exposure), 4),
                      "gamma": round(float(vs_.gamma), 4), "display": scene.display_settings.display_device}
    L = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])  # Blender -> Mitsuba, rotation part
    T = np.array([ox, oz, oy])
    report["cameras"] = []
    for o in scene.objects:  # the authors' viewpoints: spawn poses (R2R frame: x, -y_plan; heading = 180 - yaw, yaw looks along (sin, cos) of plan (x, y))
        if o.type == "CAMERA":
            wm = np.array(o.matrix_world)
            fwd = -wm[:3, 2]
            yaw = math.degrees(math.atan2(fwd[0], -fwd[1]))
            # the camera itself too (Mitsuba's frame, p = L b + T; both look along -z with y up): to render what the author saw
            c2w = np.eye(4)
            c2w[:3, :3], c2w[:3, 3] = L @ wm[:3, :3], L @ wm[:3, 3] + T
            cd = o.data
            rx, ry = scene.render.resolution_x, scene.render.resolution_y
            horizontal = cd.sensor_fit == "HORIZONTAL" or (cd.sensor_fit == "AUTO" and rx >= ry)
            hfov = math.degrees(cd.angle_x if horizontal else 2 * math.atan(math.tan(cd.angle_y / 2) * rx / max(ry, 1)))
            report["cameras"].append({"name": o.name, "position": [round(float(wm[0, 3] + ox), 3), round(float(wm[1, 3] - oy), 3), round(float(wm[2, 3] + oz), 3)],
                                      "heading_deg": round((180.0 - yaw) % 360.0, 1),
                                      "camera_to_world": [[round(float(v), 6) for v in row] for row in c2w],
                                      "hfov_deg": round(float(hfov), 3), "resolution": [int(rx), int(ry)],
                                      "perspective": cd.type == "PERSP",
                                      # lens shift (fractions of the larger image side): an off-centre crop of a wider view
                                      "shift": [round(float(cd.shift_x), 5), round(float(cd.shift_y), 5)]})
    dg = bpy.context.evaluated_depsgraph_get()

    def progress(frac: float, stage: str) -> None:
        print(f"[progress] {frac:.3f} {stage}", flush=True)  # the driver forwards these lines (the render server's status, the viewer's bar)

    progress(0.04, ".blend 읽는 중")
    if os.environ.get("OPTICALNAV_B2M_TRACE"):   # where the converter is, every N seconds (a stuck or growing run: py-spy cannot attach here)
        import faulthandler
        secs_, _, path_ = os.environ["OPTICALNAV_B2M_TRACE"].partition(":")   # "SECONDS:FILE" (the driver forwards only some of the output lines)
        faulthandler.dump_traceback_later(float(secs_), repeat=True, file=open(path_ or "/tmp/b2m_trace.txt", "w"))

    def warn(msg: str) -> None:
        if msg not in report["warnings"]:
            report["warnings"].append(msg)

    def san(name: str) -> str:
        return re.sub(r"[^0-9A-Za-z._:-]+", "_", str(name)).strip("_") or "x"

    def f(v, n=6) -> str:
        return f"{float(v):.{n}f}"

    def rgb(v) -> str:
        return " ".join(f"{max(float(c), 0.0):.5f}" for c in list(v)[:3])

    # ------------------------------------------------ textures
    saved: dict[str, str] = {}

    def image_file(img) -> str | None:
        """The image's own bytes (packed data or the file on disk) as assets/tex_<hash>.<ext>; None if there are none."""
        key = img.name
        if key in saved:
            return saved[key]
        data = None
        if img.packed_file is not None:
            data = bytes(img.packed_file.data)
            ext = Path(img.filepath or "x.png").suffix.lower() or ".png"
        else:
            p = Path(bpy.path.abspath(img.filepath))
            if p.is_file():
                data, ext = p.read_bytes(), p.suffix.lower()
        if data is None:
            warn(f"image {img.name}: no data")
            saved[key] = None
            return None
        if ext not in (".png", ".jpg", ".jpeg", ".exr", ".bmp", ".tga"):
            ext = ".png"
        name = f"tex_{hashlib.sha1(data).hexdigest()[:20]}{ext}"
        if not (assets / name).exists() or (assets / name).stat().st_size != len(data):
            write_asset(assets / name, data)  # the driver shrinks what is over --max-texture
        saved[key] = f"assets/{name}"
        return saved[key]

    # ------------------------------------------------ node graph evaluation
    # A socket is evaluated to a constant or to an image-sized array (an Image Texture seen through Mapping, colour ops, Mix,
    # Math ...), so a composite the importer had to bake through Cycles is computed here from the image's own pixels. A noise
    # texture counts as its mean (0.5): the dirt's average tone stays, its grain does not.
    class V:
        __slots__ = ("c", "a", "uv", "coord", "src", "proj")

        def __init__(self, c=None, a=None, uv=None, coord="UV", src=None, proj=None):
            # src: the Image of an untouched colour read; proj: for Object / Generated coordinates, how the image is projected
            self.c, self.a, self.uv, self.coord, self.src, self.proj = c, a, uv, coord, src, proj

    IDENT = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
    px_cache: "collections.OrderedDict[str, np.ndarray]" = collections.OrderedDict()
    # the decoded images kept for value_of (float32 RGBA: 268 MB a 4K image), least recently used dropped past this budget,
    # and Blender's own copy freed once read (PH55 and PH04_V2 took the converter past 20 GB)
    PX_BUDGET = float(os.environ.get("OPTICALNAV_B2M_IMAGE_CACHE_GB", "3")) * 1e9
    # (image array, hue, saturation, value, factor) -> (the array, the HSV node's result), the least recently used dropped past a byte
    # budget. It was unbounded: GYEONGGI14_01's 316 different 2K results (67 MB each, 619 HUE_SAT nodes) took the converter past
    # 22 GB and the OOM killer, and every entry held its input array, which kept the images px_cache had let go.
    hsv_cache: "collections.OrderedDict[tuple, tuple]" = collections.OrderedDict()
    HSV_BUDGET = float(os.environ.get("OPTICALNAV_B2M_HSV_CACHE_GB", "1")) * 1e9

    def hsv_put(ck_, x_, out_):
        hsv_cache[ck_] = (x_, out_)
        hsv_cache.move_to_end(ck_)
        held_ = sum(a_.nbytes + b_.nbytes for a_, b_ in hsv_cache.values())
        while len(hsv_cache) > 1 and held_ > HSV_BUDGET:
            a_, b_ = hsv_cache.popitem(last=False)[1]
            held_ -= a_.nbytes + b_.nbytes

    def skip_reroute(sock):
        while sock.is_linked and sock.links[0].from_node.type == "REROUTE":
            sock = sock.links[0].from_node.inputs[0]
        return sock

    def srgb_to_linear(x):
        return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

    def linear_to_srgb(x):
        x = np.clip(x, 0, 1)
        return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)

    def image_array(img) -> "np.ndarray":
        """(h, w, 4) float32, linear for colour images (sRGB decoded here: pixels returns the stored values), raw otherwise."""
        key = img.name
        if key not in px_cache:
            w, h = img.size
            a = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(a)
            a = a.reshape(h, w, 4)[::-1].copy()
            if img.colorspace_settings.name.startswith("sRGB"):
                a[..., :3] = srgb_to_linear(a[..., :3])
            try:
                img.buffers_free()   # Blender's decoded copy: read again from the file if asked for once more
            except Exception:   # noqa: BLE001 - a packed or generated image may not let go
                pass
            px_cache[key] = a
            while len(px_cache) > 1 and sum(v.nbytes for v in px_cache.values()) > PX_BUDGET:
                px_cache.popitem(last=False)
        px_cache.move_to_end(key)
        return px_cache[key]

    def relative_flat(p0: dict, p1: dict) -> list | None:
        """The 2D uv matrix taking the uv a mesh was written with (projection ``p0``: FLAT, its x, y) to the uv of projection
        ``p1`` of the same coordinates: an image looked up through another Mapping (PH75's ground: grass, dirt and gravel at
        5 m, 9 m and 30 m tiles, all by world position). None unless both are FLAT and their x, y need no z."""
        if p0.get("projection") != "FLAT" or p1.get("projection") != "FLAT" or p0.get("coord") != p1.get("coord"):
            return None
        M0, M1 = np.array(p0["M"], float).reshape(3, 3)[:2], np.array(p1["M"], float).reshape(3, 3)[:2]
        if np.abs(M0[:, 2]).max() > 1e-9 or np.abs(M1[:, 2]).max() > 1e-9 or abs(np.linalg.det(M0[:, :2])) < 1e-12:
            return None
        A = M1[:, :2] @ np.linalg.inv(M0[:, :2])
        b = np.array(p1["loc"], float)[:2] - A @ np.array(p0["loc"], float)[:2]
        return [A[0, 0], A[0, 1], b[0], A[1, 0], A[1, 1], b[1], 0.0, 0.0, 1.0]

    def coords_of(node) -> tuple[list, str, dict | None] | None:
        """(2D uv matrix, coordinate source UV | OBJECT | GENERATED, projection) an Image Texture's Vector input amounts to; None if
        it is something a mesh cannot carry (camera, window, normal ...). For Object / Generated coordinates the Mapping node is
        a 3D transform applied to the coordinate before the image's projection (FLAT: x, y; BOX: the axis pair of the face's
        dominant normal axis), so it is returned as ``proj`` and the uv matrix is the identity."""
        sock = skip_reroute(node.inputs["Vector"])
        if not sock.is_linked:
            return IDENT, "UV", None
        src = sock.links[0].from_node
        mapping = None
        if src.type == "MAPPING":
            if any(src.inputs[n].is_linked for n in ("Location", "Rotation", "Scale")) or src.vector_type not in ("POINT", "TEXTURE"):
                return None
            mapping = src
            sock = skip_reroute(src.inputs["Vector"])
            if not sock.is_linked:
                src, name = None, "UV"
            else:
                src, name = sock.links[0].from_node, sock.links[0].from_socket.name
        else:
            name = sock.links[0].from_socket.name
        if src is not None and src.type == "UVMAP":  # the UV Map node: the mesh's uv (a named map: the active one is used)
            src, name = None, "UV"
        if src is not None and src.type == "NEW_GEOMETRY" and name == "Position":  # the Geometry node's Position: world space
            coord = "WORLD"
        elif src is not None and not (src.type == "TEX_COORD" and name in ("UV", "Object", "Generated")):
            return None
        else:
            coord = name.upper() if src is not None else "UV"
        if coord == "UV":
            if mapping is None:
                return IDENT, "UV", None
            loc, rot, sc = (np.array(mapping.inputs[n].default_value, dtype=float) for n in ("Location", "Rotation", "Scale"))
            c, s = math.cos(rot[2]), math.sin(rot[2])
            return [sc[0] * c, -sc[1] * s, loc[0], sc[0] * s, sc[1] * c, loc[1], 0, 0, 1.0], "UV", None
        M, loc = np.eye(3), np.zeros(3)
        if mapping is not None:
            lo, ro, so = (np.array(mapping.inputs[n].default_value, dtype=float) for n in ("Location", "Rotation", "Scale"))
            cx, cy, cz = np.cos(ro)
            sx, sy, sz = np.sin(ro)
            R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ \
                np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
            if mapping.vector_type == "POINT":  # vec' = R (S vec) + loc
                M, loc = R @ np.diag(so), lo
            else:  # TEXTURE: the inverse
                M = np.diag(1 / so) @ R.T
                loc = -M @ lo
        return IDENT, coord, {"coord": coord, "M": M.ravel().tolist(), "loc": loc.tolist(), "projection": node.projection}

    def const(v) -> V:
        a = np.array(v if hasattr(v, "__len__") else [v] * 3, dtype=np.float32)[:3]
        return V(c=a)

    def lerp(fac, a, b):
        return a + (b - a) * fac

    def blend(kind: str, a, b):
        if kind == "MULTIPLY":
            return a * b
        if kind == "ADD":
            return a + b
        if kind == "SUBTRACT":
            return a - b
        if kind == "SCREEN":
            return 1 - (1 - a) * (1 - b)
        if kind == "DARKEN":
            return np.minimum(a, b)
        if kind == "LIGHTEN":
            return np.maximum(a, b)
        if kind == "DIVIDE":
            return a / np.maximum(b, 1e-6)
        if kind == "OVERLAY":
            return np.where(a < 0.5, 2 * a * b, 1 - 2 * (1 - a) * (1 - b))
        if kind == "DIFFERENCE":
            return np.abs(a - b)
        return b  # MIX

    def fit(a: "np.ndarray", shape: tuple) -> "np.ndarray":
        """``a`` (h, w, c) resampled (nearest) to ``shape`` (H, W): two images of different sizes meeting in one node."""
        h, w = a.shape[:2]
        if (h, w) == tuple(shape[:2]):   # the same size: as it is (resampling it was a full copy, 0.15 s a 2K image)
            return a
        return a[(np.arange(shape[0]) * h // shape[0])][:, (np.arange(shape[1]) * w // shape[1])]

    def combine(f, *vs: "V") -> V:
        """f applied to the constants / arrays of vs (the biggest array's mapping is kept; smaller ones are resampled to it)."""
        arrs = [v for v in vs if v.a is not None]
        arr = max(arrs, key=lambda v: v.a.shape[0] * v.a.shape[1]) if arrs else None
        vals = [(fit(v.a, arr.a.shape[:2]) if v.a is not None else v.c) for v in vs]
        out = f(*vals)
        if arr is None:
            return V(c=np.asarray(out, dtype=np.float32))
        return V(a=np.asarray(out, dtype=np.float32), uv=arr.uv, coord=arr.coord, proj=arr.proj)

    # a colour attribute (vertex colours: leaves coloured per leaf, baked occlusion) is read as its mean over the objects that use the material:
    # Mitsuba would need a per-vertex texture, and a constant keeps the material's tone (PH37's leaves were white with the attribute as 1.0)
    cur_mat: list = [None]
    no_program: set = set()   # materials over the scene's program budget: their sockets as value_of's means (program_budget)
    mat_users: dict = collections.defaultdict(list)
    for ob_ in bpy.data.objects:
        if ob_.type == "MESH":
            for s_ in ob_.material_slots:
                if s_.material is not None:
                    mat_users[s_.material.name].append(ob_)
    attr_cache: dict = {}

    def attr_mean(m, name: str):
        key = (m.name if m else None, name)
        if key not in attr_cache:
            acc, cnt = np.zeros(3), 0
            for ob_ in mat_users.get(m.name, []) if m else []:
                ca = ob_.data.color_attributes.get(name) if name else None
                if ca is not None and len(ca.data):
                    arr = np.empty(len(ca.data) * 4, np.float32)
                    ca.data.foreach_get("color", arr)
                    arr = arr.reshape(-1, 4)[:, :3]
                    acc, cnt = acc + arr.sum(0), cnt + len(arr)
            attr_cache[key] = acc / cnt if cnt else None
        return attr_cache[key]

    approx_nodes: set = set()   # node types value_of stood in for (reported per material)
    group_ctx: list = []  # the Group nodes being looked into, innermost last: a Group Input socket is the outer node's input of that name

    def group_shader(g):
        """The shader node feeding a Group node's output inside its node tree: its socket named Shader, else its first
        linked shader socket (Infinigen names them "surface" or "BSDF": all of its shader_* materials were the grey default)."""
        outs = [n for n in g.node_tree.nodes if n.type == "GROUP_OUTPUT" and n.is_active_output] or \
            [n for n in g.node_tree.nodes if n.type == "GROUP_OUTPUT"]
        for want in (lambda i: i.name == "Shader", lambda i: i.type == "SHADER"):
            for o_ in outs:
                for i in o_.inputs:
                    s = skip_reroute(i)
                    if want(i) and s.is_linked:
                        return s.links[0].from_node
        return None

    def rgb_to_hsv(x) -> "np.ndarray":
        """(..., 3) RGB as hue (0..1), saturation, value (Cycles' rgb_to_hsv)."""
        x = np.asarray(x, np.float32)[..., :3]
        mx, mn = x.max(-1), x.min(-1)
        d = mx - mn
        dd = np.maximum(d, 1e-12)
        r, g, b = x[..., 0], x[..., 1], x[..., 2]
        h = np.where(d == 0, 0.0, np.where(mx == r, ((g - b) / dd) % 6, np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4))) / 6
        return np.stack([h, np.where(mx == 0, 0.0, d / np.maximum(mx, 1e-12)), mx], axis=-1).astype(np.float32)

    def hsv_to_rgb(x) -> "np.ndarray":
        x = np.asarray(x, np.float32)
        h, s, v = x[..., 0], x[..., 1], x[..., 2]
        k = lambda nn: (nn + h * 6) % 6
        fn = lambda nn: v - v * s * np.clip(np.minimum(k(nn), 4 - k(nn)), 0, 1)
        return np.stack([fn(5), fn(3), fn(1)], axis=-1).astype(np.float32)

    def curve_table(n, size: int = 256) -> tuple[float, float, list[float]]:
        """A Float Curve node as a table over its x range (x0, x1, values): outside the range the end values hold."""
        mp = n.mapping
        mp.initialize()
        x0, x1 = (float(mp.clip_min_x), float(mp.clip_max_x)) if mp.use_clip else (0.0, 1.0)
        return x0, x1, [float(mp.evaluate(mp.curves[0], x0 + (x1 - x0) * i / (size - 1))) for i in range(size)]

    # nodes whose output is a constant when every input is (no coordinate, texture or attribute among them)
    CONST_NODES = ("RGB", "VALUE", "MATH", "MIX", "MIX_RGB", "SEPHSV", "COMBHSV", "SEPARATE_COLOR", "COMBINE_COLOR", "SEPRGB", "COMBRGB",
                   "SEPARATE_RGB", "COMBINE_RGB", "HUE_SAT", "MAP_RANGE", "CLAMP", "INVERT", "BRIGHTCONTRAST", "RGBTOBW", "CURVE_FLOAT",
                   "VALTORGB")

    def pure_const(sock, depth: int = 0) -> bool:
        sock = skip_reroute(sock)
        if not sock.is_linked:
            return True
        n = sock.links[0].from_node
        return depth < 24 and n.type in CONST_NODES and all(pure_const(i, depth + 1) for i in n.inputs if i.enabled)

    def value_of(sock, depth: int = 0) -> V | None:
        sock = skip_reroute(sock)
        if not sock.is_linked:
            dv = getattr(sock, "default_value", 0.0)
            return const(dv if hasattr(dv, "__len__") else float(dv))
        if depth > 24:
            return None
        link = sock.links[0]
        n, out = link.from_node, link.from_socket.name
        t = n.type

        def inp(name, i=None):
            return value_of(n.inputs[name if i is None else i], depth + 1)
        if t == "GROUP_INPUT":
            if not group_ctx:
                return None
            outer = group_ctx.pop()
            try:
                s_ = outer.inputs.get(out)
                return value_of(s_, depth + 1) if s_ is not None else None
            finally:
                group_ctx.append(outer)
        if t == "TEX_IMAGE":
            if n.image is None:
                return None
            co = coords_of(n)
            if co is None:
                # coordinates a mesh cannot carry (camera, window, normal, a driven mapping ...): the image's mean colour
                # rather than the socket's default (PH76's scanned wood and terrazzo came out white)
                warn("image texture on camera/window/normal coordinates (its mean colour)")
                approx_nodes.add("TEX_IMAGE coordinates")
                a = image_array(n.image)
                m_ = a[..., 3].mean() if out == "Alpha" else a[..., :3].reshape(-1, 3).mean(0)
                return const(float(m_) if out == "Alpha" else [float(x) for x in m_])
            a = image_array(n.image)
            a = a[..., 3:4].repeat(3, axis=2) if out == "Alpha" else a[..., :3]
            return V(a=a, uv=co[0], coord=co[1], src=n.image if out == "Color" else None, proj=co[2])
        if t in ("TEX_NOISE", "TEX_VORONOI", "TEX_MUSGRAVE", "TEX_WHITE_NOISE", "TEX_WAVE", "TEX_MAGIC", "TEX_GRADIENT", "TEX_CHECKER", "SEPXYZ",
                 "TEX_COORD", "NEW_GEOMETRY", "OBJECT_INFO", "AMBIENT_OCCLUSION", "LAYER_WEIGHT", "FRESNEL", "BEVEL"):
            return const(0.5)  # a procedural pattern: its mean
        if t in ("ATTRIBUTE", "VERTEX_COLOR"):   # (a Color Attribute node is an Attribute node of the geometry, by layer name)
            mean = attr_mean(cur_mat[0], n.attribute_name if t == "ATTRIBUTE" else n.layer_name)
            if mean is None:
                warn("attribute node read as 1.0 (no colour attribute of that name)")
                return const(1.0)
            return const(list(mean)) if out == "Color" else const(float(mean.mean()))
        if t in ("SEPHSV", "COMBHSV") or (t in ("SEPARATE_COLOR", "COMBINE_COLOR") and getattr(n, "mode", "RGB") == "HSV"):
            if t.startswith("SEP"):
                v = inp(0)
                if v is None:
                    return None
                ch = {"H": 0, "S": 1, "V": 2, "Red": 0, "Green": 1, "Blue": 2}[out]
                return combine(lambda x: np.repeat(rgb_to_hsv(x)[..., ch:ch + 1], 3, axis=-1), v)
            parts = [value_of(i, depth + 1) for i in n.inputs[:3]]
            if None in parts:
                return None
            return combine(lambda h, s, v_: hsv_to_rgb(np.stack([np.asarray(q, np.float32)[..., 0] for q in (h, s, v_)], axis=-1)), *parts)
        if t == "CURVE_FLOAT":
            v, fac = inp("Value"), inp("Factor")
            if v is None or fac is None:
                return None
            x0, x1, tab = curve_table(n)
            grid, fc = np.linspace(x0, x1, len(tab)), float(fac.c[0])
            return combine(lambda x: lerp(fc, np.asarray(x, np.float32), np.interp(np.asarray(x, np.float32), grid, tab).astype(np.float32)), v)
        if t in ("COMBINE_COLOR", "COMBINE_RGB"):
            parts = [value_of(i, depth + 1) for i in n.inputs[:3]]
            if None in parts:
                return None
            return combine(lambda r, g, b: np.stack([np.asarray(r)[..., 0] if np.ndim(r) == 3 else np.asarray(r).ravel()[0] * np.ones(1)[0],
                                                     np.asarray(g)[..., 0] if np.ndim(g) == 3 else np.asarray(g).ravel()[0] * np.ones(1)[0],
                                                     np.asarray(b)[..., 0] if np.ndim(b) == 3 else np.asarray(b).ravel()[0] * np.ones(1)[0]], axis=-1),
                           *parts)
        if t == "RGB":
            return const(list(n.outputs[0].default_value))
        if t == "VALUE":
            return const(float(n.outputs[0].default_value))
        if t in ("SEPARATE_COLOR", "SEPARATE_RGB", "SEPRGB"):
            v = inp(0)
            if v is None:
                return None
            ch = {"R": 0, "G": 1, "B": 2, "Red": 0, "Green": 1, "Blue": 2}[out]
            return combine(lambda x: np.repeat(np.asarray(x)[..., ch:ch + 1], 3, axis=-1) if np.ndim(x) == 3 else np.full(3, np.asarray(x)[ch]), v)
        if t == "HUE_SAT":
            c, h, s, vv, fac = inp("Color"), inp("Hue"), inp("Saturation"), inp("Value"), inp("Fac")
            if None in (c, h, s, vv, fac):
                return None
            hue, sat, val, fc = float(h.c[0]), float(s.c[0]), float(vv.c[0]), float(fac.c[0])

            def hsv(x):
                x = np.asarray(x, dtype=np.float32)
                ck = (id(x), x.shape, hue, sat, val, fc)
                if ck in hsv_cache and hsv_cache[ck][0] is x:   # the same image, the same change (materials share them)
                    hsv_cache.move_to_end(ck)
                    return hsv_cache[ck][1]
                if abs(hue - 0.5) < 1e-6:
                    # no hue shift (most of infinigen's: a value or saturation change): each channel keeps its place
                    # between min and max, rgb' = v' (1 - s' (max - c) / (max - min)); far fewer passes over the image
                    mx = x[..., :3].max(-1, keepdims=True)
                    d = mx - x[..., :3].min(-1, keepdims=True)
                    s0 = np.where(mx > 0, d / np.maximum(mx, 1e-9), 0.0)
                    v1 = mx * val
                    s1 = np.clip(s0 * sat, 0, 1)
                    res = v1 * (1.0 - s1 * np.where(d > 0, (mx - x[..., :3]) / np.maximum(d, 1e-9), 0.0))
                    out_ = lerp(fc, x[..., :3], res.astype(np.float32))
                    if x.shape[-1] > 3:
                        out_ = np.concatenate([out_, x[..., 3:]], -1)
                    hsv_put(ck, x, out_)
                    return out_
                r, g, b = x[..., 0], x[..., 1], x[..., 2]
                mx, mn = x.max(-1), x.min(-1)
                d = mx - mn
                hh = np.where(d == 0, 0, np.where(mx == r, ((g - b) / np.maximum(d, 1e-9)) % 6, np.where(mx == g, (b - r) / np.maximum(d, 1e-9) + 2, (r - g) / np.maximum(d, 1e-9) + 4))) / 6
                ss = np.where(mx == 0, 0, d / np.maximum(mx, 1e-9))
                hh = (hh + hue - 0.5) % 1.0
                ss = np.clip(ss * sat, 0, 1)
                vv_ = mx * val
                k = lambda nn: (nn + hh * 6) % 6
                fn = lambda nn: vv_ - vv_ * ss * np.clip(np.minimum(k(nn), 4 - k(nn)), 0, 1)
                res = np.stack([fn(5), fn(3), fn(1)], axis=-1)
                out_ = lerp(fc, x, res)
                hsv_put(ck, x, out_)
                return out_
            return combine(hsv, c)
        if t in ("MIX_RGB", "MIX"):
            if t == "MIX" and n.data_type == "VECTOR":
                return None
            # the Mix node has a Factor / A / B for each data type under the same names: the enabled ones are this type's
            live = [i for i in n.inputs if i.enabled]
            fac, a_, b_ = (value_of(live[0], depth + 1), value_of(live[1], depth + 1), value_of(live[2], depth + 1))
            if None in (fac, a_, b_):
                return None
            kind = n.blend_type
            def mix(f_, x, y):
                f_ = np.asarray(f_)[..., :1] if np.ndim(f_) == 3 else float(f_.ravel()[0])
                return lerp(f_, x, blend(kind, x, y))
            return combine(mix, fac, a_, b_)
        if t == "MAP_RANGE":
            v, a0, a1, b0, b1 = (inp(k) for k in ("Value", "From Min", "From Max", "To Min", "To Max"))
            if None in (v, a0, a1, b0, b1) or n.data_type != "FLOAT":
                return None
            f0, f1, t0, t1 = (float(x.c[0]) for x in (a0, a1, b0, b1))
            clamp = n.clamp
            def mr(x):
                y = (x - f0) / (f1 - f0 if f1 != f0 else 1e-9) * (t1 - t0) + t0
                return np.clip(y, min(t0, t1), max(t0, t1)) if clamp else y
            return combine(mr, v)
        if t == "MATH":
            xs = [value_of(i, depth + 1) for i in n.inputs[:3] if i.enabled]
            if None in xs:
                return None
            op = n.operation
            tab = {"ADD": lambda a, b=0, c=0: a + b, "SUBTRACT": lambda a, b=0, c=0: a - b, "MULTIPLY": lambda a, b=1, c=0: a * b,
                   "DIVIDE": lambda a, b=1, c=0: a / np.where(np.asarray(b) == 0, 1e-9, b), "POWER": lambda a, b=1, c=0: np.power(np.maximum(a, 0), b),
                   "MAXIMUM": lambda a, b=0, c=0: np.maximum(a, b), "MINIMUM": lambda a, b=0, c=0: np.minimum(a, b),
                   "MULTIPLY_ADD": lambda a, b=1, c=0: a * b + c, "SQRT": lambda a, b=0, c=0: np.sqrt(np.maximum(a, 0)),
                   "ABSOLUTE": lambda a, b=0, c=0: np.abs(a), "LESS_THAN": lambda a, b=0, c=0: (a < b) * 1.0,
                   "GREATER_THAN": lambda a, b=0, c=0: (a > b) * 1.0, "FLOOR": lambda a, b=0, c=0: np.floor(a),
                   "CEIL": lambda a, b=0, c=0: np.ceil(a), "FRACT": lambda a, b=0, c=0: a - np.floor(a),
                   "ROUND": lambda a, b=0, c=0: np.floor(a + 0.5), "TRUNC": lambda a, b=0, c=0: np.trunc(a),
                   "MODULO": lambda a, b=1, c=0: np.where(np.asarray(b) != 0, a - np.trunc(a / np.where(np.asarray(b) == 0, 1, b)) * b, 0),
                   "FLOORED_MODULO": lambda a, b=1, c=0: np.where(np.asarray(b) != 0, a - np.floor(a / np.where(np.asarray(b) == 0, 1, b)) * b, 0),
                   "SNAP": lambda a, b=1, c=0: np.where(np.asarray(b) != 0, np.floor(a / np.where(np.asarray(b) == 0, 1, b)) * b, 0),
                   "SINE": lambda a, b=0, c=0: np.sin(a), "COSINE": lambda a, b=0, c=0: np.cos(a),
                   "EXPONENT": lambda a, b=0, c=0: np.exp(a), "SIGN": lambda a, b=0, c=0: np.sign(a),
                   "LOGARITHM": lambda a, b=np.e, c=0: np.log(np.maximum(a, 1e-30)) / np.log(np.where(np.asarray(b) > 0, b, np.e)),
                   "COMPARE": lambda a, b=0, c=0: (np.abs(a - b) <= np.maximum(c, 1e-5)) * 1.0,
                   "PINGPONG": lambda a, b=1, c=0: np.where(np.asarray(b) != 0, np.abs((a - b) % (2 * np.where(np.asarray(b) == 0, 1, b)) - b), 0),
                   "WRAP": lambda a, b=1, c=0: np.where(np.asarray(b) != np.asarray(c), a - (b - c) * np.floor((a - c) / np.where(np.asarray(b) == np.asarray(c), 1, b - c)), c),
                   "RADIANS": lambda a, b=0, c=0: np.radians(a), "DEGREES": lambda a, b=0, c=0: np.degrees(a)}
            if op not in tab:
                warn(f"math operation {op}")
                return None
            r = combine(tab[op], *xs)
            if n.use_clamp:
                r = combine(lambda x: np.clip(x, 0, 1), r)
            return r
        if t == "BRIGHTCONTRAST":
            c, br, co_ = inp("Color"), inp("Bright"), inp("Contrast")
            if None in (c, br, co_):
                return None
            a_, b_ = 1 + float(co_.c[0]), float(br.c[0]) - float(co_.c[0]) * 0.5
            return combine(lambda x: np.maximum(a_ * x + b_, 0), c)
        if t == "RGBTOBW":
            c = inp("Color")
            if c is None:
                return None
            return combine(lambda x: np.tensordot(np.asarray(x, dtype=np.float32), np.array([0.2126, 0.7152, 0.0722], np.float32), axes=([-1], [0]))[..., None]
                           * np.ones(3, np.float32), c)
        if t == "INVERT":
            fac, c = inp("Fac"), inp("Color")
            if None in (fac, c):
                return None
            f_ = float(fac.c[0])
            return combine(lambda x: lerp(f_, x, 1 - x), c)
        if t == "CLAMP":
            v = inp("Value")
            lo, hi = (float(value_of(n.inputs[k], depth + 1).c[0]) for k in ("Min", "Max"))
            return None if v is None else combine(lambda x: np.clip(x, lo, hi), v)
        if t == "VALTORGB":
            v = inp("Fac")
            if v is None:
                return None
            els = [(e.position, np.array(e.color[:3], dtype=np.float32)) for e in n.color_ramp.elements]
            pos = np.array([e[0] for e in els], dtype=np.float32)
            cols = np.stack([e[1] for e in els])
            def ramp(x):
                x = np.asarray(x)[..., 0] if np.ndim(x) == 3 else np.asarray(x)[0]
                return np.stack([np.interp(x, pos, cols[:, k]) for k in range(3)], axis=-1)
            return combine(ramp, v)
        if t == "TEX_BRICK":
            # its mean (the cyclestex program draws the pattern itself): bricks (the two colours' average) and mortar by area
            c1, c2, mo = inp("Color1"), inp("Color2"), inp("Mortar")
            if None in (c1, c2, mo) or c1.a is not None or c2.a is not None or mo.a is not None:
                return const(0.5)
            w_, h_ = (max(float(n.inputs[k].default_value), 1e-6) for k in ("Brick Width", "Row Height"))
            m_ = min(max(float(n.inputs["Mortar Size"].default_value), 0.0), min(w_, h_))
            mortar = 1.0 - (w_ - m_) * (h_ - m_) / (w_ * h_)
            if out == "Fac":
                return const(mortar)
            return const(list((1 - mortar) * 0.5 * (np.asarray(c1.c) + np.asarray(c2.c)) + mortar * np.asarray(mo.c)))
        if t == "VECT_MATH" and n.operation in ("SCALE", "MULTIPLY", "ADD", "SUBTRACT", "MINIMUM", "MAXIMUM") \
                and out == "Vector":
            # Vector Math on a colour (HSSD's metals: Base Color = min(image, 0.9) or image x 0.9) is per-channel arithmetic; the fallback below
            # had no "Vector" input to pass on and made the whole texture a constant 0.5
            a_ = value_of(n.inputs[0], depth + 1)
            b_ = value_of(n.inputs["Scale"] if n.operation == "SCALE" else n.inputs[1], depth + 1)
            if a_ is not None and b_ is not None:
                f_ = {"SCALE": lambda x, y: x * y, "MULTIPLY": lambda x, y: x * y,
                      "ADD": lambda x, y: x + y, "SUBTRACT": lambda x, y: x - y,
                      "MINIMUM": np.minimum, "MAXIMUM": np.maximum}[n.operation]
                return combine(f_, a_, b_)
        if t == "VECT_MATH" and n.operation == "DOT_PRODUCT" and out == "Value":
            # dot of two normals (an edge-wear mask: the surface's against its Bevel'd one) is 1 away from edges; 0.5 here
            # made RURAL_04's cabinets their wear colour all over
            srcs = {skip_reroute(i).links[0].from_node.type for i in n.inputs[:2] if skip_reroute(i).is_linked}
            if srcs and srcs <= {"NEW_GEOMETRY", "BEVEL", "NORMAL_MAP", "BUMP", "TEX_COORD"}:
                approx_nodes.add("VECT_MATH dot of normals as 1")
                return const(1.0)
        # Any other node: stand in what it passes on (its colour input) or a neutral 0.5, instead of losing the whole socket
        # to its default (RURAL_04's stone walls came out the Principled default white). Counted in the report.
        approx_nodes.add(t)
        for k in ("Color", "Color1", "A", "Image", "Value", "Fac"):
            i_ = n.inputs.get(k)
            if i_ is not None and i_.enabled and i_.type in ("RGBA", "VALUE"):
                v_ = value_of(i_, depth + 1)
                if v_ is not None:
                    return v_
        return const(0.5)

    # ------------------------------------------------ procedural nodes as a cyclestex program
    # A socket whose graph holds a procedural texture (Noise ...) or a colour attribute is written as a program for Mitsuba's
    # ``cyclestex`` (mitsuba/cyclestex.cpp: Cycles' own SVM functions), evaluated per lookup: a floor's stains and wet patches
    # stay where Blender draws them instead of averaging to value_of's 0.5. A graph with a node the program does not know keeps
    # value_of's path (and the report counts it under ``procedural_fallback``).
    # (Object Info alone does not make a program: its per-object value is worth a BSDF per object only beside a pattern;
    # PH02 with it had 112 of 126 materials as programs and its renders past 22 GB)
    PROCEDURAL = ("TEX_NOISE", "ATTRIBUTE", "VERTEX_COLOR", "TEX_BRICK", "TEX_CHECKER", "TEX_GRADIENT", "TEX_WHITE_NOISE",
                  "TEX_WAVE", "TEX_VORONOI", "TEX_MAGIC")
    ctex_defs: list[str] = []      # top-level image textures the programs reference by id
    ctex_ids: dict[tuple, str] = {}

    class Prog:
        def __init__(self, stat: dict):
            self.ins: list[str] = []
            self.memo: dict = {}
            self.imgs: list[str] = []   # ids of the top-level bitmaps (img0 ..)
            self.ramps: list[list[float]] = []
            self.stat = stat

        def emit(self, s: str) -> str:
            self.ins.append(s)
            return f"%{len(self.ins) - 1}"

    class Unsupported(Exception):
        pass

    def has_procedural(sock, depth: int = 0, seen=None) -> bool:
        sock = skip_reroute(sock)
        if not sock.is_linked or depth > 40:
            return False
        seen = set() if seen is None else seen
        n = sock.links[0].from_node
        if n.name in seen:
            return False
        seen.add(n.name)
        if n.type in PROCEDURAL:
            return True
        if n.type == "TEX_IMAGE" and n.image is not None and coords_of(n) is None:
            return True   # a computed lookup (triplanar, a math-built vector): the program's imgat reads it, value_of only its mean
        if n.type == "GROUP_INPUT" and group_ctx:
            outer = group_ctx.pop()
            try:
                s_ = outer.inputs.get(sock.links[0].from_socket.name)
                return s_ is not None and has_procedural(s_, depth + 1, seen)
            finally:
                group_ctx.append(outer)
        if n.type == "GROUP" and n.node_tree is not None:
            out_ = next((o for o in n.node_tree.nodes if o.type == "GROUP_OUTPUT" and o.is_active_output), None)
            inner = out_.inputs.get(sock.links[0].from_socket.name) if out_ else None
            if inner is None:
                return False
            group_ctx.append(n)
            try:
                return has_procedural(inner, depth + 1, seen)
            finally:
                group_ctx.pop()
        return any(has_procedural(i, depth + 1, seen) for i in n.inputs if i.enabled)

    def fnum(x) -> str:
        return f"{float(x):.7g}"

    def vec(v) -> str:
        v = list(v)[:3] + [0.0] * max(0, 3 - len(list(v)[:3]))
        return "[" + ",".join(fnum(x) for x in v[:3]) + "]"

    def attr_key(name: str) -> str:
        """A colour attribute's name as a PLY property prefix (written as ``<prefix>_x/y/z``, which Mitsuba groups as ``vertex_<prefix>``)."""
        return "c" + re.sub(r"[^0-9A-Za-z]", "", name)[:24] + hashlib.sha1(name.encode()).hexdigest()[:6]

    def compile_sock(P: Prog, sock, want: str, depth: int = 0) -> str:
        """The register holding ``sock`` as ``want`` (color | float | vector): Cycles' implicit conversions (colour to float:
        luminance; vector to float: the average)."""
        sock = skip_reroute(sock)
        if not sock.is_linked:
            dv = getattr(sock, "default_value", 0.0)
            if hasattr(dv, "__len__"):
                vals = [float(x) for x in list(dv)[:3]]
                if want == "float":
                    return fnum(0.2126729 * vals[0] + 0.7151522 * vals[1] + 0.0721750 * vals[2]) if sock.type == "RGBA" else fnum(sum(vals) / 3)
                return vec(vals)
            return fnum(dv)
        if depth > 60:
            raise Unsupported("depth")
        link = sock.links[0]
        reg, kind = compile_out(P, link.from_node, link.from_socket, depth + 1)
        if want == "float" and kind == "color":
            return P.emit(f"gray {reg}")
        if want == "float" and kind == "vector":
            return P.emit(f"avg {reg}")
        return reg

    def node_input(n, name: str, ident: str | None = None):
        if ident is not None:
            for i in n.inputs:
                if i.identifier == ident:
                    return i
        return n.inputs[name]

    def const_of(sock) -> float:
        """A socket's constant value; a linked one when it comes to a constant (Infinigen's noises take their Detail from
        a Group Input set on the group node: the colour of its bricks, plastics and metals fell back to a mean)."""
        sock = skip_reroute(sock)
        if sock.is_linked:
            v = value_of(sock)
            if v is not None and v.a is None:
                return float(np.asarray(v.c).ravel()[0])
            raise Unsupported(f"linked {sock.name}")
        return float(sock.default_value)

    def mapping_affine(P: Prog, n, x: str) -> str:
        if any(skip_reroute(n.inputs[k]).is_linked for k in ("Location", "Rotation", "Scale") if k in n.inputs):
            raise Unsupported("linked mapping")
        lo, ro, so = (np.array(n.inputs[k].default_value, dtype=float) if k in n.inputs else np.zeros(3) for k in ("Location", "Rotation", "Scale"))
        cx, cy, cz = np.cos(ro)
        sx, sy, sz = np.sin(ro)
        R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ \
            np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        vt = n.vector_type
        if vt == "POINT":
            M, t = R @ np.diag(so), lo
        elif vt == "TEXTURE":
            M = np.diag(1 / np.where(so == 0, 1e-9, so)) @ R.T
            t = -M @ lo
        elif vt == "VECTOR":
            M, t = R @ np.diag(so), np.zeros(3)
        else:
            raise Unsupported(f"mapping {vt}")
        return P.emit("affine " + x + " " + " ".join(fnum(v) for v in M.ravel()) + " " + " ".join(fnum(v) for v in t))

    def generated(P: Prog) -> str:
        P.stat["program_gen"] = True
        return P.emit("attr gen")

    def compile_out(P: Prog, n, out, depth: int) -> tuple[str, str]:
        """(register, kind) of a node's output socket."""
        key = (id(group_ctx[-1]) if group_ctx else 0, n.name, out.identifier)
        if key in P.memo:
            return P.memo[key]
        r = compile_node(P, n, out, depth)
        P.memo[key] = r
        return r

    def compile_node(P: Prog, n, out, depth: int) -> tuple[str, str]:
        t, name = n.type, out.name
        c = lambda s, w: compile_sock(P, s, w, depth)
        if t == "GROUP_INPUT":
            if not group_ctx:
                raise Unsupported("group input outside a group")
            outer = group_ctx.pop()
            try:
                s_ = outer.inputs.get(name)
                if s_ is None:
                    raise Unsupported("group input")
                kind = {"RGBA": "color", "VECTOR": "vector"}.get(s_.type, "float")
                return compile_sock(P, s_, kind, depth), kind
            finally:
                group_ctx.append(outer)
        if t == "GROUP":
            if n.node_tree is None:
                raise Unsupported("empty group")
            out_ = next((o for o in n.node_tree.nodes if o.type == "GROUP_OUTPUT" and o.is_active_output), None)
            inner = out_.inputs.get(name) if out_ else None
            if inner is None:
                raise Unsupported("group output")
            kind = {"RGBA": "color", "VECTOR": "vector"}.get(out.type, "float")
            group_ctx.append(n)
            try:
                return compile_sock(P, inner, kind, depth), kind
            finally:
                group_ctx.pop()
        if t == "TEX_COORD":
            if name == "Object":
                P.stat["program_orco"] = True
                return P.emit("orco"), "vector"
            if name == "Generated":
                return generated(P), "vector"
            if name == "UV":
                return P.emit("uv"), "vector"
            raise Unsupported(f"texture coordinate {name}")
        if t == "UVMAP":
            return P.emit("uv"), "vector"
        if t == "NEW_GEOMETRY" and name in ("Normal", "True Normal"):
            # the shading normal, into Blender's world frame (L^T); triplanar mappings blend by it
            Li = np.asarray(L, float).T
            return P.emit("affine " + P.emit("nrm") + " " + " ".join(fnum(v) for v in Li.ravel()) + " 0 0 0"), "vector"
        if t == "NEW_GEOMETRY" and name == "Position":
            # Blender's world position: the hit point (Mitsuba's frame, p = L b + T) taken back, b = L^T (p - T)
            Li = np.asarray(L, float).T
            return P.emit("affine " + P.emit("pos") + " " + " ".join(fnum(v) for v in Li.ravel()) + " " +
                          " ".join(fnum(v) for v in -Li @ np.asarray(T, float))), "vector"
        if t == "MAPPING":
            return mapping_affine(P, n, c(n.inputs["Vector"], "vector")), "vector"
        if t == "RGB":
            return P.emit("const " + vec(n.outputs[0].default_value)), "color"
        if t == "VALUE":
            return P.emit("const " + fnum(n.outputs[0].default_value)), "float"
        if t == "TEX_NOISE":
            dims = {"1D": 3, "2D": 2, "3D": 3, "4D": 3}.get(n.noise_dimensions)   # 4D / 1D: the 3D noise (its W a fixed slice)
            if dims is None:
                raise Unsupported(f"noise {n.noise_dimensions}")
            if n.noise_dimensions in ("1D", "4D") or getattr(n, "noise_type", "FBM") != "FBM":
                P.stat.setdefault("approx", []).append(f"noise {n.noise_dimensions} {getattr(n, 'noise_type', 'FBM')} as 3D FBM")
            vs = node_input(n, "Vector")
            x = c(vs, "vector") if skip_reroute(vs).is_linked else generated(P)
            sc = skip_reroute(n.inputs["Scale"])
            x = P.emit(f"vscale {x} {c(sc, 'float')}") if sc.is_linked else \
                P.emit("affine " + x + " " + " ".join(fnum(v) for v in (np.eye(3) * float(sc.default_value)).ravel()) + " 0 0 0")
            det, rough, lac, dist = (const_of(n.inputs[k]) for k in ("Detail", "Roughness", "Lacunarity", "Distortion"))
            norm = int(bool(getattr(n, "normalize", True)))
            return P.emit(f"noise {x} {dims} {fnum(det)} {fnum(rough)} {fnum(lac)} {fnum(dist)} {norm} {int(name == 'Color')}"), \
                ("color" if name == "Color" else "float")
        if t == "TEX_IMAGE":
            if n.image is None or name != "Color":
                raise Unsupported("image alpha or none")
            co = coords_of(n)
            if co is None:
                # a computed lookup (Geometry Position through math, a triplanar blend): the image at that vector's x, y
                vs_ = skip_reroute(n.inputs["Vector"])
                proj_ = getattr(n, "projection", "FLAT")
                if not vs_.is_linked or proj_ not in ("FLAT", "BOX"):
                    raise Unsupported("image coordinates")
                x_ = c(vs_, "vector")
                path_ = image_file(n.image)
                if path_ is None:
                    raise Unsupported("image data")
                raw_ = not n.image.colorspace_settings.name.startswith("sRGB")
                key_ = (path_, tuple(IDENT), raw_)
                if key_ not in ctex_ids:
                    tid_ = f"ctex_img_{len(ctex_ids)}"
                    ctex_ids[key_] = tid_
                    ctex_defs.append(tex_xml("x", path_, IDENT, raw_, "  ").replace('<texture name="x" type="bitmap">',
                                                                                     f'<texture type="bitmap" id="{tid_}">', 1))
                tid_ = ctex_ids[key_]
                if tid_ not in P.imgs:
                    if len(P.imgs) >= 8:
                        raise Unsupported("over 8 images")
                    P.imgs.append(tid_)
                if proj_ == "BOX":
                    # Box projection of a computed vector (BUNDANG11_10's walls: the plaster's image at Position x 0.55; the
                    # program refused it and the wall fell back to one colour, white for coral over mint tiles): the image on
                    # the plane the normal faces most, at (y, z), (x, z) or (y, x) as Cycles looks it up. The normal is the
                    # world's (Cycles: the object's; the same for an unrotated object), the blend band between two planes is
                    # not made (it is where a surface is oblique to all three).
                    P.stat.setdefault("approx", []).append("box projection by the world normal, unblended")
                    Li_ = np.asarray(L, float).T
                    nb_ = P.emit("affine " + P.emit("nrm") + " " + " ".join(fnum(v) for v in Li_.ravel()) + " 0 0 0")
                    zero_ = P.emit("const 0")
                    an_ = [P.emit(f"math ABSOLUTE {P.emit(f'sep {nb_} {k_}')} {zero_} {zero_}") for k_ in range(3)]
                    xc_ = [P.emit(f"sep {x_} {k_}") for k_ in range(3)]
                    at_ = lambda a_, b_: P.emit(f"imgat {P.emit(f'comb {xc_[a_]} {xc_[b_]} {zero_}')} {P.imgs.index(tid_)}")
                    cx_, cy_, cz_ = at_(1, 2), at_(0, 2), at_(1, 0)
                    gt_ = lambda a_, b_: P.emit(f"math GREATER_THAN {an_[a_]} {an_[b_]} {zero_}")
                    wx_ = P.emit(f"math MULTIPLY {gt_(0, 1)} {gt_(0, 2)} {zero_}")
                    r_ = P.emit(f"lerp {gt_(1, 2)} {cz_} {cy_}")
                    return P.emit(f"lerp {wx_} {r_} {cx_}"), "color"
                return P.emit(f"imgat {x_} {P.imgs.index(tid_)}"), "color"
            if co[1] != "UV":   # projected into the mesh's uv by the material's first projection (the mesh writer below)
                if P.stat.setdefault("coord", co[1]) != co[1]:
                    raise Unsupported("mixed image coordinates")
                p0_ = P.stat.setdefault("proj", co[2])
                if p0_ != co[2]:   # another Mapping of the same coordinates: the written uv through a 2D affine, then
                    rel_ = relative_flat(p0_, co[2])   # the image there (imgat: one image slot for all its Mappings)
                    if rel_ is None:
                        raise Unsupported("mixed image projections")
                    path_ = image_file(n.image)
                    if path_ is None:
                        raise Unsupported("image data")
                    raw_ = not n.image.colorspace_settings.name.startswith("sRGB")
                    key_ = (path_, tuple(IDENT), raw_)
                    if key_ not in ctex_ids:
                        tid_ = f"ctex_img_{len(ctex_ids)}"
                        ctex_ids[key_] = tid_
                        ctex_defs.append(tex_xml("x", path_, IDENT, raw_, "  ").replace('<texture name="x" type="bitmap">',
                                                                                         f'<texture type="bitmap" id="{tid_}">', 1))
                    tid_ = ctex_ids[key_]
                    if tid_ not in P.imgs:
                        if len(P.imgs) >= 8:
                            raise Unsupported("over 8 images")
                        P.imgs.append(tid_)
                    u_ = P.emit("uv")
                    x_ = P.emit("affine " + u_ + " " + " ".join(fnum(v) for v in (rel_[0], rel_[1], 0, rel_[3], rel_[4], 0, 0, 0, 1))
                                + " " + " ".join(fnum(v) for v in (rel_[2], rel_[5], 0)))
                    return P.emit(f"imgat {x_} {P.imgs.index(tid_)}"), "color"
            elif P.stat.setdefault("coord", "UV") != "UV":
                raise Unsupported("mixed image coordinates")
            path = image_file(n.image)
            if path is None:
                raise Unsupported("image data")
            raw = not n.image.colorspace_settings.name.startswith("sRGB")
            key = (path, tuple(np.round(np.array(co[0], float), 6)), raw)
            if key not in ctex_ids:
                tid = f"ctex_img_{len(ctex_ids)}"
                ctex_ids[key] = tid
                ctex_defs.append(tex_xml("x", path, co[0], raw, "  ").replace('<texture name="x" type="bitmap">',
                                                                                f'<texture type="bitmap" id="{tid}">', 1))
            tid = ctex_ids[key]
            if tid not in P.imgs:
                if len(P.imgs) >= 8:
                    raise Unsupported("over 8 images")
                P.imgs.append(tid)
            return P.emit(f"img {P.imgs.index(tid)}"), "color"
        if t in ("ATTRIBUTE", "VERTEX_COLOR"):
            # a Color Attribute node (BUNDANG11_07's parquet: a tint per board, "Board tint"; read as its mean the herringbone
            # was one colour) is the geometry's attribute of its layer name
            an_ = n.attribute_name if t == "ATTRIBUTE" else n.layer_name
            if (t == "ATTRIBUTE" and n.attribute_type != "GEOMETRY") or not an_:
                raise Unsupported("attribute type")
            if name == "Alpha":
                return P.emit("const 1"), "float"
            k = attr_key(an_)
            P.stat.setdefault("program_attrs", {})[an_] = k
            r = P.emit(f"attr {k}")
            if name == "Fac":
                return P.emit(f"avg {r}"), "float"
            return r, ("color" if name == "Color" else "vector")
        if t == "HUE_SAT":
            return P.emit(f"hsv {c(n.inputs['Hue'], 'float')} {c(n.inputs['Saturation'], 'float')} {c(n.inputs['Value'], 'float')} "
                          f"{c(n.inputs['Fac'], 'float')} {c(n.inputs['Color'], 'color')}"), "color"
        if t == "MIX_RGB":
            fac = c(n.inputs["Fac"], "float")
            return P.emit(f"mix {n.blend_type} {fac} {c(n.inputs['Color1'], 'color')} {c(n.inputs['Color2'], 'color')} "
                          f"{int(n.use_clamp)}"), "color"
        if t == "MIX":
            dt = n.data_type
            if dt == "RGBA":
                fac = c(node_input(n, "Factor", "Factor_Float"), "float")
                if n.clamp_factor:
                    fac = P.emit(f"sat {fac}")
                return P.emit(f"mix {n.blend_type} {fac} {c(node_input(n, 'A', 'A_Color'), 'color')} "
                              f"{c(node_input(n, 'B', 'B_Color'), 'color')} {int(n.clamp_result)}"), "color"
            if dt in ("FLOAT", "VECTOR"):
                uniform = dt == "FLOAT" or n.factor_mode == "UNIFORM"
                fac = c(node_input(n, "Factor", "Factor_Float" if uniform else "Factor_Vector"), "float" if uniform else "vector")
                if n.clamp_factor:
                    fac = P.emit(f"sat {fac}")
                sfx = "Float" if dt == "FLOAT" else "Vector"
                w = "float" if dt == "FLOAT" else "vector"
                return P.emit(f"lerp {fac} {c(node_input(n, 'A', 'A_' + sfx), w)} {c(node_input(n, 'B', 'B_' + sfx), w)}"), w
            raise Unsupported(f"mix {dt}")
        if t == "MAP_RANGE":
            if n.data_type not in ("FLOAT", "FLOAT_VECTOR"):
                raise Unsupported(f"map range {n.data_type}")
            types = {"LINEAR": 0, "STEPPED": 1, "SMOOTHSTEP": 2, "SMOOTHERSTEP": 3}
            ty = types[n.interpolation_type]
            if n.data_type == "FLOAT_VECTOR":
                # per component (Infinigen's brick cutter maps a brick-local position to the mortar gap this way)
                vins = [node_input(n, "Vector", "Vector")] + [node_input(n, k, k2) for k, k2 in (
                    ("From Min", "From_Min_FLOAT3"), ("From Max", "From_Max_FLOAT3"), ("To Min", "To_Min_FLOAT3"),
                    ("To Max", "To_Max_FLOAT3"), ("Steps", "Steps_FLOAT3"))]
                if ty >= 2 and (skip_reroute(vins[1]).is_linked or skip_reroute(vins[2]).is_linked):
                    raise Unsupported("smoothstep with linked edges")
                vregs = [c(x, "vector") for x in vins]
                tlo = thi = None
                if n.clamp and ty in (0, 1):
                    tlo, thi = (np.asarray(value_of(x).c, float).ravel() if not skip_reroute(x).is_linked else None for x in vins[3:5])
                    if tlo is None or thi is None:
                        raise Unsupported("clamped vector map range with linked targets")
                comp = []
                for k in range(3):
                    ck = [P.emit(f"sep {r_} {k}") for r_ in vregs]
                    rk = P.emit("maprange " + " ".join(ck) + f" {ty}")
                    if tlo is not None:
                        a_, b_ = float(tlo[min(k, len(tlo) - 1)]), float(thi[min(k, len(thi) - 1)])
                        rk = P.emit(f"clamp {rk} {fnum(min(a_, b_))} {fnum(max(a_, b_))}")
                    comp.append(rk)
                return P.emit(f"comb {comp[0]} {comp[1]} {comp[2]}"), "vector"
            ins_ = [node_input(n, k, k2) for k, k2 in (("Value", "Value"), ("From Min", "From_Min"), ("From Max", "From_Max"),
                                                         ("To Min", "To_Min"), ("To Max", "To_Max"), ("Steps", "Steps"))]
            if ty >= 2 and (skip_reroute(ins_[1]).is_linked or skip_reroute(ins_[2]).is_linked):
                raise Unsupported("smoothstep with linked edges")
            regs = [c(s, "float") for s in ins_]
            r = P.emit("maprange " + " ".join(regs) + f" {ty}")
            if n.clamp and ty in (0, 1):
                tmin, tmax = (const_of(s) for s in ins_[3:5])
                r = P.emit(f"clamp {r} {fnum(min(tmin, tmax))} {fnum(max(tmin, tmax))}")
            return r, "float"
        if t == "MATH":
            xs = [c(i, "float") for i in n.inputs[:3]]
            r = P.emit(f"math {n.operation} {xs[0]} {xs[1]} {xs[2]}")
            if n.use_clamp:
                r = P.emit(f"sat {r}")
            return r, "float"
        if t == "VECT_MATH":
            op = n.operation
            a_, b_ = c(n.inputs[0], "vector"), c(n.inputs[1], "vector")
            tab = {"ADD": "vadd", "SUBTRACT": "vsub", "MULTIPLY": "vmul"}
            if op in tab:
                return P.emit(f"{tab[op]} {a_} {b_}"), "vector"
            if op == "SCALE":
                return P.emit(f"vscale {a_} {c(n.inputs['Scale'], 'float')}"), "vector"
            if op == "LENGTH":
                return P.emit(f"vlength {a_}"), "float"
            if op == "DOT_PRODUCT":
                return P.emit(f"vdot {a_} {b_}"), "float"
            if op == "DISTANCE":
                return P.emit(f"vlength {P.emit(f'vsub {a_} {b_}')}"), "float"
            if op == "NORMALIZE":
                ln = P.emit(f"vlength {a_}")
                return P.emit(f"vscale {a_} {P.emit(f'math DIVIDE 1 {ln} 0')}"), "vector"
            if op == "CROSS_PRODUCT":
                ax_ = [P.emit(f"sep {a_} {k}") for k in range(3)]
                bx_ = [P.emit(f"sep {b_} {k}") for k in range(3)]
                comp = []
                for i_, j_ in ((1, 2), (2, 0), (0, 1)):
                    p1 = P.emit(f"math MULTIPLY {ax_[i_]} {bx_[j_]} 0")
                    p2 = P.emit(f"math MULTIPLY {ax_[j_]} {bx_[i_]} 0")
                    comp.append(P.emit(f"math SUBTRACT {p1} {p2} 0"))
                return P.emit(f"comb {comp[0]} {comp[1]} {comp[2]}"), "vector"
            per = {"DIVIDE": "DIVIDE", "ABSOLUTE": "ABSOLUTE", "MINIMUM": "MINIMUM", "MAXIMUM": "MAXIMUM", "FLOOR": "FLOOR",
                   "CEIL": "CEIL", "FRACTION": "FRACT", "MODULO": "MODULO", "SNAP": "SNAP", "SINE": "SINE", "COSINE": "COSINE",
                   "TANGENT": "TANGENT", "WRAP": "WRAP"}
            if op in per:
                c3 = c(n.inputs[2], "vector") if op == "WRAP" else None
                comp = []
                for k in range(3):
                    ak = P.emit(f"sep {a_} {k}")
                    bk = P.emit(f"sep {b_} {k}")
                    ck = P.emit(f"sep {c3} {k}") if c3 is not None else "0"
                    comp.append(P.emit(f"math {per[op]} {ak} {bk} {ck}"))
                return P.emit(f"comb {comp[0]} {comp[1]} {comp[2]}"), "vector"
            raise Unsupported(f"vector math {op}")
        if t == "VALTORGB":
            ramp = n.color_ramp
            table = [v for i in range(256) for v in list(ramp.evaluate(i / 255.0))[:4]]
            P.ramps.append(table)
            op = "ramp" if name == "Color" else "ramp_a"
            return P.emit(f"{op} {c(n.inputs['Fac'], 'float')} {len(P.ramps) - 1} {int(ramp.interpolation != 'CONSTANT')}"), \
                ("color" if name == "Color" else "float")
        if t == "CURVE_FLOAT":   # the curve as a table (ramp_a reads a table's fourth channel)
            x0, x1, tab = curve_table(n)
            v = c(n.inputs["Value"], "float")
            x = v if (x0 == 0.0 and x1 == 1.0) else P.emit(f"maprange {v} {fnum(x0)} {fnum(x1)} 0 1 4 0")
            P.ramps.append([y for y in tab for _ in range(4)])
            r = P.emit(f"ramp_a {x} {len(P.ramps) - 1} 1")
            fs = skip_reroute(node_input(n, "Factor"))
            if fs.is_linked or float(fs.default_value) != 1.0:
                r = P.emit(f"lerp {c(fs, 'float')} {v} {r}")
            return r, "float"
        if t in ("SEPHSV", "COMBHSV") or (t in ("SEPARATE_COLOR", "COMBINE_COLOR") and getattr(n, "mode", "RGB") == "HSV"):
            # HSV of constants (infinigen's leaves: a fixed colour taken apart, darkened, put together): folded here; the
            # program has no HSV split of a varying colour
            sep = t.startswith("SEP")
            if not all(pure_const(i) for i in (n.inputs[:1] if sep else n.inputs[:3])):
                raise Unsupported("HSV of a varying colour")
            if sep:
                return fnum(rgb_to_hsv(value_of(n.inputs[0]).c)[{"H": 0, "S": 1, "V": 2, "Red": 0, "Green": 1, "Blue": 2}[name]]), "float"
            return vec(hsv_to_rgb(np.array([float(value_of(i).c[0]) for i in n.inputs[:3]], np.float32))), "color"
        if t in ("SEPARATE_COLOR", "SEPRGB", "SEPXYZ", "SEPARATE_XYZ"):
            if t == "SEPARATE_COLOR" and n.mode != "RGB":
                raise Unsupported("separate HSV/HSL")
            ch = {"Red": 0, "R": 0, "X": 0, "Green": 1, "G": 1, "Y": 1, "Blue": 2, "B": 2, "Z": 2}[name]
            src = c(n.inputs[0], "vector" if "XYZ" in t else "color")
            return P.emit(f"sep {src} {ch}"), "float"
        if t in ("COMBINE_COLOR", "COMBRGB", "COMBXYZ", "COMBINE_XYZ"):
            if t == "COMBINE_COLOR" and n.mode != "RGB":
                raise Unsupported("combine HSV/HSL")
            xs = [c(i, "float") for i in n.inputs[:3]]
            return P.emit(f"comb {xs[0]} {xs[1]} {xs[2]}"), ("vector" if "XYZ" in t else "color")
        if t == "INVERT":
            return P.emit(f"invert {c(n.inputs['Fac'], 'float')} {c(n.inputs['Color'], 'color')}"), "color"
        if t == "GAMMA":
            return P.emit(f"gamma {c(n.inputs['Color'], 'color')} {c(n.inputs['Gamma'], 'float')}"), "color"
        if t == "BRIGHTCONTRAST":
            return P.emit(f"bc {c(n.inputs['Color'], 'color')} {c(n.inputs['Bright'], 'float')} {c(n.inputs['Contrast'], 'float')}"), "color"
        if t == "RGBTOBW":
            return P.emit(f"gray {c(n.inputs['Color'], 'color')}"), "float"
        if t == "CLAMP":
            v, lo, hi = (c(n.inputs[k], "float") for k in ("Value", "Min", "Max"))
            if n.clamp_type == "RANGE":
                lo, hi = P.emit(f"math MINIMUM {lo} {hi} 0"), P.emit(f"math MAXIMUM {lo} {hi} 0")
            return P.emit(f"clamp {v} {lo} {hi}"), "float"
        if t in ("TEX_BRICK", "TEX_CHECKER", "TEX_GRADIENT", "TEX_WHITE_NOISE", "TEX_WAVE", "TEX_VORONOI", "TEX_MAGIC"):
            vs = node_input(n, "Vector")
            x = c(vs, "vector") if skip_reroute(vs).is_linked else generated(P)
            sc_ = lambda: c(n.inputs["Scale"], "float")
            colour = name == "Color"
            if t == "TEX_BRICK":
                ins_ = [c(n.inputs[k], "color") for k in ("Color1", "Color2", "Mortar")] + \
                       [c(n.inputs[k], "float") for k in ("Scale", "Mortar Size", "Mortar Smooth", "Bias", "Brick Width", "Row Height")]
                return P.emit("brick " + x + " " + " ".join(ins_) + f" {fnum(n.offset)} {int(n.offset_frequency)} "
                              f"{fnum(n.squash)} {int(n.squash_frequency)} {int(not colour)}"), "color" if colour else "float"
            if t == "TEX_CHECKER":
                return P.emit(f"checker {x} {c(n.inputs['Color1'], 'color')} {c(n.inputs['Color2'], 'color')} {sc_()} "
                              f"{int(not colour)}"), "color" if colour else "float"
            if t == "TEX_GRADIENT":
                return P.emit(f"gradient {x} {n.gradient_type}"), "color" if colour else "float"
            if t == "TEX_WHITE_NOISE":
                if n.noise_dimensions != "3D":
                    P.stat.setdefault("approx", []).append(f"white noise {n.noise_dimensions} as 3D")
                return P.emit(f"whitenoise {x} {int(colour)}"), "color" if colour else "float"
            if t == "TEX_WAVE":
                det = const_of(n.inputs["Detail"]) if "Detail" in n.inputs else 0.0
                dsc = c(n.inputs["Detail Scale"], "float") if "Detail Scale" in n.inputs else "1"
                drough = const_of(n.inputs["Detail Roughness"]) if "Detail Roughness" in n.inputs else 0.5
                phase = c(n.inputs["Phase Offset"], "float") if "Phase Offset" in n.inputs else "0"
                dir_ = n.bands_direction if n.wave_type == "BANDS" else n.rings_direction
                dir_ = {"SPHERICAL": "S", "DIAGONAL": "D"}.get(dir_, dir_)
                r = P.emit(f"wave {x} {sc_()} {c(n.inputs['Distortion'], 'float')} {fnum(det)} {dsc} {fnum(drough)} {phase} "
                           f"{n.wave_type} {dir_} {n.wave_profile}")
                return r, "color" if colour else "float"
            if t == "TEX_VORONOI":
                dims = {"2D": 2, "3D": 3}.get(n.voronoi_dimensions, 3)
                if n.voronoi_dimensions not in ("2D", "3D") or n.feature != "F1" or n.distance not in ("EUCLIDEAN", "MANHATTAN", "CHEBYCHEV"):
                    P.stat.setdefault("approx", []).append(f"voronoi {n.voronoi_dimensions} {n.feature} {n.distance} as F1")
                rnd = c(n.inputs["Randomness"], "float") if "Randomness" in n.inputs else "1"
                which = {"Distance": "dist", "Color": "color", "Position": "pos"}.get(name)
                if which is None:
                    raise Unsupported(f"voronoi output {name}")
                r = P.emit(f"voronoi {x} {sc_()} {rnd} {n.distance} {which} {dims}")
                return r, {"dist": "float", "color": "color", "pos": "vector"}[which]
            if t == "TEX_MAGIC":
                return P.emit(f"magic {x} {sc_()} {int(n.turbulence_depth)} {c(n.inputs['Distortion'], 'float')} "
                              f"{int(not colour)}"), "color" if colour else "float"
        if t == "OBJECT_INFO":
            # per object: place_program writes the object's own value for these ("objrand" / "objloc" / "objcol"); a material
            # on many objects (one BSDF for all) gets their mean
            P.stat["program_object_info"] = True
            if name == "Random":
                return P.emit("objrand"), "float"
            if name == "Location":
                return P.emit("objloc"), "vector"
            if name == "Color":
                return P.emit("objcol"), "color"
            return P.emit("const " + fnum(1.0 if name == "Alpha" else 0.0)), "float"
        if t == "AMBIENT_OCCLUSION":   # no occlusion term: the colour passes, AO reads as unoccluded
            if name == "Color":
                return c(n.inputs["Color"], "color"), "color"
            return P.emit("const 1"), "float"
        if t == "BEVEL":   # the rounded-edge normal: the shading normal (no rounding: an edge-wear mask reads "no edge")
            Li = np.asarray(L, float).T
            return P.emit("affine " + P.emit("nrm") + " " + " ".join(fnum(v) for v in Li.ravel()) + " 0 0 0"), "vector"
        if t == "VECTOR_ROTATE":
            vt = n.rotation_type
            ins_ = {i.name: skip_reroute(i) for i in n.inputs if i.enabled}
            if any(ins_[k].is_linked for k in ins_ if k != "Vector"):
                raise Unsupported("linked vector rotation")
            x = c(n.inputs["Vector"], "vector")
            cen = np.array(ins_["Center"].default_value, float) if "Center" in ins_ else np.zeros(3)
            if vt == "EULER_XYZ":
                rx, ry, rz = np.array(ins_["Rotation"].default_value, float)
                Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
                Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
                Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
                R = Rz @ Ry @ Rx
            else:
                ang = float(ins_["Angle"].default_value)
                ax = {"X_AXIS": [1, 0, 0], "Y_AXIS": [0, 1, 0], "Z_AXIS": [0, 0, 1]}.get(vt)
                ax = np.array(ax if ax is not None else ins_["Axis"].default_value, float)
                ax = ax / max(np.linalg.norm(ax), 1e-12)
                K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
            if getattr(n, "invert", False):
                R = R.T
            tr = cen - R @ cen
            return P.emit("affine " + x + " " + " ".join(fnum(v) for v in R.ravel()) + " " + " ".join(fnum(v) for v in tr)), "vector"
        raise Unsupported(f"node {t}")

    def program_xml(sock, name: str, kind: str, stat: dict, ind: str, squared: bool = False) -> str | None:
        """``<texture name=.. type="cyclestex">`` for a socket with procedural nodes, or None (none, or a node the program
        lacks: value_of's path)."""
        if not has_procedural(sock):
            return None
        trial = dict(stat)
        P = Prog(trial)
        try:
            out = compile_sock(P, sock, "color" if kind == "colour" else "float")
        except (Unsupported, KeyError, AttributeError, IndexError) as e:
            stat["procedural_fallback"] = f"{name}: {e}"[:120]
            stat.setdefault("procedural_fallbacks", []).append(f"{name}: {e}"[:120])   # every socket, not the last one only
            return None
        stat.clear()
        stat.update(trial)   # its coordinates and attributes, for the mesh writer
        if not P.ins or out != f"%{len(P.ins) - 1}":
            out = P.emit(f"const {out}")   # a constant or an earlier register as the result
        if kind == "colour":
            out = P.emit(f"sat {out}")
        elif squared:   # roughness r (0..1) as the microfacet alpha r^2, at least ALPHA_MIN
            r = P.emit(f"sat {out}")
            r = P.emit(f"math MULTIPLY {r} {r} 0")
            out = P.emit(f"math MAXIMUM {r} {fnum(ALPHA_MIN)} 0")
        stat["program"] = stat.get("program", 0) + 1
        refs = "".join(f'{ind}  <ref name="img{k}" id="{tid}" />\n' for k, tid in enumerate(P.imgs))
        old = value_of(sock)   # the earlier evaluation (noise at its mean): what the raster preview shows
        if P.imgs:
            preview = f'{ind}  <ref name="preview" id="{P.imgs[0]}" />\n'
        else:
            pv = [0.5] * 3 if old is None else ([float(x) for x in np.asarray(old.a).reshape(-1, old.a.shape[-1]).mean(0)[:3]]
                                                 if old.a is not None else [float(x) for x in (list(np.asarray(old.c).ravel()) * 3)[:3]])
            pv = [min(max(x, 0.0), 1.0) for x in pv]   # a reflectance (a height program's mean may pass 1: PH56's wave bump)
            preview = f'{ind}  <rgb name="preview" value="{rgb(pv)}" />\n'
        ramps = ""
        if P.ramps:
            ramps = f'{ind}  <string name="ramps" value="{" ".join(fnum(v) for tbl in P.ramps for v in tbl)}" />\n'
        return (f'{ind}<texture name="{name}" type="cyclestex">\n{ind}  <string name="program" value="{";".join(P.ins)}" />\n'
                f'{refs}{preview}{ramps}{ind}</texture>\n')

    EMISSION_TEX_MAX = 1024   # px, the longer side of a radiance map (a street card: 4K in Infinigen; 100 MB as float RGB)

    def emission_xml(color_sock, strength: float, ind: str) -> tuple[str, list] | None:
        """(the emitter's radiance element, its mean radiance) of an Emission colour socket. An image (a street card behind a
        window, a screen, a sign) is a linear EXR of colour x strength on the shape's UVs, at most EMISSION_TEX_MAX px: a
        bitmap radiance (area emitters sample it by its own distribution, built before the render is frozen). Flattened to its
        mean, the cafes' window cards showed a grey sheet where Cycles shows a street."""
        v = value_of(color_sock)
        if v is None:
            return None
        if v.a is None:
            rad = [float(c) * strength for c in np.asarray(v.c).ravel()[:3]]
            return f'{ind}<rgb name="radiance" value="{rgb(rad)}" />\n', rad
        a = np.clip(np.asarray(v.a, np.float32)[..., :3], 0.0, None) * float(strength)
        rad = [float(x) for x in a.reshape(-1, 3).mean(0)]
        if v.coord != "UV" or v.proj is not None or a.ndim != 3:
            report["textured_emission_flattened"] = report.get("textured_emission_flattened", 0) + 1
            return f'{ind}<rgb name="radiance" value="{rgb(rad)}" />\n', rad
        step = max(1, int(math.ceil(max(a.shape[:2]) / EMISSION_TEX_MAX)))
        if step > 1:   # box-filter down: the mean (the emitter's power) stays
            h, w = (a.shape[0] // step) * step, (a.shape[1] // step) * step
            a = a[:h, :w].reshape(h // step, step, w // step, step, 3).mean((1, 3))
        stem = f"tex_{hashlib.sha1(a.tobytes()).hexdigest()[:20]}_e"
        path = assets / f"{stem}.exr"
        if not path.exists():
            img = bpy.data.images.new(stem, a.shape[1], a.shape[0], alpha=False, float_buffer=True)
            px = np.ones((a.shape[0], a.shape[1], 4), np.float32)
            px[..., :3] = a[::-1]   # Blender's pixels: bottom row first; v.a runs top down (as write_tex's PNGs)
            img.pixels.foreach_set(px.ravel())
            img.filepath_raw, img.file_format = str(path), "OPEN_EXR"
            img.save()
            bpy.data.images.remove(img)
        report["textured_emission"] = report.get("textured_emission", 0) + 1
        return tex_xml("radiance", f"assets/{stem}.exr", v.uv or IDENT, False, ind), rad

    def write_tex(name: str, v: V, kind: str, ind: str, stat: dict, squared: bool = False) -> str:
        """A bitmap texture of an array value. An untouched image keeps its own bytes; else colours go out as 8-bit sRGB, normal
        maps as 8-bit raw, scalars as 16-bit (saved as .npy: the driver makes the PNG)."""
        if stat.setdefault("coord", v.coord) != v.coord:
            warn(f"material mixes {stat['coord']} and {v.coord} texture coordinates")
        if v.proj is not None:
            stat.setdefault("proj", v.proj)
        if v.src is not None and kind in ("colour", "normal"):
            path = image_file(v.src)
            if path:
                return tex_xml(name, path, v.uv or IDENT, kind != "colour", ind)
        if kind == "colour":
            arr, tag, ext = (linear_to_srgb(np.clip(v.a, 0, None)) * 255 + 0.5).astype(np.uint8), "c", "jpg"  # smooth composites: JPEG q95
        elif kind == "normal":
            arr, tag, ext = (np.clip(v.a, 0, 1) * 255 + 0.5).astype(np.uint8), "n", "png"
        else:  # roughness / metallic / alpha: smooth, 1024 px is enough (the driver shrinks them)
            g = np.clip(v.a[..., 0] if v.a.ndim == 3 else v.a, 0, 1)
            arr, tag, ext = ((np.maximum(g ** 2, ALPHA_MIN) if squared else g) * 65535 + 0.5).astype(np.uint16), "s2" if squared else "s", "png"
        stem = f"tex_{hashlib.sha1(arr.tobytes() + tag.encode()).hexdigest()[:20]}_{tag[0]}"
        if not (assets / f"{stem}.{ext}").exists() and not (assets / f"{stem}.npy").exists():
            np.save(assets / f"{stem}.npy", arr)
        return tex_xml(name, f"assets/{stem}.{ext}", v.uv or IDENT, kind != "colour", ind)

    # ------------------------------------------------ materials -> Mitsuba bsdf xml
    def tex_xml(name: str, path: str, uv: list, raw: bool, ind: str) -> str:
        """A bitmap texture; ``uv`` is Blender's 3x3 coordinate matrix (v up). Mitsuba's PLY loader does not flip v and its images
        run top down, so the matrix written is flipped: v' = 1 - v (checked on PH19's "16" graffiti: IoU 0.95 against Cycles,
        0.35 without)."""
        m = np.array(uv, dtype=float).reshape(3, 3)
        m = np.array([[1.0, 0, 0], [0, -1.0, 1.0], [0, 0, 1.0]]) @ m
        s = f'{ind}<texture name="{name}" type="bitmap">\n{ind}  <string name="filename" value="{path}" />\n'
        if raw:
            s += f'{ind}  <boolean name="raw" value="true" />\n'
        s += f'{ind}  <transform name="to_uv"><matrix value="{" ".join(f(v) for v in m.ravel())}" /></transform>\n'
        return s + f"{ind}</texture>\n"

    def spec(sock, name: str, ind: str, kind: str, stat: dict, squared: bool = False):
        """A pplastic / conductor parameter of a socket: (xml, constant or None). ``kind``: colour | scalar."""
        if cfg.get("procedural", True) and (cur_mat[0] is None or cur_mat[0].name not in no_program):
            prog = program_xml(sock, name, kind, stat, ind, squared)
            if prog is not None:
                stat["textured"] = stat.get("textured", 0) + 1
                return prog, None
        v = value_of(sock)
        if v is None:
            stat["unsupported"] = stat.get("unsupported", 0) + 1
            dv = getattr(skip_reroute(sock), "default_value", 0.5)
            v = const(dv if hasattr(dv, "__len__") else float(dv))
        if v.a is None:
            c = [float(x) for x in np.asarray(v.c).ravel()]
            if kind == "colour":
                c = (c * 3)[:3] if len(c) == 1 else c[:3]
                return f'{ind}<rgb name="{name}" value="{rgb(c)}" />\n', c
            return f'{ind}<float name="{name}" value="{f(max(c[0] ** 2, ALPHA_MIN) if squared else c[0])}" />\n', c[0]
        stat["textured"] = stat.get("textured", 0) + 1
        return write_tex(name, v, kind, ind, stat, squared), None

    def gulbrandsen(r) -> tuple[list, list]:
        r = [min(max(float(c), 0.0), 0.995) for c in r]
        return [(1 - c) / (1 + c) for c in r], [2 * math.sqrt(c) / math.sqrt(1 - c) for c in r]

    def scalar_const(sock, default=0.0):
        v = value_of(sock)
        return (float(np.asarray(v.c).ravel()[0]), True) if v is not None and v.a is None else (default, False)

    alpha_of: dict[str, V] = {}  # material name -> its alpha texture (cutouts are cut from it)
    emission_img: dict[str, tuple[V, float]] = {}  # material name -> (its emission image, strength): the glowing part is cut from it
    cutting = [False]  # while True, an alpha texture does not make a mask: the shape's geometry is cut instead

    def principled(node, stat: dict) -> tuple[str, list | None]:
        ind = "      "
        base = node.inputs["Base Color"]
        rough = node.inputs["Roughness"]
        metal, metal_const = scalar_const(node.inputs["Metallic"])
        trans, _ = scalar_const(node.inputs["Transmission Weight"])
        ior = float(node.inputs["IOR"].default_value) if not node.inputs["IOR"].is_linked else 1.5
        if ior < 1.0:
            # Blender's F0 = ((ior - 1) / (ior + 1))^2 is the same at 1 / ior; Mitsuba's int_ior must be above 1. IOR 0 (HSSD's
            # tables) is F0 = 1, a white mirror coat in Cycles: 1 / ior capped at 50 (F0 0.92). REF_PH64's tables came out black.
            stat["ior_inverted"] = round(ior, 4)
            ior = min(1.0 / max(ior, 1e-6), 50.0)
        elif ior < 1.0005:
            ior = 1.0005
        # Specular IOR Level scales F0 by twice its value (0.5: as the IOR says), the IOR then being the one of that F0 (Cycles'
        # principled closure). HSSD's assets pair IOR 0 with a level near 0.13: F0 0.27, a glazed ceramic; read as F0 0.92
        # GYEONGGI14_11's white vases and cups were chrome and its floors wet.
        sl_ = node.inputs.get("Specular IOR Level")
        level = float(sl_.default_value) if sl_ is not None and not sl_.is_linked else 0.5
        if abs(level - 0.5) > 1e-3:
            f0 = min(max(((ior - 1.0) / (ior + 1.0)) ** 2 * 2.0 * level, 0.0), 0.92)
            stat["specular_level"] = round(level, 4)
            ior = max((1.0 + math.sqrt(f0)) / (1.0 - math.sqrt(f0)), 1.0005)
        emission = None
        es = node.inputs["Emission Strength"]
        if not es.is_linked and float(es.default_value) > 0:
            emission = emission_xml(node.inputs["Emission Color"], float(es.default_value), "      ")
            if emission is not None and max(emission[1]) <= 0:
                emission = None
        if trans >= 0.5:
            rv, _ = scalar_const(rough, 0.1)
            stat["class"] = "dielectric"
            tint = value_of(base)
            tint_xml = ""
            if tint is not None and tint.a is None and min(tint.c[:3]) < 0.95:
                # Cycles' Principled tints each crossing by the square root of the Base Color, so a pane (in and out) has the colour once
                # (kernel/svm/closure.h, transmission_tint); a Glass BSDF by its Color itself (below). The plain colour here made
                # BUNDANG11_08's blue lift (0.16 0.28 0.40) black and its windows 10 % darker
                tint_xml = f'{ind}  <rgb name="specular_transmittance" value="{rgb(np.sqrt(np.clip(tint.c[:3], 0.0, 1.0)))}" />\n'
            if rv >= 0.15:
                core = f'{ind}<bsdf type="roughdielectric">\n{ind}  <float name="int_ior" value="{f(ior, 4)}" />\n' \
                       f'{ind}  <float name="alpha" value="{f(rv ** 2)}" />\n{tint_xml}{ind}</bsdf>\n'
            else:
                core = f'{ind}<bsdf type="dielectric">\n{ind}  <float name="int_ior" value="{f(ior, 4)}" />\n{tint_xml}{ind}</bsdf>\n'
            return core, emission
        diffuse, bcol = spec(base, "diffuse_reflectance", ind + "    ", "colour", stat)
        alpha_xml, _ = spec(rough, "alpha", ind + "    ", "scalar", stat, squared=True)
        plastic = f'{ind}<bsdf type="pplastic">\n{ind}  <float name="int_ior" value="{f(ior, 4)}" />\n{diffuse}{alpha_xml}{ind}</bsdf>\n'
        two = lambda body: f'{ind}<bsdf type="twosided">\n{body}{ind}</bsdf>\n'  # mask / normalmap wrap it: twosided cannot nest a mask
        if metal_const and metal <= 0.05:
            stat["class"] = "pplastic"
            core = plastic
        else:
            if bcol is not None:
                eta, k = gulbrandsen(bcol)
                spec_xml = f'{ind}    <rgb name="eta" value="{rgb(eta)}" />\n{ind}    <rgb name="k" value="{rgb(k)}" />\n'
            else:  # a textured metal: aluminium's optics, the texture as its reflectance
                spec_xml = f'{ind}    <string name="material" value="Al" />\n' + \
                    spec(base, "specular_reflectance", ind + "    ", "colour", stat)[0]
            conductor = f'{ind}<bsdf type="roughconductor">\n{spec_xml}{alpha_xml}{ind}</bsdf>\n'
            if metal_const and metal >= 0.95:
                stat["class"] = "roughconductor"
                core = conductor
            else:
                stat["class"] = "blend(pplastic, roughconductor)"
                w_xml, _ = spec(node.inputs["Metallic"], "weight", ind + "  ", "scalar", stat)
                core = f'{ind}<bsdf type="blendbsdf">\n{w_xml}{plastic}{conductor}{ind}</bsdf>\n'
        core = two(core)
        av = value_of(node.inputs["Alpha"])
        a_prog = None
        if skip_reroute(node.inputs["Alpha"]).is_linked and (av is None or av.a is None):
            # a procedural alpha (the window leaf card's noise through a ramp read as a constant 0: no card, no tree shadow):
            # its program, when there is one
            a_xml, a_c = spec(node.inputs["Alpha"], "opacity", ind + "  ", "scalar", stat)
            if a_c is None:
                a_prog = a_xml
            elif av is None:
                av = const(float(a_c))
        if a_prog is not None:
            stat["alpha_program"] = True
            core = f'{ind}<bsdf type="mask">\n{a_prog}{core}{ind}</bsdf>\n'
        elif av is not None and av.a is None and float(av.c[0]) < 0.99:
            core = f'{ind}<bsdf type="mask">\n{ind}  <float name="opacity" value="{f(av.c[0])}" />\n{core}{ind}</bsdf>\n'
        elif av is not None and av.a is not None:
            alpha_of[stat["name"]] = av
            stat["alpha_texture"] = True
            if not cutting[0]:
                core = f'{ind}<bsdf type="mask">\n{write_tex("opacity", av, "scalar", ind + "  ", stat)}{core}{ind}</bsdf>\n'
        tv = normal_texture(node.inputs["Normal"], stat)
        if tv is not None:
            core = f'{ind}<bsdf type="normalmap">\n{write_tex("normalmap", tv, "normal", ind + "  ", stat)}{core}{ind}</bsdf>\n'
            stat["normalmap"] = True
        # a Bump over a procedural height (bricks, noise): Mitsuba's bumpmap over that height as a program, its gradient
        # taken per lookup (cyclestex eval_1_grad), so the relief is as sharp as Blender's
        ns_ = skip_reroute(node.inputs["Normal"])
        if ns_.is_linked and ns_.links[0].from_node.type == "BUMP":
            bn = ns_.links[0].from_node
            hs_ = skip_reroute(bn.inputs["Height"])
            if hs_.is_linked and has_procedural(hs_):
                st_, _ = scalar_const(bn.inputs["Strength"], 1.0)
                di_, _ = scalar_const(bn.inputs["Distance"], 1.0)
                if st_ <= 0.0:
                    # a strength that reads 0 (BUNDANG11_10's walls: a mask of the tiled band, 0 on the plaster) is no bump; the
                    # bumpmap written for it left the one wall that has a UV map black
                    stat["bump_ignored"] = "strength 0"
                else:
                    core = bump_wrap(core, hs_, di_ * (-1.0 if bn.invert else 1.0), stat, ind, strength=st_)
        if ns_.is_linked and not stat.get("normalmap") and not stat.get("bumpmap"):
            stat["bump_ignored"] = True
        return core, emission

    def bump_wrap(core: str, height_sock, scale: float, stat: dict, ind: str, strength: float = 1.0) -> str:
        """``core`` under Mitsuba's bumpmap of a height socket (a program, or a bitmap of an image height) at ``scale``
        metres per unit of height; ``core`` unchanged when the height cannot be written. ``strength``: Cycles' Bump mixes
        the bumped normal with the surface's by it (not a scale); a program applies it (cyclestex bump_strength)."""
        tex = program_xml(height_sock, "height", "scalar", stat, ind + "  ")
        if tex is not None:
            tex = tex.replace('<string name="program"', f'<float name="bump_strength" value="{f(strength)}" />\n{ind}    '
                              f'<float name="bump_distance" value="{f(scale)}" />\n{ind}    <string name="program"', 1)
            scale = 1.0
        else:
            hv = value_of(height_sock)
            if hv is None or hv.a is None:
                return core
            tex = write_tex("height", hv, "scalar", ind + "  ", stat)
            scale *= strength   # a bitmap's gradient cannot be mixed: scaled (the same for gentle slopes)
        stat["bumpmap"] = round(float(scale), 5)
        stat["bump_strength"] = round(float(strength), 4)
        return (f'{ind}<bsdf type="bumpmap">\n{tex}{ind}  <float name="scale" value="{f(scale)}" />\n'
                f'{core}{ind}</bsdf>\n')

    def normal_texture(sock, stat: dict, depth: int = 0):
        """The tangent-space normal map (a V of 0..1 RGB) a BSDF's Normal input amounts to, or None.
        Normal Map node: its Strength blends the map's normal with the surface's, n' = normalize((1 - s) z + s n) (full
        strength made CS03's and PH20's polished floors ripple). Bump node over an image height: the height's slope per texel,
        the texture taken as one metre a uv unit, times Strength x Distance (Blender's bump in metres); a Bump fed by a normal
        map keeps that map under it. A procedural height (noise) stays ignored."""
        sock = skip_reroute(sock)
        if not sock.is_linked or depth > 4:
            return None
        nd = sock.links[0].from_node
        if nd.type == "NORMAL_MAP":
            if getattr(nd, "space", "TANGENT") != "TANGENT":
                stat["normalmap_space_ignored"] = nd.space
                return None
            tv = value_of(nd.inputs["Color"])
            if tv is None or tv.a is None:
                return None
            st_, ok_ = scalar_const(nd.inputs["Strength"], 1.0)
            if ok_ and abs(st_ - 1.0) > 1e-3:
                n_ = tv.a[..., :3].astype(np.float32) * 2 - 1
                n_ = (1 - st_) * np.array([0, 0, 1], np.float32) + st_ * n_
                n_ /= np.maximum(np.linalg.norm(n_, axis=-1, keepdims=True), 1e-6)
                stat["normalmap_strength"] = round(st_, 3)
                return V(a=(n_ * 0.5 + 0.5).astype(np.float32), uv=tv.uv, coord=tv.coord, proj=tv.proj)
            return tv
        if nd.type == "BUMP":
            hv = value_of(nd.inputs["Height"])
            under = normal_texture(nd.inputs["Normal"], stat, depth + 1)
            if hv is None or hv.a is None:
                if under is not None:
                    stat["bump_procedural_ignored"] = True
                return under
            st_, _ = scalar_const(nd.inputs["Strength"], 1.0)
            ds_, _ = scalar_const(nd.inputs["Distance"], 1.0)
            h_ = hv.a[..., :3].mean(-1).astype(np.float32) if hv.a.ndim == 3 else hv.a.astype(np.float32)
            hh, ww = h_.shape
            if getattr(nd, "invert", False):
                h_ = -h_
            # slope = d(height x distance) / d(world): a texel is 1 / (size x texture units per metre) metres. A projected
            # texture (Object / World coordinates through a Mapping) repeats at its scale: PH24's brick, ~3 a metre,
            # came out almost flat when one unit was taken as a metre; uv (unknown size) stays one metre a unit
            per_m = 1.0
            if hv.proj and hv.proj.get("M"):
                M3 = np.asarray(hv.proj["M"], float).reshape(3, 3)
                per_m = float(np.clip(np.linalg.norm(M3, axis=1).mean(), 0.05, 50.0))
            elif hv.uv is not None and list(hv.uv) != IDENT:
                per_m = float(np.clip(np.hypot(hv.uv[0], hv.uv[3]), 0.05, 50.0))
            stat["bump_texture_per_m"] = round(per_m, 3)
            gx = (np.roll(h_, -1, 1) - np.roll(h_, 1, 1)) * 0.5 * ww * per_m * ds_ * st_
            gy = (np.roll(h_, -1, 0) - np.roll(h_, 1, 0)) * 0.5 * hh * per_m * ds_ * st_
            gx, gy = np.clip(gx, -4, 4), np.clip(gy, -4, 4)
            n_ = np.stack([-gx, gy, np.ones_like(gx)], -1)     # rows run top down (v down): + y is - row
            if under is not None and under.a is not None and under.a.shape[:2] == h_.shape:
                b_ = under.a[..., :3] * 2 - 1
                n_ = np.stack([b_[..., 0] - gx, b_[..., 1] + gy, b_[..., 2]], -1)
            n_ /= np.maximum(np.linalg.norm(n_, axis=-1, keepdims=True), 1e-6)
            stat["bump_from_image"] = True
            return V(a=(n_ * 0.5 + 0.5).astype(np.float32), uv=hv.uv, coord=hv.coord, proj=hv.proj)
        return None

    # ------------------------------------------------ a water film (a puddle laid over the ground)
    # Blender's puddle: Mix(Transparent, Mix(Fresnel: Mix(Transparent, dark Diffuse), Glossy 0)), its outer factor fading the
    # film out towards the mesh's rim. Mitsuba cannot show what is under a transmitting film here: a shadow ray stops at it
    # and path_nocaustics drops light that reaches a rough surface through a specular one, so the ground under it would be
    # black. Taking the first non-transparent branch (as for other mixes) left the dark Diffuse alone: a matt slab over the wet
    # road (PH56). It is written as what it looks like instead: an opaque smooth coat (pplastic at ALPHA_MIN: Fresnel mirror
    # reflection, polarized) over a dark body, the mesh cut where the fade is under a half (clip_triangles).
    FILM_GROUND = 0.05   # the wet ground seen through the film (assumed: the film does not know what lies under it)
    film_cut: dict = {}  # material name -> opacity(uv) of its fade

    def uv_scalar(sock, depth: int = 0):
        """A function uv (n, 2) -> values (n,), or vectors (n, 3), of a socket whose graph reads only the mesh's uv; None otherwise."""
        sock = skip_reroute(sock)
        if not sock.is_linked:
            dv = sock.default_value
            if hasattr(dv, "__len__"):
                a = np.array(list(dv)[:3], dtype=float)
                return lambda uv: np.broadcast_to(a, (len(uv), 3))
            return lambda uv, x=float(dv): np.full(len(uv), x)
        if depth > 16:
            return None
        n, out = sock.links[0].from_node, sock.links[0].from_socket.name
        t = n.type
        if t == "UVMAP" or (t == "TEX_COORD" and out == "UV"):
            return lambda uv: np.concatenate([uv, np.zeros((len(uv), 1))], axis=1)
        if t == "VALUE":
            return lambda uv, x=float(n.outputs[0].default_value): np.full(len(uv), x)
        if t == "VECT_MATH":
            a, b = uv_scalar(n.inputs[0], depth + 1), uv_scalar(n.inputs[1], depth + 1)
            if a is None or b is None:
                return None
            return {"SUBTRACT": lambda uv: a(uv) - b(uv), "ADD": lambda uv: a(uv) + b(uv), "MULTIPLY": lambda uv: a(uv) * b(uv),
                    "LENGTH": lambda uv: np.linalg.norm(a(uv), axis=1),
                    "DISTANCE": lambda uv: np.linalg.norm(a(uv) - b(uv), axis=1)}.get(n.operation)
        if t == "MATH":
            xs = [uv_scalar(i, depth + 1) for i in n.inputs[:3] if i.enabled]
            ops = {"ADD": lambda a, b: a + b, "SUBTRACT": lambda a, b: a - b, "MULTIPLY": lambda a, b: a * b,
                   "DIVIDE": lambda a, b: a / np.where(b == 0, 1e-9, b), "MINIMUM": np.minimum, "MAXIMUM": np.maximum,
                   "POWER": lambda a, b: np.power(np.maximum(a, 0), b)}
            if None in xs or len(xs) != 2 or n.operation not in ops:
                return None
            op, clamp = ops[n.operation], n.use_clamp
            return lambda uv: np.clip(op(xs[0](uv), xs[1](uv)), 0, 1) if clamp else op(xs[0](uv), xs[1](uv))
        if t == "MAP_RANGE" and n.data_type == "FLOAT" and n.interpolation_type in ("LINEAR", "SMOOTHSTEP", "SMOOTHERSTEP"):
            v = uv_scalar(node_input(n, "Value", "Value"), depth + 1)
            edges = [skip_reroute(node_input(n, k, k.replace(" ", "_"))) for k in ("From Min", "From Max", "To Min", "To Max")]
            if v is None or any(e.is_linked for e in edges):
                return None
            f0, f1, t0, t1 = (float(e.default_value) for e in edges)
            kind, clamp = n.interpolation_type, n.clamp

            def mr(uv):
                x = (v(uv) - f0) / (f1 - f0 if f1 != f0 else 1e-9)
                if kind != "LINEAR":
                    x = np.clip(x, 0, 1)
                    x = x * x * (3 - 2 * x) if kind == "SMOOTHSTEP" else x * x * x * (x * (x * 6 - 15) + 10)
                elif clamp:
                    x = np.clip(x, 0, 1)
                return t0 + x * (t1 - t0)
            return mr
        return None

    def water_film(shader, stat: dict) -> str | None:
        """The BSDF of a Mix Shader tree that is a water film (see above), or None. Its fade goes to ``film_cut``."""
        fade, glossy, fresnel, body = [], None, None, []   # body: (leaf, its share) of what the Fresnel mix leaves to the film

        def linked(i):
            s = skip_reroute(i)
            return s.links[0].from_node if s.is_linked else None

        def walk(node, share, under_fresnel, depth=0) -> bool:
            nonlocal glossy, fresnel
            if node is None or depth > 6:
                return False
            if node.type == "BSDF_TRANSPARENT" or node.type in ("BSDF_DIFFUSE",):
                if under_fresnel:
                    body.append((node, share))
                return True   # (a Transparent above the Fresnel mix: the fade's other side)
            if node.type != "MIX_SHADER":
                return False
            fs, a, b = skip_reroute(node.inputs[0]), linked(node.inputs[1]), linked(node.inputs[2])
            src = fs.links[0].from_node if fs.is_linked else None
            if src is not None and src.type in ("FRESNEL", "LAYER_WEIGHT"):
                gl = b if b is not None and b.type in ("BSDF_GLOSSY", "BSDF_ANISOTROPIC") else None
                if gl is None or glossy is not None or scalar_const(gl.inputs["Roughness"], 1.0)[0] > 0.1:
                    return False
                glossy, fresnel = gl, src
                return walk(a, share, True, depth + 1)
            if src is None:
                w = float(fs.default_value)
                return walk(a, share * (1 - w), under_fresnel, depth + 1) and walk(b, share * w, under_fresnel, depth + 1)
            # a varying factor: the fade, with Transparent on one side
            if under_fresnel or a is None or b is None or (a.type == "BSDF_TRANSPARENT") == (b.type == "BSDF_TRANSPARENT"):
                return False
            fade.append((node.inputs[0], b.type != "BSDF_TRANSPARENT"))
            return walk(b if a.type == "BSDF_TRANSPARENT" else a, share, False, depth + 1)

        if not walk(shader, 1.0, False) or glossy is None or len(fade) > 1:
            return None
        through = sum(w for n_, w in body if n_.type == "BSDF_TRANSPARENT")
        if through <= 0.0:
            return None   # nothing shows through it: an ordinary glossy surface, the other path's
        col = np.full(3, FILM_GROUND * through)
        for n_, w in body:
            if n_.type == "BSDF_DIFFUSE":
                v = value_of(n_.inputs["Color"])
                col = col + w * (np.asarray(v.c, float)[:3] if v is not None and v.a is None else 0.02)
        ior = float(fresnel.inputs["IOR"].default_value) if fresnel.type == "FRESNEL" and not fresnel.inputs["IOR"].is_linked else 1.33
        stat["class"] = "water film (pplastic coat)"
        stat["film_through"] = round(float(through), 3)
        if fade:
            fn = uv_scalar(fade[0][0])
            if fn is not None:
                film_cut[stat["name"]] = fn if fade[0][1] else (lambda uv, g=fn: 1.0 - g(uv))
                stat["film_fade"] = "cut at half"
            else:
                stat["film_fade"] = "ignored (not a function of the uv alone)"
        return ('    <bsdf type="twosided">\n      <bsdf type="pplastic">\n'
                f'        <float name="int_ior" value="{f(ior, 4)}" />\n'
                f'        <rgb name="diffuse_reflectance" value="{rgb(col)}" />\n'
                f'        <float name="alpha" value="{f(ALPHA_MIN)}" />\n      </bsdf>\n    </bsdf>\n')

    def clip_triangles(P, N, UV, fn, level: float = 0.5):
        """Triangle corners (three rows a triangle) kept where fn(uv) >= level; a triangle the level crosses is cut along it
        (the crossing on an edge found by bisection in uv: the fade is not linear along it)."""
        A = np.concatenate([P, N, UV], axis=1).astype(np.float64).reshape(-1, 3, 8)
        inside = (np.asarray(fn(A[..., 6:8].reshape(-1, 2)), dtype=float).reshape(-1, 3) - level) >= 0
        cnt = inside.sum(1)
        out = [A[cnt == 3].reshape(-1, 8)]

        def cross(a, b):   # a inside, b outside: the point between them at the level
            lo, hi = np.zeros(len(a)), np.ones(len(a))
            for _ in range(20):
                mid = (lo + hi) / 2
                ok = np.asarray(fn(a[:, 6:8] + (b[:, 6:8] - a[:, 6:8]) * mid[:, None]), dtype=float) - level >= 0
                lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
            return a + (b - a) * ((lo + hi) / 2)[:, None]
        for k in range(3):
            sel = (cnt == 1) & inside[:, k]   # one corner inside: the tip
            if sel.any():
                a, b, c_ = A[sel, k], A[sel, (k + 1) % 3], A[sel, (k + 2) % 3]
                out.append(np.stack([a, cross(a, b), cross(a, c_)], axis=1).reshape(-1, 8))
            sel = (cnt == 2) & ~inside[:, k]  # one corner outside: the rest, two triangles
            if sel.any():
                o_, a, b = A[sel, k], A[sel, (k + 1) % 3], A[sel, (k + 2) % 3]
                pa, pb = cross(a, o_), cross(b, o_)
                out.append(np.stack([a, b, pb, a, pb, pa], axis=1).reshape(-1, 8))
        R = np.concatenate(out)
        return R[:, :3], R[:, 3:6], R[:, 6:8]

    cache: dict[tuple, tuple[str, list | None]] = {}

    DIFFUSE_LIKE = ("BSDF_DIFFUSE", "BSDF_TRANSLUCENT", "BSDF_TOON", "BSDF_VELVET", "SUBSURFACE_SCATTERING")

    def volume_only(m) -> bool:
        """A node material whose active output has a Volume and no Surface (Cycles draws no surface for it)."""
        if m is None or not m.use_nodes or m.node_tree is None:
            return False
        out_ = next((n for n in m.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        return (out_ is not None and not skip_reroute(out_.inputs["Surface"]).is_linked
                and skip_reroute(out_.inputs["Volume"]).is_linked)

    def material(m, cutout: bool = False) -> tuple[str, list | None]:
        """(bsdf xml, emission radiance or None) of a material (cached); ``cutout``: no mask for an alpha texture."""
        if m is None:
            return default_bsdf(), None
        if (m.name, cutout) in cache:
            return cache[(m.name, cutout)]
        cutting[0] = cutout
        cur_mat[0] = m
        approx_nodes.clear()
        stat: dict = {"name": m.name}
        out_node = next((n for n in m.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None) if m.use_nodes else None
        shader = skip_reroute(out_node.inputs["Surface"]).links[0].from_node if out_node and skip_reroute(out_node.inputs["Surface"]).is_linked else None
        res = (default_bsdf(), None)
        emission = None
        film = water_film(shader, stat) if shader is not None and shader.type == "MIX_SHADER" else None
        if film is not None:
            shader = None
        gloss_coat = None
        if shader is not None and shader.type == "MIX_SHADER":  # Transparent + Principled (glass that shadow rays pass): the Principled
            branches = [skip_reroute(i).links[0].from_node for i in shader.inputs[1:] if skip_reroute(i).is_linked]
            kinds = {b.type for b in branches}
            if len(branches) == 2 and kinds & {"BSDF_GLOSSY", "BSDF_ANISOTROPIC"} and kinds & set(DIFFUSE_LIKE):
                # Diffuse + Glossy (a varnished or polished floor): the diffuse body under a coat as rough as the Glossy
                gloss_coat = next(b for b in branches if b.type in ("BSDF_GLOSSY", "BSDF_ANISOTROPIC"))
                shader = next(b for b in branches if b.type in DIFFUSE_LIKE)
                stat["mix"] = "diffuse + glossy coat"
            # else: shade() takes it (a blend of two surfaces, or its first non-transparent branch)
        def fresnel_share(sock, stat: dict) -> float | None:
            """A Mix factor c * Fresnel(ior) through Math nodes, Backfacing read as 0 (the front: architectural glass,
            ``Fresnel * (1 - Backfacing)``, BUNDANG11_02's and SEOUL9_06's panes): c times Fresnel's cosine-weighted mean
            over the hemisphere, as a constant share. None for any other factor."""
            ops = {"ADD": lambda x, y: x + y, "SUBTRACT": lambda x, y: x - y, "MULTIPLY": lambda x, y: x * y,
                   "DIVIDE": lambda x, y: x / y if y else 0.0, "MINIMUM": min, "MAXIMUM": max}
            ior = []

            def ev(s, F, depth=0):   # the factor's value for Fresnel = F, or None
                s = skip_reroute(s)
                if not s.is_linked:
                    return float(s.default_value)
                n_, out = s.links[0].from_node, s.links[0].from_socket.name
                if depth > 8:
                    return None
                if n_.type == "FRESNEL" and not n_.inputs["IOR"].is_linked:
                    ior.append(float(n_.inputs["IOR"].default_value))
                    return F
                if n_.type == "NEW_GEOMETRY" and out == "Backfacing":
                    return 0.0
                if n_.type == "MATH" and n_.operation in ops and not n_.use_clamp:
                    x, y = (ev(i, F, depth + 1) for i in n_.inputs[:2])
                    return None if x is None or y is None else ops[n_.operation](x, y)
                return None

            f0, f1 = ev(sock, 0.0), ev(sock, 1.0)
            if f0 is None or f1 is None or abs(f0) > 1e-6 or not ior or len(set(ior)) > 1 or ior[0] <= 1.0:
                return None
            n = ior[0]
            ci = np.linspace(1e-4, 1.0, 2000)   # cos of the incidence angle; unpolarized dielectric Fresnel
            ct = np.sqrt(np.clip(1 - (1 - ci ** 2) / n ** 2, 0, 1))
            fr = 0.5 * (((ci - n * ct) / (ci + n * ct)) ** 2 + ((n * ci - ct) / (n * ci + ct)) ** 2)
            mean = float(np.trapz(fr * 2 * ci, ci))
            stat["fresnel_share"] = {"scale": round(f1, 4), "ior": n, "mean_fresnel": round(mean, 4)}
            return f1 * mean

        def thin_sheet(node, stat: dict) -> str | None:
            """Mix(constant, Transparent, a smooth Glossy), mostly transparent: a window pane made of one face (Infinigen's
            ``shader_window_glass``, the GEN scenes' ``ir_bg_glass``). A ``mask`` over a mirror, which is that mix: the ray
            goes straight on (its polarization kept) with the Transparent's share and colour, and reflects with the Glossy's.
            Not ``thindielectric``: in the polarized variants it depolarizes what is seen through it. (Taken as its
            non-transparent branch, as other Transparent mixes are, every such window was a perfect mirror that kept the
            daylight out.)"""
            fs, a, b = (skip_reroute(i) for i in node.inputs[:3])
            if not (a.is_linked and b.is_linked):
                return None
            n1, n2 = a.links[0].from_node, b.links[0].from_node
            share = float(fs.default_value) if not fs.is_linked else fresnel_share(fs, stat)
            if share is None:
                return None
            if n1.type != "BSDF_TRANSPARENT":
                n1, n2, share = n2, n1, 1.0 - share
            rough = scalar_const(n2.inputs["Roughness"], 1.0)[0] if n2.type in ("BSDF_GLOSSY", "BSDF_ANISOTROPIC") else 1.0
            if n1.type != "BSDF_TRANSPARENT" or not 0.0 < share <= 0.5 or rough > 0.1:
                return None

            def colour(sock) -> np.ndarray:
                v_ = value_of(sock)
                if v_ is None:
                    return np.ones(3)
                return np.clip(np.asarray(v_.c if v_.a is None else v_.a.reshape(-1, v_.a.shape[-1]).mean(0), float).ravel()[:3], 0, 1)

            # mask: opacity * mirror + (1 - opacity) * straight on, so 1 - opacity = what the Transparent lets through
            opacity = np.clip(1.0 - (1.0 - share) * colour(n1.inputs["Color"]), 1e-4, 1.0)
            mirror = np.clip(share * colour(n2.inputs["Color"]) / opacity, 0.0, 1.0)

            def value(name: str, v_: np.ndarray, ind: str) -> str:   # a plain number where grey: the same in near-infrared
                if np.ptp(v_) < 1e-4:
                    return f'{ind}<float name="{name}" value="{float(v_[0]):.5f}" />\n'
                return f'{ind}<rgb name="{name}" value="{rgb(v_)}" />\n'

            stat["class"] = "mask (transparent + glossy)"
            report["thin_windows"] = report.get("thin_windows", 0) + 1
            return ('    <bsdf type="mask">\n' + value("opacity", opacity, "      ") +
                    '      <bsdf type="twosided">\n        <bsdf type="roughconductor">\n'
                    '          <string name="material" value="none" />\n'
                    f'          <float name="alpha" value="{max(float(rough) ** 2, 0.001):.5f}" />\n'
                    + value("specular_reflectance", mirror, "          ") +
                    '        </bsdf>\n      </bsdf>\n    </bsdf>\n')

        def shade(shader, gloss_coat, top: bool) -> tuple[str, list | None]:
            """(bsdf xml, emission) of a shader node, through groups, Add and Mix shaders; ``top``: the material's own
            surface shader (the output's Displacement bumps it)."""
            res = (default_bsdf(), None)
            emission = None
            for _ in range(8):  # groups and mixes inside groups (PH37's trees: Group -> Mix(Diffuse, Translucent)): the first non-transparent branch
                if shader is not None and shader.type == "GROUP" and shader.node_tree is not None:
                    group_ctx.append(shader)
                    shader = group_shader(shader)
                    stat["group"] = True
                elif shader is not None and shader.type == "MIX_SHADER":
                    sheet = thin_sheet(shader, stat)
                    if sheet is not None:
                        return sheet, None
                    mixed = mix_of(shader, stat)
                    if mixed is not None:
                        return mixed
                    # Mix(surface, Transparent) by Light Path "Is Shadow Ray": shadow rays go through it (Infinigen's window
                    # panes and the street card outside them): the shape's id says so (shadowpass_, the renderer's shadow_pass)
                    # (the same for Mix by "Is Camera Ray" whose other side is Transparent: shadow rays take that side)
                    fs_ = skip_reroute(shader.inputs[0])
                    if fs_.is_linked and fs_.links[0].from_node.type == "LIGHT_PATH":
                        side_ = {"Is Shadow Ray": 2, "Is Camera Ray": 1}.get(fs_.links[0].from_socket.name)
                        s2_ = skip_reroute(shader.inputs[side_]) if side_ else None
                        if s2_ is not None and s2_.is_linked and s2_.links[0].from_node.type == "BSDF_TRANSPARENT":
                            stat["shadow_pass"] = True
                    branches = [skip_reroute(i).links[0].from_node for i in shader.inputs[1:] if skip_reroute(i).is_linked]
                    shader = next((b for b in branches if b.type != "BSDF_TRANSPARENT"), None)
                elif shader is not None and shader.type == "ADD_SHADER":   # a BSDF plus a glow: the BSDF (the glow is not an emitter here)
                    branches = [skip_reroute(i).links[0].from_node for i in shader.inputs if skip_reroute(i).is_linked]
                    shader = next((b for b in branches if b.type not in ("BSDF_TRANSPARENT", "EMISSION")), branches[0] if branches else None)
                    stat["add_shader"] = True
                else:
                    break
            if shader is not None and shader.type == "BSDF_PRINCIPLED":
                core, emission = principled(shader, stat)
                # (only when Blender bumps it alone: under "Displacement and Bump" its bump is the residual the vertices miss, and
                # the whole height as a bump on top of the moved vertices turned RURAL_04's walls black at the stones' edges)
                if top and out_node is not None and getattr(m, "displacement_method", "BUMP") == "BUMP":
                    # the output's Displacement: Blender shades it as a bump (all three methods); the relief bake moves the
                    # vertices too for BOTH / DISPLACEMENT
                    ds_ = skip_reroute(out_node.inputs["Displacement"])
                    if ds_.is_linked and ds_.links[0].from_node.type == "DISPLACEMENT":
                        dn_ = ds_.links[0].from_node
                        if skip_reroute(dn_.inputs["Height"]).is_linked:
                            core = bump_wrap(core, dn_.inputs["Height"], float(dn_.inputs["Scale"].default_value), stat, "      ")
                res = (core, emission)
            elif shader is not None and shader.type == "EMISSION":
                st, _ = scalar_const(shader.inputs["Strength"], 1.0)
                img = value_of(shader.inputs["Color"])
                if img is not None and img.a is not None and st <= float(cfg["print_max_strength"]):
                    # a picture the author showed by Emission (PH33's banners at strength 1, its wayfinding signs at 3) stands in for a print: in the
                    # room's light it is a diffuse, slightly glossy surface, so it polarizes like one (an emitter's light is unpolarized: DoLP 0).
                    # Image emissions stronger than --print-max-strength (the room numerals, 14) stay emitters, flattened to their mean
                    alb, _ = spec(shader.inputs["Color"], "diffuse_reflectance", "        ", "colour", stat)
                    res = ('    <bsdf type="twosided">\n      <bsdf type="pplastic">\n        <float name="int_ior" value="1.5000" />\n'
                           f'{alb}        <float name="alpha" value="0.3000" />\n      </bsdf>\n    </bsdf>\n', None)
                    stat["class"] = "print (image emission)"
                    report["emission_prints"] = report.get("emission_prints", 0) + 1
                else:
                    if img is not None and img.a is not None:
                        emission_img[m.name] = (img, st)
                    emission = emission_xml(shader.inputs["Color"], st, "      ")
                    stat["class"] = "emission"
                    res = ('    <bsdf type="diffuse">\n      <rgb name="reflectance" value="0.02 0.02 0.02" />\n    </bsdf>\n', emission)
            elif shader is not None and shader.type in DIFFUSE_LIKE:
                col_sock = shader.inputs.get("Color") or shader.inputs.get("Base Color")
                dif, _ = spec(col_sock, "diffuse_reflectance", "        ", "colour", stat)
                coat = '        <float name="alpha" value="0.4900" />\n'
                if gloss_coat is not None:
                    coat, _ = spec(gloss_coat.inputs["Roughness"], "alpha", "        ", "scalar", stat, squared=True)
                res = ('    <bsdf type="twosided">\n      <bsdf type="pplastic">\n        <float name="int_ior" value="1.5000" />\n'
                       f'{dif}{coat}      </bsdf>\n    </bsdf>\n', None)
                stat["class"] = f"pplastic ({shader.type.lower()}{' + glossy' if gloss_coat is not None else ''})"
            elif shader is not None and shader.type in ("BSDF_GLASS", "BSDF_REFRACTION"):
                # Glass: a dielectric (rough past 0.15), its colour as the transmittance (RURAL_04's windows were the grey default)
                rv, _ = scalar_const(shader.inputs["Roughness"], 0.0)
                ior_ = float(shader.inputs["IOR"].default_value) if not shader.inputs["IOR"].is_linked else 1.5
                ior_ = min(1.0 / max(ior_, 1e-6), 50.0) if ior_ < 1.0 else max(ior_, 1.0005)   # (as the Principled's)
                tint = value_of(shader.inputs["Color"])
                tint_xml = ""
                if tint is not None and tint.a is None and min(tint.c[:3]) < 0.95:
                    tint_xml = f'      <rgb name="specular_transmittance" value="{rgb(tint.c)}" />\n'
                if rv >= 0.15:
                    res = (f'    <bsdf type="roughdielectric">\n      <float name="int_ior" value="{f(ior_, 4)}" />\n'
                           f'      <float name="alpha" value="{f(rv ** 2)}" />\n{tint_xml}    </bsdf>\n', None)
                else:
                    res = (f'    <bsdf type="dielectric">\n      <float name="int_ior" value="{f(ior_, 4)}" />\n{tint_xml}    </bsdf>\n', None)
                stat["class"] = f"dielectric ({shader.type.lower()})"
            elif shader is not None and shader.type in ("BSDF_GLOSSY", "BSDF_ANISOTROPIC"):
                # Glossy alone: a tinted mirror (a conductor whose reflectance is the colour), as rough as the node
                col = value_of(shader.inputs["Color"])
                c_ = [float(x) for x in np.asarray(col.c).ravel()[:3]] if col is not None and col.a is None else [0.8, 0.8, 0.8]
                eta, k = gulbrandsen(c_)
                al, _ = spec(shader.inputs["Roughness"], "alpha", "        ", "scalar", stat, squared=True)
                res = ('    <bsdf type="twosided">\n      <bsdf type="roughconductor">\n'
                       f'        <rgb name="eta" value="{rgb(eta)}" />\n        <rgb name="k" value="{rgb(k)}" />\n{al}'
                       '      </bsdf>\n    </bsdf>\n', None)
                stat["class"] = f"roughconductor ({shader.type.lower()})"
            elif shader is not None and shader.type == "BSDF_SHEEN":
                dif, _ = spec(shader.inputs["Color"], "diffuse_reflectance", "        ", "colour", stat)
                res = ('    <bsdf type="twosided">\n      <bsdf type="diffuse">\n'
                       f'{dif.replace("diffuse_reflectance", "reflectance")}      </bsdf>\n    </bsdf>\n', None)
                stat["class"] = "diffuse (sheen)"
            else:
                stat["class"] = f"fallback:{shader.type if shader is not None else 'none'}"
            return res

        def mix_of(node, stat: dict):
            """A Mix Shader of two surfaces (not Transparent, not Emission, not chosen by a Light Path output) as a
            blendbsdf weighted by its Fac (Infinigen's bricks: Mix(brick mask, mortar, brick), each a node group); None
            to keep the old choice (the first non-transparent branch). Fac 0 is the first shader, 1 the second."""
            socks = [skip_reroute(i) for i in node.inputs[1:3]]
            if not all(x.is_linked for x in socks):
                return None
            b1, b2 = (x.links[0].from_node for x in socks)
            if {b1.type, b2.type} & {"BSDF_TRANSPARENT", "EMISSION", "HOLDOUT"}:
                return None
            fs = skip_reroute(node.inputs[0])
            if fs.is_linked and fs.links[0].from_node.type == "LIGHT_PATH":
                return None
            fv = value_of(node.inputs[0])
            saved = list(group_ctx)
            if fv is not None and fv.a is None and float(np.asarray(fv.c).ravel()[0]) <= 1e-3:
                return shade(b1, None, False)
            if fv is not None and fv.a is None and float(np.asarray(fv.c).ravel()[0]) >= 1 - 1e-3:
                return shade(b2, None, False)
            w_xml, _ = spec(node.inputs[0], "weight", "      ", "scalar", stat)
            r1 = shade(b1, None, False)
            c1 = stat.get("class")
            group_ctx[:] = saved
            r2 = shade(b2, None, False)
            c2 = stat.get("class")
            group_ctx[:] = saved
            if r1[1] is not None or r2[1] is not None:   # a glow in either: as before, the first
                return r1
            stat["class"] = f"blend({c1}, {c2})"
            report["shader_mixes"] = report.get("shader_mixes", 0) + 1
            return f'    <bsdf type="blendbsdf">\n{w_xml}{r1[0]}{r2[0]}    </bsdf>\n', None

        group_ctx.clear()
        if film is not None:
            res = (film, None)
        else:
            res = shade(shader, gloss_coat, True)
            emission = res[1]
            # a blend at the top: the output's Displacement bumps the two together (as it bumps a Principled alone)
            if str(stat.get("class", "")).startswith("blend(") and out_node is not None \
                    and getattr(m, "displacement_method", "BUMP") == "BUMP":
                ds_ = skip_reroute(out_node.inputs["Displacement"])
                if ds_.is_linked and ds_.links[0].from_node.type == "DISPLACEMENT":
                    dn_ = ds_.links[0].from_node
                    if skip_reroute(dn_.inputs["Height"]).is_linked:
                        res = (bump_wrap(res[0], dn_.inputs["Height"], float(dn_.inputs["Scale"].default_value), stat, "    "), None)
        cutting[0] = False
        if emission is not None:
            stat["emission"] = [round(float(x), 4) for x in emission[1]]
        if approx_nodes:
            stat["approx_nodes"] = sorted(approx_nodes)
        if not cutout:
            report["materials"][m.name] = {k: v for k, v in stat.items() if k != "name"}
        cache[(m.name, cutout)] = res
        return res

    def default_bsdf() -> str:
        return ('    <bsdf type="twosided">\n      <bsdf type="pplastic">\n        <float name="int_ior" value="1.5000" />\n'
                '        <rgb name="diffuse_reflectance" value="0.6 0.6 0.6" />\n        <float name="alpha" value="0.3600" />\n'
                "      </bsdf>\n    </bsdf>\n")

    # ------------------------------------------------ alpha cutouts as geometry
    def cut_quad(u: "np.ndarray", av: V, cells: int = 256):
        """A planar quad (4 welded vertices x, y, z, nx, ny, nz, u, v) with an alpha texture, as opaque rectangles: the cells of a
        grid over its uv range where the alpha is above 0.5, merged along rows. Mitsuba's ``mask`` hides a shape from the camera
        only: a shadow ray still stops at it, so the surface behind the transparent part of a decal went dark and
        sparkled. None if the quad is not planar / affine in uv."""
        P, N, UV = u[:, :3].astype(np.float64), u[:, 3:6].astype(np.float64), u[:, 6:8].astype(np.float64)
        X = np.c_[UV, np.ones(4)]
        coef, *_ = np.linalg.lstsq(X, P, rcond=None)  # position = [u, v, 1] @ coef
        if np.abs(X @ coef - P).max() > 1e-4 * max(np.abs(P).max(), 1.0):
            return None
        (u0, v0), (u1, v1) = UV.min(0), UV.max(0)
        if u1 - u0 < 1e-9 or v1 - v0 < 1e-9:
            return None
        lu = np.linalg.norm(coef[0]) * (u1 - u0)
        lv = np.linalg.norm(coef[1]) * (v1 - v0)
        nu = cells
        nv_ = int(min(512, max(16, round(cells * lv / max(lu, 1e-6)))))
        cu = u0 + (np.arange(nu) + 0.5) / nu * (u1 - u0)
        cv = v0 + (np.arange(nv_) + 0.5) / nv_ * (v1 - v0)
        gu, gv = np.meshgrid(cu, cv)
        M = np.array(av.uv or IDENT, dtype=float).reshape(3, 3)
        tc = np.stack([gu, gv, np.ones_like(gu)], axis=-1) @ M.T
        tu, tv = tc[..., 0] % 1.0, tc[..., 1] % 1.0
        h, w = av.a.shape[:2]
        alpha = av.a[np.clip(((1 - tv) * h).astype(int), 0, h - 1), np.clip((tu * w).astype(int), 0, w - 1), 0]
        covered = alpha > 0.5
        quads = []
        for j in range(nv_):
            row, i = covered[j], 0
            while i < nu:
                if row[i]:
                    k = i
                    while k + 1 < nu and row[k + 1]:
                        k += 1
                    quads.append((u0 + i / nu * (u1 - u0), u0 + (k + 1) / nu * (u1 - u0),
                                  v0 + j / nv_ * (v1 - v0), v0 + (j + 1) / nv_ * (v1 - v0)))
                    i = k + 1
                else:
                    i += 1
        if not quads:
            return None
        q = np.array(quads)
        corners = np.stack([np.stack([q[:, 0], q[:, 2]], -1), np.stack([q[:, 1], q[:, 2]], -1),
                            np.stack([q[:, 1], q[:, 3]], -1), np.stack([q[:, 0], q[:, 3]], -1)], axis=1).reshape(-1, 2)
        pos = np.c_[corners, np.ones(len(corners))] @ coef
        n0 = N.mean(0)
        n0 /= np.linalg.norm(n0)
        idx = np.arange(len(corners)).reshape(-1, 4)
        tris = np.concatenate([idx[:, [0, 1, 2]], idx[:, [0, 2, 3]]], axis=0)
        e1, e2 = pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]
        if (np.cross(e1, e2) @ n0).mean() < 0:  # keep the quad's own facing
            tris = tris[:, ::-1]
        out = np.c_[pos, np.tile(n0, (len(corners), 1)), corners].astype(np.float32)
        return out, tris.astype(np.uint32), len(quads)

    # ------------------------------------------------ meshes
    def weld(arr: "np.ndarray"):
        """(first row of each distinct row, each row's index among the distinct ones), rows in the order of their first
        appearance's sort: a 64-bit hash of each row sorted (a byte-wise sort of the rows took 67 s of PH82's 470), then
        every row checked against its representative; a collision falls back to the byte-wise sort."""
        a = np.ascontiguousarray(arr)
        words = a.view(np.uint32).reshape(len(a), -1).astype(np.uint64) if a.dtype.itemsize == 4 else None
        if words is not None and len(a):
            h = np.full(len(a), 0xcbf29ce484222325, dtype=np.uint64)
            with np.errstate(over="ignore"):
                for j in range(words.shape[1]):
                    h = (h ^ words[:, j]) * np.uint64(0x100000001b3)
                    h ^= h >> np.uint64(29)
            _, first, inverse = np.unique(h, return_index=True, return_inverse=True)
            inverse = inverse.ravel()
            if np.array_equal(a[first[inverse]], a):
                return first, inverse
        void = a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1])))
        _, first, inverse = np.unique(void, return_index=True, return_inverse=True)
        return first, inverse.ravel()

    from concurrent.futures import ThreadPoolExecutor
    writer, writes, written = ThreadPoolExecutor(4, thread_name_prefix="ply"), [], set()

    def write_ply(P, N, UV, tris, extra=None, props=()) -> str:
        """A binary PLY; ``extra`` (vertices x k) are vertex attributes named ``props`` (``orco_x`` ...: Mitsuba reads
        ``<prefix>_x/y/z`` or ``_r/g/b`` as the mesh attribute ``vertex_<prefix>``, for cyclestex)."""
        nv, nf = len(P), len(tris)
        extra_head = "".join(f"property float {p_}\n" for p_ in props)
        head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {nv}\nproperty float x\nproperty float y\nproperty float z\n"
                f"property float nx\nproperty float ny\nproperty float nz\nproperty float u\nproperty float v\n{extra_head}"
                f"element face {nf}\nproperty list uchar uint vertex_indices\nend_header\n").encode()
        cols = [P, N, UV] + ([extra] if props else [])
        vert = np.concatenate(cols, axis=1).astype("<f4").tobytes()
        face = np.empty(nf, dtype=[("n", "u1"), ("i", "<u4", 3)])
        face["n"], face["i"] = 3, tris
        data = head + vert + face.tobytes()
        name = f"mesh_{hashlib.sha1(data).hexdigest()[:20]}.ply"
        if name not in written and (not (assets / name).exists() or (assets / name).stat().st_size != len(data)):
            written.add(name)   # written by a thread of its own: closing 1,700 files took 23 s of PH82's conversion
            writes.append(writer.submit(write_asset, assets / name, data))
        return f"assets/{name}"

    def mesh_extra_props(mstat: dict) -> list[str]:
        """The vertex attributes a material's cyclestex programs read (program_xml): PLY property names."""
        props = []   # (Object and Generated coordinates are folded into the program per object: place_program)
        for _, k in sorted((mstat.get("program_attrs") or {}).items()):
            # (_x/_y/_z, not _r/_g/_b: Mitsuba's PLY loader names an r, g, b triple vertex_<prefix>_color, and the programs' "attr"
            # reads vertex_<prefix>: every colour attribute read 0, black wherever a program multiplied by one)
            props += [f"{k}_x", f"{k}_y", f"{k}_z"]
        return props

    def mesh_extra_columns(mstat: dict, me, co, lv, flat) -> "np.ndarray":
        """Those attributes per written corner: Object coordinates (the mesh's own, Blender's frame), Generated (them over
        the mesh's bounds, Blender's auto texture space) and colour or vector attributes (point or corner domain; 0 when
        the mesh lacks one, as Cycles reads a missing attribute)."""
        cols = []
        for name, _ in sorted((mstat.get("program_attrs") or {}).items(), key=lambda kv: kv[1]):
            a = me.attributes.get(name)
            vals = np.zeros((len(flat), 3))
            if a is not None and a.domain in ("POINT", "CORNER", "FACE") and len(a.data):
                if a.data_type in ("FLOAT_COLOR", "BYTE_COLOR"):
                    arr = np.empty(len(a.data) * 4, np.float32)
                    a.data.foreach_get("color", arr)
                    arr = arr.reshape(-1, 4)[:, :3]
                elif a.data_type == "FLOAT_VECTOR":
                    arr = np.empty(len(a.data) * 3, np.float32)
                    a.data.foreach_get("vector", arr)
                    arr = arr.reshape(-1, 3)
                elif a.data_type == "FLOAT":
                    arr = np.empty(len(a.data), np.float32)
                    a.data.foreach_get("value", arr)
                    arr = np.repeat(arr[:, None], 3, axis=1)
                else:
                    arr = None
                if arr is not None and a.domain == "FACE":   # a value per face (a tint per board): the face of each corner
                    lt_ = np.empty(len(me.polygons), np.int32)
                    me.polygons.foreach_get("loop_total", lt_)
                    vals = arr[np.repeat(np.arange(len(lt_)), lt_)[flat]]
                elif arr is not None:
                    vals = arr[flat] if a.domain == "CORNER" else arr[lv[flat]]
            cols.append(vals)
        return np.concatenate(cols, axis=1) if cols else np.zeros((len(flat), 0))

    # a material on more objects reads its Object coordinates in Blender's world instead (one BSDF for all its objects);
    # OPTICALNAV_B2M_PROGRAM_OBJECTS_MAX=0: every material (PH56's 8,364 per-object BSDFs took a recording past 19.5 GB)
    PROGRAM_OBJECTS_MAX = int(os.environ.get("OPTICALNAV_B2M_PROGRAM_OBJECTS_MAX", "16"))

    def object_info(inst_, ob_) -> dict:
        """An object's Object Info outputs for the programs: Random (Blender's per-instance random id, or a hash of the name as
        Cycles takes for a plain object), Location (Blender world), Color (the object's colour)."""
        rid = int(getattr(inst_, "random_id", 0) or 0) if getattr(inst_, "is_instance", False) else 0
        if not rid:
            rid = int(hashlib.sha1(ob_.name.encode()).hexdigest()[:8], 16)
        W_ = np.asarray(inst_.matrix_world if inst_ is not None else ob_.matrix_world, float)
        return {"rand": (rid & 0xFFFFFFFF) / 4294967295.0, "loc": W_[:3, 3].tolist(), "col": list(ob_.color)[:3]}

    def object_info_mean(bsdf: str) -> str:
        """Object Info stand-ins where no single object is known (one BSDF for many objects, a shapegroup): their means."""
        return bsdf.replace(";objrand", ";const 0.5").replace('value="objrand', 'value="const 0.5') \
            .replace(";objloc", ";const [0,0,0]").replace('value="objloc', 'value="const [0,0,0]') \
            .replace(";objcol", ";const [1,1,1]").replace('value="objcol', 'value="const [1,1,1]')

    def instancer_shown(inst_) -> bool:
        """An instance renders only when its instancer does (PH75's six hidden tree instancers still gave 12,030 parts,
        which took the instance budget from the atrium's palms)."""
        par = inst_.parent
        if par is None:
            return True
        po = par.original
        return not po.hide_render and po.name in view_layer.objects

    # per-object programs are BSDFs of their own (about 12 MB of recording each: CS02 1,586 -> 20 GB): past this many, the rest share one per material (PH56's 8,364 per-object
    # BSDFs took a recording past 19.5 GB; OPTICALNAV_B2M_PROGRAM_OBJECTS_MAX=0 did the same for every material by hand)
    PER_OBJECT_PROGRAMS_MAX = int(os.environ.get("OPTICALNAV_B2M_PER_OBJECT_PROGRAMS_MAX", "64"))
    per_object_programs = [0]

    def place_program(bsdf: str, W, co, mat=None, info: dict | None = None) -> str:
        """A material's cyclestex programs for one object: Blender's Object coordinates (``orco``) and Generated (``attr
        gen``) as the hit position through the object's inverse transform (``opos``), so the renderer reads no per-mesh
        attribute (a dispatch over every shape at each lookup: PH33's first frame took 300 s, a 16-spp frame 2 s)."""
        if "cyclestex" not in bsdf:
            return bsdf
        progs = re.findall(r'<string name="program" value="([^"]*)"', bsdf)
        per_object = any(i in ("orco", "attr gen", "objrand", "objloc", "objcol") for p_ in progs for i in p_.split(";"))
        if not per_object:
            # nothing of the object's own (world-position, uv or triplanar lookups): one BSDF for every user, not one each
            # (RURAL_04's 122 per-object copies of its triplanar stone took a recording past 22 GB)
            return bsdf
        shared = mat is None or len(mat_users.get(mat.name, [])) > PROGRAM_OBJECTS_MAX or per_object_programs[0] >= PER_OBJECT_PROGRAMS_MAX
        if not shared:
            per_object_programs[0] += 1
            report["per_object_programs"] = per_object_programs[0]
        elif mat is not None and len(mat_users.get(mat.name, [])) <= PROGRAM_OBJECTS_MAX:
            report["per_object_programs_capped"] = report.get("per_object_programs_capped", 0) + 1
        if shared or info is None:
            bsdf = object_info_mean(bsdf)
        if shared:
            # one program (one BSDF) for every user: per-object programs made CS02's 1,875 aluminium and ABS parts 1,586
            # BSDFs, whose traced kernel took 20 GB of host memory. Its patterns are a grain (50 to 240 per metre), the same
            # look in world coordinates; Generated over a unit box there
            W = np.eye(4)
            co = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        Wi = np.linalg.inv(np.asarray(W, float)[:3, :3])
        Lt = np.asarray(L, float).T
        Mo = Wi @ Lt                                    # p (Mitsuba) -> Blender world -> the object's own frame
        to = -Mo @ np.asarray(T, float) - Wi @ np.asarray(W, float)[:3, 3]
        lo_, hi_ = co.min(0), co.max(0)
        D = np.diag(1.0 / np.maximum(hi_ - lo_, 1e-9))
        opos = lambda M, t: "opos " + " ".join(f"{float(v):.7g}" for v in list(M.ravel()) + list(t))
        o_ins, g_ins = opos(Mo, to), opos(D @ Mo, D @ (to - lo_))

        obj = {}
        if info is not None:
            obj = {"objrand": "const " + f"{info['rand']:.7g}", "objloc": "const [" + ",".join(f"{v:.7g}" for v in info["loc"]) + "]",
                   "objcol": "const [" + ",".join(f"{v:.7g}" for v in info["col"]) + "]"}

        def prog(m):
            ins = [o_ins if i == "orco" else g_ins if i == "attr gen" else obj.get(i, i) for i in m.group(2).split(";")]
            return m.group(1) + ";".join(ins) + m.group(3)
        return re.sub(r'(<string name="program" value=")([^"]*)(")', prog, bsdf)

    shapes_xml: list[str] = []
    used_ids: set[str] = set()

    def unique_id(base: str) -> str:
        sid, k = san(base), 1
        while sid in used_ids:
            sid, k = f"{san(base)}__{k}", k + 1
        used_ids.add(sid)
        return sid

    def note(obj_id: str, label: str, material_name: str, center: list, size: list, base_h: float, emission,
             tree: tuple = (None, None)) -> str:
        n = {"id": obj_id, "type": "landmark", "label": label, "placement": "point", "material": san(material_name or "default"),
             "source_ref": None, "is_emitter": emission is not None, "emitter_radiance": emission, "emitter_intensity": 1.0,
             "emitter_shape": None, "emitter_polarized": False, "emitter_polarizer_angle_deg": 0.0, "emitter_pattern": None,
             "geometry": {"type": "point", "center": center, "start": None, "end": None, "height_m": None, "thickness_m": None,
                          "size_m": size, "base_height_m": base_h, "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0, "scale": None},
             "nav": {"blocks": True, "hazard_type": None, "include_hazard_mask": False, "goal_candidate": False,
                     "instruction_candidate": False},
             "object": tree[0], "collection": tree[1]}
        return json.dumps(n, separators=(",", ":"))

    def root_of(ob):
        """The top of an object's parent chain (Blender's own hierarchy: a stool's seat, stem and spokes under its empty)."""
        seen = set()
        while ob.parent is not None and ob.name not in seen:
            seen.add(ob.name)
            ob = ob.parent
        return ob

    def hierarchy(inst, ob) -> tuple:
        """(object, collection) of a drawn instance: ``object`` the root of its parent chain, for a collection instance (or a
        particle / vertex instance) the root of the empty or mesh that instances it, so every part of one placed asset
        names the same object; ``collection`` the first collection the object is in (not the scene's master collection).
        tools/physics_tag.py groups parts into objects by them."""
        src = inst.parent.original if inst.is_instance and inst.parent is not None else ob
        coll = next((c.name for c in ob.users_collection if c != scene.collection), None)
        return root_of(src).name, coll

    view_layer = bpy.context.view_layer
    # a big mesh drawn three or more times (linked duplicates, a tree instanced on the vertices of a ground: PH37's two tree meshes of
    # 29,000 polygons, 986 times, are 29 M of its 30 M triangles) is written once in object space as a Mitsuba shapegroup, each use an
    # ``instance`` with its matrix; mirrored copies, emitters, alpha cutouts and world-space textures stay separate shapes. A small one
    # (a 300-polygon leaf card: 7,800 instances made Dr.Jit's frozen recording take over 450 s, its tracing grows with the shape
    # count) is expanded, and Mitsuba merges meshes of one material into a few
    def has_mods(o_):   # its evaluated mesh is not its mesh data
        return bool(o_.modifiers) or getattr(o_.data, "shape_keys", None) is not None

    def mesh_key(ev_, o_):
        # (an object with modifiers: its own evaluated mesh, one for all its copies and for no other object's, even one sharing
        # the mesh data: Infinigen's trees, grass and bushes are such objects, thousands of copies each, once written per copy)
        base = (o_.data.name, tuple(s.material.name if s.material else None for s in o_.material_slots))
        return base + (o_.name,) if has_mods(o_) else base
    progress(0.045, "메시 사용 횟수 세는 중")
    use_counts: dict = collections.Counter()
    for inst_ in dg.object_instances:
        if inst_.object.type == "MESH" and ((inst_.is_instance and instancer_shown(inst_)) or (not inst_.object.original.hide_render and inst_.object.original.name in view_layer.objects)):
            use_counts[mesh_key(inst_.object, inst_.object.original)] += 1
    progress(0.05, f"사용 횟수: 서로 다른 메시 {len(use_counts)}개")
    n_total, n_done = max(sum(use_counts.values()), 1), [0]
    mesh_cache: dict = {}   # mesh data name -> its arrays (local space), for meshes drawn more than once without modifiers

    def sharp_by_angle(m_, deg):
        """Mark a mesh's edges sharp where its two faces meet at more than ``deg`` (Blender 4.2's Mesh has no call for it)."""
        nl_, np_ = len(m_.loops), len(m_.polygons)
        le_ = np.empty(nl_, np.int32); m_.loops.foreach_get("edge_index", le_)
        lt_ = np.empty(np_, np.int32); m_.polygons.foreach_get("loop_total", lt_)
        pn_ = np.empty(np_ * 3, np.float32); m_.polygons.foreach_get("normal", pn_); pn_ = pn_.reshape(-1, 3)
        lp_ = np.repeat(np.arange(np_), lt_)
        o_ = np.argsort(le_, kind="stable"); e_, p_ = le_[o_], lp_[o_]
        first_ = np.r_[True, e_[1:] != e_[:-1]]
        cnt_ = np.diff(np.r_[np.flatnonzero(first_), len(e_)])
        two_ = np.flatnonzero(first_)[cnt_ == 2]
        sharp_ = np.zeros(len(m_.edges), bool)
        cos_ = np.einsum("ij,ij->i", pn_[p_[two_]], pn_[p_[two_ + 1]])
        sharp_[e_[two_]] = cos_ < math.cos(math.radians(deg))
        at_ = m_.attributes.get("sharp_edge") or m_.attributes.new("sharp_edge", "BOOLEAN", "EDGE")
        at_.data.foreach_set("value", sharp_)
        m_.update()

    def mesh_arrays(m_):
        """(loop triangles, their materials, vertices, loop vertices, corner normals, uv, polygons) of a mesh, local space."""
        m_.calc_loop_triangles()
        nt_ = len(m_.loop_triangles)
        tl_ = np.empty(nt_ * 3, np.int32)
        m_.loop_triangles.foreach_get("loops", tl_)
        tm_ = np.empty(nt_, np.int32)
        m_.loop_triangles.foreach_get("material_index", tm_)
        co_ = np.empty(len(m_.vertices) * 3, np.float32)
        m_.vertices.foreach_get("co", co_)
        lv_ = np.empty(len(m_.loops), np.int32)
        m_.loops.foreach_get("vertex_index", lv_)
        nr_ = np.empty(len(m_.loops) * 3, np.float32)
        m_.corner_normals.foreach_get("vector", nr_)
        uvl_ = m_.uv_layers.active
        if uvl_ is not None:
            uv_ = np.empty(len(m_.loops) * 2, np.float32)
            uvl_.data.foreach_get("uv", uv_)
            uv_ = uv_.reshape(-1, 2)
        else:
            uv_ = np.zeros((len(m_.loops), 2), np.float32)
        return (tl_, tm_, co_.reshape(-1, 3).astype(np.float64), lv_, nr_.reshape(-1, 3).astype(np.float64), uv_, len(m_.polygons))

    # A triangle budget for the scene: a mesh repeated thousands of times (PH56: six tree meshes of 29k triangles, 10,100 copies,
    # 294 of its 305 M triangles, 40 GB of mesh files, more than the server's memory) is simplified (Blender's Decimate, once per
    # mesh, before the copies are written) so the scene fits; a mesh is never cut under ``min_tris``, single objects are kept.
    budget, min_tris = float(cfg.get("tri_budget") or 0), int(cfg.get("min_tris") or 1500)
    decimated_data: set = set()   # mesh data cut here (their arrays in mesh_cache, read from there even for a single use)
    cluster_plan: dict = {}   # mesh key -> the share of triangles its evaluated copies keep (cluster_mesh)

    def cluster_mesh(co_, lv_, tl_, tmat_, ratio):
        """Vertex clustering to about ``ratio`` of the triangles: vertices snapped to a grid (the cell found by bisection), each
        cell one vertex (their mean), triangles left with fewer than three cells dropped; corners keep their normals and uvs."""
        tv_ = lv_[tl_].reshape(-1, 3)
        want = max(int(len(tv_) * ratio), 4)
        lo_, hi_ = co_.min(0), co_.max(0)
        ext = float(np.max(hi_ - lo_)) or 1.0
        a_, b_ = ext * 1e-5, ext
        best = None
        for _ in range(14):
            cell = (a_ * b_) ** 0.5
            _, cid = np.unique(np.floor((co_ - lo_) / cell).astype(np.int64), axis=0, return_inverse=True)
            cid = cid.ravel()
            ct = cid[tv_]
            keep = (ct[:, 0] != ct[:, 1]) & (ct[:, 1] != ct[:, 2]) & (ct[:, 0] != ct[:, 2])
            n_ = int(keep.sum())
            if n_ > want:
                a_ = cell
            else:
                b_ = cell
                best = (cid, keep)
            if abs(n_ - want) < 0.1 * want:
                best = (cid, keep)
                break
        if best is None:
            return co_, lv_, tl_, tmat_
        cid, keep = best
        nc = int(cid.max()) + 1
        co2 = np.zeros((nc, 3)); np.add.at(co2, cid, co_)
        co2 /= np.maximum(np.bincount(cid, minlength=nc), 1)[:, None]
        return co2, cid[lv_], tl_.reshape(-1, 3)[keep].ravel(), tmat_[keep]
    progress(0.052, "삼각형 예산 계산")
    if budget > 0:
        tris_of: dict = {}
        polys_of: dict = {}
        modded: set = set()   # keys of objects with modifiers
        obj_of: dict = {}     # mesh key -> an object drawing it
        rep: dict = {}   # mesh data name -> an evaluated object showing it (one without modifiers or shape keys)
        for inst_ in dg.object_instances:
            ob_ = inst_.object
            if ob_.type != "MESH" or not ((inst_.is_instance and instancer_shown(inst_)) or (not ob_.original.hide_render and ob_.original.name in view_layer.objects)):
                continue
            o_ = ob_.original
            k_ = mesh_key(ob_, o_)
            if k_ not in tris_of:
                lt = np.empty(len(ob_.data.polygons), np.int32)
                ob_.data.polygons.foreach_get("loop_total", lt)
                tris_of[k_] = int((lt - 2).sum())
                polys_of[k_] = len(lt)
                obj_of[k_] = o_
                if not has_mods(o_):
                    rep[k_] = (o_.data.name, o_.name, inst_.is_instance)
                else:
                    modded.add(k_)
        # What the scene costs: a mesh that is written once as a shapegroup and placed by the ``instancer`` shape (the rule of
        # ``grp`` below) costs its triangles once, its copies being transforms in a file (SEOULGEUN10_01: three tree meshes of
        # 1-2 M triangles, 142,000 copies, 4,318 billion expanded; BUNDANG11_06 2.6 million million: the trees had been cut to
        # the floor and the rest clustered to nothing, for a scene whose copies cost a few MB). Every other mesh costs one
        # copy of its triangles per use. OPTICALNAV_B2M_BUDGET_UNIQUE=0 counts every copy again (the older budget).
        by_copies = cfg.get("instancer") and os.environ.get("OPTICALNAV_B2M_BUDGET_UNIQUE", "1") == "1"
        group_mats: dict = {}

        def mats_ok(k_):   # the rule of ``grp`` for materials: an emitter, world-space coordinates or an alpha cut-out stay per object
            if k_ not in group_mats:
                ok_ = True
                for sl_ in obj_of[k_].material_slots:
                    if sl_.material is None:
                        continue
                    _, em_ = material(sl_.material)
                    ms_ = report["materials"].get(sl_.material.name, {})
                    if em_ is not None or ms_.get("coord") == "WORLD" or ms_.get("alpha_texture"):
                        ok_ = False
                        break
                group_mats[k_] = ok_
            return group_mats[k_]

        def cost_copies(k_):
            n_ = use_counts[k_]
            if (by_copies and k_ in obj_of and n_ >= 3 and mats_ok(k_) and polys_of.get(k_, 0) >= int(cfg["instance_min_polys"])
                    and polys_of.get(k_, 0) * n_ >= int(cfg.get("instance_min_total") or 0)):
                return 2   # the group and its mirrored twin (Infinigen flips about half of its scattered copies)
            return n_
        expanded_tris = sum(tris_of[k_] * n_ for k_, n_ in use_counts.items() if k_ in tris_of)
        total_tris = sum(tris_of[k_] * cost_copies(k_) for k_ in use_counts if k_ in tris_of)
        report["triangle_budget"] = {"budget": budget, "counted": total_tris, "expanded": expanded_tris}
        # (a mesh drawn once is a candidate too)
        repeated = {k_: tris_of[k_] for k_, n_ in use_counts.items() if k_ in rep and tris_of.get(k_, 0) > min_tris}
        fixed = total_tris - sum(t_ * cost_copies(k_) for k_, t_ in repeated.items())
        # The meshes made by modifiers (cut later, by clustering) and the repeated ones share what the rest of the scene leaves of
        # the budget: before, the modifier meshes' triangles were all charged to the repeated ones, so a scene with 275 M of
        # them left the trees nothing (cut to ``min_tris``) and was clustered flat after (SEOULGEUN10_01, BUNDANG11_06).
        extra = {k_: tris_of[k_] for k_ in use_counts if k_ not in rep and tris_of.get(k_, 0) > min_tris}
        g_ = sum(t_ * cost_copies(k_) for k_, t_ in extra.items())
        room_ = max(0.0, budget - (fixed - g_))
        fixed_eff = (fixed - g_) + min(g_, 0.5 * room_) if by_copies else fixed
        if total_tris > budget and repeated:
            # only the meshes that hold the triangles are cut: the fewest of the largest (triangles x copies) whose cut is at
            # most 20 % deeper than cutting every repeated mesh alike (PH56: the trees, 294 of 305 M; an air-conditioner of
            # 6k triangles x 12 had been cut to 7 % with the rest, its sharp edges smoothed into dark blotches)
            order = sorted(repeated, key=lambda k_: -repeated[k_] * cost_copies(k_))
            all_ = sum(repeated[k_] * cost_copies(k_) for k_ in order)
            f_all = max(0.0, budget - fixed_eff) / max(all_, 1)
            big, s_ = [], 0
            for k_ in order:
                big.append(k_); s_ += repeated[k_] * cost_copies(k_)
                if max(0.0, budget - fixed_eff - (all_ - s_)) / s_ >= 0.8 * f_all:
                    break
            f_ = max(0.0, budget - fixed_eff - (all_ - s_)) / max(s_, 1)
            plan = {k_: max(min_tris / repeated[k_], f_) for k_ in big if f_ < 1.0}
            achieved_: dict = {}   # data name -> triangles left after the cut
            # the cuts are evaluated in a scene of their own: linking a temporary object into the real scene and updating its
            # depsgraph re-evaluated every instance of it each time (SEOULGEUN10_01: 700,000 of them; minutes and GBs a mesh)
            tmp_scene = bpy.data.scenes.new("__b2m_decimate")
            with bpy.context.temp_override(scene=tmp_scene, view_layer=tmp_scene.view_layers[0]):
                dg_t = bpy.context.evaluated_depsgraph_get()
            for k_, ratio in plan.items():
                data_name, obj_name, _ = rep[k_]
                src = bpy.data.objects.get(obj_name)
                if src is None or data_name in mesh_cache:
                    continue
                tmp = bpy.data.objects.new("__b2m_decimate", src.data.copy())
                tmp_scene.collection.objects.link(tmp)
                mod = tmp.modifiers.new("decimate", "DECIMATE")
                mod.ratio = float(ratio)
                dg_t.update()
                ev_t = tmp.evaluated_get(dg_t)
                m_t = ev_t.to_mesh()
                decimated_data.add(data_name)
                try:
                    sh_ = src.data.attributes.get("sharp_edge")
                    if sh_ is not None and any(v_.value for v_ in sh_.data):   # Decimate smooths over the author's sharp edges
                        sharp_by_angle(m_t, 30.0)
                    arr_ = mesh_arrays(m_t)
                    want_ = ratio * repeated[k_]
                    got_ = len(arr_[0]) // 3
                    if got_ > 1.3 * want_:
                        # Collapse stops short on leaf cards that touch nothing (PH66's trees: asked 0.105, left 0.249 of 29k
                        # triangles, 44 M of the scene's 55.7 M): the rest by vertex clustering
                        co_c, lv_c, tl_c, tm_c = cluster_mesh(arr_[2], arr_[3], arr_[0], arr_[1], want_ / got_)
                        arr_ = (tl_c, tm_c, co_c, lv_c, arr_[4], arr_[5], arr_[6])
                    achieved_[data_name] = len(arr_[0]) // 3
                    mesh_cache[data_name] = arr_
                finally:
                    ev_t.to_mesh_clear()
                    old_mesh = tmp.data
                    bpy.data.objects.remove(tmp)
                    bpy.data.meshes.remove(old_mesh)
            bpy.data.scenes.remove(tmp_scene)
            dg.update()
            report["decimated"] = {"budget": budget, "scene_triangles": total_tris,
                                   "meshes": {rep[k_][0]: {"triangles": tris_of[k_], "copies": use_counts[k_], "counted_copies": cost_copies(k_), "ratio": round(r_, 4), "left": achieved_.get(rep[k_][0])}
                                              for k_, r_ in plan.items()}}
            print(f"[blend_to_pack] {total_tris / 1e6:.1f} M triangles ({expanded_tris / 1e6:.0f} M with every copy) over the budget of {budget / 1e6:.0f} M: "
                  f"{len(plan)} repeated meshes simplified (x{f_:.3f})", flush=True)
        # meshes Decimate cannot reach (made by modifiers, geometry nodes: PH04_V2's Infinigen branches, 4,025 copies of 57k
        # triangles, 228 M): each copy's evaluated mesh is clustered on a grid when it is written (cluster_mesh), if the scene
        # is still over the budget
        est = total_tris - sum(tris_of[k_] * cost_copies(k_) * (1.0 - r_) for k_, r_ in (report.get("decimated") and plan or {}).items())
        if est > budget and g_ > 0:
            fc_ = max(0.0, budget - (est - g_)) / g_
            if fc_ < 1.0:
                cluster_plan.update({k_: max(min_tris / t_, fc_) for k_, t_ in extra.items()})
                report["clustered"] = {"meshes": len(cluster_plan), "copies": sum(use_counts[k_] for k_ in cluster_plan),
                                       "triangles": g_, "ratio": round(fc_, 4)}
                print(f"[blend_to_pack] {g_ / 1e6:.1f} M triangles in modifier meshes: {len(cluster_plan)} clustered (x{fc_:.3f})", flush=True)
    groups: dict = {}  # (mesh key, mirrored) -> shapegroup id; a mirrored copy (negative determinant) has a group of its own, its winding reversed
    group_xml: dict = {}  # shapegroup id -> its xml, written only if one of its instances is kept
    pending_inst: list = []  # (distance to the nearest author camera, group id, matrix, object name)
    cam_pos = np.array([np.array(o_.matrix_world)[:3, 3] for o_ in scene.objects if o_.type == "CAMERA"]).reshape(-1, 3)
    A4 = np.eye(4)
    A4[:3, :3], A4[:3, 3] = L, T
    # every drawn instance, not just scene.objects: trees, vines and grass are leaf / branch objects instanced on the vertices or faces of a
    # parent (PH37: 1,976 instances; scene.objects alone left them out), each with its own matrix
    # The scene's program budget. Every cyclestex program is traced into the render kernel (once per BSDF), so their sum is
    # what a recording holds: PH51 (37,513 shapes) at 34,000 weighted instructions recorded past 22 GB, PH20 (6,109 shapes)
    # at 31,000 did not. All materials are converted once up front; past the budget the most expensive ones (cost x their
    # objects, up to the per-object cap) go back to their means until the rest fits.
    progress(0.056, "재질 프로그램 예산")
    PROGRAM_BUDGET = float(os.environ.get("OPTICALNAV_B2M_PROGRAM_BUDGET", "25000"))
    OP_COST = {"noise": 8, "voronoi": 30, "brick": 4, "wave": 10, "magic": 4, "imgat": 2, "img": 2, "whitenoise": 2}

    def program_cost(xml: str) -> float:
        c_ = 0.0
        progs_ = re.findall(r'<texture name="([^"]*)" type="cyclestex">(?:\s*<float [^>]*/>)*\s*<string name="program" value="([^"]*)"', xml)
        for tname_, p_ in progs_:
            reps_ = 3 if tname_ == "height" else 1   # a bump's height runs three times (cyclestex eval_1_grad)
            c_ += (reps_ - 1) * program_cost_one(p_)
        for p_ in re.findall(r'<string name="program" value="([^"]*)"', xml):
            for i_ in p_.split(";"):
                parts_ = i_.split()
                w_ = OP_COST.get(parts_[0], 1) if parts_ else 0
                if parts_ and parts_[0] == "noise" and len(parts_) > 3:
                    try:
                        w_ *= 1 + int(float(parts_[3]))   # its octaves
                    except ValueError:
                        pass
                c_ += w_
        return c_
    def program_cost_one(p_: str) -> float:
        return program_cost(f'<string name="program" value="{p_}"')

    surface_cache: dict = {}

    def surface_of(o_, mname: str) -> float:
        """The area (m2) of the object's faces with that material. The object's box overstated what is thin and long: a
        room's baseboard counted as a wall and kept its pattern while the bathroom's tiled walls lost theirs."""
        if o_.name not in surface_cache:
            me_, by_ = o_.data, collections.defaultdict(float)
            n_ = len(me_.polygons)
            if n_:
                a_ = np.empty(n_, np.float32)
                me_.polygons.foreach_get("area", a_)
                mi_ = np.empty(n_, np.int32)
                me_.polygons.foreach_get("material_index", mi_)
                s_ = [abs(float(x)) for x in o_.matrix_world.to_scale()]
                scale_ = (s_[0] * s_[1] + s_[1] * s_[2] + s_[0] * s_[2]) / 3
                tot_ = np.bincount(np.clip(mi_, 0, None), weights=a_)
                slots_ = o_.material_slots
                for k_, v_ in enumerate(tot_):
                    m_ = slots_[min(k_, len(slots_) - 1)].material if len(slots_) else None
                    if m_ is not None:
                        by_[m_.name] += float(v_) * scale_
            else:   # no faces of its own (its modifiers make them): the box, for each of its materials
                d_ = o_.dimensions
                box_ = 2 * (d_[0] * d_[1] + d_[1] * d_[2] + d_[0] * d_[2])
                for sl_ in o_.material_slots:
                    if sl_.material is not None:
                        by_[sl_.material.name] = box_ / len(o_.material_slots)
            surface_cache[o_.name] = by_
        return surface_cache[o_.name].get(mname, 0.0)

    if cfg.get("procedural", True) and PROGRAM_BUDGET > 0:
        costs, areas = {}, {}
        for mname, users in mat_users.items():
            m_ = bpy.data.materials.get(mname)
            if m_ is None:
                continue
            xml_, _ = material(m_)
            c_ = program_cost(xml_)
            if c_:
                per_obj = any(t_ in xml_ for t_ in ("orco", "attr gen", "objrand", "objloc", "objcol"))
                copies = min(len(users), PROGRAM_OBJECTS_MAX if PROGRAM_OBJECTS_MAX > 0 else 1) if per_obj else 1
                costs[mname] = c_ * copies
                # the surface it covers: a wall's pattern is worth more than a knob's
                areas[mname] = max(sum(surface_of(o_, mname) for o_ in users), 0.01)
        total = sum(costs.values())
        report["program_cost"] = round(total)
        report["program_costs"] = {m: [round(costs[m]), round(areas[m], 2), len(mat_users[m])] for m in costs}
        if total > PROGRAM_BUDGET:
            # most expensive per square metre first (RURAL_04's triplanar stone walls went first by cost alone)
            for mname, c_ in sorted(costs.items(), key=lambda kv: -kv[1] / areas.get(kv[0], 0.01)):
                if total <= PROGRAM_BUDGET:
                    break
                no_program.add(mname)
                total -= c_
                for key_ in [k for k in cache if k[0] == mname]:
                    del cache[key_]
                report["materials"].pop(mname, None)
            report["program_cost_kept"] = round(total)
            report["programs_demoted"] = sorted(no_program)[:200]
            print(f"[blend_to_pack] program budget {PROGRAM_BUDGET:.0f}: {len(no_program)} materials back to their means "
                  f"({report['program_cost']} -> {report['program_cost_kept']})", flush=True)

    # ------------------------------------------------ relief: a material's Displacement (and a procedural Bump on a dense
    # mesh) moved into the mesh itself. Blender displaces RURAL_04's 86k-polygon stone walls by their shader ("Displacement
    # and Bump"); Mitsuba has no displacement, and a procedural height cannot be a normal map. The height is baked by Cycles
    # into a colour attribute at every vertex (exact for any node graph), and the export moves each vertex along its normal.
    disp_heights: dict = {}   # mesh data name -> (per-vertex displacement in object units, kind)
    DENSE_PER_M2 = float(os.environ.get("OPTICALNAV_B2M_BUMP_DENSE_PER_M2", "800"))

    def height_spec(m_):
        """(height socket, midlevel, scale, kind) of a material's relief, or None."""
        if m_ is None or not m_.use_nodes:
            return None
        out_ = next((n for n in m_.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        if out_ is None:
            return None
        ds_ = skip_reroute(out_.inputs["Displacement"])
        if ds_.is_linked and getattr(m_, "displacement_method", "BUMP") in ("BOTH", "DISPLACEMENT"):
            dn = ds_.links[0].from_node
            if dn.type == "DISPLACEMENT" and skip_reroute(dn.inputs["Height"]).is_linked:
                mid_ = float(dn.inputs["Midlevel"].default_value)
                sc_ = float(dn.inputs["Scale"].default_value)
                return skip_reroute(dn.inputs["Height"]).links[0].from_socket, mid_, sc_, "displacement"
        sh_ = skip_reroute(out_.inputs["Surface"])
        bs_ = sh_.links[0].from_node if sh_.is_linked else None
        if bs_ is not None and bs_.type == "BSDF_PRINCIPLED":
            ns_ = skip_reroute(bs_.inputs["Normal"])
            if ns_.is_linked and ns_.links[0].from_node.type == "BUMP":
                bn = ns_.links[0].from_node
                hs_ = skip_reroute(bn.inputs["Height"])
                if hs_.is_linked and has_procedural(hs_) and os.environ.get("OPTICALNAV_B2M_BUMP_AS_GEOMETRY"):
                    st_, _ = scalar_const(bn.inputs["Strength"], 1.0)
                    di_, _ = scalar_const(bn.inputs["Distance"], 1.0)
                    return hs_.links[0].from_socket, None, st_ * di_ * (-1.0 if bn.invert else 1.0), "bump"
        return None

    def bake_heights():
        targets = []
        for o_ in scene.objects:
            if o_.type != "MESH" or o_.hide_render or o_.name not in view_layer.objects or o_.modifiers:
                continue
            specs_ = {s_.material.name: height_spec(s_.material) for s_ in o_.material_slots if s_.material}
            specs_ = {k: v for k, v in specs_.items() if v is not None}
            if not specs_ or o_.data.name in disp_heights or any(t_[0].data.name == o_.data.name for t_ in targets):
                continue
            if all(v[3] == "bump" for v in specs_.values()):
                d_ = o_.dimensions
                area_ = max(2 * (d_[0] * d_[1] + d_[1] * d_[2] + d_[0] * d_[2]), 1e-6)
                if len(o_.data.polygons) / area_ < DENSE_PER_M2:
                    continue   # too coarse to carry a bump's relief: it stays a flat surface
            targets.append((o_, specs_))
        if not targets:
            return
        progress(0.06, f"요철 굽기 {len(targets)}")
        mats = {}
        for _, sp_ in targets:
            mats.update(sp_)
        saved = []
        for mn, (sock_, _, _, _) in mats.items():
            m_ = bpy.data.materials[mn]
            nt_ = m_.node_tree
            out_ = next(n for n in nt_.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
            old_ = out_.inputs["Surface"].links[0].from_socket if out_.inputs["Surface"].is_linked else None
            em_ = nt_.nodes.new("ShaderNodeEmission")
            nt_.links.new(sock_, em_.inputs["Color"])
            nt_.links.new(em_.outputs["Emission"], out_.inputs["Surface"])
            saved.append((m_, out_, old_, em_, getattr(m_, "displacement_method", None)))
            if hasattr(m_, "displacement_method"):
                m_.displacement_method = "BUMP"
        eng_ = scene.render.engine
        scene.render.engine = "CYCLES"
        scene.cycles.device, scene.cycles.samples = "CPU", 1
        try:
            for o_, sp_ in targets:
                me_ = o_.data
                at_ = me_.color_attributes.new("b2m_height", "FLOAT_COLOR", "POINT")
                me_.color_attributes.active_color = at_
                for x_ in list(bpy.context.selected_objects):
                    x_.select_set(False)
                o_.select_set(True)
                view_layer.objects.active = o_
                try:
                    bpy.ops.object.bake(type="EMIT", target="VERTEX_COLORS")
                    arr_ = np.empty(len(at_.data) * 4, np.float32)
                    at_.data.foreach_get("color", arr_)
                    h_ = arr_.reshape(-1, 4)[:, 0].astype(np.float64)
                    mid_, sc_, kind_ = next(iter(sp_.values()))[1:]
                    d_ = (h_ - (mid_ if mid_ is not None else float(np.median(h_)))) * sc_
                    slots_ = {k_ for k_, s_ in enumerate(o_.material_slots) if s_.material and s_.material.name in sp_}
                    bumped_ = all("bumpmap" in material(bpy.data.materials[mn_])[0] for mn_ in sp_)
                    disp_heights[me_.name] = (d_, kind_, slots_, bumped_)
                    report.setdefault("relief_baked", []).append(f"{o_.name}: {kind_}, {len(h_)} vertices, {float(np.ptp(d_)):.4f} m")
                except Exception as exc:  # noqa: BLE001 - this mesh stays flat
                    warn(f"relief bake failed: {type(exc).__name__}: {exc}"[:200])
                finally:
                    me_.color_attributes.remove(me_.color_attributes["b2m_height"])
        finally:
            for m_, out_, old_, em_, dm_ in saved:
                nt_ = m_.node_tree
                nt_.nodes.remove(em_)
                if old_ is not None:
                    nt_.links.new(old_, out_.inputs["Surface"])
                if dm_ is not None:
                    m_.displacement_method = dm_
            scene.render.engine = eng_
    if cfg.get("relief", True):
        bake_heights()
        report["relief_meshes"] = len(disp_heights)
        if disp_heights:
            dg = bpy.context.evaluated_depsgraph_get()
            dg.update()

    def apply_relief(mesh_name, me_, co_, lv_, tl_, nrm_, tmat_=None):
        """co, corner normals of a mesh with its baked relief (unchanged when it has none). Only the vertices of faces
        whose material has the relief move (a wall's plaster slot beside its stone stays put)."""
        got_ = disp_heights.get(mesh_name)
        if got_ is None or len(got_[0]) != len(co_):
            return co_, nrm_
        d_ = got_[0].copy()
        if tmat_ is not None and got_[2]:
            keep_ = np.zeros(len(co_), bool)
            tri_v = lv_[tl_].reshape(-1, 3)
            sel_ = np.isin(tmat_, list(got_[2]))
            keep_[tri_v[sel_].ravel()] = True
            d_[~keep_] = 0.0
        vn_ = np.empty(len(me_.vertices) * 3, np.float32)
        me_.vertices.foreach_get("normal", vn_)
        co2 = co_ + vn_.reshape(-1, 3).astype(np.float64) * d_[:, None]
        if got_[3]:
            return co2, nrm_   # its materials shade the height as a bump: the surface's own normals under it, not twice
        tri_ = lv_[tl_].reshape(-1, 3)   # the displaced surface's own smooth normals: the relief shades as Blender's
        fn_ = np.cross(co2[tri_[:, 1]] - co2[tri_[:, 0]], co2[tri_[:, 2]] - co2[tri_[:, 0]])
        vn2 = np.zeros_like(co2)
        for k_ in range(3):
            np.add.at(vn2, tri_[:, k_], fn_)
        vn2 /= np.maximum(np.linalg.norm(vn2, axis=1, keepdims=True), 1e-12)
        return co2, vn2[lv_]

    written_by_key: dict = {}   # mesh key -> triangles written for it (against the budget's count, in the report)
    for inst in dg.object_instances:
        ev = inst.object
        o = ev.original
        if ev.type != "MESH":
            continue
        if inst.is_instance and not instancer_shown(inst):
            report["hidden_instancer_parts"] = report.get("hidden_instancer_parts", 0) + 1
            continue
        if not inst.is_instance and (o.hide_render or o.name not in view_layer.objects):
            continue
        n_done[0] += 1
        if n_done[0] % 25 == 0:
            progress(0.06 + 0.52 * n_done[0] / n_total, f"메시·재질 변환 {n_done[0]}/{n_total}")
        key = mesh_key(ev, o)
        W = np.array(inst.matrix_world, dtype=np.float64)
        W3 = W[:3, :3]
        flip = np.linalg.det(W3) < 0
        plain = not has_mods(o)   # its evaluated mesh is its mesh data
        shared = plain or use_counts[key] >= 3   # (an object with modifiers: the evaluated mesh of one object, whatever the copy)
        if (key, bool(flip)) in groups and shared:
            # a further use of a mesh already made a shapegroup: its matrix alone (each one was evaluated, welded and written
            # again, the same file every time: PH56's 21,400 instances)
            report["objects"] += 1
            dist = float(np.linalg.norm(cam_pos - W[:3, 3], axis=1).min()) if len(cam_pos) else 0.0
            pending_inst.append((dist, groups[key, bool(flip)], A4 @ W, o.name))
            continue
        # a mesh drawn more than once without modifiers: read from Blender once (to_mesh evaluated it for every copy)
        mkey = (o.data.name if plain and (use_counts[key] >= 2 or o.data.name in decimated_data)
                else ("obj:" + o.name if shared and not plain else None))
        got = mesh_cache.get(mkey) if mkey else None
        me = None
        try:
            if got is None:
                me = ev.to_mesh()
                me.calc_loop_triangles()
                nt = len(me.loop_triangles)
                tl = np.empty(nt * 3, np.int32)
                me.loop_triangles.foreach_get("loops", tl)
                tmat = np.empty(nt, np.int32)
                me.loop_triangles.foreach_get("material_index", tmat)
                co = np.empty(len(me.vertices) * 3, np.float32)
                me.vertices.foreach_get("co", co)
                co = co.reshape(-1, 3).astype(np.float64)
                lv = np.empty(len(me.loops), np.int32)
                me.loops.foreach_get("vertex_index", lv)
                nrm = np.empty(len(me.loops) * 3, np.float32)
                me.corner_normals.foreach_get("vector", nrm)
                nrm = nrm.reshape(-1, 3).astype(np.float64)
                uvl = me.uv_layers.active
                if uvl is not None:
                    uv = np.empty(len(me.loops) * 2, np.float32)
                    uvl.data.foreach_get("uv", uv)
                    uv = uv.reshape(-1, 2)
                else:
                    uv = np.zeros((len(me.loops), 2), np.float32)
                npoly = len(me.polygons)
                co, nrm = apply_relief(o.data.name, me, co, lv, tl, nrm, tmat)
                if key in cluster_plan:
                    co, lv, tl, tmat = cluster_mesh(co, lv, tl, tmat, cluster_plan[key])
                if mkey:
                    mesh_cache[mkey] = (tl, tmat, co, lv, nrm, uv, npoly)
            else:
                tl, tmat, co, lv, nrm, uv, npoly = got
            if len(tmat) == 0:
                continue
            nmat = np.linalg.inv(W3).T
            slots = [s.material for s in o.material_slots] or [None]
            tree = hierarchy(inst, o)
            report["objects"] += 1
            parts = sorted(set(tmat.tolist()))
            # one shapegroup holds every material part of the mesh, one ``instance`` per use: all parts must qualify
            # (and only when its copies hold many polygons: a dozen air-conditioners of 2,888 are cheaper written out, and as
            # instances --max-instances dropped them behind PH56's 8,000 tree copies)
            grp = (use_counts[key] >= 3 and npoly >= int(cfg["instance_min_polys"])
                   and npoly * use_counts[key] >= int(cfg.get("instance_min_total") or 0) and shared)
            for k in parts if grp else ():
                mat_ = slots[min(k, len(slots) - 1)]
                if mat_ is None:   # the default plastic: nothing that differs from copy to copy (Infinigen's branches have no material)
                    continue
                _, em_ = material(mat_)
                ms_ = report["materials"].get(mat_.name, {})
                # (a program's Object / Generated coordinates and attributes are written into the group's mesh: the same
                # for every copy; an emitter, world-space texture coordinates or an alpha cut-out stay per object)
                if em_ is not None or ms_.get("coord") == "WORLD" or ms_.get("alpha_texture"):
                    grp = False
                    break
            obj_parts: list = []
            for k in parts:
                if volume_only(slots[min(k, len(slots) - 1)]):
                    # a volume with no surface (PH04_V2's 10 km haze sphere, Volume Scatter of density 0.0002): Cycles' surface there
                    # is nothing; written as the fallback plastic it shut the sky out (the scene rendered as night)
                    report["volume_only_parts"] = report.get("volume_only_parts", 0) + 1
                    continue
                sel = np.nonzero(tmat == k)[0]
                idx = tl.reshape(-1, 3)[sel]
                if flip:
                    idx = idx[:, ::-1]
                flat = idx.ravel()
                P = (co[lv[flat]] @ W3.T + W[:3, 3]) @ L.T + T
                N = nrm[flat] @ nmat.T @ L.T
                N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
                mat = slots[min(k, len(slots) - 1)]
                bsdf, emission = material(mat)
                if not grp:   # (a group's copies read their coordinates from the mesh: vertex_orco, vertex_gen)
                    bsdf = place_program(bsdf, W, co, mat, object_info(inst, o))
                else:
                    bsdf = object_info_mean(bsdf)
                mstat = report["materials"].get(mat.name, {}) if mat else {}
                coord = mstat.get("coord", "UV")
                if coord in ("OBJECT", "GENERATED", "WORLD") and mstat.get("proj"):
                    # the image is looked up by the object's own coordinates: the Mapping applied here, then FLAT (x, y) or BOX (the axis
                    # pair and signs Cycles uses for the triangle's dominant normal axis, below)
                    pr = mstat["proj"]
                    base = co[lv[idx]]  # (triangles, 3 corners, xyz)
                    if coord == "WORLD":  # Blender's world space (the Geometry node's Position), before the Mitsuba frame
                        base = base @ W3.T + W[:3, 3]
                    if coord == "GENERATED":  # the object's bounding box, 0..1
                        lo_, hi_ = co.min(0), co.max(0)
                        base = (base - lo_) / np.maximum(hi_ - lo_, 1e-9)
                    X = base @ np.array(pr["M"]).reshape(3, 3).T + np.array(pr["loc"])
                    if pr["projection"] == "BOX":
                        # measured on a cube in Cycles (6 faces, a u = R / v = G gradient image): seen from outside u grows to the right,
                        #   +x: u = +y   -x: u = -y   +y: u = -x   -y: u = +x   +z: u = -y   -z: u = +y;   v = z on the x and y faces, x on z
                        fn = nrm[idx].mean(1)
                        axis = np.abs(fn).argmax(1)
                        s = np.sign(np.take_along_axis(fn, axis[:, None], 1))[:, 0]
                        s[s == 0] = 1.0
                        ax_ = axis[:, None]
                        uu = np.where(ax_ == 0, s[:, None] * X[..., 1], np.where(ax_ == 1, -s[:, None] * X[..., 0], -s[:, None] * X[..., 1]))
                        vv = np.where(ax_ == 2, X[..., 0], X[..., 2])
                        uvs = np.stack([uu, vv], axis=-1).reshape(-1, 2)
                    else:
                        uvs = X[..., :2].reshape(-1, 2)
                else:
                    uvs = uv[flat].astype(np.float64)
                if not grp and mat is not None and mat.name in film_cut and coord == "UV":
                    kept = clip_triangles(P, N, uvs, film_cut[mat.name])   # a water film ends where its fade is half
                    if len(kept[0]):
                        report["film_triangles_cut"] = report.get("film_triangles_cut", 0) + (len(P) - len(kept[0])) // 3
                        P, N, uvs = kept
                if grp:
                    gprops, gcols = [], []
                    if mstat.get("program_attrs"):   # the attributes the program reads, per corner
                        if me is None:
                            me = ev.to_mesh()
                        gprops += mesh_extra_props(mstat)
                        gcols.append(mesh_extra_columns(mstat, me, co, lv, flat))
                    if mstat.get("program_orco") or mstat.get("program_gen"):   # the object's own coordinates (Blender frame)
                        lo_g, hi_g = co.min(0), co.max(0)
                        gprops += ["orco_x", "orco_y", "orco_z", "gen_x", "gen_y", "gen_z"]
                        gcols += [co[lv[flat]], (co[lv[flat]] - lo_g) / np.maximum(hi_g - lo_g, 1e-9)]
                    loc = np.concatenate([co[lv[flat]], nrm[flat] / np.maximum(np.linalg.norm(nrm[flat], axis=1, keepdims=True), 1e-12),
                                          uvs] + gcols, axis=1).astype(np.float32)
                    f_, inv_ = weld(loc)
                    ul = loc[f_]
                    obj_parts.append((write_ply(ul[:, :3], ul[:, 3:6], ul[:, 6:8], inv_.reshape(-1, 3), ul[:, 8:] if gprops else None,
                                                gprops), bsdf))
                    continue
                xprops = mesh_extra_props(mstat)
                if xprops and me is None:   # (a cached mesh: its attributes read from Blender after all)
                    me = ev.to_mesh()
                xcols = mesh_extra_columns(mstat, me, co, lv, flat) if xprops else np.zeros((len(P), 0))
                data = np.concatenate([P, N, uvs, xcols], axis=1).astype(np.float32)
                first, inverse = weld(data)
                tris = inverse.reshape(-1, 3)
                u = data[first]
                if len(u) == 4 and not xprops and mat is not None and report["materials"].get(mat.name, {}).get("alpha_texture") and mat.name in alpha_of:
                    cut = cut_quad(u, alpha_of[mat.name])
                    if cut is not None:
                        u, tris, n_quads = cut
                        bsdf, emission = material(mat, cutout=True)
                        bsdf = place_program(bsdf, W, co, mat, object_info(inst, o))
                        report["cutouts"] = report.get("cutouts", 0) + 1
                        report["cutout_quads"] = report.get("cutout_quads", 0) + n_quads
                digits = None
                if emission and not xprops and mat is not None and mat.name in emission_img and len(u) == 4:
                    # a lit sign (the room numerals, strength 14): the plate stays dark, the bright texels glow as opaque rectangles cut
                    # from the image (a textured emitter breaks Dr.Jit's frozen recording), on both sides as Cycles' Emission is
                    pic, strength = emission_img[mat.name]
                    lum = pic.a.mean(-1)
                    on = lum > 0.5 * lum.max()
                    cut = cut_quad(u, V(a=np.repeat(on[..., None].astype(np.float32), 3, axis=-1), uv=pic.uv))
                    if cut is not None:
                        digits = (cut[0], cut[1], [float(x) * strength for x in pic.a[on].mean(0)])
                        bsdf, emission = '    <bsdf type="diffuse">\n      <rgb name="reflectance" value="0.02 0.02 0.02" />\n    </bsdf>\n', None
                        report["glowing_cutouts"] = report.get("glowing_cutouts", 0) + 1
                path = write_ply(u[:, :3], u[:, 3:6], u[:, 6:8], tris, u[:, 8:], xprops)
                sid = unique_id(o.name if len(parts) == 1 else f"{o.name}__part_{k}_")
                if not getattr(o.original, "visible_camera", True) and not emission:
                    # Ray Visibility > Camera off (a bounce card, an outside backdrop the author kept out of view): the
                    # renderer's camera-transparent prefix (path_nocaustics ``hidden``), lit and lighting as before; one that
                    # keeps Shadow on still casts shadows (``hidden_shadow``: the leaf card throwing a tree's shadow inside)
                    gobo = getattr(o.original, "visible_shadow", True)
                    sid = unique_id(f"light_hidden_gobo_{o.name}" if gobo else f"light_hidden_{o.name}")
                    report["camera_invisible"] = report.get("camera_invisible", 0) + 1
                    if gobo:
                        report["shadow_casting_hidden"] = report.get("shadow_casting_hidden", 0) + 1
                elif mat is not None and report["materials"].get(mat.name, {}).get("shadow_pass"):
                    # shadow rays go through it (its material: Mix by "Is Shadow Ray" with Transparent): path_nocaustics
                    # ``shadow_pass``; seen by every other ray
                    sid = unique_id(f"shadowpass_{o.name}" if len(parts) == 1 else f"shadowpass_{o.name}__part_{k}_")
                    report["shadow_pass_shapes"] = report.get("shadow_pass_shapes", 0) + 1
                lo, hi = u[:, :3].min(0), u[:, :3].max(0)
                note_xml = note(sid, o.name, mat.name if mat else "default", [float((lo[0] + hi[0]) / 2), float((lo[2] + hi[2]) / 2)],
                                [float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])], float(lo[1]),
                                emission[1] if emission else None, tree)
                emit = f'    <emitter type="area">\n{emission[0]}    </emitter>\n' if emission else ""
                shapes_xml.append(f'\n  <!--opticalnav-obj:{note_xml}-->\n  <shape type="ply" id="{sid}">\n'
                                  f'    <string name="filename" value="{path}" />\n{bsdf}{emit}  </shape>')
                if digits is not None:
                    gu, gt, grad = digits
                    nn = gu[:, 3:6].mean(0)
                    nn /= max(np.linalg.norm(nn), 1e-9)
                    gem = f'    <emitter type="area">\n      <rgb name="radiance" value="{rgb(grad)}" />\n    </emitter>\n'
                    dark = '    <bsdf type="diffuse">\n      <rgb name="reflectance" value="0.02 0.02 0.02" />\n    </bsdf>\n'
                    for side, sgn in (("a", 1.0), ("b", -1.0)):
                        sid3 = unique_id(f"{sid}__glow_{side}")
                        pos3 = gu[:, :3] + sgn * 0.0005 * nn
                        pth = write_ply(pos3, sgn * gu[:, 3:6], gu[:, 6:8], np.ascontiguousarray(gt if sgn > 0 else gt[:, ::-1]))
                        note3 = note(sid3, o.name, mat.name, [float((lo[0] + hi[0]) / 2), float((lo[2] + hi[2]) / 2)],
                                     [float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])], float(lo[1]), grad, tree)
                        shapes_xml.append(f'\n  <!--opticalnav-obj:{note3}-->\n  <shape type="ply" id="{sid3}">\n'
                                          f'    <string name="filename" value="{pth}" />\n{dark}{gem}  </shape>')
                elif emission and float((hi - lo).min()) < 0.03:
                    # Cycles' Emission is two-sided (checked: a plane reads 5.0 from both sides), Mitsuba's area emitter is not: a thin
                    # emitter (a painting, a sign, a screen) gets a copy that faces the other way
                    sid2 = unique_id(f"{sid}__back")
                    # displaced 0.5 mm along its own facing: coplanar with the original, a ray from that side hit the original first
                    # (which emits the other way) and the painting stayed black
                    nback = -u[:, 3:6].mean(0)
                    nback /= max(np.linalg.norm(nback), 1e-9)
                    path2 = write_ply(u[:, :3] + 0.0005 * nback, -u[:, 3:6], u[:, 6:8], np.ascontiguousarray(tris[:, ::-1]))
                    note2 = note(sid2, o.name, mat.name if mat else "default", [float((lo[0] + hi[0]) / 2), float((lo[2] + hi[2]) / 2)],
                                 [float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])], float(lo[1]), emission[1], tree)
                    shapes_xml.append(f'\n  <!--opticalnav-obj:{note2}-->\n  <shape type="ply" id="{sid2}">\n'
                                      f'    <string name="filename" value="{path2}" />\n{bsdf}{emit}  </shape>')
                    report["two_sided_emitters"] = report.get("two_sided_emitters", 0) + 1
                report["shapes"] += 1
                report["triangles"] += len(tris)
                written_by_key[key] = written_by_key.get(key, 0) + len(tris)
            if grp and obj_parts:
                if (key, bool(flip)) not in groups:
                    gid = unique_id(f"group_{o.data.name}")
                    inner = "".join(f'    <shape type="ply">\n      <string name="filename" value="{gp}" />\n{gb}    </shape>\n' for gp, gb in obj_parts)
                    group_xml[gid] = f'\n  <shape type="shapegroup" id="{gid}">\n{inner}  </shape>'
                    groups[key, bool(flip)] = gid
                dist = float(np.linalg.norm(cam_pos - W[:3, 3], axis=1).min()) if len(cam_pos) else 0.0
                pending_inst.append((dist, groups[key, bool(flip)], A4 @ W, o.name))
        finally:
            if me is not None:
                ev.to_mesh_clear()

    progress(0.6, "인스턴스·조명")
    # the instances kept: the ones nearest an author camera, up to the budget (Dr.Jit's frozen recording gives each instance variables of its
    # own: PH37's 999 tree instances took the server's RAM from 7.7 to 22 GB and the OOM killer ended it)
    pending_inst.sort(key=lambda x: x[0])
    if cfg.get("instancer"):
        # every copy kept: one ``instancer`` shape per group (the opticalnav Mitsuba build's plugin: one shape for all its
        # copies, where an ``instance`` each made Dr.Jit trace every one: more than 20 GB at 10,000), its transforms a file
        # of float32 rows (3 x 4 each); a group of more than 65,536 copies is split
        kept = pending_inst
        by_group: dict = collections.defaultdict(list)
        for _, gid, mw, oname in kept:
            by_group[gid].append(mw)
        for gid, mats in by_group.items():
            shapes_xml.append(group_xml[gid])
            report["shapegroups"] = report.get("shapegroups", 0) + 1
            for part_ in range(0, len(mats), 65536):
                rows = np.asarray([m[:3, :4] for m in mats[part_:part_ + 65536]], dtype="<f4")
                data = rows.tobytes()
                name = f"inst_{hashlib.sha1(data).hexdigest()[:20]}.bin"
                write_asset(assets / name, data)
                sid = unique_id(f"{gid}__copies")
                shapes_xml.append(f'\n  <shape type="instancer" id="{sid}">\n    <ref id="{gid}" />\n'
                                  f'    <string name="filename" value="assets/{name}" />\n  </shape>')
                report["instancers"] = report.get("instancers", 0) + 1
                report["shapes"] += 1
            report["instances"] = report.get("instances", 0) + len(mats)
    else:
        kept = pending_inst[:int(cfg["max_instances"])]
        for gid in dict.fromkeys(g for _, g, _, _ in kept):
            shapes_xml.append(group_xml[gid])
            report["shapegroups"] = report.get("shapegroups", 0) + 1
        for _, gid, mw, oname in kept:
            sid = unique_id(f"{oname}__inst")
            shapes_xml.append(f'\n  <shape type="instance" id="{sid}">\n    <ref id="{gid}" />\n'
                              f'    <transform name="to_world"><matrix value="{" ".join(f(v) for v in mw.ravel())}" /></transform>\n  </shape>')
            report["instances"] = report.get("instances", 0) + 1
            report["shapes"] += 1
    if len(pending_inst) > len(kept):
        report["instances_dropped"] = len(pending_inst) - len(kept)
        warn(f"{len(pending_inst) - len(kept)} of {len(pending_inst)} instances dropped (farthest from the author cameras; --max-instances)")

    # ------------------------------------------------ lights (the importer's boxes: the server reads them as before)
    lights_xml: list[str] = []
    # a sun is the directional emitter below, not a box (its box glowed as a square where the sun object stood)
    for i, o in enumerate(o for o in scene.objects if o.type == "LIGHT" and not o.hide_render and o.data.type != "SUN"):
        d = o.data
        W = np.array(o.matrix_world, dtype=np.float64)
        pos = L @ W[:3, 3] + T  # Mitsuba
        direction = L @ (W[:3, :3] @ np.array([0.0, 0.0, -1.0]))
        direction /= np.linalg.norm(direction)
        col = [float(c) for c in d.color]
        info = {"type": d.type, "energy": float(d.energy), "color": col,
                "position": [float(pos[0]), float(pos[2]), float(pos[1])],  # plan x, y, height
                "direction": [float(direction[0]), float(direction[2]), float(direction[1])],
                "spot_size_deg": math.degrees(d.spot_size) if d.type == "SPOT" else None,
                "spot_blend": float(d.spot_blend) if d.type == "SPOT" else None,
                "radius_m": float(getattr(d, "shadow_soft_size", 0.0)) if d.type in ("SPOT", "POINT") else None,
                "area_shape": d.shape if d.type == "AREA" else None,
                "area_size_m": [float(d.size), float(d.size_y if d.shape in ("RECTANGLE", "ELLIPSE") else d.size)] if d.type == "AREA" else None,
                "spread_deg": math.degrees(d.spread) if d.type == "AREA" else None,
                "sun_angle_deg": math.degrees(d.angle) if d.type == "SUN" else None,
                "use_shadow": bool(getattr(d, "use_shadow", True)),
                # the light's own axes in the scene's (Mitsuba) frame, columns x, y, z (it shines along -z): an area
                # light's facing and in-plane turn, a spot's aim (server.area_rotation_xml, point_light_xml)
                "basis": [[round(float(v), 6) for v in row] for row in (L @ W[:3, :3])]}
        radiance = [round(c * (1.0 + IMPORTER_WATTS * float(d.energy)), 5) for c in col]
        # a Blender light is not seen by the camera when its Ray Visibility > Camera is off (every light of PH19 and PH33): the
        # server's ``hidden`` prefix lets camera rays through such a box, which lights the room without a white square on the ceiling
        # also off for glossy and transmission rays (the window light of CS02): the server's ``hidden_specular`` hides it from
        # reflections in metal and from the view through glass as well
        spec_hidden = not (o.visible_camera or o.visible_glossy or o.visible_transmission)
        prefix = "light_hidden_spec_" if spec_hidden else "light_hidden_" if not o.visible_camera else "light_"
        sid = unique_id(f"{prefix}{i}_{o.name}")
        n = {"id": sid, "type": "landmark", "label": f"light:{o.name}", "placement": "point", "material": "infinigen_default",
             "source_ref": None, "is_emitter": True, "emitter_radiance": radiance, "emitter_intensity": 1.0,
             "emitter_shape": "ceiling_panel", "emitter_polarized": False, "emitter_polarizer_angle_deg": 0.0, "emitter_pattern": None,
             "geometry": {"type": "point", "center": [float(pos[0]), float(pos[2])], "start": None, "end": None, "height_m": None,
                          "thickness_m": None, "size_m": [0.6, 0.08, 0.6], "base_height_m": float(pos[1]), "yaw_deg": 0.0,
                          "pitch_deg": 0.0, "roll_deg": 0.0, "scale": None},
             "nav": {"blocks": False, "hazard_type": None, "include_hazard_mask": False, "goal_candidate": False,
                     "instruction_candidate": False}, "metadata": {"light": info}}
        lights_xml.append(f'\n  <!--opticalnav-obj:{json.dumps(n, separators=(",", ":"))}-->\n  <shape type="rectangle" id="{sid}">\n'
                          f'    <transform name="to_world">\n      <scale x="0.300000" y="0.300000" />\n      <rotate x="1" angle="90" />\n'
                          f'      <translate x="{f(pos[0])}" y="{f(pos[1] + 0.01)}" z="{f(pos[2])}" />\n    </transform>\n'
                          f'    <emitter type="area">\n      <rgb name="radiance" value="{rgb(radiance)}" />\n    </emitter>\n  </shape>')
        report["lights"] += 1

    import xml.etree.ElementTree as ET
    # the template's integrator, sensor and constant sky as they are; its notes, materials and shapes are not carried over
    keep = []
    for child in ET.parse(cfg["template_xml"]).getroot():
        if child.tag in ("integrator", "sensor", "emitter"):
            child.tail = None
            keep.append("  " + ET.tostring(child, encoding="unicode").strip())
    # suns: a directional emitter (Cycles' sun strength is its irradiance on a surface facing it: measured 3.0 for 3.0)
    for o in scene.objects:
        if o.type == "LIGHT" and o.data.type == "SUN" and not o.hide_render:
            travel = L @ (np.array(o.matrix_world)[:3, :3] @ np.array([0.0, 0.0, -1.0]))
            travel /= np.linalg.norm(travel)
            col = [float(c) * float(o.data.energy) for c in o.data.color]
            keep.append(f'  <emitter type="directional">\n    <vector name="direction" x="{f(travel[0])}" y="{f(travel[1])}" z="{f(travel[2])}" />\n'
                        f'    <rgb name="irradiance" value="{rgb(col)}" />\n  </emitter>')
            report["suns"] = report.get("suns", 0) + 1
    # the image textures cyclestex programs read, declared once at the top (a texture nested in a texture would break the
    # server's regex wrappers: nir_scene_text)
    # One BSDF per distinct program material, shared by reference: every inline copy was a BSDF of its own, and each is
    # traced into the render kernel (PH51: 64 distinct programs in 8,150 shapes recorded past 22 GB). Only BSDFs holding a
    # cyclestex program are shared (the rest stay inline, as the server's and merger's rewrites expect).
    bsdf_defs: list[str] = []
    bsdf_ids: dict[str, str] = {}
    tag_ = re.compile(r"<bsdf\b[^>]*?(/?)>|</bsdf>")

    def outer_bsdf(txt: str):
        """(start, end) of a shape's first, outermost BSDF element (nesting counted: twosided wraps pplastic at one indent)."""
        depth, start = 0, None
        for m_ in tag_.finditer(txt):
            if m_.group(0).startswith("</"):
                depth -= 1
                if depth == 0:
                    end = txt.find("\n", m_.end())
                    return start, (len(txt) if end < 0 else end + 1)
            elif m_.group(1) == "/":
                if depth == 0:
                    return None   # a self-closing BSDF (nothing to share)
            else:
                if depth == 0:
                    start = txt.rfind("\n", 0, m_.start()) + 1
                depth += 1
        return None

    def share(shape_txt: str) -> str:
        span = outer_bsdf(shape_txt)
        if span is None:
            return shape_txt
        body_ = shape_txt[span[0]:span[1]]
        if "cyclestex" not in body_:
            return shape_txt
        bid = bsdf_ids.get(body_)
        if bid is None:
            bid = bsdf_ids[body_] = f"ctex_bsdf_{len(bsdf_ids)}"
            bsdf_defs.append("  " + re.sub(r"^ *<bsdf\b", f'<bsdf id="{bid}"', body_, count=1).rstrip() + "\n")
        ind_ = body_[:len(body_) - len(body_.lstrip(" "))]
        return shape_txt[:span[0]] + f'{ind_}<ref id="{bid}" />\n' + shape_txt[span[1]:]
    shapes_xml[:] = [share(x) for x in shapes_xml]
    report["shared_program_bsdfs"] = len(bsdf_ids)
    xml = ('<scene version="3.0.0">\n' + "\n".join(keep) + "\n" + "".join(ctex_defs) + "".join(bsdf_defs) + "".join(shapes_xml)
           + "".join(lights_xml) + "\n</scene>\n")
    (out / "base.xml").write_text(xml)
    # the viewer's bird's-eye map: the scene from above (orthographic, Cycles on the CPU), everything above a standing person's head hidden
    # (ceilings, roofs, tree crowns), around the author cameras; scene.json "map" gets the file and its bounds in the R2R frame the map draws
    heavy = budget > 0 and "decimated" in report   # Blender's own scene still holds every triangle (PH56: 305 M)
    if heavy:
        # Cycles rendering the whole scene from above took the memory to 97 % (the server's guard stopped the conversion);
        # the viewer's map then has no picture, its ground map draws the floor as before
        print("[blend_to_pack] bird's-eye map skipped: the scene is over the triangle budget", flush=True)
        report["map_skipped"] = "over the triangle budget"
    if cfg.get("map", True) and not heavy:
        progress(0.64, "버드아이 지도 렌더")
        from mathutils import Matrix, Vector
        cams_ = [np.array(o_.matrix_world)[:3, 3] for o_ in scene.objects if o_.type == "CAMERA"]
        c_ = np.array(cams_) if cams_ else None
        floor_z = float(np.median(c_[:, 2])) - 1.5 if cams_ else float(-oz)
        near_lo = c_[:, :2].min(0) - 60.0 if cams_ else np.array([-1e9, -1e9])
        near_hi = c_[:, :2].max(0) + 60.0 if cams_ else np.array([1e9, 1e9])
        pts_lo, pts_hi = [], []
        for o_ in scene.objects:
            if o_.type in ("MESH", "CURVE", "SURFACE", "FONT") and not o_.hide_render:
                bb_ = np.array([np.array(o_.matrix_world @ Vector(c)) for c in o_.bound_box])
                if bb_[:, 2].min() > floor_z + 2.4:
                    o_.hide_render = True  # above a standing person's head: ceilings, roofs, crowns
                elif (bb_[:, :2].max(0) - bb_[:, :2].min(0)).max() < 120.0 and (bb_[:, :2].min(0) >= near_lo).all() and (bb_[:, :2].max(0) <= near_hi).all():
                    pts_lo.append(bb_[:, :2].min(0))  # a part of the place itself (not a ground plane or the hills)
                    pts_hi.append(bb_[:, :2].max(0))
        if cams_:
            pts_lo.append(c_[:, :2].min(0))
            pts_hi.append(c_[:, :2].max(0))
        lo_xy = np.min(pts_lo, axis=0) - 5.0 if pts_lo else np.array([-ox, oy - 60.0])
        hi_xy = np.max(pts_hi, axis=0) + 5.0 if pts_hi else np.array([-ox + 60.0, oy])
        span = float(min(max(hi_xy[0] - lo_xy[0], hi_xy[1] - lo_xy[1], 30.0), 260.0))
        mid = (lo_xy + hi_xy) / 2
        half = span / 2
        (out / "map").mkdir(exist_ok=True)
        mcam = bpy.data.objects.new("OPTICALNAV_MAP_CAM", bpy.data.cameras.new("OPTICALNAV_MAP_CAM"))
        scene.collection.objects.link(mcam)
        mcam.data.type, mcam.data.ortho_scale = "ORTHO", span
        mcam.matrix_world = Matrix.Translation((float(mid[0]), float(mid[1]), 400.0))  # looking down -z, +y up the image
        mcam.data.clip_end = 1000.0
        scene.camera = mcam
        r = scene.render
        r.engine, r.resolution_x, r.resolution_y, r.resolution_percentage = "CYCLES", 1024, 1024, 100
        scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising, scene.cycles.max_bounces = "CPU", 24, False, 2
        r.film_transparent, r.use_compositing, r.use_sequencer = False, False, False
        r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGB"
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.exposure = 0.0
        r.filepath, r.use_file_extension = str(out / "map" / "birdeye.png"), False
        bpy.ops.render.render(write_still=True)
        # bounds [x0, y0, x1, y1] in the R2R frame: x = bx + ox, y = by - oy (the image's top row is the largest by)
        report["map"] = {"file": "map/birdeye.png", "bounds": [round(float(mid[0] - half + ox), 2), round(float(mid[1] - half - oy), 2),
                                                               round(float(mid[0] + half + ox), 2), round(float(mid[1] + half - oy), 2)]}
        for o_ in scene.objects:
            o_.hide_render = False  # the sky render below hides them all again; keep the state simple
    # the world (HDRI, sky texture, a gradient with noise ...) as one equirectangular EXR, rendered by Cycles with everything else hidden:
    # the camera looks along -x with +z up, which is Blender's own world lookup (u = atan2(y, -x) / 2 pi + 0.5)
    if cfg.get("sky", True) and scene.world is not None:
        progress(0.8, "하늘 렌더")
        (out / "sky").mkdir(exist_ok=True)
        cam = bpy.data.objects.new("OPTICALNAV_WORLD_CAM", bpy.data.cameras.new("OPTICALNAV_WORLD_CAM"))
        scene.collection.objects.link(cam)
        cam.data.type = "PANO"
        cam.data.panorama_type = "EQUIRECTANGULAR"
        from mathutils import Matrix
        cam.matrix_world = Matrix([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
        scene.camera = cam
        for o in scene.objects:
            if o is not cam:
                o.hide_render = True
        r = scene.render
        r.engine, r.resolution_x, r.resolution_y, r.resolution_percentage = "CYCLES", 1024, 512, 100
        scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising = "CPU", 24, False
        scene.cycles.max_bounces = 0
        r.film_transparent, r.use_compositing, r.use_sequencer = False, False, False
        r.image_settings.file_format, r.image_settings.color_depth, r.image_settings.exr_codec = "OPEN_EXR", "32", "NONE"
        scene.view_settings.view_transform = "Standard"
        r.filepath, r.use_file_extension = str(out / "sky" / "world.exr"), False
        # A sky texture's sun disc (Nishita's: half a degree, most of a clear sky's light) as a directional emitter of its
        # own, out of the map: in the map it was a few texels among the whole sky, picked by few light samples next to a
        # room's lamps, and its leaf-dappled patches (GEN cafes: the Cycles renders' sunlight is the disc's, not the sun
        # lamp's) came out as noise the denoiser flattened. The world is rendered with the disc and without it; the
        # difference, integrated over the texels' solid angles, is the disc's irradiance, its weighted mean direction the
        # sun's. The map keeps the sky without the disc.
        discs = [n_ for n_ in (scene.world.node_tree.nodes if scene.world.use_nodes else [])
                 if n_.type == "TEX_SKY" and getattr(n_, "sun_disc", False)]
        if discs:
            scene.cycles.samples = 128   # the disc is smaller than a texel: its texels' integrals, not one sample of them
            bpy.ops.render.render(write_still=True)
            with_disc = np.array(bpy.data.images.load(str(out / "sky" / "world.exr")).pixels[:], np.float64)
            for n_ in discs:
                n_.sun_disc = False
            bpy.ops.render.render(write_still=True)
            for n_ in discs:
                n_.sun_disc = True
            img_ = bpy.data.images.load(str(out / "sky" / "world.exr"), check_existing=False)
            no_disc = np.array(img_.pixels[:], np.float64)
            w_, h_ = 1024, 512
            diff = np.clip((with_disc - no_disc).reshape(h_, w_, 4)[::-1, :, :3], 0.0, None)   # Blender's pixels: bottom row first
            lat = np.pi / 2 - (np.arange(h_) + 0.5) / h_ * np.pi
            uu = (np.arange(w_) + 0.5) / w_
            dom = (2 * np.pi / w_) * (np.pi / h_) * np.cos(lat)[:, None]           # each texel's solid angle
            e_rgb = (diff * dom[..., None]).sum((0, 1))
            wsum = diff.mean(-1) * dom
            if float(e_rgb.max()) > 1e-4 and float(wsum.sum()) > 0:
                # u = atan2(y, -x) / 2 pi + 0.5 (the camera above): the texel's world direction, Blender's z up
                phi = (uu - 0.5) * 2 * np.pi
                dirs = np.stack([-np.cos(lat)[:, None] * np.cos(phi)[None], np.cos(lat)[:, None] * np.sin(phi)[None],
                                 np.repeat(np.sin(lat)[:, None], w_, 1)], -1)
                to_sun = (dirs * wsum[..., None]).sum((0, 1))
                to_sun /= np.linalg.norm(to_sun)
                travel = L @ (-to_sun)
                sun_xml = (f'  <emitter type="directional">\n    <vector name="direction" x="{f(travel[0])}" y="{f(travel[1])}" '
                           f'z="{f(travel[2])}" />\n    <rgb name="irradiance" value="{rgb(e_rgb)}" />\n  </emitter>\n')
                base_ = (out / "base.xml").read_text()
                head_ = base_.index("\n") + 1
                (out / "base.xml").write_text(base_[:head_] + sun_xml + base_[head_:])
                report["sky_sun"] = {"irradiance": [round(float(x), 4) for x in e_rgb],
                                     "elevation_deg": round(float(np.degrees(np.arcsin(to_sun[2]))), 2),
                                     "to_sun_blender": [round(float(x), 4) for x in to_sun]}
                report["suns"] = report.get("suns", 0) + 1
            else:   # no disc above the horizon: the sky as rendered with it
                for n_ in discs:
                    n_.sun_disc = True
                bpy.ops.render.render(write_still=True)
        else:   # an HDRI, a gradient, a sky without a disc: one render (round 3's 6ff170886242 skipped it: every REF sky lost)
            bpy.ops.render.render(write_still=True)
        if not (out / "sky" / "world.exr").is_file():
            raise RuntimeError("sky render wrote no sky/world.exr")
        report["sky"] = "sky/world.exr"
    progress(0.86, "씬 파일 쓰는 중")
    report["seconds"] = round(time.perf_counter() - t_start, 1)
    if budget > 0 and "triangle_budget" in report:   # what was counted for the meshes that wrote the most (the count and the files disagreed)
        report["triangle_budget"]["written"] = sum(written_by_key.values())
        report["triangle_budget"]["largest_written"] = [
            {"mesh": str(k_)[:60], "written": w_, "counted": tris_of.get(k_), "uses": use_counts.get(k_)}
            for k_, w_ in sorted(written_by_key.items(), key=lambda kv: -kv[1])[:12]]
    for w_ in writes:   # every mesh file on disk before the scene is
        w_.result()
    writer.shutdown()
    (out / "convert_report.json").write_text(json.dumps(report, indent=1))
    print(f"[blend_to_pack] {report['objects']} objects -> {report['shapes']} shapes, {report['triangles']} triangles, "
          f"{len(report['materials'])} materials, {report['lights']} lights in {report['seconds']} s", flush=True)


# ---------------------------------------------------------------- driver
def postprocess_assets(assets: Path, cap: int) -> None:
    """16-bit PNGs for the roughness / metallic maps Blender saved as .npy; textures over ``cap`` px shrunk."""
    import numpy as np
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    for npy in assets.glob("*.npy"):
        arr = np.ascontiguousarray(np.load(npy))
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[..., 0]
        if arr.ndim == 3 and arr.dtype == np.uint16:   # PIL has no 16-bit colour: 8 bits a channel
            arr = (arr >> 8).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 2:        # grey + alpha
            arr = np.ascontiguousarray(arr)
        if 0 in arr.shape:
            arr = np.zeros((1, 1) + arr.shape[2:], arr.dtype)
        try:
            im = Image.fromarray(arr)
        except (ValueError, TypeError) as exc:   # (CS03: "tile cannot extend outside image") an 8-bit copy rather than no scene
            print(f"[blend_to_pack] {npy.name}: {arr.shape} {arr.dtype} {arr.strides}: {exc}; saved as 8 bits", flush=True)
            a8 = arr.astype(np.float64)
            top = float(a8.max()) if a8.size else 1.0
            a8 = a8 / max(top, 1e-9) * 255.0 if (top > 255 or arr.dtype.kind == "f") else a8
            im = Image.fromarray(np.ascontiguousarray(np.clip(a8, 0, 255).astype(np.uint8)))
        if arr.dtype == np.uint16 and max(im.size) > 1024:  # scalar maps (_s): smooth
            s = 1024 / max(im.size)
            small = Image.fromarray(arr.astype(np.float32), "F").resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BILINEAR)
            im = Image.fromarray(np.clip(np.asarray(small) + 0.5, 0, 65535).astype(np.uint16))
        if npy.stem.endswith("_c"):
            im.save(npy.with_suffix(".jpg"), quality=95, subsampling=0)
        else:
            im.save(npy.with_suffix(".png"))
        npy.unlink()
    for p in list(assets.glob("tex_*.png")) + list(assets.glob("tex_*.jp*g")):
        try:
            with Image.open(p) as im:
                if max(im.size) <= cap:
                    continue
                s = cap / max(im.size)
                small = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
        except (OSError, ValueError) as exc:   # a file PIL cannot read (RURAL_04: an image Blender wrote that PIL does not know): as it is
            print(f"[blend_to_pack] {p.name}: not shrunk ({type(exc).__name__}: {exc})", flush=True)
            continue
        small.save(p)


def main() -> int:
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True, type=Path)
    ap.add_argument("--scene", help="a pack scene to take the .blend, origin offset, camera rig and spawns from (without it: --blend and "
                                    "--scene-id, the offset from the scene's bounding box, spawns from the .blend's cameras)")
    ap.add_argument("--template", default="sim_v2a_REF_PH19", help="the pack scene whose camera rig, Stokes basis and integrator a scene "
                                                                  "without --scene takes")
    ap.add_argument("--scene-id", help="the new scene (default: sim_v3_ + the scene's id without sim_v2a_)")
    ap.add_argument("--blend", type=Path)
    ap.add_argument("--origin-offset", type=float, nargs=3)
    ap.add_argument("--origin", help="the .blend given is a copy (opticalnav_sim/blend_paths.py): the original's path, for its relative file paths")
    ap.add_argument("--moves", help="a JSON file of old path -> new path (a scene library's manifests): files moved since the .blend was made")
    ap.add_argument("--max-texture", type=int, default=4096)
    ap.add_argument("--instance-min-polys", type=int, default=2000,
                    help="a mesh drawn 3+ times becomes a shapegroup with instances only from this many polygons (smaller ones are "
                         "expanded: fewer shapes for Dr.Jit to trace)")
    ap.add_argument("--instance-min-total", type=int, default=300000,
                    help="... and when its copies together hold this many polygons (fewer: written out as meshes, never dropped by "
                         "--max-instances)")
    ap.add_argument("--max-instances", type=int, default=300,
                    help="instances of shapegroups kept, the nearest to the .blend's cameras first (default 300: the server's RAM grows "
                         "with them during Dr.Jit's recording; 999 tree instances were an out-of-memory kill)")
    ap.add_argument("--no-map", action="store_true", help="skip the bird's-eye map render (10 to 30 s on the CPU)")
    ap.add_argument("--no-merge", action="store_true",
                    help="leave every object a shape of its own (tools/merge_meshes.py merges static meshes of one material)")
    ap.add_argument("--no-scene-pack", action="store_true",
                    help="leave the meshes and images as files only (tools/scene_pack.py writes them into scene.pack, read ahead "
                         "by the server with OPTICALNAV_SCENEPACK=1; the files stay either way)")
    ap.add_argument("--no-physics", action="store_true",
                    help="do not decide which objects are movable (tools/physics_tag.py writes physics.json; the merge keeps them apart)")
    ap.add_argument("--link-blend", action="store_true",
                    help="development: scene.json points at the source .blend instead of a packed copy (seconds, not minutes, for a big one)")
    ap.add_argument("--sky-rotation", type=float, default=270.0,
                    help="degrees the world map is turned about the vertical when the server looks it up (Blender's and Mitsuba's "
                         "equirectangular conventions differ by a quarter turn)")
    ap.add_argument("--print-max-strength", type=float, default=5.0,
                    help="an Emission shader coloured by an image, up to this strength, becomes a lit print (image albedo, polarizing) "
                         "instead of an emitter (default 5: banners 1, wayfinding signs 3; the room numerals, 14, glow)")
    args = ap.parse_args()
    import attach_blend
    from opticalnav_sim import cycles_backend as cb

    pack = args.pack.resolve()
    own_template = bool(args.scene)  # the scene's own pack folder: its blend, offset, spawns (else the generic template's rig only)
    template = pack / "scenes" / (args.scene or args.template)
    if not (template / "scene.json").is_file() and not own_template:
        template = REPO / "opticalnav_sim" / "data" / "blend_template"  # a pack without a PH19 scene: the built-in camera rig, Stokes basis and integrator
    meta = json.loads((template / "scene.json").read_text())
    if own_template:
        blend = args.blend or (template / meta["blend"]["file"] if meta.get("blend") else attach_blend.find_source(args.scene, attach_blend.TSV))
        offset = args.origin_offset or (meta.get("blend") or {}).get("origin_offset")
    else:
        blend, offset = args.blend, args.origin_offset  # offset None: from the bounding box
    if blend is None or (own_template and offset is None) or (not own_template and not args.scene_id):
        raise SystemExit("no .blend / origin offset (--scene S, or --blend FILE --scene-id ID)")
    scene_id = args.scene_id or "sim_v3_" + args.scene.removeprefix("sim_v2a_")
    out = pack / "scenes" / scene_id
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"blend": str(blend), "out": str(out), "origin_offset": list(offset) if offset else None, "max_texture": args.max_texture,
           "print_max_strength": args.print_max_strength, "instance_min_polys": args.instance_min_polys, "instance_min_total": args.instance_min_total, "max_instances": args.max_instances, "map": not args.no_map,
           "instancer": os.environ.get("OPTICALNAV_B2M_INSTANCER", "1") == "1",
           "tri_budget": float(os.environ.get("OPTICALNAV_B2M_TRI_BUDGET", "30e6")), "min_tris": int(os.environ.get("OPTICALNAV_B2M_MIN_TRIS", "1500")),
           "template_xml": str(template / "base.xml"), "origin": args.origin, "moves": args.moves}
    env = dict(os.environ, OPTICALNAV_B2M_INSIDE="1", OPTICALNAV_B2M_CFG=json.dumps(cfg),
               LD_LIBRARY_PATH=f"{cb.DRIVER_DIRS}:{cb.BLENDER.parent / 'lib'}:{cb.lib_dir()}")
    t0 = time.time()
    if not Path(blend).is_file():  # before anything of the last conversion is touched
        print(f"{blend}: no such .blend file")
        return 1
    # The last conversion's outputs are set aside, not deleted: a run that fails (a .blend gone missing, Blender failing)
    # puts them back, so the scene keeps working as it was. A successful run drops them. (Deleted up front, a failed
    # reconversion of REF_CS02 left the scene without its XML, meshes and sky.)
    previous = out / ".previous"
    if previous.exists():
        shutil.rmtree(previous)
    previous.mkdir()
    kept = [p for p in ("base.xml", "convert_report.json", "merged_meshes.json", "physics.json", "assets", "map/birdeye.png", "sky/world.exr")
            if (out / p).exists()]
    for p in kept:  # content-addressed asset names: what this run does not write is not wanted
        (previous / p).parent.mkdir(parents=True, exist_ok=True)
        (out / p).rename(previous / p)
    (out / "assets").mkdir(exist_ok=True)

    def restore() -> None:
        for p in kept:
            if (out / p).is_dir():
                shutil.rmtree(out / p)
            elif (out / p).exists():
                (out / p).unlink()
            (previous / p).rename(out / p)
        shutil.rmtree(previous)
    proc = subprocess.Popen([str(cb.BLENDER), "-b", "--python-exit-code", "1", "--python", str(Path(__file__).resolve())], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail: list[str] = []
    for line in proc.stdout:
        if line.startswith("[progress]") or line.startswith("[blend_to_pack]"):
            print(line.rstrip(), flush=True)  # the caller (blend_scenes.ensure) reads the progress lines
        tail = (tail + [line])[-60:]
    proc.wait()
    if proc.returncode or not (out / "base.xml").is_file():
        print("".join(tail)[-2500:])
        restore()
        print(f"{scene_id}: conversion failed, the previous one is back in place", flush=True)
        return 1
    shutil.rmtree(previous)
    print("[progress] 0.88 텍스처 정리", flush=True)
    postprocess_assets(out / "assets", args.max_texture)
    # scene.json: the template's, with this scene's ids
    report = json.loads((out / "convert_report.json").read_text())
    offset = report["origin_offset"]
    meta["scan"] = scene_id
    meta["variants"] = {"base": {**meta["variants"]["base"], "xml": "base.xml", "protocol": "blend_direct_v1"}}
    meta["converter"] = {"tool": "blend_to_pack", "source": str(blend), "seconds": round(time.time() - t0, 1), "report": report}
    for k in ("flat_colors", "flat_normalmaps", "gray_textures", "asset_compaction", "emissive_parts", "staged", "spawn_before", "blend", "sky",
              "mesh_merge"):
        meta.pop(k, None)
    if report.get("sky"):
        meta["sky"] = {"file": report["sky"], "gain": 1.0, "rotation_deg": args.sky_rotation}
    meta.pop("map", None)
    if report.get("map"):
        meta["map"] = report["map"]
    if not own_template:  # the authors' camera positions are the spawns (up to 12), nothing of the template's scene
        cams = report["cameras"][:12] or [{"position": [0.0, 0.0, 1.5], "heading_deg": 0.0, "name": "origin"}]
        meta["spawn"] = [{"position": c["position"], "heading_deg": c["heading_deg"], "clearance_m": 0.0, "note": c["name"]} for c in cams]
        meta["graph"], meta["episodes"], meta["reference_views"] = None, {}, []
    elif meta.get("spawn"):
        pass  # the template's own spawns
    (out / "scene.json").write_text(json.dumps(meta, indent=1))
    # the .blend travels with the scene (images packed): attach_blend, or the template's packed copy when it is the same file
    if args.link_blend:
        m2 = json.loads((out / "scene.json").read_text())
        m2["blend"] = {"file": str(Path(blend).resolve()), "origin_offset": list(offset), "linked": True}
        if args.origin:   # a working copy: Cycles opens it, and needs the original's place for its relative paths
            m2["blend"].update(origin=args.origin, moves=args.moves)
        (out / "scene.json").write_text(json.dumps(m2, indent=1))
    elif own_template and (template / "blend" / "scene.blend").is_file() and template.name != scene_id:
        (out / "blend").mkdir(exist_ok=True)
        (out / "blend" / "scene.blend").write_bytes((template / "blend" / "scene.blend").read_bytes())
        m2 = json.loads((out / "scene.json").read_text())
        m2["blend"] = {"file": "blend/scene.blend", "origin_offset": list(offset)}
        (out / "scene.json").write_text(json.dumps(m2, indent=1))
    else:
        print("[progress] 0.94 .blend 패킹", flush=True)
        print(attach_blend.attach(pack, scene_id, blend, attach_blend.TSV, attach_blend.IMPORTS, False, offset=offset))
    conn = pack / "connectivity"
    if own_template and (conn / f"{args.scene}_connectivity.json").is_file():
        (conn / f"{scene_id}_connectivity.json").write_text((conn / f"{args.scene}_connectivity.json").read_text().replace(args.scene, scene_id))
    if not args.no_physics:
        # Which objects a robot could push (tools/physics_tag.py -> physics.json), before the merge so it keeps them apart
        # the first time. A failure leaves the scene without physics.json: every object static, as before.
        print("[progress] 0.95 움직이는 물체", flush=True)
        tagged = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "physics_tag.py"), "--pack", str(pack),
                                 "--scene", scene_id], capture_output=True, text=True)
        print((tagged.stdout or "").strip()[-400:] or f"physics_tag: exit {tagged.returncode}", flush=True)
        if tagged.returncode:
            print(f"[blend_to_pack] physics tagging failed, every object stays static:\n{tagged.stderr[-1500:]}", flush=True)
    if not args.no_merge:
        # Static meshes of one material become one mesh (tools/merge_meshes.py): thousands of shapes in the file left the
        # loaded meshes with registry ids in the thousands, and with a robot (instances) in the scene every frozen replay
        # rebuilt call tables that long (CS02: 4964 shapes -> 215, a replay 16.5 -> 8.6 ms). Objects marked dynamic stay
        # apart; merged_meshes.json gives every object back. A failure leaves the scene as converted.
        print("[progress] 0.97 메시 병합", flush=True)
        merged = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "merge_meshes.py"), "--pack", str(pack),
                                 "--scene", scene_id], capture_output=True, text=True)
        print((merged.stdout or "").strip()[-400:] or f"merge_meshes: exit {merged.returncode}", flush=True)
        if merged.returncode:
            print(f"[blend_to_pack] mesh merging failed, the scene stays unmerged:\n{merged.stderr[-1500:]}", flush=True)
    # The scene's meshes and images in one file (tools/scene_pack.py; the files stay, so a server without the loader reads
    # them as before). Last, after the merge has written the meshes the scene names. A pack of an earlier conversion is
    # removed first: its entries are found by file name, and a name the new conversion wrote again would load the old data.
    for name in ("scene.pack", "scene.pack.json"):
        (out / name).unlink(missing_ok=True)
    if not args.no_scene_pack:
        print("[progress] 0.99 장면 묶음", flush=True)
        packed = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "scene_pack.py"), "--pack", str(pack),
                                 "--scene", scene_id], capture_output=True, text=True)
        print((packed.stdout or "").strip()[-400:] or f"scene_pack: exit {packed.returncode}", flush=True)
        if packed.returncode:
            print(f"[blend_to_pack] scene pack failed, the scene loads from its files:\n{packed.stderr[-1500:]}", flush=True)
            for name in ("scene.pack", "scene.pack.json"):
                (out / name).unlink(missing_ok=True)
    print(f"{scene_id}: done in {time.time() - t0:.0f} s -> {out}")
    return 0


if __name__ == "__main__":
    if INSIDE:
        if os.environ.get("OPTICALNAV_B2M_PROFILE"):   # a cProfile of the conversion inside Blender, to this file
            import cProfile
            cProfile.run('run_inside(json.loads(os.environ["OPTICALNAV_B2M_CFG"]))', os.environ["OPTICALNAV_B2M_PROFILE"])
        else:
            run_inside(json.loads(os.environ["OPTICALNAV_B2M_CFG"]))
    else:
        raise SystemExit(main())
