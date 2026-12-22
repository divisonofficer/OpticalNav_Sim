#!/usr/bin/env python3
"""Write a scene's meshes and images into one file for the read-ahead loader (opticalnav_sim/scenepack.py).

    python3 tools/scene_pack.py --pack packs/blend-cache --scene blend_INST_PH56 [--level 3] [--remove]

``scene.pack`` + ``scene.pack.json`` go beside base.xml. A mesh is packed when every shape that names its file is a plain
``ply`` shape (a shapegroup's too) without a ``to_world`` and the file holds positions, optionally normals and UVs, and triangles (a mesh with
further vertex attributes stays a file). Left out of a packed mesh:
  * normals, when every vertex normal is its face's normal (the mesh is loaded with ``face_normals``: the same shading);
  * UVs, when no BSDF of a shape that names the file reads them (no bitmap, no image or uv in a cyclestex program).
A PNG is stored as its pixels (lossless), a JPEG as its own bytes; EXR and other files are not packed. ``--remove`` deletes the
files the pack now holds (the scene then needs the loader: OPTICALNAV_SCENEPACK=1); without it nothing else is touched."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opticalnav_sim import scenepack  # noqa: E402

FLOATS = ["x", "y", "z", "nx", "ny", "nz", "u", "v"]


def read_ply(path: Path):
    """(positions, normals | None, uvs | None, faces) of a binary PLY of float32 vertices and triangles; None if it is not that."""
    raw = path.read_bytes()
    head, sep, data = raw.partition(b"end_header\n")
    hs = head.decode("latin1")
    if not sep or "binary_little_endian" not in hs:
        return None
    props = re.findall(r"property (\w+) (\w+)\n", hs + "\n")
    vprops = [{"s": "u", "t": "v"}.get(n, n) for t, n in props if t in ("float", "float32")]   # (Mitsuba writes UVs as s, t)
    if [n for n in vprops if n not in FLOATS] or len(vprops) != len([1 for line in hs.split("element face")[0].splitlines() if line.startswith("property")]):
        return None
    if vprops not in (FLOATS[:3], FLOATS[:6], FLOATS[:3] + FLOATS[6:], FLOATS):
        return None
    face = re.search(r"property list (\w+) (\w+) vertex_ind", hs)
    if face is None or face.group(1) not in ("uchar", "uint8") or face.group(2) not in ("int", "int32", "uint", "uint32"):
        return None
    nv, nf, k = int(re.search(r"element vertex (\d+)", hs).group(1)), int(re.search(r"element face (\d+)", hs).group(1)), len(vprops)
    if len(data) != nv * k * 4 + nf * 13:
        return None
    V = np.frombuffer(data, dtype="<f4", count=nv * k).reshape(nv, k)
    F = np.frombuffer(data, dtype=np.dtype([("n", "u1"), ("i", "<u4", 3)]), count=nf, offset=nv * k * 4)
    if nf and not np.all(F["n"] == 3):
        return None
    has_n, has_uv = "nx" in vprops, "u" in vprops
    return V[:, :3], V[:, 3:6] if has_n else None, V[:, k - 2:] if has_uv else None, F["i"]


_mi = [None]


def read_ply_mitsuba(path: Path):
    """The same of a PLY with further vertex attributes (a movable object's ``body``, a program's colour attributes, orco / gen),
    read by Mitsuba's own loader so the attributes come out under the names and sizes its scenes see: (positions, normals |
    None, uvs | None, faces, [(name, size, values)]); None when the mesh has face attributes, RuntimeError without Mitsuba."""
    if _mi[0] is None:
        try:
            import mitsuba as mi
            mi.set_variant("scalar_rgb")
            _mi[0] = mi
        except Exception:  # noqa: BLE001 - these files then stay files
            _mi[0] = False
    mi = _mi[0]
    if not mi:   # not skipped in silence: 56 scenes packed so on 12-22 left their largest meshes (the plants) to be read one by one
        raise RuntimeError(f"{path.name} has further vertex attributes: packing it needs Mitsuba (PYTHONPATH=<mitsuba build>/python)")
    mesh = mi.load_dict({"type": "ply", "filename": str(path)})
    params = mi.traverse(mesh)
    nv = mesh.vertex_count()
    attrs = []
    for k in params.keys():
        if k in ("faces", "vertex_positions", "vertex_normals", "vertex_texcoords") or not k.startswith(("vertex_", "face_")):
            continue
        if k.startswith("face_"):
            return None
        a = np.array(params[k], dtype="<f4").ravel()
        if nv == 0 or a.size % nv:
            return None
        attrs.append((k, a.size // nv, a))
    P = np.array(params["vertex_positions"], dtype="<f4").reshape(-1, 3)
    N = np.array(params["vertex_normals"], dtype="<f4").reshape(-1, 3) if mesh.has_vertex_normals() else None
    UV = np.array(params["vertex_texcoords"], dtype="<f4").reshape(-1, 2) if mesh.has_vertex_texcoords() else None
    return P, N, UV, np.array(params["faces"], dtype="<u4").reshape(-1, 3), attrs


def is_flat(P, N, F) -> bool:
    """Every corner's vertex normal is the normal of its (non-degenerate) face."""
    p = P.astype(np.float64)
    fn = np.cross(p[F[:, 1]] - p[F[:, 0]], p[F[:, 2]] - p[F[:, 0]])
    ln = np.linalg.norm(fn, axis=1)
    ok = ln > 1e-12
    if not ok.any():
        return False
    fn = fn[ok] / ln[ok, None]
    return all(float(np.einsum("ij,ij->i", N[F[ok, c]], fn).min()) > 0.999999 for c in range(3))


_BSDF_TAG = re.compile(r'<(/?)bsdf\b[^>]*?(/?)>')
_TOP_BSDF = re.compile(r'\n  <bsdf (?:id="([^"]+)" type="\w+"|type="\w+" id="([^"]+)")>')


def top_level_bsdfs(text: str) -> dict[str, str]:
    """The scene's named top-level BSDFs, id -> text, each to its matching </bsdf> (by nesting, not indentation: the
    converter's program BSDFs close at deeper indents, and a match to the next two-space </bsdf> swallowed the BSDFs after
    it, so their meshes lost the UVs their programs read: GEN_cafeP_minimal's leaf card came out uniform)."""
    out = {}
    for m in _TOP_BSDF.finditer(text):
        depth, pos = 0, m.start() + 1
        for tag in _BSDF_TAG.finditer(text, pos):
            if tag.group(2):        # <bsdf ... />
                continue
            depth += -1 if tag.group(1) else 1
            if depth == 0:
                out[m.group(1) or m.group(2)] = text[m.start():tag.end()]
                break
    return out


def uses_uv(bsdf_text: str) -> bool:
    return ('type="bitmap"' in bsdf_text or 'type="packtex"' in bsdf_text or '<ref name="img' in bsdf_text
            or bool(re.search(r'name="program" value="[^"]*(?:^|;|")(?:uv|img)\b', bsdf_text))
            or bool(re.search(r'name="program" value="(?:[^";]*;)*(?:uv|img)(?:[ ;"])', bsdf_text)))


def pack_scene(scene_dir: Path, level: int = 3, remove: bool = False) -> dict:
    import zstandard
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None

    t0 = time.time()
    texts = [f.read_text() for f in sorted(scene_dir.glob("*.xml"))]
    top_bsdf = {}
    for t in texts:
        top_bsdf.update(top_level_bsdfs(t))
    mesh_ok: dict[str, bool] = {}
    mesh_uv: dict[str, bool] = {}
    images: set[str] = set()
    for t in texts:
        # every ply shape, a shapegroup's own too (left out until 12-22: the plants' meshes, GYEONGGI14_03's 1.6 GB in 166 files, were read one
        # by one). A ply holds no other shape, so its body ends at the next </shape>
        for m in re.finditer(r'<shape type="(ply)"[^>]*>(.*?)</shape>', t, re.S):
            body = m.group(2)
            fm = re.match(r'\s*<string name="filename" value="([^"]+)" />', body)
            if fm is None:
                continue
            f = fm.group(1)
            plain = '<transform name="to_world"' not in body
            mesh_ok[f] = mesh_ok.get(f, True) and plain
            text = body + "".join(top_bsdf.get(r, "") for r in re.findall(r'<ref id="([^"]+)"', body))
            mesh_uv[f] = mesh_uv.get(f, False) or uses_uv(text) or "<emitter" in body
        images.update(re.findall(r'type="bitmap"(?: id="[^"]*")?>\s*<string name="filename" value="([^"]+)" />', t))
    entries, stats = {}, {"meshes": 0, "mesh_files_skipped": 0, "flat": 0, "no_uv": 0, "images": 0, "jpeg": 0, "bytes_before": 0}
    cctx = zstandard.ZstdCompressor(level=level, threads=-1)
    tmp = scene_dir / (scenepack.PACK + ".tmp")
    try:
        with open(tmp, "wb") as out:
            out.write(scenepack.MAGIC)

            def put(key: str, blob: bytes, raw: int, **meta) -> None:
                entries[key] = {"offset": out.tell(), "size": len(blob), "raw": raw, **meta}
                out.write(blob)

            for f in sorted(mesh_ok):
                path = scene_dir / f
                arrays = read_ply(path) if mesh_ok[f] and path.is_file() else None
                attrs = []
                if arrays is None and mesh_ok[f] and path.is_file():   # further vertex attributes: through Mitsuba's loader
                    full = read_ply_mitsuba(path)
                    if full is not None:
                        arrays, attrs = full[:4], full[4]
                        stats["with_attributes"] = stats.get("with_attributes", 0) + 1
                if arrays is None:
                    stats["mesh_files_skipped"] += 1
                    continue
                P, N, UV, F = arrays
                flat = N is not None and is_flat(P, N, F)
                if flat:
                    N = None
                    stats["flat"] += 1
                if UV is not None and not mesh_uv[f]:
                    UV = None
                    stats["no_uv"] += 1
                raw = b"".join(np.ascontiguousarray(a, dtype=d).tobytes() for a, d in ((P, "<f4"), (N, "<f4"), (UV, "<f4"), (F, "<u4")) if a is not None)
                raw += b"".join(np.ascontiguousarray(a, dtype="<f4").tobytes() for _, _, a in attrs)
                put(f, cctx.compress(raw), len(raw), kind="mesh", vertices=len(P), faces=len(F), normals=N is not None,
                    uvs=UV is not None, flat=bool(flat), attrs=[[k, int(n)] for k, n, _ in attrs])
                stats["meshes"] += 1
                stats["bytes_before"] += path.stat().st_size
            for f in sorted(images):
                path = scene_dir / f
                ext = path.suffix.lower()
                if not path.is_file() or ext not in (".png", ".jpg", ".jpeg"):
                    continue
                if ext == ".png":
                    try:
                        im = Image.open(path)
                    except (OSError, ValueError):   # not a PNG inside (the converter's EXR under .png: PH24): left as a file
                        stats["unreadable_images"] = stats.get("unreadable_images", 0) + 1
                        continue
                    if im.mode not in ("L", "LA", "RGB", "RGBA", "I;16", "I"):
                        continue
                    a = np.asarray(im)
                    if im.mode in ("I", "I;16"):
                        if a.min() < 0 or a.max() > 65535:
                            continue
                        a = a.astype("<u2")
                    raw = np.ascontiguousarray(a).tobytes()
                    put(f, cctx.compress(raw), len(raw), kind="image", dtype=a.dtype.str, shape=list(a.shape), srgb=True)
                    stats["images"] += 1
                else:
                    blob = path.read_bytes()
                    try:
                        with Image.open(path) as im:
                            w, h, bands = im.size[0], im.size[1], len(im.getbands())
                    except (OSError, ValueError):
                        stats["unreadable_images"] = stats.get("unreadable_images", 0) + 1
                        continue
                    put(f, blob, w * h * bands, kind="jpeg", srgb=True)
                    stats["jpeg"] += 1
                stats["bytes_before"] += path.stat().st_size
            size = out.tell()
    except BaseException:   # no half-written pack left behind (nine stale scene.pack.tmp on 12-05)
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(scene_dir / scenepack.PACK)
    (scene_dir / scenepack.INDEX).write_text(json.dumps({"version": 1, "size": size, "entries": entries}, separators=(",", ":")))
    stats.update(pack_bytes=size, seconds=round(time.time() - t0, 1))
    if remove:
        for f in entries:
            (scene_dir / f).unlink(missing_ok=True)
        stats["removed"] = len(entries)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True, type=Path)
    ap.add_argument("--scene", action="append", required=True)
    ap.add_argument("--level", type=int, default=3, help="zstd level")
    ap.add_argument("--remove", action="store_true", help="delete the files the pack holds")
    args = ap.parse_args()
    for scene in args.scene:
        s = pack_scene((args.pack / "scenes" / scene).resolve(), args.level, args.remove)
        print(f"{scene}: {s['meshes']} meshes ({s['flat']} without normals, {s['no_uv']} without UVs, {s.get('with_attributes', 0)} with further attributes, {s['mesh_files_skipped']} left as files), "
              f"{s['images']} PNG, {s['jpeg']} JPEG: {s['bytes_before'] / 1e6:.0f} MB -> {s['pack_bytes'] / 1e6:.0f} MB in {s['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
