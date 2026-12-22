"""A scene's meshes and images in one file, read ahead in parallel while Mitsuba builds the scene in order.

Why. A scene converted from a .blend is hundreds of small files (PH56: 678 PLY, 121 PNG / JPEG, 1.09 GB) on a network share
that the client does not cache: every load fetches all of it again, and Mitsuba's loaders read file after file, a few kB a
call (67 MB in 8 kB reads: 6.2 s; in one read: 0.7 s). The load has to stay one thread (``OPTICALNAV_LOAD_PARALLEL=0``):
objects take their registry ids in the order they are built, and the render kernel's cached form depends on those ids.
Reading and building are two things, though. Here the bytes are fetched and decoded by a few threads in any order, and the
objects are built from arrays in memory, by the one thread, in the scene file's order.

``scene.pack`` (written by tools/scene_pack.py beside base.xml) holds, zstd-compressed:
  * each PLY's arrays (positions, faces, and normals / UVs only where they matter: a mesh whose every vertex normal is its
    face's normal is stored without normals and loaded with ``face_normals``; UVs are left out where no texture reads them);
  * each PNG as its pixels (lossless: a PNG's inflate was 15 to 25 % of a load), each JPEG as the file's own bytes.
``scene.pack.json`` is its index. ``attach`` rewrites the scene text: ``<shape type="ply">`` and ``<texture type="bitmap">``
that name a packed file become ``packmesh`` / ``packtex``, two plugins registered here whose constructors take the arrays
from the read-ahead and return Mitsuba's own Mesh and bitmap texture (nothing of this stays in the scene's objects).
Files the pack does not hold (EXR, meshes with extra vertex attributes or a to_world) load from disk as before."""
from __future__ import annotations

import json
import os
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np

PACK, INDEX = "scene.pack", "scene.pack.json"
MAGIC = b"ONPACK1\n"
BUDGET = int(float(os.environ.get("OPTICALNAV_SCENEPACK_BUDGET_MB", "512")) * 1e6)   # decoded bytes waiting to be built
THREADS = int(os.environ.get("OPTICALNAV_SCENEPACK_THREADS", "8"))
_active: dict[str, "Reader"] = {}
_registered: set[str] = set()

BOTH = re.compile(r'<shape type="ply"(?P<sid>(?: id="[^"]*")?)>(?P<sgap>\s*)<string name="filename" value="(?P<sfile>[^"]+)" />'
                  r'|<texture (?P<tname>(?:name="[^"]*" )?)type="bitmap"(?P<tid>(?: id="[^"]*")?)>(?P<tgap>\s*)'
                  r'<string name="filename" value="(?P<tfile>[^"]+)" />')


def index_of(scene_dir: Path) -> dict | None:
    """The pack's index, or None when the scene has no pack (or the pack file is not the one the index describes)."""
    scene_dir = Path(scene_dir)
    try:
        index = json.loads((scene_dir / INDEX).read_text())
        if index.get("version") != 1 or (scene_dir / PACK).stat().st_size != index["size"]:
            return None
        return index
    except (OSError, ValueError, KeyError):
        return None


class _Taken:
    """In place of a future whose value has been handed out for the last time."""

    def result(self):
        raise RuntimeError("scene pack: an entry was asked for more often than the scene names it")


class Reader:
    """The read-ahead of one scene load: entries fetched in the order the scene names them, within a memory budget."""

    def __init__(self, scene_dir: Path, index: dict, order: list[str]):
        self.fd = os.open(Path(scene_dir) / PACK, os.O_RDONLY)
        self.entries = index["entries"]
        self.uses: dict[str, int] = {}
        for k in order:
            self.uses[k] = self.uses.get(k, 0) + 1
        self.order = list(dict.fromkeys(order))
        self.futures: dict[str, object] = {k: Future() for k in self.order}
        self.cv = threading.Condition()
        self.waiting = 0          # decoded bytes read ahead and not yet taken
        self.claimed: set[str] = set()
        self.counted: set[str] = set()
        self.closed = False
        self.token = ""
        self.pool = ThreadPoolExecutor(THREADS, thread_name_prefix="scenepack")
        self.feeder = threading.Thread(target=self._feed, name="scenepack-feed", daemon=True)
        self.feeder.start()

    def _feed(self) -> None:
        for k in self.order:
            size = int(self.entries[k]["raw"])
            with self.cv:   # the first entry always goes; later ones wait for room
                self.cv.wait_for(lambda: self.closed or k in self.claimed or self.waiting == 0 or self.waiting + size <= BUDGET)
                if self.closed:
                    return
                if k in self.claimed:   # the building thread came for it first and read it itself
                    continue
                self.claimed.add(k)
                self.counted.add(k)
                self.waiting += size
            self.pool.submit(self._load, k)

    def _load(self, key: str) -> None:
        try:
            self.futures[key].set_result(self._decode(key))
        except BaseException as exc:  # noqa: BLE001 - handed to the thread that builds the object
            self.futures[key].set_exception(exc)

    def _decode(self, key: str):
        import zstandard

        e = self.entries[key]
        blob = os.pread(self.fd, int(e["size"]), int(e["offset"]))
        if e["kind"] == "jpeg":
            import io

            from PIL import Image
            im = Image.open(io.BytesIO(blob))
            im.load()
            return np.asarray(im)
        raw = zstandard.ZstdDecompressor().decompress(blob, max_output_size=int(e["raw"]))
        if e["kind"] == "image":
            return np.frombuffer(raw, dtype=e["dtype"]).reshape(e["shape"])
        nv, nf, at = int(e["vertices"]), int(e["faces"]), 0
        out = {}
        for name, width, dtype, rows in (("positions", 3, "<f4", nv), ("normals", 3, "<f4", nv if e["normals"] else 0),
                                         ("uvs", 2, "<f4", nv if e["uvs"] else 0), ("faces", 3, "<u4", nf)):
            out[name] = np.frombuffer(raw, dtype=dtype, count=rows * width, offset=at) if rows else None
            at += rows * width * 4
        out["attrs"] = []
        for name, width in e.get("attrs") or ():   # further vertex attributes (a movable object's body, a program's colours)
            out["attrs"].append((name, int(width), np.frombuffer(raw, dtype="<f4", count=nv * int(width), offset=at)))
            at += nv * int(width) * 4
        return out

    def take(self, key: str):
        """The decoded entry, for the object being built now. One the read-ahead has not reached (the budget is held by
        entries of objects built later: a mesh waits for its own textures) is read here, by the caller."""
        with self.cv:
            mine = key not in self.claimed
            if mine:
                self.claimed.add(key)
                self.cv.notify_all()
        if mine:
            self._load(key)
        value = self.futures[key].result()
        with self.cv:
            if key in self.counted:   # room for the next one as soon as this one is in use
                self.counted.discard(key)
                self.waiting -= int(self.entries[key]["raw"])
                self.cv.notify_all()
            self.uses[key] -= 1
            if self.uses[key] <= 0:   # (a file named more than once stays until the load ends: equal nodes are built once)
                self.futures[key] = _Taken()
        return value

    def close(self) -> None:
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.futures.clear()
        os.close(self.fd)


def _register(mi) -> None:
    variant = mi.variant()
    if variant in _registered:
        return

    def packmesh(props):
        token, _, key = str(props["key"]).partition("|")
        reader = _active[token]
        e, a = reader.entries[key], reader.take(key)
        p = mi.Properties()
        for k in props.keys():
            if k != "key":
                p[k] = props[k]
        p.set_id(props.id())
        if e.get("flat"):   # stored without normals: every vertex normal was its face's
            p["face_normals"] = True
        # a PLY without normals (and not flat) gets smooth ones from Mitsuba's loader: made here the same way below
        smooth = a["normals"] is None and not e.get("flat") and not bool(p.get("face_normals", False))
        mesh = mi.Mesh(props.id() or key, int(e["vertices"]), int(e["faces"]), p, a["normals"] is not None or smooth,
                       a["uvs"] is not None)
        for name, width, _ in a["attrs"]:   # made at their size, filled below with the other buffers
            mesh.add_attribute(name, width, [0.0] * (int(e["vertices"]) * width))
        q = mi.traverse(mesh)
        for name, _, values in a["attrs"]:
            q[name] = values
        q["vertex_positions"] = a["positions"]
        q["faces"] = a["faces"]
        if a["normals"] is not None:
            q["vertex_normals"] = a["normals"]
        if a["uvs"] is not None:
            q["vertex_texcoords"] = a["uvs"]
        q.update()
        if smooth:
            mesh.recompute_vertex_normals()
        return mesh

    def packtex(props):
        token, _, key = str(props["key"]).partition("|")
        reader = _active[token]
        e, a = reader.entries[key], reader.take(key)
        fmt = {1: mi.Bitmap.PixelFormat.Y, 2: mi.Bitmap.PixelFormat.YA, 3: mi.Bitmap.PixelFormat.RGB,
               4: mi.Bitmap.PixelFormat.RGBA}[1 if a.ndim == 2 else a.shape[2]]
        bmp = mi.Bitmap(np.array(a, order="C"), fmt)   # (a copy: the decoded buffer is read-only, Bitmap wants its own)
        bmp.set_srgb_gamma(bool(e.get("srgb", True)))
        spec = {"type": "bitmap", "bitmap": bmp}
        for k in props.keys():
            if k != "key":
                spec[k] = props[k]
        return mi.load_dict(spec)

    mi.register_shape("packmesh", packmesh)
    mi.register_texture("packtex", packtex)
    _registered.add(variant)


def attach(mi, scene_dir: Path, text: str) -> tuple[str, Reader | None]:
    """(the scene text with packed files named by ``packmesh`` / ``packtex``, the read-ahead to close after the load); the
    text as it was and None for a scene without a pack."""
    index = index_of(scene_dir)
    if index is None:
        return text, None
    entries = index["entries"]
    token = f"{os.getpid()}-{len(_active)}-{id(index)}"
    order: list[str] = []

    def swap(m):
        if m.group("sfile") is not None:
            key = m.group("sfile")
            if key not in entries or entries[key]["kind"] != "mesh":
                return m.group(0)
            order.append(key)
            return f'<shape type="packmesh"{m.group("sid")}>{m.group("sgap")}<string name="key" value="{token}|{key}" />'
        key = m.group("tfile")
        if key not in entries or entries[key]["kind"] == "mesh":
            return m.group(0)
        order.append(key)
        return (f'<texture {m.group("tname")}type="packtex"{m.group("tid")}>{m.group("tgap")}'
                f'<string name="key" value="{token}|{key}" />')

    out = BOTH.sub(swap, text)
    if not order:
        return text, None
    _register(mi)
    reader = Reader(scene_dir, index, order)
    reader.token = token
    _active[token] = reader
    return out, reader


def detach(reader: Reader | None) -> None:
    if reader is not None:
        _active.pop(reader.token, None)
        reader.close()
