"""tools/scene_pack.py + opticalnav_sim/scenepack.py: a scene loaded through its pack is the scene loaded from its files.
Needs Mitsuba (scalar_rgb) and zstandard; skipped without them."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def write_ply(path: Path, v, f, n=None, uv=None) -> None:
    props = "property float x\nproperty float y\nproperty float z\n"
    cols = [v]
    if n is not None:
        props += "property float nx\nproperty float ny\nproperty float nz\n"
        cols.append(n)
    if uv is not None:
        props += "property float u\nproperty float v\n"
        cols.append(uv)
    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n{props}"
            f"element face {len(f)}\nproperty list uchar uint vertex_indices\nend_header\n").encode()
    face = np.empty(len(f), dtype=[("n", "u1"), ("i", "<u4", 3)])
    face["n"], face["i"] = 3, f
    path.write_bytes(head + np.concatenate(cols, 1).astype("<f4").tobytes() + face.tobytes())


def make_scene(d: Path) -> None:
    from PIL import Image
    (d / "assets").mkdir()
    quad = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    # a: smooth normals (not its faces'), UVs read by a bitmap
    n = np.array([[-0.3, 0, 1], [0.3, 0, 1], [0.3, 0.2, 1], [-0.3, 0.2, 1]], float)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    write_ply(d / "assets/a.ply", quad + [0, 0, -3], faces, n, np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float))
    # b: every vertex normal its face's, UVs nobody reads
    write_ply(d / "assets/b.ply", quad * 0.5 + [0, 0, -2], faces, np.tile([0, 0, 1.0], (4, 1)), np.zeros((4, 2)))
    # c: a mesh placed by a to_world (left as a file)
    write_ply(d / "assets/c.ply", quad * 0.25, faces)
    # a shapegroup's mesh, with normals of its own
    write_ply(d / "assets/leaf.ply", quad * 0.2, faces, n)
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)).save(d / "assets/t.png")
    (d / "base.xml").write_text(
        '<scene version="3.0.0">\n'
        '  <shape type="ply" id="a">\n    <string name="filename" value="assets/a.ply" />\n'
        '    <bsdf type="diffuse">\n      <texture name="reflectance" type="bitmap">\n'
        '        <string name="filename" value="assets/t.png" />\n      </texture>\n    </bsdf>\n  </shape>\n'
        '  <shape type="ply" id="b">\n    <string name="filename" value="assets/b.ply" />\n'
        '    <bsdf type="diffuse">\n      <rgb name="reflectance" value="0.5 0.5 0.5" />\n    </bsdf>\n  </shape>\n'
        '  <shape type="ply" id="c">\n    <string name="filename" value="assets/c.ply" />\n'
        '    <transform name="to_world">\n      <translate value="0.6 0.6 -1" />\n    </transform>\n  </shape>\n'
        '  <shape type="shapegroup" id="g">\n    <shape type="ply">\n      <string name="filename" value="assets/leaf.ply" />\n'
        '      <bsdf type="diffuse" />\n    </shape>\n  </shape>\n'
        '  <shape type="instance" id="copy">\n    <ref id="g" />\n    <transform name="to_world">\n      <translate value="-0.7 -0.7 -1.5" />\n'
        '    </transform>\n  </shape>\n'
        '</scene>\n')


def test_packed_scene_loads_the_same(tmp_path):
    mi = pytest.importorskip("mitsuba")
    pytest.importorskip("zstandard")
    import scene_pack

    from opticalnav_sim import scenepack

    d = tmp_path / "scenes" / "s"
    d.mkdir(parents=True)
    make_scene(d)
    stats = scene_pack.pack_scene(d)
    entries = scenepack.index_of(d)["entries"]
    assert set(entries) == {"assets/a.ply", "assets/b.ply", "assets/leaf.ply", "assets/t.png"}   # c has a to_world: left as a file
    assert stats["mesh_files_skipped"] == 1
    assert entries["assets/b.ply"]["flat"] and not entries["assets/b.ply"]["uvs"]
    assert entries["assets/a.ply"]["normals"] and entries["assets/a.ply"]["uvs"]

    mi.set_variant("scalar_rgb")
    mi.Thread.thread().file_resolver().prepend(str(d))
    text = (d / "base.xml").read_text()
    plain = mi.load_string(text)
    packed_text, reader = scenepack.attach(mi, d, text)
    assert packed_text.count('type="packmesh"') == 3 and packed_text.count('type="packtex"') == 1
    try:
        packed = mi.load_string(packed_text)
    finally:
        scenepack.detach(reader)

    # the same hits: points, shading normals, UVs and the texture's value there
    seen = set()
    for x in np.linspace(-0.9, 0.9, 7):
        for y in np.linspace(-0.9, 0.9, 7):
            ray = mi.Ray3f(mi.Point3f(x, y, 1.0), mi.Vector3f(0, 0, -1))
            hits = [s.ray_intersect(ray) for s in (plain, packed)]
            assert hits[0].is_valid() == hits[1].is_valid()
            if not hits[0].is_valid():
                continue
            a, b = hits
            assert np.allclose(np.array(a.p), np.array(b.p), atol=1e-6)
            assert np.allclose(np.array(a.sh_frame.n), np.array(b.sh_frame.n), atol=1e-5)
            assert np.allclose(np.array(a.n), np.array(b.n), atol=1e-6)
            assert a.shape.id() == b.shape.id()
            seen.add(a.instance is not None and a.shape.id() not in ("a", "b", "c"))
            if a.shape.id() == "a":
                assert np.allclose(np.array(a.uv), np.array(b.uv), atol=1e-6)
                ctx = mi.BSDFContext()
                ea, eb = a.bsdf().eval_diffuse_reflectance(a), b.bsdf().eval_diffuse_reflectance(b)
                assert np.allclose(np.array(ea), np.array(eb), atol=1e-6), ctx
    assert seen == {True, False}   # the group's copy was hit too


def test_server_packs_a_scene_its_merge_changed(tmp_path, monkeypatch):
    """Renderer.merge_if_needed: when the merge rewrote base.xml, scene_pack.py runs after it (a pack from before holds
    none of the merged meshes); when there was nothing to do, it does not."""
    import subprocess
    import threading
    import types

    from opticalnav_sim import server

    d = tmp_path / "scenes" / "s"
    d.mkdir(parents=True)
    (d / "base.xml").write_text("<scene/>")
    calls = []

    def run(argv, **kw):
        calls.append(Path(argv[1]).name)
        said = "s: nothing to do" if nothing else "s: shapes 9 -> 2"
        return types.SimpleNamespace(returncode=0, stdout=said, stderr="")

    class Stamps:
        def get(self, k):
            return None

        def put(self, k, v):
            pass

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(server, "MERGE_STAMPS", Stamps())
    monkeypatch.setattr(server, "SCENEPACK", True)
    for nothing, expected in ((False, ["physics_tag.py", "merge_meshes.py", "scene_pack.py"]),
                              (True, ["physics_tag.py", "merge_meshes.py"])):
        r = object.__new__(server.Renderer)
        r.merge_lock, r.merge_checked, r.pack_of = threading.Lock(), set(), {"s": str(tmp_path)}
        r.reload_meta = lambda scan: None
        calls.clear()
        assert r.merge_if_needed("s") is (not nothing)
        assert calls == expected
