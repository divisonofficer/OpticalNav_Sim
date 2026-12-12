"""A content-addressed asset only ever holds all of its bytes (tools/blend_to_pack.py write_asset)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import blend_to_pack  # noqa: E402


def test_write_asset_leaves_the_whole_file_under_its_name(tmp_path):
    blend_to_pack.write_asset(tmp_path / "mesh_a.ply", b"x" * 1000)
    assert (tmp_path / "mesh_a.ply").read_bytes() == b"x" * 1000
    assert [p.name for p in tmp_path.iterdir()] == ["mesh_a.ply"]   # no temporary file left behind


def test_a_write_that_dies_midway_leaves_nothing_under_the_name(tmp_path, monkeypatch):
    # the OOM killer or a full disk in the middle of a mesh: the name must not hold half of it, or the next conversion skips it
    real_replace = blend_to_pack.os.replace

    def dies(src, dst):
        raise OSError("killed before the rename")

    monkeypatch.setattr(blend_to_pack.os, "replace", dies)
    with pytest.raises(OSError):
        blend_to_pack.write_asset(tmp_path / "mesh_b.ply", b"y" * 1000)
    monkeypatch.setattr(blend_to_pack.os, "replace", real_replace)
    assert not (tmp_path / "mesh_b.ply").exists()


def test_write_asset_replaces_a_stale_file_of_the_same_name(tmp_path):
    (tmp_path / "mesh_c.ply").write_bytes(b"half")
    blend_to_pack.write_asset(tmp_path / "mesh_c.ply", b"whole file")
    assert (tmp_path / "mesh_c.ply").read_bytes() == b"whole file"
