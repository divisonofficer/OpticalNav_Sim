"""opticalnav_sim/server.py's memory guard: the machine's memory read, a held scene refused after an exit."""
from __future__ import annotations

import json
import time

from opticalnav_sim import server


def test_machine_memory_reads_proc():
    used, total = server.machine_memory()
    assert 0.0 <= used <= 1.0 and total > 0.5


def test_last_abort_holds_for_a_while(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ABORT_FILE", tmp_path / "abort.json")
    assert server.last_abort() is None
    (tmp_path / "abort.json").write_text(json.dumps({"time": time.time(), "scan": "s", "used": 0.96, "total_gb": 23}))
    assert server.last_abort()["scan"] == "s"
    (tmp_path / "abort.json").write_text(json.dumps({"time": time.time() - server.ABORT_HOLD_S - 1, "scan": "s"}))
    assert server.last_abort() is None


def test_switch_frees_the_other_by_need(monkeypatch):
    mem = {"used": 0.2}
    monkeypatch.setattr(server, "machine_memory", lambda: (mem["used"], 20.0))
    need = server.SwitchNeed()
    # never seen: half the machine assumed; 4 GB in use + 10 > 17 is false, 8 + 10 is true
    assert not need.must_free_other("cycles", "small")
    mem["used"] = 0.4
    assert need.must_free_other("cycles", "small")
    # seen: loading it took 2 GB, so 8 GB in use leaves room
    need.begin("cycles", "small")
    mem["used"] = 0.5
    need.done("cycles", "small")
    assert need.need[("cycles", "small")] >= 2.0 - 1e-6
    mem["used"] = 0.4
    assert not need.must_free_other("cycles", "small")
    assert need.must_free_other("mitsuba", "small")   # per backend


def test_merge_stamp_changes_with_the_scene_files(tmp_path):
    scene = tmp_path / "s"
    scene.mkdir()
    assert server.merge_stamp(scene) is None   # no base.xml: nothing to merge
    (scene / "base.xml").write_text("<scene/>")
    a = server.merge_stamp(scene)
    assert a == server.merge_stamp(scene)
    (scene / "base.xml").write_text("<scene version='2'/>")
    assert server.merge_stamp(scene) != a
    stamps = server._MergeStamps(tmp_path / "cache" / "merge_checked.json")
    assert stamps.get("s") is None
    stamps.put("s", server.merge_stamp(scene))
    assert stamps.get("s") == server.merge_stamp(scene)
