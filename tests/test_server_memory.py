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
