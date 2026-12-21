"""The server's GPU memory switches: BVH compaction written into the scene text, cached buffers given back once a request grew."""
from opticalnav_sim import server


def test_compact_accel_is_a_scene_property(monkeypatch):
    monkeypatch.setattr(server, "COMPACT_ACCEL", True)
    text = '<scene version="3.0.0"><shape type="ply"/></scene>'
    out = server.compact_accel(text)
    assert out == '<scene version="3.0.0"><boolean name="compact_acceleration_structures" value="true"/><shape type="ply"/></scene>'
    assert server.compact_accel(out) == out   # a scene naming its own setting keeps it


def test_compact_accel_off(monkeypatch):
    monkeypatch.setattr(server, "COMPACT_ACCEL", False)
    text = '<scene version="3.0.0"></scene>'
    assert server.compact_accel(text) == text


def test_on_by_default():
    assert server.COMPACT_ACCEL and server.GIVE_BACK


class _Frozen:
    def __init__(self, n):
        self.n_recordings = n


class _Resident:
    def __init__(self, n):
        self.frozen = {"a": _Frozen(n)}
        self.lidar = {}


def test_recordings_count_loads_and_new_recordings():
    r = object.__new__(server.Renderer)
    r.cache = {"x": _Resident(1)}
    before = r._recordings()
    assert r._recordings() == before
    r.cache["x"].frozen["a"].n_recordings = 2
    assert r._recordings() != before
    after = r._recordings()
    r.cache["y"] = _Resident(0)
    assert r._recordings() != after
