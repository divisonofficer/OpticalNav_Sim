"""The server's session record: explicit commands only, versioned, long-polled, never persisted."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opticalnav_sim.session_state import SessionError, SessionRecord  # noqa: E402


def test_starts_empty():
    s = SessionRecord().get()
    assert s["scene"] is None and s["version"] == 0 and s["pose"] == {} and s["settings"] == {}


def test_open_set_close_and_versions():
    r = SessionRecord()
    a = r.apply({"cmd": "open", "scene": "blend_A", "variant": "base", "pose": {"x": 1.0}, "client": "viewer"})
    assert (a["scene"], a["variant"], a["pose"], a["version"], a["client"]) == ("blend_A", "base", {"x": 1.0}, 1, "viewer")
    b = r.apply({"cmd": "set", "pose": {"y": 2.0}, "settings": {"spp": 64}})
    assert b["pose"] == {"x": 1.0, "y": 2.0} and b["settings"] == {"spp": 64} and b["version"] == 2
    assert r.apply({"cmd": "set", "pose": {"y": 2.0}})["version"] == 2          # nothing changed: same version
    c = r.apply({"cmd": "close"})
    assert c["scene"] is None and c["pose"] == {} and c["version"] == 3


def test_a_scene_is_chosen_only_by_open():
    r = SessionRecord()
    with pytest.raises(SessionError):
        r.apply({"cmd": "set", "pose": {"x": 1}})                                # nothing open
    r.apply({"cmd": "open", "scene": "blend_A"})
    with pytest.raises(SessionError):
        r.apply({"cmd": "set", "scene": "blend_B"})                              # set never swaps the scene
    assert r.get()["scene"] == "blend_A"


@pytest.mark.parametrize("bad", [{"cmd": "x"}, {"cmd": "open"}, {"cmd": "open", "scene": " "},
                                 {"cmd": "open", "scene": "a", "pose": [1]}, {"cmd": "open", "scene": "a", "settings": {"k": "x" * 70000}},
                                 {"cmd": "open", "scene": "a", "pose": {"k": object()}}, "no"])
def test_refuses_bad_commands(bad):
    with pytest.raises(SessionError):
        SessionRecord().apply(bad)


def test_open_keeps_settings_unless_given():
    r = SessionRecord()
    r.apply({"cmd": "open", "scene": "a", "settings": {"spp": 128}})
    assert r.apply({"cmd": "open", "scene": "b"})["settings"] == {"spp": 128}
    assert r.apply({"cmd": "open", "scene": "b", "settings": {}})["settings"] == {}


def test_long_poll_wakes_on_a_change_and_times_out_without_one():
    r = SessionRecord()
    t0 = time.monotonic()
    assert r.get(since=0, wait=0.2)["version"] == 0 and time.monotonic() - t0 >= 0.19   # no change: the timeout
    out = {}
    th = threading.Thread(target=lambda: out.update(r.get(since=0, wait=5.0)))
    th.start()
    time.sleep(0.1)
    r.apply({"cmd": "open", "scene": "a"})
    th.join(2)
    assert out["version"] == 1 and out["scene"] == "a"


def test_get_returns_a_copy():
    r = SessionRecord()
    r.apply({"cmd": "open", "scene": "a", "pose": {"x": 1}})
    r.get()["pose"]["x"] = 99
    assert r.get()["pose"] == {"x": 1}


# --- over HTTP, on the server's real handler with a renderer that holds one scene (no GPU) ---
import json  # noqa: E402
import urllib.request  # noqa: E402
from http.server import ThreadingHTTPServer  # noqa: E402


class _Renderer:
    def __init__(self):
        self.resident = ["blend_B"]

    def served(self):
        return [((s, "base", "polar"), None, ()) for s in self.resident]


@pytest.fixture()
def http_server():
    from opticalnav_sim import server
    r = _Renderer()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(r))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    yield base, r
    srv.shutdown()


def _call(base, path, body=None):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_http_session_diverges_when_another_client_swaps_the_scene(http_server):
    base, renderer = http_server
    assert _call(base, "/v1/session")[1]["scene"] is None
    code, rec = _call(base, "/v1/session", {"cmd": "open", "scene": "blend_A", "client": "viewer"})
    assert code == 200 and rec["version"] == 1
    st = _call(base, "/v1/session")[1]
    assert st["scene"] == "blend_A" and st["resident"] == ["blend_B"] and st["diverged"] is True   # the server holds B
    renderer.resident = ["blend_A"]
    assert _call(base, "/v1/session")[1]["diverged"] is False
    assert _call(base, "/v1/session", {"cmd": "set", "scene": "blend_B"})[0] == 400                 # a set never swaps
    code, st = _call(base, "/v1/session?since=1&wait=0.2")                                          # nothing newer: the same record
    assert code == 200 and st["version"] == 1


# --- the viewer is a reader of the server's scene: it renders only what the server holds, unless the user says so ---

def _viewer(resident):
    from opticalnav_sim import MatterSim, gui
    from test_sim import FakeClient, _rows
    sim = MatterSim.Simulator()
    sim.setCameraResolution(64, 48)
    sim.initialize()
    sim._client = FakeClient(_rows([(0, 0), (0, 2), (2, 0)], [(0, 1), (0, 2)]))
    session = gui.Session(sim, {"scene": ["base"], "other": ["base"]}, pass_spp=16, target_spp=16)
    session.renderer = {"reachable": True, "resident": resident}
    return session, sim


def test_viewer_holds_back_when_server_has_another_scene():
    session, sim = _viewer([["other", "base", "polar"]])
    session.run("start", session.start, "scene", "v0", 0.0)   # the user chose it: the server may load it
    session.wait_idle(10)
    assert session.status()["diverged"] is False and session.allow_load
    assert sim._client.views and "resident_only" not in sim._client.views[-1]
    n = len(sim._client.views)
    session.allow_load = False                                # the server has it from now on (the watcher clears the permit)
    session.renderer = {"reachable": True, "resident": [["other", "base", "polar"]]}   # a script's request replaced it
    st = session.status()
    assert st["diverged"] is True
    session.run("goto", session.goto, 0.0, 2.0)               # moving does not take the GPU back
    time.sleep(0.4)
    assert len(sim._client.views) == n and session.status()["diverged"] is True
    # the one way back: the explicit command
    session.run("resume", session.resume)
    session.wait_idle(10)
    assert len(sim._client.views) > n and session.allow_load and session.status()["diverged"] is False


def test_viewer_never_loads_by_itself_and_sends_resident_only():
    session, sim = _viewer([["scene", "base", "polar"]])
    session.run("start", session.start, "scene", "v0", 0.0)
    session.wait_idle(10)
    session.allow_load = False    # as the watcher clears it once the server holds the scene
    session.run("goto", session.goto, 0.0, 2.0)
    session.wait_idle(10)
    assert sim._client.views[-1].get("resident_only") is True


def test_viewer_server_refusal_stops_passes_without_an_error():
    session, sim = _viewer([["scene", "base", "polar"]])
    session.run("start", session.start, "scene", "v0", 0.0)
    session.wait_idle(10)
    session.allow_load = False
    calls = []

    def refuse(views, dtype):
        calls.append(views)
        raise RuntimeError("render server 409 on /v1/render: scene 'scene' is not resident")
    sim._client.render = refuse
    session.run("goto", session.goto, 0.0, 2.0)
    deadline = time.time() + 5
    while not session.denied and time.time() < deadline:
        time.sleep(0.02)
    n = len(calls)
    time.sleep(0.3)
    st = session.status()
    assert session.denied == "scene" and st["diverged"] is True and not st["error"]
    assert len(calls) == n                                   # refused once, then no more passes


# --- the server's scene is the session's scene: a viewer follows it ---

def test_the_scene_the_server_loads_becomes_the_sessions():
    rec = SessionRecord()
    rec.note_loaded("blend_A")
    st = rec.get()
    assert st["scene"] == "blend_A" and st["client"] == "server" and st["version"] == 1 and st["pose"] == {}
    rec.apply({"cmd": "set", "pose": {"viewpoint": "v1"}, "client": "viewer"})
    v = rec.get()["version"]
    rec.note_loaded("blend_A")                          # the same scene again (bodies reload it): nothing changes
    assert rec.get()["version"] == v and rec.get()["pose"] == {"viewpoint": "v1"}
    rec.note_loaded("blend_B")                          # another client's render swapped it
    st = rec.get()
    assert st["scene"] == "blend_B" and st["pose"] == {} and st["client"] == "server" and st["version"] == v + 1


def test_http_record_follows_a_scene_load(http_server):
    base, renderer = http_server
    renderer.on_scene_loaded("blend_Z", None)           # make_handler wired the renderer's hook to the record
    st = _call(base, "/v1/session")[1]
    assert st["scene"] == "blend_Z" and st["client"] == "server"


def test_viewer_follows_the_servers_scene_without_asking_it_to_load():
    session, sim = _viewer([["other", "base", "polar"]])
    session.run("start", session.start, "scene", "v0", 0.0)
    session.wait_idle(10)
    session.allow_load = False
    session.server_session = {"scene": "other", "client": "server", "pose": {}}
    session._follow_loop()
    session.wait_idle(10)
    st = session.status()
    assert st["scene"] == "other" and not session.allow_load and st["diverged"] is False
    assert sim._client.views[-1]["scan"] == "other" and sim._client.views[-1].get("resident_only") is True


def test_viewer_follows_a_resident_scene_even_when_the_record_is_its_own():
    """The server holds another scene (loaded by a script, no record change): the view shows it, with no button to take back."""
    session, sim = _viewer([["scene", "base", "polar"]])
    session.run("start", session.start, "scene", "v0", 0.0)
    session.wait_idle(10)
    session.allow_load = False
    session.server_session = {"scene": "scene", "client": "viewer", "pose": {}}
    session.renderer = {"reachable": True, "resident": [["other", "base", "polar"]]}
    session._follow_loop()
    session.wait_idle(10)
    assert session.status()["scene"] == "other" and not session.allow_load
    assert sim._client.views[-1]["scan"] == "other" and sim._client.views[-1].get("resident_only") is True


def test_viewer_does_not_follow_its_own_record():
    session, sim = _viewer([["scene", "base", "polar"]])
    session.run("start", session.start, "scene", "v0", 0.0)
    session.wait_idle(10)
    session.server_session = {"scene": "other", "client": "viewer", "pose": {}}   # what this viewer last posted
    session._follow_loop()
    assert session.status()["scene"] == "scene"


def test_a_scene_loaded_with_a_robots_bodies_is_resident():
    """The render server's resident list names the scene a robot's bodies were loaded into (the viewer called it absent)."""
    from collections import OrderedDict
    from opticalnav_sim import server
    r = object.__new__(server.Renderer)
    plain, bodied = ("s", "base.xml", None, "rgb"), ("s", "base.xml", None, "rgb", (("robot", "m", "h"),))
    r.plans = {("s", "base", "polar"): (plain, ("passive",))}
    r.cache = OrderedDict({bodied: "resident-with-bodies"})
    assert [(k, res) for k, res, _ in r.served()] == [(("s", "base", "polar"), "resident-with-bodies")]
    r.cache = OrderedDict({plain: "plain", bodied: "with-bodies"})
    assert [res for _, res, _ in r.served()] == ["plain"]
    r.cache = OrderedDict()
    assert r.served() == []
