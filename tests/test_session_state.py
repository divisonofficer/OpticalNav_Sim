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
        self.meta = {"blend_A": {}, "blend_B": {}}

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


def test_no_render_of_a_viewer_ever_loads_a_scene():
    session, sim = _viewer([["scene", "base", "polar"]])
    session.run("start", session.start, "scene", "v0", 0.0)
    session.wait_idle(10)
    session.run("goto", session.goto, 0.0, 2.0)
    session.wait_idle(10)
    assert sim._client.views and all(v.get("resident_only") is True for v in sim._client.views)
    n = len(sim._client.views)
    session.renderer = {"reachable": True, "resident": [["other", "base", "polar"]]}   # a script's request replaced it
    assert session.status()["diverged"] is True
    session.run("goto", session.goto, 0.0, 0.0)               # moving does not take the GPU back
    time.sleep(0.4)
    assert len(sim._client.views) == n


def test_a_scene_is_opened_by_a_command_and_rendered_once_it_is_there():
    session, sim = _viewer([["other", "base", "polar"]])
    session._loads = lambda scene: scene not in session._held()
    session.run("start", session.start, "scene", "v0", 0.0)
    time.sleep(0.4)
    assert session.asked and not sim._client.views and session.status()["diverged"] is False
    session._outbox = None
    session._post_session("open")
    body = session._outbox
    assert body["cmd"] == "open" and body["load"]["scan"] == "scene" and json.dumps(body)       # the server loads it with this view
    session._post_session("set")                              # moved while it loads: still the command to open
    assert session._outbox["cmd"] == "open" and session._outbox["load"]["scan"] == "scene"
    with session.cv:                                          # as _watch_renderer when the server holds it
        session.renderer, session.asked = {"reachable": True, "resident": [["scene", "base", "polar"]]}, False
        session.cv.notify_all()
    session.wait_idle(10)
    assert sim._client.views and sim._client.views[-1].get("resident_only") is True


def test_a_viewer_shows_the_camera_and_settings_another_set():
    session, sim = _viewer([["scene", "base", "polar"]])
    session.run("start", session.start, "scene", "v0", 0.0)
    session.wait_idle(10)
    mine = session._session_state()
    theirs = {"scene": "scene", "client": "viewer-of-someone", "variant": "base", "pose": dict(mine["pose"], heading_deg=90.0),
              "settings": dict(mine["settings"], lights=0.5, rr_depth=3)}
    session._apply_record(theirs)
    session.wait_idle(10)
    assert sim.lights == 0.5 and sim.rr_depth == 3 and session.pose["heading_deg"] == 90.0
    now = session._session_state()
    assert now["settings"] == theirs["settings"]              # told back, the record sees nothing new: no echo
    gen = session.gen
    session._apply_record(dict(theirs, settings=now["settings"], pose=now["pose"]))
    session._apply_record({"scene": "scene", "client": session.SESSION_CLIENT, "pose": {}, "settings": {"lights": 1.0}})   # its own words
    assert session.gen == gen and sim.lights == 0.5


def test_viewer_server_refusal_stops_passes_without_an_error():
    session, sim = _viewer([["scene", "base", "polar"]])
    session.run("start", session.start, "scene", "v0", 0.0)
    session.wait_idle(10)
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
    session.server_session = {"scene": "other", "client": "server", "pose": {}}
    session._follow_loop()
    session.wait_idle(10)
    st = session.status()
    assert st["scene"] == "other" and st["diverged"] is False
    assert sim._client.views[-1]["scan"] == "other" and sim._client.views[-1].get("resident_only") is True


def test_viewer_follows_a_resident_scene_even_when_the_record_is_its_own():
    """The server holds another scene (loaded by a script, no record change): the view shows it, with no button to take back."""
    session, sim = _viewer([["scene", "base", "polar"]])
    session.run("start", session.start, "scene", "v0", 0.0)
    session.wait_idle(10)
    session.server_session = {"scene": "scene", "client": "viewer", "pose": {}}
    session.renderer = {"reachable": True, "resident": [["other", "base", "polar"]]}
    session._follow_loop()
    session.wait_idle(10)
    assert session.status()["scene"] == "other"
    assert sim._client.views[-1]["scan"] == "other" and sim._client.views[-1].get("resident_only") is True


def test_viewer_does_not_follow_its_own_record():
    session, sim = _viewer([["scene", "base", "polar"]])
    session.run("start", session.start, "scene", "v0", 0.0)
    session.wait_idle(10)
    session.server_session = {"scene": "other", "client": session.SESSION_CLIENT, "pose": {}}   # what this viewer last posted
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


def test_viewer_follows_a_scene_added_since_it_started():
    session, sim = _viewer([["scene", "base", "polar"]])
    session.run("start", session.start, "scene", "v0", 0.0)
    session.wait_idle(10)
    other = session.scans.pop("other")                  # not in the list this viewer was started with
    session._session_client = lambda timeout: type("C", (), {"info": staticmethod(lambda: {"scans": {"other": other}})})()
    session.renderer = {"reachable": True, "resident": [["other", "base", "polar"]]}
    session._follow_loop()
    session.wait_idle(10)
    assert session.status()["scene"] == "other"


def test_a_scene_asked_for_is_given_up_when_the_server_moves_on():
    session, _ = _viewer([["scene", "base", "polar"]])
    up = lambda *held: {"reachable": True, "resident": [[h, "base", "polar"] for h in held]}   # noqa: E731
    session.renderer = up("old")
    session.start("scene", "v0", 0.0)
    assert session._keep_say(up("old"), up("old")) and session._keep_say(up(), up("old"))   # its own swap under way
    assert not session._keep_say(up("theirs"), up("old"))                                   # another client's scene
    assert not session._keep_say({"reachable": False}, up("old")) and not session._keep_say(up(), {"reachable": False})   # restarted


def test_http_open_with_a_load_has_the_server_load_the_scene(http_server):
    base, renderer = http_server
    got = []
    renderer.render_views = lambda views, dtype: got.append(views)
    load = {"scan": "blend_A", "variant": "base", "resident_only": True}
    assert _call(base, "/v1/session", {"cmd": "set", "scene": "blend_A", "load": load})[0] == 400
    assert _call(base, "/v1/session", {"cmd": "open", "scene": "blend_B", "load": load})[0] == 400      # another scene's view
    assert _call(base, "/v1/session", {"cmd": "open", "scene": "blend_A", "load": load, "client": "v"})[0] == 200
    for _ in range(50):
        if got:
            break
        time.sleep(0.02)
    assert got == [[{"scan": "blend_A", "variant": "base"}]]

    def fail(views, dtype):
        raise ValueError("no such file")
    renderer.render_views = fail
    _call(base, "/v1/session", {"cmd": "open", "scene": "blend_A", "load": load, "client": "v"})
    v = _call(base, "/v1/session?since=1&wait=3")[1]
    assert "no such file" in v["load_error"]


def test_a_followed_scene_is_not_loaded_again_for_a_robot_not_there():
    session, sim = _viewer([["other", "base", "polar"]])
    session.robot = type("R", (), {"scene": None, "running": False, "bodies": lambda s, scene: [], "loaded": lambda s: None,
                                   "parked_bodies": lambda s, scene: [{"id": "robot", "model": "m", "links": {}}], "polar_policy": "off"})()
    session.start("other", "v0", 0.0, follow=True)
    assert "bodies" not in session.view
    session.start("other", "v0", 0.0)          # opened here: ready for a robot
    assert session.view["bodies"]
