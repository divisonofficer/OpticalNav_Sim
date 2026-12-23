"""Checks that need no GPU. Run: python -m pytest tests -q   (or python tests/test_sim.py)

The pose-parity test reads the dataset reference frames stored in a scene pack
($OPTICALNAV_PACK, default packs/opticalnav-v0.2) and is skipped when none exists.
"""
from __future__ import annotations

import json
import math
import re
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opticalnav_sim import MatterSim, frames, server  # noqa: E402
from opticalnav_sim.client import RenderClient  # noqa: E402
from opticalnav_sim.navgraph import NavGraph  # noqa: E402

PACK = Path(os.environ.get("OPTICALNAV_PACK", Path(__file__).resolve().parents[1] / "packs" / "opticalnav-v0.2"))
MOUNT = {"xyz_m": [0.0, 1.5, 0.1], "rpy_deg": [0.0, 0.0, 0.0]}


def _rows(points, edges, z=1.5):
    n = len(points)
    adj = [[False] * n for _ in range(n)]
    for a, b in edges:
        adj[a][b] = adj[b][a] = True
    return [{"image_id": f"v{i}", "pose": [1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z, 0, 0, 0, 1],
             "included": True, "unobstructed": adj[i], "height": z} for i, (x, y) in enumerate(points)]


def test_pose_parity_with_dataset_manifests():
    """Viewpoint + heading in the R2R frame must reproduce the dataset camera matrices of the pack's reference frames."""
    scenes = sorted(PACK.glob("scenes/*/scene.json")) if PACK.is_dir() else []
    checked = 0
    for meta_path in scenes:
        meta = json.loads(meta_path.read_text())
        if not meta.get("reference_views"):
            continue
        graph = NavGraph.load(PACK / "connectivity", meta["scan"])
        for ref in meta["reference_views"]:
            manifest = json.loads((meta_path.parent / ref["path"] / "manifest.json").read_text())
            spec = manifest["camera_specs"][0]
            loc = graph.viewpoint(graph.index(ref["node_id"]))
            heading = frames.heading_from_yaw(math.radians(int(ref["heading_id"].split("_")[1])))
            got = frames.camera_at_viewpoint(loc.x, loc.y, heading, 0.0, spec["extras"]["robot_mount"])
            want = frames.legacy_flat_to_matrix(spec["camera_to_world"])
            assert np.abs(got - want).max() < 1e-9, (meta["scan"], ref, np.abs(got - want).max())
            checked += 1
    if not checked:
        print("skip: no pack with reference views")
        return
    print(f"pose parity: {checked} dataset reference views reproduced from connectivity + heading")


def test_frames_mattersim_conventions():
    # heading 0 looks along +y of the R2R frame and image-right is +x (MatterSim: positive heading turns right)
    c2w = frames.camera_at_position([0.0, 0.0, 1.5], 0.0, 0.0, MOUNT)
    forward_dataset = -c2w[:3, 2]
    assert abs(forward_dataset[0]) < 1e-12 and forward_dataset[2] < 0  # dataset y decreases == R2R y increases
    assert c2w[0, 0] > 0.99  # image right = +x
    right = frames.camera_at_position([0.0, 0.0, 1.5], math.pi / 2, 0.0, MOUNT)
    assert -right[0, 2] > 0.98  # heading +90 deg (turn right) faces +x
    up = frames.camera_at_position([0.0, 0.0, 1.5], 0.0, 0.3, MOUNT)
    assert -up[1, 2] > -c2w[1, 2]  # positive elevation looks up
    assert abs(frames.yaw_from_heading(frames.heading_from_yaw(1.234)) - 1.234) < 1e-12


def test_navigable_matches_mattersim_rules():
    # v0 at origin; v1 ahead (+y), v2 to the right (+x), v3 behind (-y)
    g = NavGraph.from_connectivity("s", _rows([(0, 0), (0, 2), (2, 0), (0, -2)], [(0, 1), (0, 2), (0, 3)]))
    hfov = 0.8 * 640 / 480
    cands = g.navigable(0, 0.0, 0.0, hfov, restricted=True)
    assert [c.viewpointId for c in cands] == ["v0", "v1"]
    allc = g.navigable(0, 0.0, 0.0, hfov, restricted=False)
    assert [c.viewpointId for c in allc] == ["v0", "v1", "v2", "v3"]
    assert math.isclose(allc[2].rel_heading, math.pi / 2)  # right of the camera is positive
    assert math.isclose(allc[1].rel_distance, 2.0)
    assert g.shortest_path("v1", "v2") == ["v1", "v0", "v2"]


def test_flash_matrix_matches_production_staging():
    # production stages the flash for an identity camera; these are the matrices it wrote into the XML
    light = server.flash_matrix(np.eye(4), [0.12, 0.08], 0.2)
    polarizer = server.flash_matrix(np.eye(4), [0.12, 0.08], 0.21, 0.0)
    want = np.array([[0.06, 0, 0, 0], [0, 0.04, 0, 0], [0, 0, -1, 0.2], [0, 0, 0, 1]])
    assert np.abs(light - want).max() < 1e-7
    assert abs(polarizer[2, 3] - 0.21) < 1e-12
    rolled = server.flash_matrix(np.eye(4), [0.12, 0.08], 0.2, 90.0)
    assert np.abs(rolled[:3, 0] - [0, 0.06, 0]).max() < 1e-9  # roll turns image-right into up


class FakeClient:
    def __init__(self, rows):
        self.rows, self.views, self.last_render_seconds = rows, [], 0.0

    def connectivity(self, scan):
        return self.rows

    def meta(self, scan):
        return {"camera": {"mount": MOUNT}}

    def render(self, views, dtype):
        self.views.extend(views)
        out = []
        for v in views:
            rgb = np.zeros((v["height"], v["width"], 3), np.uint8)
            rgb[..., 0] = 255  # pure red in RGB
            s = np.zeros((v["height"], v["width"], 3), np.float16)
            out.append({"radiance": s + 1} if v.get("mode") == "rgb" else {"rgb": rgb, "s0": s, "s1": s, "s2": s, "s3": s})
        return out

    def close(self):
        pass


def test_simulator_discretized_actions_follow_mattersim():
    sim = MatterSim.Simulator()
    sim.setDiscretizedViewingAngles(True)
    sim.setCameraResolution(64, 48)
    sim.initialize()
    sim._client = FakeClient(_rows([(0, 0), (0, 2), (2, 0)], [(0, 1), (0, 2)]))
    sim.newEpisode(["scene"], ["v0"], [0.1], [0.0])
    st = sim.getState()[0]
    assert st.heading == 0.0 and st.viewIndex == 12 and st.rgb.shape == (48, 64, 3)
    assert st.radiance is st.stokes["s0"] and sim._client.views[-1]["mode"] == "polar"
    assert st.rgb[0, 0].tolist() == [0, 0, 255]  # BGR like MatterSim
    assert [c.viewpointId for c in st.navigableLocations] == ["v0", "v1"]
    sim.makeAction([0], [5.0], [0.0])  # any positive heading = one 30 degree right turn
    st = sim.getState()[0]
    assert math.isclose(st.heading, math.pi / 6) and st.viewIndex == 13 and st.step == 1
    sim.makeAction([0], [0.0], [1.0])
    assert sim.getState()[0].viewIndex == 25
    for _ in range(2):
        sim.makeAction([0], [1.0], [0.0])
    sim.makeAction([0], [0.0], [-1.0])
    st = sim.getState()[0]
    assert math.isclose(st.heading, math.pi / 2) and st.navigableLocations[1].viewpointId == "v2"
    sim.makeAction([1], [0.0], [0.0])
    assert sim.getState()[0].location.viewpointId == "v2"
    try:
        sim.makeAction([5], [0.0], [0.0])
        raise AssertionError("invalid index accepted")
    except ValueError:
        pass
    # the camera sent to the renderer is the dataset rig camera at that viewpoint and heading
    view = sim._client.views[-1]
    want = frames.camera_at_viewpoint(2.0, 0.0, math.pi / 2, 0.0, MOUNT)
    assert np.abs(np.asarray(view["camera_to_world"]) - want).max() < 1e-12
    assert view["variant"] == "base"
    sim.newEpisode(["scene__active_polar"], ["v0"], [0.0], [0.0])
    assert sim._client.views[-1]["variant"] == "active_polar"
    sim.teleport(["scene"], [[0.3, 0.1, 1.2]], [0.0], [0.0])
    st = sim.getState()[0]
    assert st.location.viewpointId == "v0" and abs(st.camera_to_world[1, 3] - 1.2) < 1e-12


def test_pipelined_executor_overlaps_neighbours():
    ex = server.MainThreadExecutor()
    ex.main = -1  # run_forever runs on a helper thread here
    log = []

    def start(name, fail=False):
        log.append(f"start {name}")
        if fail:
            raise RuntimeError(name)

        def finish():
            log.append(f"finish {name}")
            return name.upper()
        return finish

    futures = [ex.submit_pipelined(start, "a"), ex.submit_pipelined(start, "b"),
               ex.submit_pipelined(start, "bad", True), ex.submit(lambda: log.append("plain") or "p")]
    worker = threading.Thread(target=ex.run_forever)
    worker.start()
    assert [f.result(timeout=5) for f in futures[:2]] == ["A", "B"] and futures[3].result(timeout=5) == "p"
    try:
        futures[2].result(timeout=5)
        raise AssertionError("failed start not reported")
    except RuntimeError as exc:
        assert str(exc) == "bad"
    ex.jobs.put((None, (), None, False))
    worker.join(timeout=5)
    # b is queued on the GPU before a is read back; a plain job completes the job in flight first
    assert log.index("start b") < log.index("finish a") and log.index("finish b") < log.index("plain")


def test_extra_shapes_finds_added_mirrors_only():
    head = '<scene version="3.0.0">\n  <integrator type="path" />\n  <sensor type="perspective">\n    <float name="fov" value="{fov}" />\n  </sensor>\n'
    wall = '  <shape type="obj" id="wall">\n    <string name="filename" value="w.obj" />\n  </shape>\n'
    mirror = ('  <!--opticalnav-obj:{"id":"mirror_auto_001"}-->\n  <bsdf type="conductor" id="mirror_bsdf" />\n'
              '  <shape type="cube" id="mirror_auto_001">\n    <ref id="mirror_bsdf" />\n  </shape>\n')
    flash = '  <shape type="rectangle" id="camera_assist_light">\n    <bsdf type="null" />\n  </shape>\n'
    base = head.format(fov=60) + wall + "</scene>"
    perturbed = head.format(fov=90) + wall + mirror + "</scene>"
    active = head.format(fov=90) + wall + mirror + flash + "</scene>"
    assert server.extra_shapes(perturbed, base) == ("mirror_auto_001",)  # the sensor differs: ignored
    assert server.extra_shapes(active, perturbed) == ()  # assist shapes are not scene content
    assert server.extra_shapes(active, base) == ("mirror_auto_001",)
    assert server.extra_shapes(perturbed, base.replace("w.obj", "v.obj")) is None  # anything else differs


class FakeRenderer:
    pack = Path(".")
    variant, has_nocaustics, freeze, cache, envmaps, has_rgb2nir = "fake", False, False, {}, {}, False
    variant_of = {"polar": "fake", "rgb": "fake_rgb"}
    meta = {"scene": {"variants": {"base": {}}}}

    def variants(self, scan):
        return ["base"]

    def served(self):
        return []

    def render_views(self, views, dtype):
        out = []
        for view in views:
            if view["scan"] != "scene":
                raise ValueError("unknown scan")
            h, w = view["height"], view["width"]
            keys = ("radiance",) if view.get("mode") == "rgb" else ("s0", "s1", "s2", "s3")
            out.append({"rgb": np.full((h, w, 3), 7, np.uint8), **{k: np.full((h, w, 3), 0.5, dtype) for k in keys}})
        return out, {"render_s": 0.01, "denoise_s": 0.0, "post_s": 0.0, "views": len(views)}


def test_http_roundtrip():
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(FakeRenderer()))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        client = RenderClient(f"http://127.0.0.1:{httpd.server_address[1]}")
        assert client.info()["mitsuba_variant"] == "fake"
        view = {"scan": "scene", "variant": "base", "camera_to_world": np.eye(4), "width": 8, "height": 6,
                "hfov_deg": 90.0, "spp": 4, "seed": 0}
        out = client.render([view, view], "float32")
        assert len(out) == 2 and out[1]["s2"].dtype == np.float32 and out[0]["rgb"].shape == (6, 8, 3)
        assert client.last_timing["render_s"] > 0
        rgb_out = client.render([dict(view, mode="rgb")])
        assert set(rgb_out[0]) == {"rgb", "radiance"}
        try:
            client.render([dict(view, scan="nope")])
            raise AssertionError("bad scan accepted")
        except RuntimeError as exc:
            assert "400" in str(exc)
    finally:
        httpd.shutdown()
    secured = server.ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(FakeRenderer(), token="s3cret"))
    threading.Thread(target=secured.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{secured.server_address[1]}"
        try:
            RenderClient(url, token="wrong").info()
            raise AssertionError("wrong token accepted")
        except RuntimeError as exc:
            assert "401" in str(exc)
        assert RenderClient(url, token="s3cret").info()["mitsuba_variant"] == "fake"
    finally:
        secured.shutdown()


def test_gui_draws_the_robot_and_rides_with_it():
    """A robot attached to the viewer's session: its links are bodies of the editor's view, a move of it renders the
    view again, the camera can ride with it, and it stays behind when another scene opens."""
    from opticalnav_sim import gui

    class Robot:
        scene, running, pose_seq, view_source, viewers, gone, seen = "scene", True, 0, None, None, 0, 0
        at = (1.0, 2.0, 0.0, 0.0)          # x, y, z, yaw: facing +x
        links = [{"id": "robot", "model": "ranger", "links": {"base_link": np.eye(4)}}]

        def bodies(self, scene):
            return list(self.links) if scene == self.scene and self.running else []

        def pose2d(self):
            return self.at if self.running else None

        def despawn(self):
            self.running, self.gone = False, self.gone + 1

        def loaded(self):
            self.seen += 1

    sim = MatterSim.Simulator()
    sim.setCameraResolution(64, 48)
    sim.initialize()
    sim._client = FakeClient(_rows([(0, 0), (0, 2), (2, 0)], [(0, 1), (0, 2)]))
    session = gui.Session(sim, {"scene": ["base"], "other": ["base"]}, pass_spp=16, target_spp=16)
    robot = Robot()
    session.attach_robot(robot)
    assert robot.view_source() is None
    session.run("start", session.start, "scene", "v0", 0.0)
    session.wait_idle(10)
    assert sim._client.views[-1]["bodies"] == robot.links and robot.view_source()["scan"] == "scene" and robot.seen
    n = len(sim._client.views)
    robot.at, robot.pose_seq = (2.0, 2.0, 0.0, 0.0), robot.pose_seq + 1            # it drove a metre: the view is rendered again
    deadline = time.time() + 5
    while len(sim._client.views) == n and time.time() < deadline:
        time.sleep(0.02)
    assert len(sim._client.views) > n
    # riding: behind (-x of a robot facing +x) and above it, looking where it looks (heading 90 degrees: along +x)
    st = session.run("robot", session.set_follow, True)
    back, _, above, _, elevation = gui.Session.FOLLOW
    assert np.allclose(st["position"], [2.0 + back, 2.0], atol=1e-3) and abs(st["heading_deg"] - 90.0) < 1e-6
    assert abs(session.free_pose()[2] - above) < 1e-6 and abs(st["elevation_deg"] - math.degrees(elevation)) < 0.01
    robot.at, robot.pose_seq = (2.0, 3.0, 0.0, math.pi / 2), robot.pose_seq + 1    # it turned to +y and moved: the camera too
    deadline = time.time() + 5
    while abs(session.status()["heading_deg"]) > 1e-6 and time.time() < deadline:
        time.sleep(0.02)
    st = session.status()
    assert np.allclose(st["position"], [2.0, 3.0 + back], atol=1e-3) and abs(st["heading_deg"]) < 1e-6
    session.run("fly", session.fly, 0.0, 1.0)                                      # flown a metre to the right: rides from there
    assert np.allclose(session.follow[:3], [back, -1.0, above], atol=1e-6)
    # polarization off: the view is the server's rgb mode, its radiance shown as unpolarized Stokes images
    with pytest.raises(ValueError):
        session.configure({"polarization": False})                                # this server has no rgb mode
    session.modes = ["polar", "rgb"]
    session.run("configure", session.configure, {"polarization": False})
    assert session.view["mode"] == "rgb" and session.status()["polarization"] is False
    st = session.wait_idle(10)
    frame = session._frame(st["frame_id"])
    assert sim._client.views[-1]["mode"] == "rgb" and not frame["s1"].any() and frame["s0"].shape == (48, 64, 3)
    assert session.image(st["frame_id"], "rgb.dolp", 0.2)[:2] == b"\xff\xd8"
    session.run("configure", session.configure, {"polarization": True})
    assert session.view["mode"] == "polar"
    # the editor's own view switched off: a move changes the camera, nothing is rendered; switched on, the view as it is now
    session.wait_idle(10)
    n = len(sim._client.views)
    session.run("configure", session.configure, {"editor_render": False})
    st = session.run("fly", session.fly, 0.5)
    time.sleep(0.3)
    assert len(sim._client.views) == n and st["editor_render"] is False and not st["stale"] and not st["server"]["busy"]
    session.run("configure", session.configure, {"editor_render": True})
    st = session.wait_idle(10)
    assert len(sim._client.views) > n and st["editor_render"] and np.allclose(sim._client.views[-1]["camera_to_world"], session.view["camera_to_world"])
    # the robot's sensors a connected page shows are the ones rendered; when every page has gone, a move of the robot
    # no longer renders the editor's view (the next page finds it moved)
    assert session.viewed_sensors() == set() and robot.viewers() == set()
    page = {"panes": {"a": "rgb.img"}, "scale": 0.2, "ev": {}, "dirty": False, "sensors": {"hdr"}}
    session.subs[1], session.pages_seen = page, True
    assert robot.viewers() == {"hdr"}
    del session.subs[1]
    assert robot.viewers() == set()
    n = len(sim._client.views)
    robot.at, robot.pose_seq = (2.0, 3.5, 0.0, math.pi / 2), robot.pose_seq + 1
    time.sleep(0.4)
    assert len(sim._client.views) == n                                             # nobody watches: not rendered
    session.subs[1] = page                                                         # a page again: the view follows the robot
    deadline = time.time() + 5
    while len(sim._client.views) == n and time.time() < deadline:
        time.sleep(0.02)
    assert len(sim._client.views) > n
    session.wait_idle(10)
    sim.renderer = "raster"                                                        # the raster previews draw the robot too
    session.run("moved", session._moved)
    assert session.view.get("bodies")
    sim.renderer = "cycles"                                                        # Cycles draws none
    session.run("moved", session._moved)
    assert "bodies" not in session.view
    sim.renderer = "solid"                                                         # the Solid preview's filter rides in its view
    session.configure({"solid_filter": "movable"})
    session.run("moved", session._moved)
    assert session.view["renderer"] == "solid" and session.view["solid_filter"] == "movable"
    session.configure({"solid_filter": None})
    session.run("moved", session._moved)
    assert "solid_filter" not in session.view
    with pytest.raises(ValueError):
        sim.setSolidFilter("shiny")
    sim.renderer = "path"
    session.run("start", session.start, "other", "v0", 0.0)                        # another scene: the robot stays behind
    assert robot.gone == 1 and session.follow is None and "bodies" not in session.view


def test_gui_session_and_routes():
    from urllib.request import Request, urlopen

    from opticalnav_sim import gui

    sim = MatterSim.Simulator()
    sim.setCameraResolution(64, 48)
    sim.initialize()
    sim._client = FakeClient(_rows([(0, 0), (0, 2), (2, 0)], [(0, 1), (0, 2)]))
    session = gui.Session(sim, {"scene": ["base", "perturbed"]}, pass_spp=16, target_spp=48)
    session.run("start", session.start, "scene", "v0", 0.0)
    st = session.wait_idle(10)  # inputs return at once; the render loop accumulates to the target by itself
    assert st["done"] and st["frame_spp"] == 48 and st["passes"] == 3
    assert [c["viewpoint"] for c in st["candidates"]] == ["v1"]
    views = sim._client.views
    assert [v["seed"] for v in views] == [0, 1, 2] and {v["spp"] for v in views} == {16}  # one recording, new seeds
    assert views[0]["preview"] is False

    st = session.run("forward", session.act, "forward")
    assert st["viewpoint"] == "v1" and st["step"] == 1 and st["trail"] == [[0.0, 0.0], [0.0, 2.0]]
    assert st["stale"]  # the new camera has no frame yet; the last one stays readable
    st = session.wait_idle(10)
    assert not st["stale"] and st["passes"] == 3 and sim._client.views[-3]["seed"] == 0  # a move starts over
    session.configure({"auto": False})
    session.run("turn", session.act, "turn", 6)  # 6 x 15 degrees
    st = session.wait_frame(st["frame_id"], 10)
    assert abs(st["heading_deg"] - 90.0) < 1e-6 and st["passes"] == 1 and st["done"]  # no accumulation when off
    session.configure({"auto": True})
    session.run("configure", session.configure, {"variant": "perturbed"})
    st = session.wait_idle(10)
    assert sim._client.views[-1]["variant"] == "perturbed" and st["frame_variant"] == "perturbed"
    session.run("goto", session.goto, 1.9, 0.1)
    st = session.wait_idle(10)
    assert st["viewpoint"] == "v2" and st["step"] == 0
    for ch in gui.CHANNELS:
        assert session.image(st["frame_id"], ch, 0.2)[:2] == b"\xff\xd8"  # JPEG
    assert session.probe(st["frame_id"], 999, -5)["x"] == 63
    # exposure: a page's EV offset darkens the pane it is sent; a refit fits the tone to the frame on screen
    frame = dict(session._frame(st["frame_id"]))
    dark, plain = session._tonemapped(frame, "rgb", -2.0), session._tonemapped(frame, "rgb", 0.0)
    assert dark.mean() <= plain.mean() and session.image(st["frame_id"], "rgb", 0.2, {"rgb": -2.0})[:2] == b"\xff\xd8"
    for pol in ("r", "g", "b"):  # one channel's own Stokes vector: the same as a mono derivation of it
        k = "rgb".index(pol)
        want = gui.stokes.derived_mono(frame["s0"][..., k], frame["s1"][..., k], frame["s2"][..., k])
        assert np.array_equal(session._polarization(frame, pol)["dolp"], want["dolp"])
        for view in gui.PANE_VIEWS:  # every band x view pane
            assert session.image(st["frame_id"], f"{pol}.{view}", 0.2)[:2] == b"\xff\xd8"
    probe = session.probe(st["frame_id"], 3, 3, "g")
    assert probe["dolp"] == float(session._polarization(frame, "g")["dolp"][3, 3]) and probe["s0"] == float(frame["s0"][3, 3, 1])
    assert gui.pane_channel("nir_aolp") == ("nir", "aolp") and gui.pane_channel("rgb.img") == ("rgb", "img")
    assert [gui.pane_byte(p) for p in ("a", "b", "s0", "s7", "s250", "x")] == [0, 1, 3, 10, None, None]  # 2: the depth grid
    session.configure({"refit_tone": True})
    assert session.tones[(frame["scan"], frame["variant"])] == gui.tonemap.global_params([frame["s0"]])

    httpd = gui.ThreadingHTTPServer(("127.0.0.1", 0), gui.make_handler(session))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        assert b"OpticalNav Sim Viewer" in urlopen(base + "/").read()
        post = Request(base + "/api/action", data=json.dumps({"op": "pitch", "value": 1}).encode(),
                       headers={"Content-Type": "application/json"})
        st = json.loads(urlopen(post).read())
        assert abs(st["elevation_deg"] - 10.0) < 1e-6
        polled = json.loads(urlopen(f"{base}/api/state?after={st['version']}&wait=5").read())  # long poll
        assert polled["version"] > st["version"]
        st = session.wait_idle(10)
        assert urlopen(f"{base}/api/frame/{st['frame_id']}/aolp.jpg").read()[:2] == b"\xff\xd8"
        assert len(json.loads(urlopen(base + "/api/graph?scene=scene").read())["x"]) == 3
        try:
            urlopen(Request(base + "/api/action", data=b'{"op": "move", "value": 7}'))
            raise AssertionError("invalid candidate accepted")
        except Exception as exc:  # urllib raises HTTPError for 400
            assert "400" in str(exc)
    finally:
        httpd.shutdown()

    # free viewpoint: WASD-style moves leave the graph; G snaps back to the nearest viewpoint
    import math as _m
    h = sim.getState()[0].heading
    x0, y0, z0 = session.free_pose()
    fst = session.run("fly", session.act, "fly", {"forward": 0.5, "up": 10.0})
    assert fst["free"] and abs(fst["position"][0] - (x0 + 0.5 * _m.sin(h))) < 1e-3 \
        and abs(fst["position"][1] - (y0 + 0.5 * _m.cos(h))) < 1e-3 and fst["height_m"] == 3.0  # height is clamped
    session.run("fly", session.act, "fly", {"yaw_deg": 90.0, "right": 0.25})
    h2 = sim.getState()[0].heading
    assert abs((h2 - h - _m.pi / 2 + _m.pi) % (2 * _m.pi) - _m.pi) < 1e-9
    session.wait_idle(10)
    assert abs(np.asarray(sim._client.views[-1]["camera_to_world"])[1, 3] - 3.0) < 1e-12  # rendered at that height
    back = session.run("free_off", session.act, "free_off")
    assert not back["free"] and back["viewpoint"] in ("v0", "v1", "v2")
    st = session.wait_idle(10)

    # a slow render (e.g. a freeze recording) holds up neither inputs nor /api/state
    import time as _time

    slow_client = sim._client
    real_render = slow_client.render

    def slow_render(views, dtype):
        _time.sleep(0.8)
        return real_render(views, dtype)

    slow_client.render = slow_render
    t0 = _time.perf_counter()
    session.run("turn", session.act, "turn", 1)
    busy = session.status()
    assert _time.perf_counter() - t0 < 0.1 and busy["server"]["busy"] and busy["stale"]
    assert busy["frame_id"] == st["frame_id"]  # the last finished frame stays readable meanwhile
    assert session.image(busy["frame_id"], "rgb", 0.2)[:2] == b"\xff\xd8"
    # inputs that arrive mid-render win: the loop renders the newest camera, not every one in between
    for _ in range(3):
        session.run("turn", session.act, "turn", 1)
    slow_client.render = real_render
    done = session.wait_idle(20)
    assert not done["server"]["busy"] and abs(done["heading_deg"] - (_m.degrees(h2) + 60.0) % 360) < 1e-6

    locked = gui.ThreadingHTTPServer(("127.0.0.1", 0), gui.make_handler(session, token="s3cret"))
    threading.Thread(target=locked.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{locked.server_address[1]}"
        for path in ("/", "/api/state", f"/api/state?token=wrong"):
            try:
                urlopen(base + path)
                raise AssertionError(f"{path} served without the token")
            except Exception as exc:
                assert "401" in str(exc)
        assert json.loads(urlopen(Request(base + "/api/state", headers={"Authorization": "Bearer s3cret"})).read())["started"]
        assert json.loads(urlopen(Request(base + "/api/state", headers={"Cookie": "opticalnav_gui=s3cret"})).read())["started"]
        # /?token= sets the cookie and redirects to / (urllib follows the redirect but keeps no cookies)
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", locked.server_address[1])
        conn.request("GET", "/?token=s3cret")
        resp = conn.getresponse()
        assert resp.status == 303 and "opticalnav_gui=s3cret" in resp.getheader("Set-Cookie") and resp.getheader("Location") == "/"
        conn.close()
    finally:
        locked.shutdown()


def test_episode_replay_bundle(tmp_path=None):
    import tempfile

    from opticalnav_sim import episodes, tonemap
    from opticalnav_sim.bundle import BundleWriter

    raw = {"episode_id": "scene_val_unseen_000001", "scene_id": "scene", "split": "val_unseen",
           "path_nodes": ["v0", "v0", "v1", "v1"], "path_headings": ["h_000", "h_015", "h_015", "h_015"],
           "actions": ["turn_right", "move_forward", "move_forward", "stop"], "timesteps": []}
    ep = episodes.parse(raw)
    assert [s.frame_key for s in ep.steps][1] == ("v0", "h_015") and ep.unique_frames() == [
        ("v0", "h_000"), ("v0", "h_015"), ("v1", "h_015")]
    legacy = episodes.parse({"episode_id": "e", "scene_id": "scene", "path_nodes": ["v0", "v1"], "actions": ["a", "b", "c"],
                             "timesteps": [{"action": a, "extras": {"node_id": n, "heading_id": h}}
                                           for a, n, h in (("a", "v0", "h_000"), ("b", "v0", "h_030"), ("c", "v1", "h_030"))]})
    assert [s.frame_key for s in legacy.steps] == [("v0", "h_000"), ("v0", "h_030"), ("v1", "h_030")]
    # camera and flat layout round-trip the export's convention
    c2w = episodes.camera_to_world((1.0, -2.0), 15.0, MOUNT)
    assert np.abs(frames.legacy_flat_to_matrix(episodes.flat(c2w)) - c2w).max() == 0.0
    assert abs(episodes.base_pose((1.0, -2.0), 15.0, MOUNT)[1, 3] - 1.5) < 1e-12

    # one exposure for every frame: a bright frame does not darken the next one
    dim = np.full((8, 8, 3), 0.1, np.float32)
    bright = dim.copy(); bright[:2] = 50.0
    tone = tonemap.Tone("fixed", exposure=5.0, white=4.0)
    assert tone(dim)[4, 4, 0] == tone(bright)[4, 4, 0]
    auto = tonemap.Tone("auto")
    assert auto(dim)[4, 4, 0] != auto(bright)[4, 4, 0]
    ep_tone = tonemap.Tone("episode")
    first = ep_tone(dim)
    assert ep_tone(bright)[4, 4, 0] == first[4, 4, 0]

    out = Path(tempfile.mkdtemp())
    w = BundleWriter(out, tone=tone, hdr=("npz",))
    stk = {k: np.full((6, 8, 3), v, np.float32) for k, v in (("s0", 0.5), ("s1", 0.05), ("s2", -0.05), ("s3", 0.0))}
    for variant in ("base", "active_polar"):
        w.add_frame(scene_id="scene", variant=variant, node_id="v0", heading_id="h_015", camera_to_world=c2w,
                    base_pose=None, fov_deg=90.0, resolution=(8, 6), stokes_images=stk, render={"spp": 4})
    w.add_frame(scene_id="scene", variant="base", node_id="v0", heading_id="h_015", camera_to_world=c2w,
                base_pose=None, fov_deg=90.0, resolution=(8, 6), stokes_images=stk, render={"spp": 4})  # dedup
    w.add_episode(raw)
    meta = w.close()
    rows = [json.loads(line) for line in (out / "index.jsonl").read_text().splitlines()]
    assert meta["frame_count"] == 2 and len(rows) == 6 and meta["tonemap"]["scope"] == "fixed"
    assert {r["variant"] for r in rows} == {"base", "perturbed_active_polar"}
    assert rows[0]["frame_id"] == "scene_v0_h_015" and rows[0]["vp_id"] == "v0" and rows[0]["yaw_deg"] == 15.0
    assert (out / rows[0]["image"]).is_file() and (out / "episodes/val_unseen/scene_val_unseen_000001.json").is_file()
    raw_npz = np.load(out / "polarization_raw/base/scene_v0_h_015__polar_cam__stokes.npz")
    assert raw_npz["s1"].dtype == np.float16 and raw_npz["s0"].shape == (6, 8, 3)

    # the same bundle read back as the wizard uploads it: zipped under bundle/, split into byte parts
    import zipfile

    from opticalnav_sim.sources import open_source

    up = Path(tempfile.mkdtemp())
    with zipfile.ZipFile(up / "bundle.zip", "w") as z:
        for f in out.rglob("*"):
            if f.is_file():
                z.write(f, "bundle/" + f.relative_to(out).as_posix())
    data = (up / "bundle.zip").read_bytes()
    (up / "bundle.zip").unlink()
    for i in range(0, len(data), 1500):
        (up / f"bundle.zip.part{i // 1500:03d}").write_bytes(data[i:i + 1500])
    assert len(list(up.glob("bundle.zip.part*"))) > 2
    for where in (up / "bundle.zip.part000", up, out):
        src = open_source(where)
        assert src.kind == "export bundle"
        got = src.episodes("scene", ["val_unseen"])
        assert [e.episode_id for e in got] == ["scene_val_unseen_000001"] and got[0].steps[2].node_id == "v1"
        s = src.stokes("scene", "active_polar", "v0", "h_015")
        assert s is not None and float(s["s1"][0, 0, 0]) == float(np.float16(0.05))
        assert src.stokes("scene", "base", "v9", "h_000") is None


def test_generated_episodes_follow_the_support_graph():
    from opticalnav_sim import episodes
    from opticalnav_sim.generate import SupportGraph, generate

    # a 1x5 lane of poses 0.25 m apart, 24 headings each, forward lanes both ways along x
    poses = [{"motion_pose_id": f"p{i}", "position": [0.25 * i, 0.0, 0.0]} for i in range(5)]
    heads = [f"h_{15 * k:03d}" for k in range(24)]
    states = [{"motion_state_id": f"p{i}:{h}", "motion_pose_id": f"p{i}", "heading_id": h} for i in range(5) for h in heads]
    trans, edges, n = [], [], 0
    for i in range(5):
        for k, h in enumerate(heads):
            for action, kk in (("turn_left", (k + 1) % 24), ("turn_right", (k - 1) % 24)):
                n += 1
                trans.append({"transition_id": f"t{n}", "source_state_id": f"p{i}:{h}",
                              "target_state_id": f"p{i}:{heads[kk]}", "action": action})
        for j, h in ((i + 1, "h_090"), (i - 1, "h_270")):
            if 0 <= j < 5:
                n += 1
                trans.append({"transition_id": f"t{n}", "source_state_id": f"p{i}:{h}", "target_state_id": f"p{j}:{h}",
                              "action": "move_forward"})
                edges.append({"source": f"p{i}", "target": f"p{j}", "distance_m": 0.25, "action": "move_forward"})
    raw = {"profile_id": "adaptive_navigation_support_v4", "scene_id": "scene", "place_graph_id": "g", "poses": poses,
           "states": states, "transitions": trans, "edges": edges, "forward_step_m": 0.25}
    graph = SupportGraph(raw)
    eps = generate(graph, 4, "val_unseen", seed=3, min_m=0.5, max_m=1.0)
    assert len(eps) == 4 and len({(e["start_node"], e["goal_node"]) for e in eps}) == 4
    valid = {(t["source_state_id"], t["target_state_id"], t["action"]) for t in trans}
    for e in eps:
        st = [f"{a}:{b}" for a, b in zip(e["path_nodes"], e["path_headings"])]
        assert all((a, b, act) in valid for a, b, act in zip(st, st[1:], e["actions"])) and e["actions"][-1] == "stop"
        assert 0.5 <= e["metadata"]["path_distance_m"] <= 1.0 and e["episode_id"].startswith("scene_val_unseen_sim_")
        assert len(episodes.parse(e).steps) == len(e["actions"]) == len(e["timesteps"])
    assert generate(graph, 4, seed=3, min_m=0.5, max_m=1.0)[0]["path_nodes"] == \
        generate(graph, 4, seed=3, min_m=0.5, max_m=1.0)[0]["path_nodes"]  # the seed fixes the draw


def test_compact_assets_rewrites_textures_and_obj_shapes():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from compact_assets import rewrite

    text = ('  <shape type="obj" id="cup">\n    <string name="filename" value="assets/a_cup.obj" />\n'
            '    <bsdf type="diffuse"><texture name="reflectance" type="bitmap">'
            '<string name="filename" value="assets/x_base_color.png" /></texture></bsdf>\n  </shape>\n'
            '  <shape type="obj" id="kept">\n    <string name="filename" value="assets/b_bad.obj" />\n  </shape>\n'
            '  <shape type="ply" id="light">\n    <string name="filename" value="/tmp/rect.ply" />\n  </shape>\n')
    out = rewrite(text, {"assets/x_base_color.png": "assets/tex_1.png"}, {"assets/a_cup.obj": "assets/mesh_2.ply"})
    assert '<shape type="ply" id="cup">\n    <string name="filename" value="assets/mesh_2.ply" />' in out
    assert 'value="assets/tex_1.png"' in out and "x_base_color" not in out
    assert '<shape type="obj" id="kept">\n    <string name="filename" value="assets/b_bad.obj" />' in out  # failed: stays OBJ
    assert 'value="/tmp/rect.ply"' in out  # files outside assets/ are not the pack's
    assert rewrite(out, {"assets/tex_1.png": "assets/tex_1.png"}, {}) == out  # a second run changes nothing
    from compact_assets import needs_compaction
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:  # a scene shared before compaction is found, a compacted one is not
        scene = Path(tmp)
        (scene / "base.xml").write_text(text)
        assert needs_compaction(scene)
        done = rewrite(text, {"assets/x_base_color.png": "assets/tex_0123456789abcdef0123.png"},
                       {"assets/a_cup.obj": "assets/mesh_2.ply", "assets/b_bad.obj": "assets/mesh_3.ply"})
        (scene / "base.xml").write_text(done)
        assert not needs_compaction(scene)
        (scene / "base.xml").write_text(done.replace("tex_0123456789abcdef0123", "x_base_color"))
        assert needs_compaction(scene)  # a texture not yet named by its content
        from compact_assets import SceneBusy, scene_lock

        with scene_lock(scene):  # one writer per scene: a second one is turned away, then let in
            try:
                with scene_lock(scene):
                    raise AssertionError("a second writer got the lock")
            except SceneBusy:
                pass
        with scene_lock(scene):
            pass


def test_decimation_policy_and_crease_normals():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import decimate_meshes as dm

    assert dm.ladder(100_000) == 0.30 and dm.ladder(300_000) == 0.10 and dm.ladder(2_000_000) == 0.03
    assert dm.ladder(5_000) == 0.30 and dm.ladder(10_000) == 0.30 and math.isclose(dm.ladder(7_000_000), 0.01)
    text = ('\n  <shape type="ply" id="cup">\n    <string name="filename" value="assets/a.ply" />'
            '<bsdf type="pplastic"/>\n  </shape>'
            '\n  <shape type="ply" id="glass">\n    <string name="filename" value="assets/b.ply" />'
            '<bsdf type="dielectric"/>\n  </shape>'
            '\n  <shape type="ply" id="lamp">\n    <string name="filename" value="assets/b.ply" />'
            '<emitter type="area"/>\n  </shape>')
    assert dm.shape_roles(text) == {"assets/a.ply": "plain", "assets/b.ply": "emitter"}  # most protected wins
    # a 90-degree edge stays sharp, a shallow fold is smoothed across
    square = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    sharp = dm.crease_normals(np.vstack([square, [[1, 0, 1]]]), np.array([[0, 1, 2], [1, 4, 0]]))
    assert np.allclose(sharp[:3], [0, 0, 1]) and np.allclose(sharp[3:], [0, -1, 0])
    fold = dm.crease_normals(square + [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0.2]], np.array([[0, 1, 2], [1, 3, 2]]))
    assert np.allclose(fold[1], fold[3]) and fold[1][2] < 1.0 and np.allclose(fold[0], [0, 0, 1])
    # a re-baked shape names its new mesh and textures and loses its normal map; other shapes are untouched
    body = ('\n    <string name="filename" value="assets/m.ply" />\n    <bsdf type="twosided"><bsdf type="normalmap">'
            '<texture name="normalmap" type="bitmap"><string name="filename" value="assets/n.png" /></texture>'
            '<bsdf type="pplastic"><texture name="diffuse_reflectance" type="bitmap">'
            '<string name="filename" value="assets/c.png" /></texture></bsdf></bsdf></bsdf>')
    assert dm.material(body) == (("assets/c.png",), True)
    row = {"ref": "assets/m.ply", "kind": "rebaked", "textures": {"assets/c.png": "assets/tex_new.png"}}
    out = dm.rewrite_shape(body, "assets/mesh_new.ply", row)
    assert 'value="assets/mesh_new.ply"' in out and 'value="assets/tex_new.png"' in out
    assert "normalmap" not in out and '<bsdf type="twosided"><bsdf type="pplastic">' in out
    kept = dm.rewrite_shape(body, "assets/mesh_new.ply", {**row, "kind": "atlas_kept", "textures": {}})
    assert "normalmap" in kept and 'value="assets/c.png"' in kept



def test_hand_built_lamps_pair_with_their_lights_by_position():
    def note(obj):
        return f"\n  <!--opticalnav-obj:{json.dumps(obj)}-->"

    def shape(sid, body):
        return f'\n  <shape type="ply" id="{sid}">\n    <string name="filename" value="assets/{sid}.ply" />{body}\n  </shape>'

    lamp = "DomePendantFactory_3_.spawn_asset_3"
    plastic, metal = '<bsdf type="pplastic"/>', '<bsdf type="roughconductor"/>'
    box = '<emitter type="area"><rgb name="radiance" value="10 10 10" /></emitter>'
    text = ("<scene>"
            + note({"id": lamp, "label": "DomePendantFactory(3).spawn_asset(3)",
                    "geometry": {"center": [4.0, 1.0], "size_m": [0.4, 1.0, 0.4]}})
            + shape(lamp, metal) + shape(lamp + "__part_000_cord", plastic) + shape(lamp + "__part_002_bulb", plastic)
            + note({"id": "light_1_PointLampFactory_pendant_.spawn_asset_3", "is_emitter": True,
                    "emitter_radiance": [10, 10, 10], "geometry": {"center": [4.0, 1.0], "size_m": [0.6, 0.08, 0.6]}})
            + shape("light_1_PointLampFactory_pendant_.spawn_asset_3", box)
            + note({"id": "light_2_PointLampFactory_added_.spawn_asset_0", "is_emitter": True,  # 2 m away: a ceiling light
                    "emitter_radiance": [10, 10, 10], "geometry": {"center": [6.0, 1.0], "size_m": [0.6, 0.08, 0.6]}})
            + shape("light_2_PointLampFactory_added_.spawn_asset_0", box) + "\n</scene>")
    lowest = {"cord": 0.25, "bulb": 0.0}  # the cord hangs above the dome, the bulb inside it
    info = lambda kind, f: (0.02, lowest[f.split("_")[-1][:-4]])  # noqa: E731
    out, added = server.lamp_lights_text(text, mesh_info=info)  # no bounds: the bulb, not the cord or the dome
    assert added == [lamp + "__part_002_bulb", "light_2_PointLampFactory_added_.spawn_asset_0__downlight"]
    assert 'id="light_1_PointLampFactory_pendant_.spawn_asset_3"' not in out  # its box is gone
    # a light by no lamp: a round downlight where its square hung, at the square's power
    assert 'id="light_2_PointLampFactory_added_.spawn_asset_0"' not in out
    assert 'id="light_2_PointLampFactory_added_.spawn_asset_0__downlight"' in out
    # with the dome's world box: a disk across its opening glows, facing down, with the box's power
    dome = ([3.8, 1.8, 0.8], [4.2, 2.0, 1.2])
    out, added = server.lamp_lights_text(text, mesh_info=info, mesh_bounds=lambda kind, body: dome)
    assert added == [lamp + "__glow", "light_2_PointLampFactory_added_.spawn_asset_0__downlight"] and 'id="light_1_PointLampFactory_pendant_.spawn_asset_3"' not in out
    disk = out.split(f'<shape type="ply" id="{lamp}__glow">')[1].split("</shape>")[0]
    assert '<rotate x="1" angle="90" />' in disk and 'y="1.800000"' in disk and 'x="4.000000"' in disk
    r = 0.47 * 0.4
    rad = float(disk.split('name="radiance" value="')[1].split()[0])
    assert math.isclose(rad * math.pi * r * r, 10 * 0.912, rel_tol=1e-3)  # the box cube's power (0.912 m2), from the disk
    assert "<emitter" not in out.split(f'id="{lamp}__part_002_bulb">')[1].split("</shape>")[0]


def test_fixtures_no_rule_names_pair_with_their_lights_by_position():
    """A kit's track spot and ceiling fixture: no lamp name, found under their lights; a light by no fixture is a
    downlight; a scene without notes pairs by ids; nothing stays a square."""
    def note(obj):
        return f"\n  <!--opticalnav-obj:{json.dumps(obj)}-->"

    def shape(sid, body, kind="ply"):
        return f'\n  <shape type="{kind}" id="{sid}">\n    <string name="filename" value="assets/{sid}.ply" />{body}\n  </shape>'

    def light(sid, x, z):
        return (note({"id": sid, "is_emitter": True, "emitter_radiance": [1, 1, 1], "label": f"light:{sid}",
                      "geometry": {"center": [x, z], "size_m": [0.6, 0.08, 0.6], "base_height_m": 2.44}})
                + f'\n  <shape type="rectangle" id="{sid}">\n    <transform name="to_world"><scale x="0.3" y="0.3" />'
                  f'<rotate x="1" angle="90" /><translate x="{x}" y="2.48" z="{z}" /></transform>'
                  '<emitter type="area"><rgb name="radiance" value="1 1 1" /></emitter>\n  </shape>')

    plastic, metal = '<bsdf type="pplastic"/>', '<bsdf type="roughconductor"/>'
    spot, fixture = "TrackSpotFactory_7_.spawn_asset_10", "AboCeilingFixtureFactory_B07Q_.spawn_asset_0"
    rail, shelf = "TrackRailFactory_7_.spawn_asset_5", "ShelfFactory_7_.spawn_asset_1"
    text = ("<scene>"
            + note({"id": spot, "label": "TrackSpotFactory(7).spawn_asset(10)",
                    "geometry": {"center": [1.0, 1.0], "size_m": [0.08, 0.15, 0.08], "base_height_m": 2.69}})
            + shape(spot, metal)
            + note({"id": rail, "label": "TrackRailFactory(7).spawn_asset(5)",
                    "geometry": {"center": [3.0, 1.0], "size_m": [8.0, 0.04, 0.04], "base_height_m": 2.69}})
            + shape(rail, metal)
            + note({"id": fixture, "label": "AboCeilingFixtureFactory(B07Q).spawn_asset(0)",
                    "geometry": {"center": [5.0, 3.0], "size_m": [0.62, 0.05, 0.62], "base_height_m": 2.85}})
            + shape(fixture, plastic) + shape(fixture + "__part_001_ir_led_panel_2", plastic)
            + note({"id": shelf, "label": "ShelfFactory(7).spawn_asset(1)",  # under a light, but on the floor
                    "geometry": {"center": [8.0, 8.0], "size_m": [1.0, 1.8, 0.4], "base_height_m": 0.0}})
            + shape(shelf, plastic)
            + light("light_1_PointLampFactory_track_.spawn_asset_10_4", 1.0, 1.0)
            + light("light_2_PointLampFactory_added_.spawn_asset_0", 5.0, 3.0)
            + light("light_3_PointLampFactory_kit_.spawn_asset_svc0", 8.0, 8.0) + "\n</scene>")
    notes = [json.loads(n) for n in re.findall(r"<!--opticalnav-obj:(\{.*?\})-->", text)]
    _, kinds, paired, orphans = server.pair_lamp_lights(notes)
    assert {k: v["id"][:7] for k, v in paired.items()} == {spot: "light_1", fixture: "light_2"}  # the spot, not the rail
    assert kinds[spot] == kinds[fixture] == server.FIXTURE and [o["id"][:7] for o in orphans] == ["light_3"]
    can = ([0.96, 2.54, 0.96], [1.04, 2.69, 1.04])
    out, added = server.lamp_lights_text(text, mesh_info=lambda kind, f: (0.3, 0.0), mesh_bounds=lambda kind, body: can)
    assert sorted(added) == sorted([spot + "__glow", fixture + "__part_001_ir_led_panel_2",
                                    "light_3_PointLampFactory_kit_.spawn_asset_svc0__downlight"])
    assert not re.search(r'<shape type="(rectangle|cube)" id="light_', out)  # no square left
    glow = out.split(f'id="{spot}__glow">')[1].split("</shape>")[0]  # across the can's opening, facing down
    assert 'y="2.540000"' in glow and '<rotate x="1" angle="90" />' in glow
    down = out.split('id="light_3_PointLampFactory_kit_.spawn_asset_svc0__downlight">')[1].split("</shape>")[0]
    r = server.ORPHAN_DOWNLIGHT_R
    rad = float(down.split('name="radiance" value="')[1].split()[0])
    assert 'y="2.480000"' in down and math.isclose(rad * math.pi * r * r, 0.36, rel_tol=1e-3)  # the square's power
    assert "<emitter" not in out.split(f'id="{fixture}">')[1].split("</shape>")[0]  # the panel glows, not the body
    # the oldest packs have no notes: lamps and lights pair by their seed and spawn ids
    desk = "DeskLampFactory_7_.spawn_asset_10"
    bare = re.sub(r"\n  <!--opticalnav-obj:.*?-->", "", light("light_1_PointLampFactory_7_.spawn_asset_10", 1.0, 1.0))
    out, added = server.lamp_lights_text("<scene>" + shape(desk, plastic) + bare + "\n</scene>",
                                         mesh_info=lambda kind, f: (0.3, 0.2))  # its shade: up from the desk
    assert added == [desk] and 'id="light_1_' not in out and "<emitter" in out.split(f'id="{desk}">')[1]


def test_lights_tagged_with_their_fixture_by_the_importer_pair_by_the_tag():
    """metadata.fixture_id names the fixture whatever it is called; null says the importer found none, so nothing
    near it is taken; an unknown id falls through to the name and position rules."""
    def light(sid, x, z, **md):
        return {"id": sid, "is_emitter": True, "emitter_radiance": [1, 1, 1], "label": f"light:{sid}",
                "metadata": md, "geometry": {"center": [x, z], "size_m": [0.6, 0.08, 0.6], "base_height_m": 2.44}}

    def asset(sid, x, z):
        return {"id": sid, "label": f"{sid}Factory(1).spawn_asset(0)",
                "geometry": {"center": [x, z], "size_m": [0.3, 0.3, 0.3], "base_height_m": 2.5}}

    far, near = asset("BeamBarFactory_1_.spawn_asset_0", 20.0, 20.0), asset("StripFactory_1_.spawn_asset_1", 1.0, 1.0)
    notes = [far, near,
             light("light_1_PointLampFactory_a_.spawn_asset_0", 1.0, 1.0, fixture_id=far["id"]),  # tag beats position
             light("light_2_PointLampFactory_b_.spawn_asset_1", 1.0, 1.0, fixture_id=None),  # none: stays an orphan
             light("light_3_PointLampFactory_c_.spawn_asset_2", 1.0, 1.0, fixture_id="NoSuchObject"),
             light("light_4_PointLampFactory_d_.spawn_asset_3", 1.0, 1.0)]  # untagged (an older blend)
    lamps, kinds, paired, orphans = server.pair_lamp_lights(notes)
    assert paired[far["id"]]["id"].startswith("light_1") and kinds[far["id"]] == server.FIXTURE
    assert paired[near["id"]]["id"].startswith("light_3")  # the unknown tag fell to position, nearest first
    assert [o["id"][:7] for o in orphans] == ["light_2", "light_4"]  # tagged none; untagged, its asset was taken


def test_lights_sharing_a_merged_fixture_stay_lights_at_their_own_places():
    """A track rail merged into one mesh is named by every spot on it: the mesh must not glow, and each light is an
    orphan (a downlight at its own place); a fixture with one light still pairs."""
    def light(sid, x, fid):
        return {"id": sid, "is_emitter": True, "emitter_radiance": [1, 1, 1], "label": f"light:{sid}", "metadata": {"fixture_id": fid},
                "geometry": {"center": [x, 1.0], "size_m": [0.6, 0.08, 0.6], "base_height_m": 2.44}}

    rail = {"id": "TrackLoopFactory_1_.spawn_asset_0", "label": "TrackLoopFactory(1).spawn_asset(0)",
            "geometry": {"center": [3.0, 1.0], "size_m": [8.0, 0.04, 0.04], "base_height_m": 2.69}}
    bar = {"id": "HangingBarsFactory_1_.spawn_asset_1", "label": "HangingBarsFactory(1).spawn_asset(1)",
           "geometry": {"center": [9.0, 1.0], "size_m": [1.0, 0.04, 0.04], "base_height_m": 2.69}}
    notes = [rail, bar, light("light_1_PointLampFactory_t_.spawn_asset_0", 1.0, rail["id"]),
             light("light_2_PointLampFactory_t_.spawn_asset_1", 3.0, rail["id"]),
             light("light_3_PointLampFactory_h_.spawn_asset_2", 9.0, bar["id"])]
    _, _, paired, orphans = server.pair_lamp_lights(notes)
    assert list(paired) == [bar["id"]]  # the one-light fixture pairs
    assert [o["id"][:7] for o in orphans] == ["light_1", "light_2"]  # the rail's spots stay where they are


def test_build_pack_copies_the_importers_fixture_tags_into_the_scene_notes(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import build_pack

    def note(obj):
        return f"\n  <!--opticalnav-obj:{json.dumps(obj)}-->"

    xml = tmp_path / "base.xml"
    xml.write_text("<scene>" + note({"id": "light_1", "is_emitter": True}) + note({"id": "light_2", "is_emitter": True})
                   + note({"id": "Chair", "is_emitter": False}) + "\n</scene>")
    amap = tmp_path / "authoring_map.json"
    amap.write_text(json.dumps({"objects": [
        {"id": "light_1", "is_emitter": True, "metadata": {"fixture_id": "Strip_0", "other": 1}},
        {"id": "light_2", "is_emitter": True, "metadata": {"fixture_id": None}},  # tagged: no fixture mesh
        {"id": "Chair", "is_emitter": False, "metadata": {"fixture_id": "x"}}]}))
    assert build_pack.tag_fixtures(xml, amap) == 2
    notes = {n["id"]: n for n in map(json.loads, re.findall(r"<!--opticalnav-obj:(\{.*?\})-->", xml.read_text()))}
    assert notes["light_1"]["metadata"] == {"fixture_id": "Strip_0"} and notes["light_2"]["metadata"] == {"fixture_id": None}
    assert "metadata" not in notes["Chair"]  # only lights are tagged
    amap.write_text(json.dumps({"objects": [{"id": "light_1", "is_emitter": True, "metadata": {}}]}))  # an older blend
    assert build_pack.tag_fixtures(xml, amap) == 0


def test_open_doors_opens_closed_interior_doors_only():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import numpy as np

    import open_doors

    def box(lo, hi):
        return np.array(lo, float), np.array(hi, float)

    boxes = {
        "outer.wall": box([0, 0, 0], [20, 3, 10]),  # the building's walls: x 0-20, z 0-10
        # an interior wall along x at z=5 (thin in z): a casing 1.1 m wide, leaf closed across it
        "DoorCasingFactory_1_.spawn_asset_0": box([8, 0, 4.95], [9.1, 2.2, 5.05]),
        "LiteDoorFactory_1_.spawn_asset_0": box([8.1, 0, 4.98], [9.0, 2.1, 5.02]),
        # a second casing, its leaf swung open (thin along x, wide along z)
        "DoorCasingFactory_2_.spawn_asset_1": box([14, 0, 4.95], [15.1, 2.2, 5.05]),
        "LiteDoorFactory_2_.spawn_asset_1": box([14.0, 0, 4.2], [14.1, 2.1, 5.1]),
        # a closed door in the outer wall (x=0): stays closed
        "DoorCasingFactory_3_.spawn_asset_2": box([-0.05, 0, 2], [0.05, 2.2, 3.1]),
        "LiteDoorFactory_3_.spawn_asset_2": box([-0.02, 0, 2.1], [0.02, 2.1, 3.0]),
    }
    found = open_doors.closed_doors(boxes)
    assert [d["key"] for d in found] == ["1_0"] and found[0]["shapes"] == ["LiteDoorFactory_1_.spawn_asset_0"]
    assert [d["key"] for d in open_doors.closed_doors(boxes, exterior=True)] == ["1_0", "3_2"]


def test_viewer_mean_holds_back_fireflies():
    from opticalnav_sim import gui

    B = gui.FIREFLY_BUCKETS
    s0 = np.full((B, 2, 2, 3), 0.5, np.float32)
    s1 = 0.2 * s0  # 20% linearly polarized everywhere
    s0[3, 0, 0] = s1[3, 0, 0] = 400.0  # one bucket's firefly at one pixel
    acc = {"s0": s0, "s1": s1, "s2": np.zeros_like(s0), "nir_s0": np.full((B, 2, 2), 0.3, np.float32)}
    mean = gui.robust_mean(acc, [1] * B)
    assert np.allclose(mean["s0"][1, 1], 0.5) and np.allclose(mean["nir_s0"], 0.3)  # light that is there keeps
    cap = gui.FIREFLY_K * 0.5 + gui.FIREFLY_FLOOR
    assert np.allclose(mean["s0"][0, 0], (7 * 0.5 + cap) / 8, rtol=1e-4)  # the firefly bucket down to the cap
    assert mean["s0"][0, 0, 0] < 0.05 * acc["s0"][:, 0, 0, 0].mean()  # vs ~50 as a plain mean
    assert np.allclose(mean["s1"][1, 1] / mean["s0"][1, 1], 0.2)  # polarization kept where nothing was cut
    two = gui.robust_mean({k: v[:2] for k, v in acc.items()}, [1, 1])  # too few buckets: the plain mean
    assert np.allclose(two["s0"], acc["s0"][:2].mean(axis=0))


def test_filmic_curve_is_monotonic_and_deeper_in_the_shadows():
    from opticalnav_sim import tonemap

    ramp = np.repeat(np.linspace(0, 40, 400, dtype=np.float32)[None, :, None], 3, axis=2)
    f, r = tonemap.filmic(ramp, 1.0, 4.0)[0, :, 0].astype(int), tonemap.reinhard(ramp, 1.0, 4.0)[0, :, 0].astype(int)
    assert f[0] == 0 and f[-1] == 255 and (np.diff(f) >= 0).all()
    assert f[5] < r[5]  # a dark tone: deeper than Reinhard
    assert tonemap.curve("filmic") is tonemap.filmic and tonemap.curve("reinhard") is tonemap.reinhard


def test_tone_curve_table_is_within_one_step_of_the_curve():
    from opticalnav_sim import tonemap

    rng = np.random.default_rng(0)
    img = rng.lognormal(-1.5, 2.0, (64, 80, 3)).astype(np.float32)
    img[0, 0, 0], img[0, 1, 0] = np.nan, -1.0
    for name in ("filmic", "reinhard"):
        for exposure, white in ((3.0, 4.0), (0.2, 1.0), (50.0, 8.0)):
            exact, fast = tonemap.curve(name)(img, exposure, white), tonemap.fast(name, img, exposure, white)
            assert fast.dtype == np.uint8 and fast.shape == img.shape
            assert np.abs(exact.astype(int) - fast.astype(int)).max() <= 1
            assert fast[0, 0, 0] == 0 and fast[0, 1, 0] == 0   # NaN and negative: black


def test_a_lamp_in_view_does_not_darken_the_room():
    from opticalnav_sim import tonemap

    room = np.random.default_rng(1).uniform(0.02, 0.3, (100, 100, 3)).astype(np.float32)
    lit = room.copy()
    lit[:2, :10] = 100.0   # 0.2 % of the picture: a glowing lamp
    seen = []
    for img in (room, lit):
        p = tonemap.global_params([img], stride=1)
        seen.append(float(tonemap.filmic(img, p["exposure"], p["white"])[10:].mean()))
    assert seen[1] > 0.6 * seen[0]


def test_display_gamma_lifts_the_mid_tones_and_keeps_black_and_white():
    from opticalnav_sim import tonemap

    ramp = np.repeat(np.linspace(0, 40, 4000, dtype=np.float32)[None, :, None], 3, axis=2)
    for name in ("filmic", "reinhard"):
        plain, high = tonemap.fast(name, ramp, 1.0, 4.0), tonemap.fast(name, ramp, 1.0, 4.0, 3.0)
        assert np.array_equal(plain, tonemap.fast(name, ramp, 1.0, 4.0, tonemap.GAMMA))
        assert high[0, 0, 0] == 0 and high[0, -1, 0] == 255 and high[0, 20, 0] > plain[0, 20, 0] + 10
        assert np.abs(high.astype(int) - tonemap.curve(name)(ramp, 1.0, 4.0, 3.0).astype(int)).max() <= 1


def test_gray_textures_become_one_channel_except_normal_maps_and_colour(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from PIL import Image

    import gray_textures

    (tmp_path / "assets").mkdir()
    grey = np.tile(np.arange(64, dtype=np.uint8)[:, None, None], (1, 64, 3))
    colour = grey.copy()
    colour[..., 0] += 9
    for name, arr in (("a_grey", grey), ("b_colour", colour), ("c_normal", grey), ("d_alpha", np.dstack([grey, grey[..., :1]]))):
        Image.fromarray(arr).save(tmp_path / "assets" / f"{name}.png")

    def tex(role, name):
        return f'<texture name="{role}" type="bitmap"><string name="filename" value="assets/{name}.png" /></texture>'

    (tmp_path / "base.xml").write_text("<scene>" + tex("alpha", "a_grey") + tex("diffuse_reflectance", "b_colour")
                                      + tex("normalmap", "c_normal") + tex("diffuse_reflectance", "d_alpha") + "</scene>")
    s = gray_textures.gray_scene(tmp_path)
    assert s["grey"] == 1 and s["gpu_bytes_saved"] == 64 * 64 * 2 * 4
    xml = (tmp_path / "base.xml").read_text()
    new = [m for m in re.findall(r'value="(assets/[^"]+)"', xml) if "tex_" in m]
    assert len(new) == 1 and Image.open(tmp_path / new[0]).mode == "L"
    assert np.array_equal(np.asarray(Image.open(tmp_path / new[0])), grey[..., 0])  # the same values, one channel
    assert not (tmp_path / "assets" / "a_grey.png").exists()  # the RGB file no XML names is gone
    for kept in ("b_colour", "c_normal", "d_alpha"):  # colour, a normal map and an RGBA texture stay as they were
        assert f"assets/{kept}.png" in xml


def test_scale_fill_text_scales_only_the_room_softboxes():
    text = ('<scene>\n  <shape type="ply" id="light_softbox_hall_0">\n    <emitter type="area"><rgb name="radiance" value="3 3 3" /></emitter>'
            '\n  </shape>\n  <shape type="ply" id="lamp_1">\n    <emitter type="area"><rgb name="radiance" value="2.5 2 1.5" /></emitter>'
            '\n  </shape>\n</scene>')
    out = server.scale_fill_text(text, 0.4)
    assert 'value="1.2000 1.2000 1.2000"' in out and 'value="2.5 2 1.5"' in out  # the softbox only
    assert server.scale_fill_text(text, 1.0).count("1.2000") == 0  # a gain of 1 writes the same values (3 3 3 stays)


def test_a_spot_light_sets_its_glowing_disk_back_in_the_housing():
    d90, g90 = server.cone_recess(0.19, 0.5, 90.0)
    assert math.isclose(d90, 0.19, rel_tol=1e-3) and math.isclose(g90, 2.618, rel_tol=1e-3)  # depth = radius at 45 deg half angle
    d30, g30 = server.cone_recess(0.19, 0.5, 30.0)
    assert d30 > d90 and g30 == 3.0  # a narrower beam sits deeper; the gain is capped
    assert server.cone_recess(0.19, 0.1, 30.0)[0] == 0.085  # never deeper than 85% of a short housing

    def note(obj):
        return f"\n  <!--opticalnav-obj:{json.dumps(obj)}-->"

    def shape(sid, body):
        return f'\n  <shape type="ply" id="{sid}">\n    <string name="filename" value="assets/{sid}.ply" />{body}\n  </shape>'

    lamp = "DomePendantFactory_3_.spawn_asset_3"
    box = '<emitter type="area"><rgb name="radiance" value="10 10 10" /></emitter>'

    def build(cone, direction=None, disk_text=False):
        light = {"id": "light_1_PointLampFactory_pendant_.spawn_asset_3", "is_emitter": True, "emitter_radiance": [10, 10, 10],
                 "geometry": {"center": [4.0, 1.0], "size_m": [0.6, 0.08, 0.6]}}
        if cone:
            light["metadata"] = {"light": {"type": "SPOT", "spot_size_deg": cone}}
            if direction:
                light["metadata"]["light"]["direction"] = direction
        text = ("<scene>" + note({"id": lamp, "label": "DomePendantFactory(3).spawn_asset(3)",
                                  "geometry": {"center": [4.0, 1.0], "size_m": [0.4, 1.0, 0.4]}})
                + shape(lamp, "<bsdf type=\"roughconductor\"/>") + note(light) + shape(light["id"], box) + "\n</scene>")
        out, added = server.lamp_lights_text(text, mesh_info=lambda kind, f: (0.02, 0.0),
                                             mesh_bounds=lambda kind, body: ([3.8, 1.8, 0.8], [4.2, 2.0, 1.2]))
        disk = out.split(f'<shape type="ply" id="{lamp}__glow">')[1].split("</shape>")[0]
        if disk_text:
            return disk
        y = float(re.search(r'<translate x="[-\d.]+" y="([-\d.]+)"', disk).group(1))
        return y, float(disk.split('name="radiance" value="')[1].split()[0])

    y0, rad0 = build(None)
    y1, rad1 = build(60.0)
    assert math.isclose(y0, 1.8) and y1 > y0 and y1 <= 1.97  # set back into the 0.2 m housing (85%: 0.17 m)
    assert rad1 > 1.5 * rad0  # the walls take flux: the disk is brighter to make up
    assert "angle=\"" not in build(60.0, [0.0, 0.0, -1.0], True).split("<rotate x=\"1\"")[1].split("<translate")[0].replace('angle="90"', "")
    # a tilted spot (plan frame x, y, up): the disk's normal turns from straight down onto the direction
    aim = np.array([0.4, -0.3, -0.866])
    aim /= np.linalg.norm(aim)
    disk = build(60.0, list(aim), True)
    r = re.search(r'<rotate x="([-\d.]+)" y="([-\d.]+)" z="([-\d.]+)" angle="([-\d.]+)"', disk.split('angle="90"')[1])
    axis, a = np.array([float(v) for v in r.groups()[:3]]), math.radians(float(r.group(4)))
    down = np.array([0.0, -1.0, 0.0])  # Rodrigues rotation of the floor-facing normal
    turned = down * math.cos(a) + np.cross(axis, down) * math.sin(a) + axis * np.dot(axis, down) * (1 - math.cos(a))
    assert np.allclose(turned, [aim[0], aim[2], aim[1]], atol=1e-3)  # scene frame (x, up, y)


def test_blender_power_lights_a_lamp_at_its_blender_watts():
    lamp = "DomePendantFactory_3_.spawn_asset_3"
    box = '<emitter type="area"><rgb name="radiance" value="1 1 1" /></emitter>'

    def build(kind, energy, blender):
        light = {"id": "light_1_PointLampFactory_pendant_.spawn_asset_3", "is_emitter": True, "emitter_radiance": [1, 1, 1],
                 "geometry": {"center": [4.0, 1.0], "size_m": [0.6, 0.08, 0.6]},
                 "metadata": {"light": {"type": kind, "energy": energy}}}
        text = ("<scene>" + f"\n  <!--opticalnav-obj:{json.dumps({'id': lamp, 'label': 'DomePendantFactory(3).spawn_asset(3)', 'geometry': {'center': [4.0, 1.0], 'size_m': [0.4, 1.0, 0.4]}})}-->"
                + f'\n  <shape type="ply" id="{lamp}">\n    <string name="filename" value="assets/a.ply" /><bsdf type="roughconductor"/>\n  </shape>'
                + f"\n  <!--opticalnav-obj:{json.dumps(light)}-->"
                + f'\n  <shape type="ply" id="{light["id"]}">\n    <string name="filename" value="assets/b.ply" />{box}\n  </shape>\n</scene>')
        out, _ = server.lamp_lights_text(text, mesh_info=lambda k, f: (0.02, 0.0),
                                         mesh_bounds=lambda k, b: ([3.8, 1.8, 0.8], [4.2, 2.0, 1.2]), blender_power=blender)
        disk = out.split(f'<shape type="ply" id="{lamp}__glow">')[1].split("</shape>")[0]
        return float(disk.split('name="radiance" value="')[1].split()[0])

    area = math.pi * (0.47 * 0.4) ** 2
    assert math.isclose(build("POINT", 60.0, True), 60.0 / math.pi ** 2 / area, rel_tol=1e-3)  # flux energy / pi
    assert math.isclose(build("SPOT", 12.0, True), 12.0 / (4 * math.pi ** 2) / area, rel_tol=1e-3)  # spot: intensity
    assert build("POINT", 60.0, False) != build("POINT", 60.0, True)  # the importer's own box radiance otherwise
    assert math.isclose(build("SUN", 5.0, True), build("SUN", 5.0, False))  # a sun's energy is W/m2: left alone


def test_metal_parts_take_their_objects_textures(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import metal_textures

    def shape(sid, bsdf):
        return f'\n  <shape type="ply" id="{sid}">\n    <string name="filename" value="assets/a.ply" />\n    {bsdf}\n  </shape>'

    plastic = ('<bsdf type="pplastic"><texture name="diffuse_reflectance" type="bitmap"><string name="filename" '
               'value="assets/tex_a.png" /></texture><texture name="alpha" type="bitmap"><string name="filename" '
               'value="assets/tex_r.png" /><boolean name="raw" value="true" /></texture></bsdf>')
    steel = '<bsdf type="roughconductor">\n <string name="material" value="Al" />\n <float name="alpha" value="0.6000" />\n</bsdf>'
    (tmp_path / "base.xml").write_text("<scene>" + shape("Counter_6_.spawn_asset_6__part_001_x__1", plastic)
                                       + shape("Counter_6_.spawn_asset_6__part_002_x__2", steel)
                                       + shape("Lonely_1_.spawn_asset_1", steel) + "\n</scene>")
    assert metal_textures.metal_scene(tmp_path)["metal_parts"] == 1  # the counter's steel; a part with no textured sibling stays
    out = (tmp_path / "base.xml").read_text()
    assert out.count('name="specular_reflectance"') == 1 and 'value="assets/tex_a.png"' in out.split("Lonely_1_")[0].split("part_002")[1]
    assert out.split("Lonely_1_")[1].count('value="Al"') == 1


def test_alpha_power_squares_roughness_numbers_and_textures(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(server, "ALPHA_CACHE", tmp_path / "cache")
    (tmp_path / "assets").mkdir()
    Image.fromarray(np.full((4, 4), 128, np.uint8)).save(tmp_path / "assets" / "tex_r.png")
    text = ('<bsdf type="twosided"><bsdf type="roughconductor"><string name="material" value="Al" />'
            '<float name="alpha" value="0.5000" /></bsdf></bsdf>'
            '<bsdf type="pplastic"><texture name="alpha" type="bitmap"><string name="filename" value="assets/tex_r.png" />'
            '<boolean name="raw" value="true" /></texture><float name="specular_ior" value="0.5" /></bsdf>')
    out = server.power_alpha_text(text, tmp_path, 2.0)
    assert 'name="alpha" value="0.250000"' in out and 'name="specular_ior" value="0.5"' in out
    new = Path(re.search(r'value="([^"]+tex_r\.p2\.png)"', out).group(1))
    value = float(np.asarray(Image.open(new)).mean()) / 65535.0
    assert abs(value - (128 / 255) ** 2) < 1e-3  # a roughness of 0.5 is an alpha of 0.25


def test_sheer_parts_get_the_materials_alpha(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import struct
    import sheer_parts

    doc = json.dumps({"materials": [{"name": "drape"}, {"name": "track"}, {"name": "sheer"}],
                      "meshes": [{"primitives": [{"material": 0}, {"material": 1}, {"material": 2}]}]}).encode()
    doc += b" " * (-len(doc) % 4)
    (tmp_path / "meshes").mkdir()
    (tmp_path / "meshes" / "c.glb").write_bytes(b"glTF" + struct.pack("<II", 2, 20 + len(doc)) + struct.pack("<I", len(doc)) + b"JSON" + doc)
    monkeypatch.setattr(sheer_parts, "ROBOMITUBA", tmp_path)
    imports = tmp_path / "imports"
    imports.mkdir()
    (imports / "scn__authoring_map.json").write_text(json.dumps({
        "materials": [{"material_id": "sheer", "params": {"pbr": {"alpha": 0.12}}}, {"material_id": "drape", "params": {"pbr": {"alpha": 1.0}}}],
        "objects": [{"id": "Curtain_1_", "source_ref": "meshes/c.glb"}]}))
    scene = tmp_path / "scn"
    scene.mkdir()
    shape = lambda sid: (f'\n  <shape type="ply" id="{sid}">\n    <string name="filename" value="a.ply" />\n'
                         '    <bsdf type="twosided">\n      <bsdf type="pplastic" />\n    </bsdf>\n  </shape>')
    (scene / "base.xml").write_text("<scene>" + shape("Curtain_1_") + shape("Curtain_1___part_001_Curtain_1___1")
                                    + shape("Curtain_1___part_002_Curtain_1___2") + "\n</scene>")
    assert sheer_parts.sheer_scene(scene, imports=imports)["sheer_parts"] == 1  # primitive 2 only
    out = (scene / "base.xml").read_text()
    assert out.count('type="mask"') == 1 and 'name="opacity" value="0.1200"' in out
    assert out.index('type="mask"') > out.index("Curtain_1___part_002")
    assert sheer_parts.sheer_scene(scene, imports=imports)["sheer_parts"] == 0  # already masked


def test_blender_power_reads_watts_back_from_the_importer_radiance_and_keeps_the_colour():
    lamp = "DomePendantFactory_3_.spawn_asset_3"

    def build(radiance, name):
        light = {"id": name, "is_emitter": True, "emitter_radiance": radiance, "emitter_intensity": 1.0,
                 "geometry": {"center": [4.0, 1.0], "size_m": [0.6, 0.08, 0.6]}}  # no metadata.light: an older import
        text = ("<scene>" + f"\n  <!--opticalnav-obj:{json.dumps({'id': lamp, 'label': 'DomePendantFactory(3).spawn_asset(3)', 'geometry': {'center': [4.0, 1.0], 'size_m': [0.4, 1.0, 0.4]}})}-->"
                + f'\n  <shape type="ply" id="{lamp}">\n    <string name="filename" value="assets/a.ply" /><bsdf type="roughconductor"/>\n  </shape>'
                + f"\n  <!--opticalnav-obj:{json.dumps(light)}-->"
                + f'\n  <shape type="ply" id="{name}">\n    <string name="filename" value="assets/b.ply" /><emitter type="area"><rgb name="radiance" value="1 1 1" /></emitter>\n  </shape>\n</scene>')
        out, _ = server.lamp_lights_text(text, mesh_info=lambda k, f: (0.02, 0.0),
                                         mesh_bounds=lambda k, b: ([3.8, 1.8, 0.8], [4.2, 2.0, 1.2]), blender_power=True)
        disk = out.split(f'<shape type="ply" id="{lamp}__glow">')[1].split("</shape>")[0]
        return [float(v) for v in disk.split('name="radiance" value="')[1].split('"')[0].split()]

    area = math.pi * (0.47 * 0.4) ** 2
    # the importer writes (1 + 0.025 W) x colour: 60 W of (1, 0.718, 0.511) is 2.5 x colour, a point light's pendant
    red, green, blue = build([2.5, 2.5 * 0.718, 2.5 * 0.511], "light_6_PointLampFactory_pendant_.spawn_asset_0")
    assert math.isclose(red, 60.0 / math.pi ** 2 / area, rel_tol=1e-3)
    assert math.isclose(green / red, 0.718, rel_tol=1e-3) and math.isclose(blue / red, 0.511, rel_tol=1e-3)
    # a track spot: 12 W (1.3), the intensity of a spot (energy / 4 pi^2), no cone flux gain without metadata
    spot = build([1.3, 1.3, 1.3], "light_9_PointLampFactory_track_.spawn_asset_10_2")[0]
    assert math.isclose(spot, 12.0 / (4 * math.pi ** 2) / area, rel_tol=1e-3)


def test_unpaired_light_boxes_glow_at_blender_power_and_flat_whites_take_their_colour(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import flat_colors

    box = ('\n  <shape type="rectangle" id="light_0_al">\n    <transform name="to_world">\n      <scale x="0.300000" y="0.300000" />\n'
           '      <rotate x="1" angle="90" />\n    </transform>\n    <emitter type="area">\n'
           '      <rgb name="radiance" value="2.1250 2.0000 1.8000" />\n    </emitter>\n  </shape>')
    out = server.boxes_at_blender_power("<scene>" + box + "\n</scene>", [])
    level = float(re.search(r'name="radiance" value="([\d.]+)', out).group(1))
    assert math.isclose(level, 45.0 / (math.pi ** 2 * 0.36) * 1.0, rel_tol=1e-3)  # (2.125 - 1) / 0.025 W over 0.36 m2
    # a Blender disk area light is a disk of its own size, at its own height (not the importer's 0.6 m square)
    note = {"id": "light_0_al", "metadata": {"light": {"type": "AREA", "energy": 45.0, "area_shape": "DISK", "area_size_m": [0.18, 0.18],
                                                      "position": [8.75, 4.45, 2.56]}}}
    box2 = box.replace("<rotate", '<translate x="8.75" y="2.6" z="4.45" />\n      <rotate')
    out = server.boxes_at_blender_power("<scene>" + box2 + "\n</scene>", [note])
    assert '<shape type="disk" id="light_0_al">' in out and 'scale x="0.090000" y="0.090000"' in out and 'y="2.560000"' in out
    assert math.isclose(float(re.search(r'name="radiance" value="([\d.]+)', out).group(1)), 45.0 / (math.pi ** 2 * math.pi * 0.09 ** 2), rel_tol=1e-3)
    # a plastic part with the white placeholder takes its material's colour, from the authoring map
    scene = tmp_path / "scn"
    scene.mkdir()
    (scene / "base.xml").write_text('<scene>\n  <shape type="ply" id="wall">\n    <bsdf type="twosided">\n      <bsdf type="pplastic">\n'
                                    '        <rgb name="diffuse_reflectance" value="1 1 1" />\n        <float name="alpha" value="0.9" />\n'
                                    '      </bsdf>\n    </bsdf>\n  </shape>\n</scene>')
    imports = tmp_path / "imports"
    imports.mkdir()
    (imports / "scn__authoring_map.json").write_text(json.dumps({
        "materials": [{"material_id": "m", "render_binding": {"base_color_factor": [0.55, 0.52, 0.47], "bsdf_strategy": "pplastic"}}],
        "objects": [{"id": "wall", "material": "m"}]}))
    assert flat_colors.colour_scene(scene, imports)["coloured"] == 1
    assert 'value="0.5500 0.5200 0.4700"' in (scene / "base.xml").read_text()


def test_an_unpaired_spot_light_is_a_small_disk_in_a_tube_that_cuts_its_cone(monkeypatch):
    monkeypatch.setattr(server, "POINT_EMITTERS", False)   # the earlier stand-in (OPTICALNAV_POINT_EMITTERS=0)
    note = {"id": "light_18_blue_pool", "metadata": {"light": {
        "type": "SPOT", "energy": 1000.0, "color": [0.18, 0.38, 1.0], "position": [5.75, 28.15, 3.242],
        "direction": [0.0, 0.0, -1.0], "spot_size_deg": 58.0, "spot_blend": 0.9, "radius_m": 0.1}}}
    box = ('\n  <shape type="rectangle" id="light_18_blue_pool">\n    <transform name="to_world">\n      <scale x="0.300000" y="0.300000" />\n'
           '      <rotate x="1" angle="90" />\n      <translate x="5.75" y="3.28" z="28.15" />\n    </transform>\n    <emitter type="area">\n'
           '      <rgb name="radiance" value="1.8 3.8 10" />\n    </emitter>\n  </shape>')
    out = server.boxes_at_blender_power("<scene>" + box + "\n</scene>", [note])
    assert '<shape type="disk" id="light_18_blue_pool">' in out and 'scale value="0.100000"' in out
    tube = out.split('id="light_18_blue_pool__housing">')[1].split("</shape>")[0]
    length = float(re.search(r'name="p1" x="[\d.]+" y="([\d.]+)"', tube).group(1))
    assert math.isclose(3.242 - length, 2 * 0.1 / math.tan(math.radians(29.0)), rel_tol=1e-3)  # the tube hangs down to cut the cone
    radiance = [float(v) for v in re.search(r'name="radiance" value="([^"]+)"', out).group(1).split()]
    assert math.isclose(radiance[2], 1000.0 / (4 * math.pi ** 2 * math.pi * 0.01), rel_tol=1e-3) and radiance[0] < radiance[2]  # the light's colour


_SPOT = {"type": "SPOT", "energy": 1000.0, "color": [0.18, 0.38, 1.0], "position": [5.75, 28.15, 3.242],
         "direction": [0.0, 0.0, -1.0], "spot_size_deg": 58.0, "spot_blend": 0.9, "radius_m": 0.1}


def _box(sid, radiance="1.8 3.8 10"):
    return (f'\n  <shape type="rectangle" id="{sid}">\n    <transform name="to_world">\n      <scale x="0.300000" y="0.300000" />\n'
            '      <rotate x="1" angle="90" />\n      <translate x="5.75" y="3.28" z="28.15" />\n    </transform>\n    <emitter type="area">\n'
            f'      <rgb name="radiance" value="{radiance}" />\n    </emitter>\n  </shape>')


def test_a_blender_spot_becomes_mitsubas_spot_at_its_intensity_cone_and_aim():
    """Not a square, not a disk in a tube: Mitsuba's spot, energy / 4 pi W/sr (watt_gain pi), the cone's half angle as
    the cutoff, the ramp starting where Cycles' smoothstep edge (spot_blend) reaches full, aimed along the light."""
    out = server.boxes_at_blender_power("<scene>" + _box("light_18_blue_pool") + "\n</scene>",
                                        [{"id": "light_18_blue_pool", "metadata": {"light": dict(_SPOT)}}], math.pi)
    m = server.DELTA_LIGHT.search(out)
    assert m and m.group(1) == "spot" and m.group(2) == "light_18_blue_pool" and "<shape" not in out
    rgb = [float(v) for v in re.search(r'name="intensity" value="([^"]+)"', out).group(1).split()]
    assert math.isclose(rgb[2], 1000.0 / (4 * math.pi), rel_tol=1e-4) and math.isclose(rgb[0] / rgb[2], 0.18, rel_tol=1e-3)
    assert float(re.search(r'name="cutoff_angle" value="([^"]+)"', out).group(1)) == 29.0
    c = math.cos(math.radians(29.0))
    beam = float(re.search(r'name="beam_width" value="([^"]+)"', out).group(1))
    assert math.isclose(math.cos(math.radians(beam)), c + (1 - c) * 0.9, rel_tol=1e-4)
    o = [float(v) for v in re.search(r'origin="([^"]+)"', out).group(1).split(",")]
    t = [float(v) for v in re.search(r'target="([^"]+)"', out).group(1).split(",")]
    assert o == [5.75, 3.242, 28.15] and np.allclose(np.subtract(t, o), [0, -1, 0])   # plan (x, y, up) -> (x, up, y), down
    # it loads, and its intensity goes behind the per-band levels as an area light's radiance does
    banded = server.band_lights_text(out, {}, {})
    assert '<texture name="intensity" type="bandscale">' in banded and 'id="light_rgb_fixture"' in banded


def test_point_lights_and_a_sun_box():
    point = dict(_SPOT, type="POINT", radius_m=0.0, spot_size_deg=None, energy=100.0)
    out = server.boxes_at_blender_power("<scene>" + _box("light_1_p") + "\n</scene>",
                                        [{"id": "light_1_p", "metadata": {"light": point}}], math.pi)
    assert '<emitter type="point" id="light_1_p">' in out and 'x="5.750000" y="3.242000" z="28.150000"' in out
    ball = dict(point, radius_m=0.05)   # Cycles 4's sphere light: radiance x pi r^2 = the point's intensity
    out = server.boxes_at_blender_power("<scene>" + _box("light_1_p") + "\n</scene>",
                                        [{"id": "light_1_p", "metadata": {"light": ball}}], math.pi)
    rad = float(re.search(r'name="radiance" value="([^"]+)"', out).group(1).split()[2])
    assert '<shape type="sphere" id="light_1_p">' in out and math.isclose(rad * math.pi * 0.05 ** 2, 100 / (4 * math.pi), rel_tol=1e-3)
    sun = {"type": "SUN", "energy": 3.0, "color": [1, 1, 1], "position": [0, 0, 9], "direction": [0, 0, -1]}
    scene = '<scene>\n  <emitter type="directional">\n  </emitter>' + _box("light_2_sun") + "\n</scene>"
    assert 'id="light_2_sun"' not in server.boxes_at_blender_power(scene, [{"id": "light_2_sun", "metadata": {"light": sun}}])


def test_an_area_light_faces_its_own_way():
    """A wall washer (shining along +x) turns its rectangle to face +x; one shining down keeps the converter's turn."""
    assert server.area_rotation_xml({"direction": [0.0, 0.0, -1.0]}) is None
    m = np.array([float(v) for v in re.search(r'value="([^"]+)"', server.area_rotation_xml({"direction": [1.0, 0.0, 0.0]}))
                  .group(1).split()]).reshape(4, 4)
    assert np.allclose(m[:3, 2], [1, 0, 0]) and np.isclose(np.linalg.det(m[:3, :3]), 1.0)
    # from the converter's basis (columns: the light's x, y, z in the scene's frame; it shines along -z)
    b = np.stack([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]], 1)   # its z is the scene's +y: it shines down
    m = np.array([float(v) for v in re.search(r'value="([^"]+)"', server.area_rotation_xml({"basis": b.tolist()}))
                  .group(1).split()]).reshape(4, 4)
    assert np.allclose(m[:3, 2], [0, -1, 0]) and np.allclose(m[:3, 0], b[:, 0])


def test_viewer_passes_double_the_running_total():
    from opticalnav_sim import gui

    s = gui.Session.__new__(gui.Session)
    s.pass_spp, s.max_pass_spp, s.target_spp, s.spp_issued = 16, 128, 1024, 0
    sizes, totals = [], []
    while s.spp_issued < s.target_spp:
        n = s._next_pass_spp()
        sizes.append(n)
        s.spp_issued += n
        totals.append(s.spp_issued)
    assert totals[:5] == [16, 32, 64, 128, 256] and sizes == [16, 16, 32, 64, 128] + [128] * 6  # 16, 32, 64, 128 ...
    assert totals[-1] == 1024 and all(n % 16 == 0 for n in sizes)  # the server replays its 16 spp recording
    s.pass_spp, s.target_spp, s.spp_issued = 16, 40, 32  # a target that is not a power of two: no overshoot of a whole pass
    assert s._next_pass_spp() == 16


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")


class SpawnClient(FakeClient):
    """A scene packed without a navigation graph: no connectivity, spawn points in scene.json."""

    def connectivity(self, scan):
        raise AssertionError("a spawn-only scene has no connectivity to fetch")

    def meta(self, scan):
        return {"camera": {"mount": MOUNT}, "graph": None,
                "spawn": [{"position": [1.0, -2.0, 1.5], "heading_deg": 90.0}, {"position": [3.0, 0.0, 1.5]}]}


def test_spawn_points_stand_in_for_a_missing_graph():
    sim = MatterSim.Simulator()
    sim.setCameraResolution(64, 48)
    sim.initialize()
    sim._client = SpawnClient([])
    graph = sim._graph("scene")
    assert graph.ids == ["spawn_0", "spawn_1"] and graph.adjacent == [[], []]
    assert math.isclose(graph.headings[0], math.pi / 2) and graph.headings[1] == 0.0
    sim.newEpisode(["scene"], ["spawn_1"], [0.0], [0.0])
    st = sim.getState()[0]
    assert (st.location.x, st.location.y) == (3.0, 0.0) and [c.viewpointId for c in st.navigableLocations] == ["spawn_1"]
    sim.teleport(["scene"], [[1.2, -2.1, 1.4]], [0.0], [0.0])  # free movement snaps to the nearest spawn id
    assert sim.getState()[0].location.viewpointId == "spawn_0"


def test_base_only_scene_gets_synthetic_variants():
    """A scene packed with base alone gets perturbed (its pool's share) and active_polar (the dataset's flash) on
    the same scene file; one with dataset mirrors but no flash gets the flash on the perturbed file."""
    meta = {"variants": {"base": {"xml": "base.xml"}}}
    assert server.synthesize_variants(meta, has_pool=True, has_nocaustics=True) == ["perturbed", "active_polar"]
    v = meta["variants"]
    assert v["perturbed"]["xml"] == v["active_polar"]["xml"] == "base.xml"
    assert v["perturbed"]["pool_share"] == v["active_polar"]["pool_share"] == list(server.SYNTHETIC_POOL_SHARE)
    assert v["active_polar"]["flash"]["synthetic"] and "flash_xml" not in v["active_polar"]
    meta = {"variants": {"base": {"xml": "base.xml"}, "perturbed": {"xml": "perturbed.xml"}}}
    assert server.synthesize_variants(meta, has_pool=True, has_nocaustics=True) == ["active_polar"]
    assert meta["variants"]["active_polar"]["xml"] == "perturbed.xml" and meta["variants"]["active_polar"]["pool_share"] is None
    lit = {"variants": {"base": {"xml": "base.xml"}, "active_polar": {"xml": "a.xml", "flash": {"distance_m": 0.2}}}}
    assert server.synthesize_variants(lit, True, True) == ["perturbed"]  # a dataset flash is kept as it is
    assert server.synthesize_variants({"variants": {"base": {"xml": "b.xml"}}}, False, False) == []
    text = server.flash_scene_text("<scene>\n</scene>", server.SYNTHETIC_FLASH)
    shape = server.ASSIST_SHAPE.search(text)
    assert shape and 'id="camera_assist_light"' in shape.group(0) and 'type="polarized_area"' in text
    assert "0.06 0 0 0 0 0.04 0 0 0 0 -1 0.2" in text and text.rstrip().endswith("</scene>")


def test_rig_offsets_move_along_the_level_view():
    """Flash and camera offsets are [right, up, forward] of the observer's level view, whatever the pitch."""
    c2w = frames.camera_at_position((1.0, 2.0, 1.5), math.radians(30.0), math.radians(-25.0), MOUNT)
    right, level_fwd = c2w[:3, 0], np.array([math.sin(frames.yaw_from_heading(math.radians(30.0))), 0.0,
                                             math.cos(frames.yaw_from_heading(math.radians(30.0)))])
    assert np.allclose(server.level_offset(c2w, (0.0, 0.0, 1.0)), level_fwd)
    assert np.allclose(server.level_offset(c2w, (1.0, 0.0, 0.0)), right / np.linalg.norm(right))
    assert np.allclose(server.level_offset(c2w, (0.0, 0.3)), [0.0, 0.3, 0.0])  # two values: no forward
    sim = MatterSim.Simulator()
    sim.setCameraResolution(64, 48)
    sim.initialize()
    sim._client = SpawnClient([])
    sim.newEpisode(["scene"], ["spawn_1"], [0.5], [0.0])
    st = sim.getState()[0]
    before = sim._camera(st)
    sim.setCameraOffset(0.1, 0.2, 0.3)
    after = sim._camera(st)
    shift = after[:3, 3] - before[:3, 3]
    assert np.allclose(shift, server.level_offset(before, (0.1, 0.2, 0.3)), atol=1e-9)
    assert after[1, 2] > before[1, 2]  # raised: the rig looks further down (camera back axis tilts up)
    rig = sim.rig("scene")
    assert rig["camera_offset"] == [0.1, 0.2, 0.3] and rig["mount_xyz_m"] == MOUNT["xyz_m"] and rig["flash"] is None


def test_room_map_drawn_in_the_r2r_frame():
    from opticalnav_sim.gui import room_map_r2r
    data = {"rooms": [{"id": "bedroom_0/0", "type": "bedroom", "area_m2": 4.0, "centroid": [1.0, 2.0],
                       "polygons": [[[0, 1], [2, 1], [2, 3], [0, 3]]]}],
            "connections": [{"rooms": ["bedroom_0/0", "hallway_0/0"], "kind": "Door", "midpoint": [2.0, 2.0],
                             "passage_width_m": 0.9}, {"rooms": ["a", "b"], "kind": "Open"}]}
    out = room_map_r2r(data)
    assert out["rooms"][0]["centroid"] == [1.0, -2.0] and out["rooms"][0]["polygons"][0][2] == [2.0, -3.0]
    assert out["connections"] == [{"rooms": ["bedroom_0/0", "hallway_0/0"], "kind": "Door", "midpoint": [2.0, -2.0],
                                   "width_m": 0.9}]  # a passage without a midpoint has nowhere to be drawn


def test_cycles_frame_maps_blender_to_mitsuba():
    """sim_v2a_REF_PH19: Blender light (2, 0, 2.32) is the importer's light_0 at plan (8.75, 4.45, 2.56), Mitsuba (8.75, 2.56, 4.45);
    the light at Blender y = -1.5 sits at plan y 5.95 (the importer flips y: plan y = oy - by)."""
    from opticalnav_sim import cycles_backend as cb
    to_mitsuba = np.linalg.inv(cb.mitsuba_to_blender((6.75, 4.45, 0.24)))
    assert np.allclose(to_mitsuba @ [2.0, 0.0, 2.32, 1.0], [8.75, 2.56, 4.45, 1.0])
    assert np.allclose(to_mitsuba @ [-3.0, -1.5, 2.32, 1.0], [3.75, 2.56, 5.95, 1.0])
    assert np.isclose(np.linalg.det(cb.mitsuba_to_blender((1, 2, 3))[:3, :3]), 1.0)  # a rotation: nothing mirrored
    # the camera of the pack's PH19 spawn (heading 90: looking along plan +x) looks along Blender +x, level to 8.5 degrees down
    c2w = frames.camera_at_position((8.0, -4.45, 1.5), math.radians(90.0), 0.0, MOUNT)
    cam = cb.blender_camera(c2w, (6.75, 4.45, 0.24))
    assert np.allclose(cam[:3, 3], [1.25, 0.0, 1.26])
    forward = -cam[:3, 2]
    assert forward[0] > 0.98 and abs(forward[1]) < 1e-9 and forward[2] < 0
    assert np.allclose(cam[:3, 0], [0.0, -1.0, 0.0])  # right: Blender -y (plan +y)
    assert np.isclose(np.linalg.det(cam[:3, :3]), 1.0)


def test_cycles_view_needs_a_blend_and_rgb(tmp_path):
    """A view asking for renderer cycles is refused for a scene without a .blend and for the near-infrared band."""
    r = object.__new__(server.Renderer)
    r.meta = {"plain": {"variants": {"base": {}}}, "withblend": {"variants": {"base": {}}, "blend": {"file": "b.blend", "origin_offset": [0, 0, 0]}}}
    r.pack_of, r.pack = {}, tmp_path
    assert r.blend_of("plain") is None and r.blend_of("withblend") is None  # no file on disk
    (tmp_path / "scenes" / "withblend").mkdir(parents=True)
    (tmp_path / "scenes" / "withblend" / "b.blend").write_bytes(b"BLENDER")
    path, offset = r.blend_of("withblend")
    assert path.name == "b.blend" and offset == (0.0, 0.0, 0.0)


def test_attach_blend_finds_the_promoted_file(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import attach_blend
    blend = tmp_path / "PH19_passed_r004.blend"
    blend.write_bytes(b"BLENDER")
    tsv = tmp_path / "promoted.tsv"
    tsv.write_text(f"indoor_outdoor\tid\tround\tpromoted_at\tpassed_blend\nindoor\tREF_PH19\tr004\t2026-10-31\t{blend}\n"
                   f"indoor\tREF_PH20\tr001\t2026-10-31\t{tmp_path / 'missing.blend'}\n")
    assert attach_blend.find_source("sim_v2a_REF_PH19", tsv) == blend
    assert attach_blend.find_source("sim_v2a_REF_PH20", tsv) is None  # listed, but the file is gone
    assert attach_blend.find_source("sim_v2a_REF_PH99", tsv) is None


def test_synthetic_variants_of_an_own_scene_are_own_scenes():
    """The viewer's flash switch asks for active_polar, a variant the server makes up (protocol active_polar_flash...):
    on a scene staged without a render it must still get the own-scene looks (light boxes at Blender power, sky, fill)."""
    r = object.__new__(server.Renderer)
    meta = {"variants": {"base": {"xml": "base.xml", "protocol": "staged_without_render_v1"}}}
    server.synthesize_variants(meta, True, True)
    r.meta = {"own": meta, "dataset": {"variants": {"base": {"xml": "b.xml", "protocol": "dataset_v1"}}}}
    assert {"perturbed", "active_polar"} <= set(meta["variants"])
    assert all(r.own_scene("own", v) for v in ("base", "perturbed", "active_polar"))
    assert not r.own_scene("dataset", "base")


def test_cycles_reads_blenders_uncompressed_exr(tmp_path):
    """cycles_backend.read_exr parses the worker's EXR (uncompressed 32-bit scanlines, channels A, B, G, R) without OpenEXR."""
    import struct
    from opticalnav_sim import cycles_backend as cb
    w, h = 5, 3
    rgb = np.random.default_rng(0).random((h, w, 3)).astype("<f4")
    alpha = np.ones((h, w), "<f4")

    def attr(name, kind, payload):
        return name.encode() + b"\0" + kind.encode() + b"\0" + struct.pack("<i", len(payload)) + payload
    chans = b"".join(n.encode() + b"\0" + struct.pack("<iBBBBii", 2, 0, 0, 0, 0, 1, 1) for n in "ABGR") + b"\0"
    box = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    header = (attr("channels", "chlist", chans) + attr("compression", "compression", b"\0") + attr("dataWindow", "box2i", box)
              + attr("displayWindow", "box2i", box) + b"\0")
    base = 8 + len(header) + 8 * h
    blocks, table = b"", b""
    for y in range(h):
        table += struct.pack("<Q", base + len(blocks))
        blocks += struct.pack("<ii", y, 4 * w * 4) + b"".join(p.tobytes() for p in (alpha[y], rgb[y, :, 2], rgb[y, :, 1], rgb[y, :, 0]))
    path = tmp_path / "f.exr"
    path.write_bytes(b"v/1\x01" + struct.pack("<i", 2) + header + table + blocks)
    assert np.array_equal(cb.read_exr(str(path)), rgb)


def test_direct_scenes_light_at_blenders_measured_power():
    """Measured against Cycles (a lone light over a Lambertian plane): an area light's radiance is W / (pi A) and a point or spot
    light's intensity W / (4 pi) W/sr, pi times the importer-era formulas. watt_gain=pi (the scenes converted from their .blend)
    gives the measured value, 1 keeps the old one."""
    xml = ('<scene version="3.0.0">\n  <!--opticalnav-obj:{"id":"light_0_al","type":"landmark","label":"light:al","is_emitter":true,'
           '"emitter_radiance":[2.125,2.125,2.125],"emitter_intensity":1.0,"geometry":{"center":[0,0],"size_m":[0.6,0.08,0.6],'
           '"base_height_m":2.5},"metadata":{"light":{"type":"AREA","energy":45.0,"color":[1,1,1],"position":[0,0,2.5],'
           '"direction":[0,0,-1],"area_shape":"DISK","area_size_m":[0.18,0.18]}}}-->\n'
           '  <shape type="rectangle" id="light_0_al">\n    <transform name="to_world">\n      <scale x="0.300000" y="0.300000" />\n'
           '      <rotate x="1" angle="90" />\n      <translate x="0" y="2.51" z="0" />\n    </transform>\n'
           '    <emitter type="area">\n      <rgb name="radiance" value="2.125 2.125 2.125" />\n    </emitter>\n  </shape>\n</scene>\n')
    area = math.pi * 0.09 ** 2

    def radiance(gain):
        text, _ = server.lamp_lights_text(xml, None, True, None, True, watt_gain=gain)
        return float(re.search(r'<rgb name="radiance" value="([\d.]+)', text).group(1))
    assert math.isclose(radiance(math.pi), 45.0 / (math.pi * area), rel_tol=2e-3)
    assert math.isclose(radiance(1.0), 45.0 / (math.pi ** 2 * area), rel_tol=2e-3)


def test_blend_scenes_ids_lists_and_cache_stamp(tmp_path):
    """.blend scenes: ids from file names, the listed files of a dir and of robomituba's tsv, and the conversion stamp (size, mtime, converter)."""
    from opticalnav_sim import blend_scenes
    f = tmp_path / "PH19 passed r4.blend"
    f.write_bytes(b"BLENDER")
    assert blend_scenes.scene_id(f) == "blend_PH19_passed_r4"
    assert blend_scenes.parse_spec(f"mine={f}") == ("mine", f.resolve())
    tsv = tmp_path / "list.tsv"
    tsv.write_text(f"indoor_outdoor\tid\tround\tpromoted_at\tpassed_blend\nindoor\tREF_X1\tr1\t2026\t{f}\n")
    assert blend_scenes.listed([str(tmp_path)], [str(tsv)]) == {"blend_PH19_passed_r4": f.resolve(), "blend_REF_X1": f}
    pack = tmp_path / "pack"
    scene = pack / "scenes" / "s1"
    scene.mkdir(parents=True)
    (scene / "base.xml").write_text("<scene/>")
    assert not blend_scenes.up_to_date(pack, "s1", f)  # no stamp yet
    st = f.stat()
    (scene / ".source.json").write_text(json.dumps({"blend": str(f.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                                                    "converter": blend_scenes.converter_version()}))
    assert blend_scenes.up_to_date(pack, "s1", f.resolve())
    assert blend_scenes.stale(pack) == []
    (scene / ".source.json").write_text(json.dumps({"blend": str(f.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                                                    "converter": "an older converter"}))
    assert not blend_scenes.up_to_date(pack, "s1", f.resolve())               # another converter: converted again by a tool
    assert blend_scenes.up_to_date(pack, "s1", f.resolve(), any_converter=True)   # ... but a server serves it as it is
    assert blend_scenes.stale(pack) == ["s1"]
    f.write_bytes(b"BLENDER2")  # the file changed: converted again, whichever converter
    assert not blend_scenes.up_to_date(pack, "s1", f.resolve())
    assert not blend_scenes.up_to_date(pack, "s1", f.resolve(), any_converter=True)


def test_one_server_with_shader_reordering_per_gpu(tmp_path):
    """Two servers with SER on kill each other (CUDA 700): the second one is told, another GPU or a freed lock is not."""
    first = server.ser_lock("0", tmp_path)
    assert first is not None and server.ser_lock("0", tmp_path) is None
    assert server.ser_lock("1", tmp_path) is not None
    first.close()                                          # the first server ended
    assert server.ser_lock("0", tmp_path) is not None


def test_shared_temp_file_is_never_seen_half_written(tmp_path, monkeypatch):
    """Servers started together write the same temp files: a reader gets a whole file, at the same path every time."""
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    path = server.shared_temp_file("shared.ply", lambda p: p.write_text("old"))
    assert path == tmp_path / "shared.ply" and path.stat().st_mode & 0o777 == 0o644

    def slow(p):
        assert p.suffix == ".ply" and p != path
        p.write_text("n")
        assert path.read_text() == "old"
        p.write_text("new")

    assert server.shared_temp_file("shared.ply", slow) == path and path.read_text() == "new"
    with pytest.raises(OSError):
        server.shared_temp_file("shared.ply", lambda p: (_ for _ in ()).throw(OSError("disk full")))
    assert path.read_text() == "new" and [f.name for f in tmp_path.iterdir()] == ["shared.ply"]


def test_despeckle_lowers_lone_fireflies_and_keeps_bright_regions():
    """Before the denoiser: a pixel far above all its neighbours goes down to them; a bright patch stays."""
    from opticalnav_sim.server import despeckle
    img = np.full((40, 50, 3), 0.1, np.float32)
    img[10, 10] = 50.0               # a firefly
    img[20:26, 30:36] = 5.0          # a lamp seen directly
    out = despeckle(img)
    assert np.allclose(out[10, 10], 0.1) and np.allclose(out[22, 32], 5.0) and np.allclose(out[0, 0], 0.1)
    grey = img[..., 0].copy()
    assert np.isclose(despeckle(grey)[10, 10], 0.1)
