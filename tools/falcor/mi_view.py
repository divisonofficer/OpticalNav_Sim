"""The same view rendered by the Mitsuba server (in process), timed. Usage: mi_view.py <scan> <out.npy> <spp> ox oy oz tx ty tz W H [mode]"""
import sys, os, time, threading
import numpy as np
sys.path.insert(0, "/root/opticalnav_rb")
from pathlib import Path
from opticalnav_sim import server as S
scan, out, spp = sys.argv[1], sys.argv[2], int(sys.argv[3]); e = [float(x) for x in sys.argv[4:10]]; W, H = int(sys.argv[10]), int(sys.argv[11])
mode = sys.argv[12] if len(sys.argv) > 12 else "rgb"
r = S.Renderer([Path("/root/opticalnav_loadfix_packs/blend-cache").resolve()], None, 1, "auto", None, ("polar", "rgb"),
               kernel_history=False, freeze_spp=64, ser=False, default_depth=10, lamp_power="blender", alpha_power=2.0, fill_gain=2.0)
o, t = np.array(e[:3]), np.array(e[3:]); d = (t - o) / np.linalg.norm(t - o); up = np.array([0, 1.0, 0])
left = np.cross(up, d); left /= np.linalg.norm(left); nu = np.cross(d, left)
c2w = np.eye(4); c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = left, nu, d, o
def work():
    global c2w
    try:
        if os.environ.get("ROUTE_K"):  # the robot camera's pose at route_drive.json[k] (hw world -> scene coords)
            import json, math
            from opticalnav_sim import hw
            from opticalnav_sim.hw import config, robots
            from opticalnav_sim.hw.transform import Transform
            class Client:
                last_timing = {}
                def meta(self, scene): return {}
                def register_body(self, name, links): return r.register_body(name, {"links": {}})
                def render(self, views, dtype="float32"): return r.render_views(views, np.float32)[0]
            world = hw.SimWorld(scene=scan, variant="base", client=Client())
            p = json.load(open("/tmp/claude-0/s/291680619947/scratchpad/vln/route_drive.json"))["poses"][int(os.environ["ROUTE_K"])]
            rs = robots.ranger_mini(); rs.visuals = lambda: {}
            base = world.spawn(rs, at=Transform((p[0], p[1], p[2]), (0.0, 0.0, math.degrees(p[3]))))
            cam = world.spawn(config.CAMERAS["jai_fs3200d"](drawn=False), attach_to=base, link="top_plate", mount=Transform((0.15, 0.0, 0.8)))
            vv, _, _ = world.view(cam, 4, 0.25, 1.0, mode="rgb")
            c2w = np.array(vv["camera_to_world"], np.float64)
            print("[pose]", " ".join(f"{x:.5f}" for x in list(c2w[:3, 3]) + list(c2w[:3, 3] + c2w[:3, 2]) + list(c2w[:3, 1])), flush=True)
        v = {"scan": scan, "variant": "base", "mode": mode, "camera_to_world": c2w.tolist(), "width": W, "height": H, "hfov_deg": 60.0,
             "spp": spp, "denoise": False}
        r.render_views([dict(v, spp=4)], np.float32)  # load and compile
        ts = []
        for s in range(3):
            t0 = time.time(); res = r.render_views([dict(v, seed=s)], np.float32)[0][0]; ts.append(time.time() - t0)
        img = np.asarray(res["rgb"] if "rgb" in res else res["radiance"], np.float32)
        np.save(out.replace(".npy", "_lin.npy"), np.asarray(res["radiance"], np.float32))  # linear radiance: same tone map as Falcor
        np.save(out, img); print(f"[mitsuba] {spp} spp {min(ts):.2f}s ({min(ts) / spp * 1000:.1f} ms/spp) {W}x{H} keys={list(res)}", flush=True)
    except BaseException:
        import traceback; traceback.print_exc()
    import subprocess  # this process's whole VRAM as the driver counts it
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    print("[mitsuba] process VRAM MiB", [l.split(",")[1].strip() for l in q.splitlines() if l.split(",")[0].strip() == str(os.getpid())], flush=True)
    os._exit(0)
threading.Thread(target=work, daemon=True).start()
r.executor.run_forever()
