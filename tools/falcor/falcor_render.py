"""Render the converted scene with Falcor's PathTracer: one view, a given spp, timed. Usage:
python -I falcor_render.py <scene dir> <out.exr> <spp> [ox oy oz tx ty tz] [width height] [gpu]"""
import sys, os, time
import numpy as np
D, OUTP, SPP = sys.argv[1], sys.argv[2], int(sys.argv[3])
eye = [float(x) for x in sys.argv[4:10]] if len(sys.argv) >= 10 else [20.5, 1.0, 4.6, 20.5, 1.0, 5.6]
W, H = (int(sys.argv[10]), int(sys.argv[11])) if len(sys.argv) >= 12 else (640, 480)
GPU = int(sys.argv[12]) if len(sys.argv) >= 13 else 4
os.environ["OPTICALNAV_FALCOR_SCENE"] = D
if os.environ.get('OPTICALNAV_FALCOR_BUILD'):
    sys.path.insert(0, '/root/opticalnav_falcor/src/build/linux-gcc/bin/Release/python')
    import falcor
else:
    import falcorcomp as falcor
# OPTICALNAV_FALCOR_BUILD=1: our patched source build (glass lets shadow rays through) instead of the wheel
falcor.Logger.verbosity = falcor.Logger.Level.Warning
tb = falcor.Testbed(width=W, height=H, create_window=False, gpu=GPU)
t = time.time(); tb.load_scene("/root/opticalnav_falcor/opticalnav.pyscene"); load_s = time.time() - t
tb.resize_frame_buffer(W, H)
cam = tb.scene.camera
cam.position = falcor.float3(*eye[:3]); cam.target = falcor.float3(*eye[3:]); cam.up = falcor.float3(0, 1, 0)
cam.aspectRatio = W / H; cam.focalLength = 0.5 * cam.frameHeight * W / H / np.tan(np.radians(60.0) / 2)  # 60 deg horizontal fov (Mitsuba fov axis x)
tb.clock.pause()
g = tb.create_render_graph("PT")
g.create_pass("VBuffer", "VBufferRT", {"samplePattern": "Stratified", "sampleCount": 16, "useAlphaTest": True})
if os.environ.get("OPTICALNAV_FALCOR_PASS") == "OpticalNavPT":  # phase 2: Mitsuba's BSDFs, RGBN in one pass
    g.create_pass("PT", "OpticalNavPT", {"maxBounces": int(os.environ.get("OPTICALNAV_MAX_BOUNCES", "9")), "sceneDir": os.path.abspath(D), "envNir": 0.75,
                                         "clampIndirect": float(os.environ.get("OPTICALNAV_CLAMP", "0")), "debug": int(os.environ.get("OPTICALNAV_DEBUG", "0"))})
else:
    g.create_pass("PT", "PathTracer", {"samplesPerPixel": 1, "maxSurfaceBounces": 9, "useRussianRoulette": True})
g.create_pass("Acc", "AccumulatePass", {"enabled": True, "precisionMode": "Single"})
NO_VB = os.environ.get("OPTICALNAV_NO_VBUFFER") and os.environ.get("OPTICALNAV_FALCOR_PASS") == "OpticalNavPT"
if NO_VB:  # the pass traces its own primary rays: no second TLAS (the VBuffer's ray type count differs)
    g.remove_pass("VBuffer")
else:
    g.add_edge("VBuffer.vbuffer", "PT.vbuffer"); g.add_edge("VBuffer.viewW", "PT.viewW")
if os.environ.get("OPTICALNAV_FALCOR_PASS") != "OpticalNavPT":
    g.add_edge("VBuffer.mvec", "PT.mvec")
g.add_edge("PT.color", "Acc.input"); g.mark_output("Acc.output")
tb.render_graph = g
tb.frame()  # compile
t = time.time()
BUDGET = float(os.environ.get("OPTICALNAV_FALCOR_BUDGET", "0"))  # seconds: accumulate until then (equal-time runs)
n = 0
while (n < SPP) if not BUDGET else (time.time() - t < BUDGET):
    tb.frame(); n += 1
SPP = n
tb.device.wait() if hasattr(tb.device, "wait") else None
dt = time.time() - t
tb.capture_output(OUTP) if hasattr(tb, "capture_output") else None
img = g.get_output("Acc.output").to_numpy() if hasattr(g, "get_output") else None
if os.environ.get("DEBUG_OUT"):
    for name in ("VBuffer.viewW", "PT.color", "PT.albedo", "PT.guideNormal"):
        try:
            g.mark_output(name); tb.frame(); a = g.get_output(name).to_numpy(); np.save(f"/root/opticalnav_falcor/out/dbg_{name}.npy", a); print("[debug]", name, a.shape, a.dtype, float(np.abs(a.astype(np.float64)).mean()), flush=True)
        except Exception as e:
            print("[debug]", name, e, flush=True)
    print("[debug] lights", len(tb.scene.lights), "acc", float(np.abs(img).mean()), flush=True)
if img is not None:
    np.save(OUTP.replace(".exr", ".npy"), img)
print(f"[falcor] load {load_s:.1f}s render {SPP} spp {dt:.2f}s ({dt / SPP * 1000:.1f} ms/spp) {W}x{H}", flush=True)
if os.environ.get("OPTICALNAV_STATS"):  # Falcor's own memory accounting (MiB), nonzero entries
    st = tb.scene.stats
    st = {k: v for k, v in (st.items() if isinstance(st, dict) else vars(st).items())}
    def flat(d, pre=""):
        for k, v in d.items():
            if isinstance(v, dict): yield from flat(v, pre + k + ".")
            elif "Bytes" in k and v: yield pre + k, v / 2**20
    print("[stats]", " ".join(f"{k}={v:.0f}" for k, v in flat(st)), flush=True)
    print("[stats] counts", {k: v for k, v in st.items() if isinstance(v, int) and "Bytes" not in k and v}, flush=True)
