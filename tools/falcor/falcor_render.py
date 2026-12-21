"""Render the converted scene with Falcor's PathTracer: one view, a given spp, timed. Usage:
python -I falcor_render.py <scene dir> <out.exr> <spp> [ox oy oz tx ty tz] [width height] [gpu]"""
import sys, os, time
import numpy as np
D, OUTP = sys.argv[1], sys.argv[2]
MARKS = [int(x) for x in sys.argv[3].split(",")]  # "4,8,16": one accumulation, a snapshot (and its time) at each count
SPP = MARKS[-1]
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
if os.environ.get("OPTICALNAV_FALCOR_PASS") == "OpticalNavPT" and os.environ.get('OPTICALNAV_FALCOR_BUILD'):
    # the scene's node programs as straight code (OPTICALNAV_CTGEN=0: the interpreter). ponytail: one file in the shared
    # build's shader dir, so concurrent runs of different scenes race; a per-scene include path if that ever happens
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ctgen
    cg = "/root/opticalnav_falcor/src/build/linux-gcc/bin/Release/shaders/RenderPasses/OpticalNavPT/CtGen.slang"
    src, k = ctgen.gen(__import__("pathlib").Path(D)) if os.environ.get("OPTICALNAV_CTGEN", "1") != "0" else \
        ("float3 ctRunGen(uint off, float3 p, float3 nrm, float2 uv) { return ctRun(off, p, nrm, uv); }\n", 0)
    open(cg, "w").write(src); print(f"[falcor] ctgen {k} programs", flush=True)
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
paused = 0.0
while (n < SPP) if not BUDGET else (time.time() - t < BUDGET):
    tb.frame(); n += 1
    if n in MARKS[:-1]:
        tb.device.wait() if hasattr(tb.device, "wait") else None
        el = time.time() - t - paused; t0 = time.time()
        np.save(OUTP.replace(".exr", f"_{n}spp.npy"), g.get_output("Acc.output").to_numpy())
        print(f"[falcor] mark {n} spp {el:.3f}s ({el / n * 1000:.1f} ms/spp)", flush=True); paused += time.time() - t0
SPP = n
tb.device.wait() if hasattr(tb.device, "wait") else None
dt = time.time() - t - paused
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
import subprocess  # this process's whole VRAM, as the driver counts it (other users' jobs excluded)
q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
print("[falcor] process VRAM MiB", [l.split(",")[1].strip() for l in q.splitlines() if l.split(",")[0].strip() == str(os.getpid())], flush=True)
if os.environ.get("OPTICALNAV_STATS"):  # Falcor's own memory accounting (MiB), nonzero entries
    st = tb.scene.stats
    st = {k: v for k, v in (st.items() if isinstance(st, dict) else vars(st).items())}
    def flat(d, pre=""):
        for k, v in d.items():
            if isinstance(v, dict): yield from flat(v, pre + k + ".")
            elif "Bytes" in k and v: yield pre + k, v / 2**20
    print("[stats]", " ".join(f"{k}={v:.0f}" for k, v in flat(st)), flush=True)
    print("[stats] counts", {k: v for k, v in st.items() if isinstance(v, int) and "Bytes" not in k and v}, flush=True)
