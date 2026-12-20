"""Export the scene exactly as the render server loads it (its text transforms included) for the Falcor backend:
<out>/geometry.npz  every mesh (world space; a shapegroup's meshes in their group's space), faces, normals, uvs
<out>/scene.json    meshes -> material tree, instancers -> (group, matrices), emitters, the sky and sun
<out>/tex/*.npy     bitmap textures (as Mitsuba holds them)
Material values are read in the RGBN variant: every spectrum is 4 numbers (R, G, B, NIR).
Usage (in the render env, like the recording scripts): python export_scene.py <scene name> <out dir>"""
import sys, os, json, re, hashlib, threading
import numpy as np
sys.path.insert(0, os.environ.get("REPO", "/root/opticalnav_rb"))
from pathlib import Path
from opticalnav_sim import server as S

SCAN, OUT = sys.argv[1], Path(sys.argv[2]).resolve()
(OUT / "tex").mkdir(parents=True, exist_ok=True)
captured = {}
_load = S.load_scene
def load_scene(mi, text, parallel=False):
    scene = _load(mi, text, parallel)
    captured.setdefault("scene", scene); captured.setdefault("text", text); captured.setdefault("variant", mi.variant())
    return scene
S.load_scene = load_scene

XML = SCAN.endswith(".xml")  # a plain Mitsuba file (small test scenes): loaded and rendered as it is, no server
r = None if XML else S.Renderer([Path("/root/opticalnav_loadfix_packs/blend-cache").resolve()], None, 1, "auto", None, ("rgb",),
               kernel_history=False, freeze_spp=64, ser=False, default_depth=10, lamp_power="blender", alpha_power=2.0, fill_gain=2.0)


def arr(v):
    a = np.array(v)
    return a.astype(np.float32) if a.dtype.kind == "f" else a


def node_type(keys: set) -> str:
    """A BSDF's type from the names of its parameters (Mitsuba's traverse names)."""
    if "brdf_0" in keys: return "twosided"
    if "weight" in keys and "bsdf_0" in keys: return "blendbsdf"
    if "normalmap" in keys: return "normalmap"
    if "nested_texture" in keys or "scale" in keys: return "bumpmap"
    if "k" in keys: return "roughconductor" if "alpha" in keys or "alpha_u" in keys else "conductor"
    if "diffuse_reflectance" in keys and "eta" in keys: return "pplastic"
    if "eta" in keys: return "dielectric"
    if "reflectance" in keys: return "diffuse"
    return "unknown"


def tree(params: dict, prefix: str, textures: dict):
    """{type, params} of the BSDF at ``prefix`` (its traverse keys start with prefix + '.')."""
    sub = {k[len(prefix) + 1:]: v for k, v in params.items() if k.startswith(prefix + ".")}
    heads = {k.split(".")[0] for k in sub}
    node = {"type": node_type(heads)}
    for h in sorted(heads):
        leaf = {k[len(h) + 1:]: v for k, v in sub.items() if k.startswith(h + ".")}
        if h.startswith(("bsdf_", "brdf_")) or h == "nested_bsdf":
            node[h] = tree(params, f"{prefix}.{h}", textures)
        elif not leaf:  # a scalar parameter (bsdf.eta, bsdf.scale)
            node[h] = arr(sub[h]).ravel().tolist()
        elif "data" in leaf:  # a bitmap
            a = arr(leaf["data"]); key = hashlib.sha1(a.tobytes()).hexdigest()[:16]
            if key not in textures:
                np.save(OUT / "tex" / f"{key}.npy", a); textures[key] = list(a.shape)
            node[h] = {"bitmap": key, "to_uv": arr(leaf["to_uv"].matrix if hasattr(leaf.get("to_uv"), "matrix") else leaf.get("to_uv", np.eye(3))).tolist()}
        elif "preview" in leaf or any(k.startswith("img") for k in leaf):  # a Cycles node program: its constant preview for now
            p = leaf.get("preview.value", leaf.get("preview"))
            node[h] = {"cyclestex": True, "preview": arr(p).ravel().tolist() if p is not None else None}
        elif "value" in leaf:
            node[h] = arr(leaf["value"]).ravel().tolist()
        else:  # a wrapper (rgb2nir: nested, override, affine_a/b, low, high): bitmaps saved, scalars kept
            d = {}
            for k, v in leaf.items():
                if k.endswith(".data"):
                    a = arr(v); key = hashlib.sha1(a.tobytes()).hexdigest()[:16]
                    if key not in textures:
                        np.save(OUT / "tex" / f"{key}.npy", a); textures[key] = list(a.shape)
                    d.setdefault(k[:-5], {})["bitmap"] = key
                elif k.endswith(".to_uv"):
                    d.setdefault(k[:-6], {})["to_uv"] = arr(v.matrix if hasattr(v, "matrix") else v).tolist()
                elif not hasattr(v, "matrix"):
                    a = arr(v).ravel()
                    d[k] = a.tolist() if a.size <= 64 else f"<{a.size} values>"
            node[h] = d
    return node


def emission(e, m):
    """m["emission"]: the emitter's radiance as this view set it (bandscale: nested x its band uniform; lamps: 0)."""
    if e is None:
        return
    ep = {k: v for k, v in __import__("mitsuba").traverse(e).items()}
    if "radiance.nested.value" in ep:
        m["emission"] = (arr(ep["radiance.nested.value"]).ravel() * float(np.ravel(arr(ep.get("radiance.rgb.value", 1.0)))[0])).tolist()
        m["emission_nir_scale"] = float(np.ravel(arr(ep.get("radiance.nir.value", 0.0)))[0])
    elif "radiance.value" in ep:
        m["emission"] = arr(ep["radiance.value"]).ravel().tolist()


def unit_shape(kind, n=48):
    """(points, faces) of Mitsuba's unit disk / rectangle (z = 0, facing +z) or unit sphere (facing out)."""
    if kind == "rectangle":
        return np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float), np.array([[0, 1, 2], [0, 2, 3]])
    if kind == "disk":
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        p = np.concatenate([[[0, 0, 0]], np.stack([np.cos(a), np.sin(a), 0 * a], 1)])
        return p, np.array([[0, 1 + j, 1 + (j + 1) % n] for j in range(n)])
    th, ph = np.meshgrid(np.linspace(0, np.pi, n // 2 + 1), np.linspace(0, 2 * np.pi, n + 1), indexing="ij")
    p = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
    W = n + 1
    f = [[i * W + j, (i + 1) * W + j, (i + 1) * W + j + 1] for i in range(n // 2) for j in range(n)] + \
        [[i * W + j, (i + 1) * W + j + 1, i * W + j + 1] for i in range(n // 2) for j in range(n)]
    return p, np.array(f)


def work():
    try:
        import mitsuba as mi
        if XML:  # the reference: argv[3:] = spp ox oy oz tx ty tz W H (the camera looks at t)
            mi.set_variant("cuda_rgbn")
            text = Path(SCAN).read_text(); os.chdir(Path(SCAN).parent); scene = mi.load_file(Path(SCAN).name)
            if len(sys.argv) > 3:
                spp, e, W, H = int(sys.argv[3]), [float(x) for x in sys.argv[4:10]], int(sys.argv[10]), int(sys.argv[11])
                sensor = mi.load_dict({"type": "perspective", "fov": 60.0, "fov_axis": "x",
                                       "to_world": mi.ScalarTransform4f().look_at(origin=e[:3], target=e[3:], up=[0, 1, 0]),
                                       "film": {"type": "hdrfilm", "width": W, "height": H, "rfilter": {"type": "box"}}})
                import time; mi.render(scene, sensor=sensor, spp=4); t0 = time.time()
                img = np.array(mi.render(scene, sensor=sensor, spp=spp))
                print(f"[export] mitsuba {spp} spp {time.time() - t0:.2f}s", flush=True)
                np.save(OUT / "mi_ref.npy", img.astype(np.float32))
        else:
            # a plain view, as mi_view.py renders the Mitsuba reference: the sky and light uniforms are what that view sets
            v = {"scan": SCAN, "variant": "base", "mode": "rgb", "camera_to_world": np.eye(4).tolist(), "width": 64,
                 "height": 48, "hfov_deg": 60.0, "spp": 1, "denoise": False}
            r.render_views([v], np.float32)
            scene, text = captured["scene"], captured["text"]
        (OUT / "scene.xml").write_text(text)
        P = mi.traverse(scene); params = dict(P.items())
        # the sky as the view rendered it: the file in the text is a blank (all ones) image, the server writes the real
        # pixels and scale into the emitter after load (server.blank_env_file, _write_look)
        if "environment.data" in params:
            # resampled in Falcor's lat-long convention (EnvMap: u = (1 + atan2(x, -z) / pi) / 2, v = acos(y) / pi) by
            # evaluating Mitsuba's emitter itself: its to_world, scale and pixel layout come along
            em = next(e for e in scene.emitters() if e.id() == "environment")
            Hh, Ww = 512, 1024
            v_, u_ = np.meshgrid((np.arange(Hh) + 0.5) / Hh, (np.arange(Ww) + 0.5) / Ww, indexing="ij")
            th, ph = v_.ravel() * np.pi, (2 * u_.ravel() - 1) * np.pi
            d = np.stack([np.sin(th) * np.sin(ph), np.cos(th), -np.sin(th) * np.cos(ph)])
            si = mi.SurfaceInteraction3f(); si.wi = mi.Vector3f(*(-d).astype(np.float32))
            env = np.array(em.eval(si)).T.reshape(Hh, Ww, -1)
            mi.Bitmap(np.ascontiguousarray(env[..., :3]).astype(np.float32)).write(str(OUT / "env.exr"))
            np.save(OUT / "env_nir.npy", env[..., 3].astype(np.float32)) if env.shape[-1] > 3 else None
            print("[export] env mean", env[..., :3].mean(), "to_world", arr(params["environment.to_world"].matrix if hasattr(params.get("environment.to_world"), "matrix") else params.get("environment.to_world", np.eye(4))).round(3).tolist(), flush=True)
        geo, textures, meshes, inst = {}, {}, [], []
        for key in sorted(k[: -len(".vertex_positions")] for k in params if k.endswith(".vertex_positions")):
            i = len(meshes)
            geo[f"p{i}"] = arr(params[key + ".vertex_positions"]).reshape(-1, 3)
            geo[f"f{i}"] = arr(params[key + ".faces"]).reshape(-1, 3).astype(np.uint32)
            for a, n in (("vertex_normals", 3), ("vertex_texcoords", 2)):
                if key + "." + a in params and len(params[key + "." + a]):
                    geo[f"{a[7]}{i}"] = arr(params[key + "." + a]).reshape(-1, n)
            node = P.properties[key + ".vertex_positions"][2]  # shared BSDFs / emitters are traversed under their own ids
            bid = key + ".bsdf" if any(k.startswith(key + ".bsdf.") for k in params) else (node.bsdf().id() if node.bsdf() else "")
            # every BSDF traversed on its own: a shared one (or a shared nested one) appears once in the scene's traversal,
            # under whichever shape came first
            b = node.bsdf()
            m = {"key": key, "bsdf": tree({"B." + k: v for k, v in mi.traverse(b).items()}, "B", textures) if b else None,
                 "bsdf_id": b.id() if b else ""}
            emission(node.emitter(), m)
            meshes.append(m)
        # analytic shapes (Mitsuba disk / rectangle / sphere: the hidden helper lights, lamp globes) as meshes
        kinds = dict((i, t) for t, i in re.findall(r'<shape type="(disk|rectangle|sphere)" id="([^"]+)"', text))
        for sh in scene.shapes():
            if sh.id() not in kinds:
                continue
            i, kind = len(meshes), kinds[sh.id()]
            p, f = unit_shape(kind)
            if kind == "sphere":
                body = text[text.index(f'id="{sh.id()}"'):]; body = body[:body.index("</shape>")]
                c = re.search(r'name="center" x="([^"]+)" y="([^"]+)" z="([^"]+)"', body)
                rad = re.search(r'name="radius" value="([^"]+)"', body)
                if c:
                    p = p * float(rad.group(1) if rad else 1.0) + np.array([float(x) for x in c.groups()])
                else:
                    M = np.array(mi.traverse(sh)["to_world"].matrix, np.float64).reshape(4, 4); p = p @ M[:3, :3].T + M[:3, 3]
            else:
                M = np.array(mi.traverse(sh)["to_world"].matrix, np.float64).reshape(4, 4); p = p @ M[:3, :3].T + M[:3, 3]
            geo[f"p{i}"], geo[f"f{i}"] = p.astype(np.float32), f.astype(np.uint32)
            b = sh.bsdf()
            m = {"key": sh.id(), "bsdf": tree({"B." + k: v for k, v in mi.traverse(b).items()}, "B", textures) if b else None,
                 "bsdf_id": b.id() if b else "", "analytic": kind, "hidden": sh.id().startswith(("light_hidden", "light_softbox"))}
            emission(sh.emitter(), m)
            meshes.append(m)
        for k in params:
            if k.endswith(".to_world_rows"):
                geo[f"r{len(inst)}"] = arr(params[k]).reshape(-1, 12); inst.append({"key": k[: -len(".to_world_rows")], "rows": f"r{len(inst)}", "count": len(geo[f"r{len(inst)}"])})
        groups = re.findall(r'<shape type="instancer" id="([^"]+)">\s*<ref id="([^"]+)"', text)
        for d in inst:
            d["group"] = dict(groups).get(d["key"])
        np.savez(OUT / "geometry.npz", **geo)
        lights = [{"key": k[: -len(".radiance.value")], "radiance": arr(v).ravel().tolist()} for k, v in params.items()
                  if k.endswith(".radiance.value") and ".emitter." not in k]
        json.dump({"scan": SCAN, "variant": mi.variant(), "meshes": meshes, "instancers": inst, "env": lights,
                   "textures": textures, "sun": re.findall(r'<emitter type="directional".*?</emitter>', text, re.S)},
                  open(OUT / "scene.json", "w"))
        print("[export]", len(meshes), "meshes", len(inst), "instancers", len(textures), "textures",
              sum(len(geo[f"f{i}"]) for i in range(len(meshes))), "faces", flush=True)
    except BaseException:
        import traceback; traceback.print_exc()
    os._exit(0)


if XML:
    work()
else:
    threading.Thread(target=work, daemon=True).start()
    r.executor.run_forever()
