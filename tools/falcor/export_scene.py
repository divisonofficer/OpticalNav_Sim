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

SCAN, OUT = sys.argv[1], Path(sys.argv[2])
(OUT / "tex").mkdir(parents=True, exist_ok=True)
captured = {}
_load = S.load_scene
def load_scene(mi, text, parallel=False):
    scene = _load(mi, text, parallel)
    captured.setdefault("scene", scene); captured.setdefault("text", text); captured.setdefault("variant", mi.variant())
    return scene
S.load_scene = load_scene

r = S.Renderer([Path("/root/opticalnav_loadfix_packs/blend-cache").resolve()], None, 1, "auto", None, ("rgb",),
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


def work():
    try:
        from opticalnav_sim import hw
        class Client:
            last_timing = {}
            def meta(self, scene): return {}
            def register_body(self, name, links): return r.register_body(name, {"links": {}})
            def render(self, views, dtype="float32"): return r.render_views(views, np.float32)[0]
        from opticalnav_sim.hw import config, robots
        from opticalnav_sim.hw.transform import Transform
        world = hw.SimWorld(scene=SCAN, variant="base", client=Client())
        rs = robots.ranger_mini(); rs.visuals = lambda: {}
        sp = (world.meta.get("spawn_points") or [[0.0, 0.0, 0.0]])[0]
        base = world.spawn(rs, at=Transform(tuple(sp[:3]) if len(sp) >= 3 else (0.0, 0.0, 0.0)))
        cam = world.spawn(config.CAMERAS["jai_fs3200d"](drawn=False), attach_to=base, link="top_plate", mount=Transform((0.15, 0.0, 0.8)))
        v, _, _ = world.view(cam, 1, 0.05, 1.0, mode="rgb", denoise=False)
        world.client.render([v])
        import mitsuba as mi
        scene, text = captured["scene"], captured["text"]
        (OUT / "scene.xml").write_text(text)
        P = mi.traverse(scene); params = dict(P.items())
        # the sky as the view rendered it: the file in the text is a blank (all ones) image, the server writes the real
        # pixels and scale into the emitter after load (server.blank_env_file, _write_look)
        env = arr(params["environment.data"]) * float(np.ravel(arr(params.get("environment.scale", 1.0)))[0])
        mi.Bitmap(env[..., :3].astype(np.float32)).write(str(OUT / "env.exr"))
        print("[export] env mean", env[..., :3].mean(), flush=True)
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
            e = node.emitter()
            if e is not None:
                eid = key + ".emitter" if any(k.startswith(key + ".emitter.") for k in params) else e.id()
                R = eid + ".radiance"
                if R + ".nested.value" in params:  # bandscale: nested x the band's uniform as this view set it (lamps: 0)
                    m["emission"] = (arr(params[R + ".nested.value"]).ravel() *
                                     float(np.ravel(arr(params.get(R + ".rgb.value", 1.0)))[0])).tolist()
                    m["emission_nir_scale"] = float(np.ravel(arr(params.get(R + ".nir.value", 0.0)))[0])
                elif R + ".value" in params:
                    m["emission"] = arr(params[R + ".value"]).ravel().tolist()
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
        json.dump({"scan": SCAN, "variant": captured["variant"], "meshes": meshes, "instancers": inst, "env": lights,
                   "textures": textures, "sun": re.findall(r'<emitter type="directional".*?</emitter>', text, re.S)},
                  open(OUT / "scene.json", "w"))
        print("[export]", len(meshes), "meshes", len(inst), "instancers", len(textures), "textures",
              sum(len(geo[f"f{i}"]) for i in range(len(meshes))), "faces", flush=True)
    except BaseException:
        import traceback; traceback.print_exc()
    os._exit(0)


threading.Thread(target=work, daemon=True).start()
r.executor.run_forever()
