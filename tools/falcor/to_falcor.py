"""Our exported scene (export_scene.py: geometry.npz, scene.json, tex/) -> a Falcor scene (.pyscene + PLY + images).

Phase 1: Falcor's StandardMaterial (metallic-roughness), so Falcor's own PathTracer renders it. Mapping:
  twosided -> doubleSided; normalmap -> the normal texture; blendbsdf(w, base, metal) -> metallic = w (texture or value);
  pplastic / diffuse -> base color, IOR, roughness = sqrt(alpha); roughconductor / conductor -> base color = F0 from
  (eta, k) or its specular_reflectance; dielectric -> specular transmission 1, IOR eta.
``band``: "rgb" (R, G, B) or "nir" (the 4th lane of every value, rgb2nir rules for textures, in all three channels).
ponytail: Beckmann -> GGX and Falcor's diffuse are approximations; the exact BSDFs are phase 2 (a custom material).
Usage: python to_falcor.py <export dir> <out dir> <rgb|nir>"""
import sys, os, json, struct
from pathlib import Path
import numpy as np
from PIL import Image

SRC, OUT, BAND = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
(OUT / "ply").mkdir(parents=True, exist_ok=True); (OUT / "tex").mkdir(exist_ok=True)
meta = json.load(open(SRC / "scene.json"))
geo = np.load(SRC / "geometry.npz")
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def write_ply(path, p, f, n=None, t=None):
    if n is None and len(f):  # Mitsuba shades a mesh without normals flat; assimp would smooth it: give face normals
        e = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        n = np.repeat(e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-20), 3, 0)
        p = p[f].reshape(-1, 3); t = t[f].reshape(-1, 2) if t is not None else None
        f = np.arange(len(p), dtype=np.uint32).reshape(-1, 3)
    cols = [p] + ([n] if n is not None else []) + ([t] if t is not None else [])
    v = np.concatenate(cols, 1).astype("<f4")
    props = ["x", "y", "z"] + (["nx", "ny", "nz"] if n is not None else []) + (["u", "v"] if t is not None else [])
    head = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(v) + "".join(f"property float {q}\n" for q in props)
            + "element face %d\nproperty list uchar uint vertex_indices\nend_header\n" % len(f))
    face = np.empty(len(f), dtype=[("n", "u1"), ("i", "<u4", 3)]); face["n"] = 3; face["i"] = f
    with open(path, "wb") as fh:
        fh.write(head.encode()); fh.write(v.tobytes()); fh.write(face.tobytes())


_tex = {}
def texture(key, kind="color", nir=None):
    """A texture file for bitmap ``key``. kind: color (sRGB-ish u8 kept), linear, normal. nir: (override, a, b) rgb2nir rule."""
    name = f"{key}_{kind}_{BAND if nir else 'rgb'}"
    if name in _tex:
        return _tex[name]
    a = np.load(SRC / "tex" / f"{key}.npy").astype(np.float32)
    if a.dtype != np.float32 or a.max() > 1.5:
        a = a / 255.0
    if a.ndim == 2:
        a = a[..., None]
    if BAND == "nir" and nir is not None:  # the NIR lane of an rgb2nir wrapper, from the texel's colour
        ov, aa, bb = nir
        c = np.clip(a[..., :3] if a.shape[2] >= 3 else np.repeat(a[..., :1], 3, 2), 0, 1)
        n = np.where(ov >= 0, ov, np.where(aa >= 0, np.clip(aa + bb * (c @ LUM), 0, 1), (np.maximum(c, 1 - c) @ np.array([0.229, 0.587, 0.114]))))
        a = np.repeat(np.asarray(n, np.float32)[..., None], 3, 2)
    a = a[::-1]  # Mitsuba's to_uv flips v (checked: every exported to_uv is the flip); Falcor reads top-down
    img = np.clip(a if a.shape[2] in (3, 4) else np.repeat(a[..., :1], 3, 2), 0, 1)
    path = OUT / "tex" / f"{name}.png"
    Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(path)
    _tex[name] = path.name
    return path.name


def tint(name, c):
    """A copy of texture ``name`` multiplied by colour c (in linear light)."""
    c = np.broadcast_to(np.asarray(c, np.float32), (3,))
    out = name.replace(".png", "_t%02x%02x%02x.png" % tuple(int(x * 255) for x in c))
    a = (np.asarray(Image.open(OUT / "tex" / name).convert("RGB"), np.float32) / 255.0) ** 2.2 * c
    Image.fromarray((np.clip(a, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)).save(OUT / "tex" / out)
    return out


def lane(v, default=0.0):
    """A constant value in this band: (r, g, b) or (n, n, n); a scalar stays a scalar."""
    if v is None:
        return default
    v = list(v)
    if len(v) == 1:
        return v[0]
    if BAND == "nir":
        return [v[3]] * 3 if len(v) >= 4 else [float(np.dot(v[:3], LUM))] * 3
    return v[:3]


def spec(d):
    """(constant, texture name) of a spectrum parameter (plain list, bitmap dict or rgb2nir wrapper dict)."""
    if isinstance(d, list):
        return lane(d), None
    if isinstance(d, dict):
        if "bitmap" in d:
            return None, texture(d["bitmap"])
        nested = d.get("nested")
        nir = (d.get("override.value", [-1])[0], d.get("affine_a.value", [-1])[0], d.get("affine_b.value", [0])[0])
        if isinstance(nested, dict) and "bitmap" in nested:
            return None, texture(nested["bitmap"], nir=nir)
        if "nested.value" in d:
            v = d["nested.value"]
            if BAND == "nir":
                ov, aa, bb = nir
                c = np.clip(np.array(v[:3]), 0, 1)
                n = ov if ov >= 0 else (min(max(aa + bb * float(c @ LUM), 0), 1) if aa >= 0 else (v[3] if len(v) > 3 else float(c @ LUM)))
                return [n] * 3, None
            return v[:3], None
        if d.get("preview") is not None:
            return lane(d["preview"]), None
    return None, None


def f0(eta, k):
    eta, k = np.array(eta, np.float32), np.array(k, np.float32)
    return (((eta - 1) ** 2 + k ** 2) / ((eta + 1) ** 2 + k ** 2)).tolist()


def material(i, node, emission):
    """Material parameters (a dict the .pyscene turns into a StandardMaterial)."""
    m = {"name": f"m{i}", "doubleSided": False, "base": [0.5, 0.5, 0.5], "roughness": 1.0, "metallic": 0.0, "ior": 1.5}
    def leaf(n, into, w=1.0):
        t = n.get("type")
        a = n.get("alpha", n.get("alpha_u"))
        if isinstance(a, list):
            into["roughness"] = float(np.sqrt(max(a[0], 1e-4)))
        if t in ("pplastic", "diffuse"):
            c, tx = spec(n.get("diffuse_reflectance", n.get("reflectance")))
            into["diffuse"] = (c, tx)
            if isinstance(n.get("eta"), list):
                into["ior"] = min(max(n["eta"][0], 1.01), 60.0)  # eta 50: a strong specular coat (F0 0.92), kept
            if t == "diffuse":
                into["roughness"] = 1.0
        elif t in ("roughconductor", "conductor"):
            sr = n.get("specular_reflectance")
            c, tx = spec(sr) if sr is not None else (None, None)
            if tx and "eta" in n and "k" in n:  # Mitsuba: F(eta, k) x texture; Falcor's metal base colour = F0 x texture
                tx = tint(tx, lane(f0(n["eta"], n["k"])))
            into["metal"] = (c if c is not None else (lane(f0(n["eta"], n["k"])) if "eta" in n and "k" in n else [0.9] * 3), tx)
            if t == "conductor":
                into["roughness"] = 0.02
        elif t == "dielectric":
            into["transmission"] = 1.0; into["roughness"] = 0.0
            e = n.get("eta"); into["ior"] = e[0] if isinstance(e, list) and 1.01 < e[0] < 3.0 else 1.5  # eta 50 / 1.0002: thin-glass encodings
    def walk(n):
        if not n:
            return
        t = n["type"]
        if t == "twosided":
            m["doubleSided"] = True; walk(n.get("brdf_0"))
        elif t == "normalmap":
            nm = n.get("normalmap")
            if isinstance(nm, dict) and "bitmap" in nm:
                m["normal"] = texture(nm["bitmap"], "normal")
            walk(n.get("nested_bsdf"))
        elif t in ("bumpmap", "unknown"):
            walk(n.get("nested_bsdf", n.get("bsdf_0")))
        elif t == "blendbsdf":
            w = n.get("weight")
            if isinstance(w, list):
                m["metallic"] = w[0]
            elif isinstance(w, dict) and "bitmap" in w:
                m["metallic_tex"] = texture(w["bitmap"], "linear")
            leaf(n["bsdf_0"], m); leaf(n["bsdf_1"], m)
            for c in (n["bsdf_0"], n["bsdf_1"]):
                if c.get("type") in ("twosided", "normalmap", "blendbsdf", "bumpmap"):
                    walk(c)
        else:
            leaf(n, m)
            if t in ("roughconductor", "conductor"):
                m["metallic"] = 1.0
    walk(node)
    d = m.pop("diffuse", (None, None)); mt = m.pop("metal", (None, None))
    # one base colour (Falcor's metallic workflow): the diffuse one, the metal's F0 where the blend is all metal
    if d[1] or mt[1]:
        m["base_tex"] = d[1] or mt[1]
    base_d, base_m = d[0], mt[0]
    if base_d is not None and base_m is not None:
        w = m["metallic"] if "metallic_tex" not in m else 0.5
        m["base"] = (np.array(base_d) * (1 - w) + np.array(base_m) * w).tolist()
    elif base_d is not None or base_m is not None:
        m["base"] = base_d if base_d is not None else base_m
    if emission is not None and BAND == "rgb":
        m["emissive"] = lane(emission)
    return m


# ---- RGBN (phase 2, the OpticalNavPT pass): Mitsuba's own BSDF parameters, 4 lanes, one row block per mesh ----
import re
XML = (SRC / "scene.xml").read_text()
NIR_CLASS = {"led": 0.0, "incandescent": 0.45}  # server.NIR_DEFAULTS: a lamp's NIR radiance / its luminance
EMIT_NIR = {sid: NIR_CLASS.get(c, 0.0) for sid, c in re.findall(
    r'<shape type="[a-z_]+" id="([^"]+)">(?:(?!</shape>).)*?<ref name="nir" id="light_nir_[a-z]+_([a-z]+)"', XML, re.S)}
TYPES = {"diffuse": 1, "pplastic": 2, "roughconductor": 3, "conductor": 4, "dielectric": 5}


# ---- Cycles node programs (Mitsuba cyclestex), evaluated by the OpticalNavPT shader: encoded as float4 words ----
CT_OPS = ["", "opos", "pos", "orco", "nrm", "attr", "const", "affine", "noise", "math", "sat", "clamp", "maprange", "mix",
          "lerp", "ramp", "ramp_a", "hsv", "gray", "avg", "sep", "comb", "vadd", "vsub", "vmul", "vscale", "vlength",
          "vdot", "brick", "imgat", "img", "invert", "gamma", "bc", "uv"]
CT_MATH = ["ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "MULTIPLY_ADD", "POWER", "LOGARITHM", "SQRT", "INVERSE_SQRT",
           "ABSOLUTE", "EXPONENT", "MINIMUM", "MAXIMUM", "LESS_THAN", "GREATER_THAN", "SIGN", "COMPARE", "ROUND",
           "FLOOR", "CEIL", "TRUNC", "FRACT", "MODULO", "FLOORED_MODULO", "SNAP", "PINGPONG", "SINE", "COSINE",
           "TANGENT", "ARCSINE", "ARCCOSINE", "ARCTANGENT", "ARCTAN2", "SINH", "COSH", "TANH", "SMOOTH_MIN",
           "SMOOTH_MAX", "WRAP", "RADIANS", "DEGREES"]
CT_MIX = ["MIX", "ADD", "MULTIPLY", "SCREEN", "OVERLAY", "SUBTRACT", "DIVIDE", "DIFFERENCE", "EXCLUSION", "DARKEN",
          "LIGHTEN", "DODGE", "BURN", "HUE", "COLOR", "SATURATION", "VALUE", "SOFT_LIGHT", "LINEAR_LIGHT"]
PROG, RAMPS = [], []   # float4 words; ramp tables (256 RGBA each)
_prog_cache = {}


def encode_program(text, ramps):
    """A cyclestex program -> its offset in PROG: (n, 0, 0, 0), then per instruction (op, nargs, sub, 0) and its args
    (x, y, z, w): w = -1 a constant, else the register it reads. Unknown ops encode as 0 (the shader returns 0.5)."""
    key = (text, ramps)
    if key in _prog_cache:
        return _prog_cache[key]
    base = len(RAMPS) // (256 * 4)
    if ramps:
        RAMPS.extend(float(x) for x in ramps.split())
    ins = [t.split() for t in text.split(";") if t.strip()]
    assert len(ins) <= 64, f"cyclestex program of {len(ins)} instructions"
    lh = [float(re.search(rf'id="nir_{k}"><float name="value" value="([^"]*)"', XML).group(1)) if f'id="nir_{k}"' in XML else d
          for k, d in (("low", .5), ("high", 1.))]
    off = len(PROG); PROG.append((len(ins), lh[0], lh[1], 0))  # rgb2nir's low / high (scene-wide) ride in the header
    for w in ins:
        op, toks = w[0], w[1:]
        sub, args = 0, []
        for t in toks:
            if t.startswith("%"):
                args.append((0, 0, 0, int(t[1:])))
            elif t.startswith("["):
                x, y, z = (float(v) for v in t.strip("[]").split(","))
                args.append((x, y, z, -1))
            else:
                try:
                    v = float(t); args.append((v, v, v, -1))
                except ValueError:  # a word: math / mix operation (sub), or a name the shader does not use
                    sub = CT_MATH.index(t) if op == "math" and t in CT_MATH else CT_MIX.index(t) if op == "mix" and t in CT_MIX else 0
                    if op == "math" or op == "mix":
                        continue
                    args.append((0, 0, 0, -1))
        if op in ("ramp", "ramp_a"):
            args[1] = (args[1][0] + base,) * 3 + (-1,)
        PROG.append((CT_OPS.index(op) if op in CT_OPS else 0, len(args), sub, 0)); PROG.extend(args)
    _prog_cache[key] = off
    return off


LEAF = r'<bsdf type="(pplastic|roughconductor|conductor|diffuse|dielectric|plastic|roughplastic|thindielectric)"'
REFL_SLOTS = ("diffuse_reflectance", "reflectance", "specular_reflectance")


def top_block(start):
    """XML from ``start`` to the next top-level element (2-space indent; nested indentation is not reliable)."""
    m = re.compile(r"\n  <[a-z]").search(XML, start + 1)
    return XML[start:m.start() if m else len(XML)]


def ctex_list(bsdf_id, key):
    """(height program, [(reflectance program, rgb2nir rule)] per leaf BSDF in file order) of a mesh's BSDF.
    Read from the scene file: Mitsuba merges equal textures, so a lobe's program may be absent from its traversal."""
    i = XML.find(f'<bsdf id="{bsdf_id}"') if bsdf_id else -1
    blk = top_block(i) if i >= 0 else ""
    if not blk:
        j = XML.find(f'id="{key}">')
        blk = top_block(j) if j >= 0 else ""
    g = re.match(r"^(.+)\.shape(?:_(\d+))?$", key) if not blk else None
    if g:  # a shape group's child: Mitsuba names them shape, shape_1, ... in file order
        j = XML.find(f'<shape type="shapegroup" id="{g.group(1)}">')
        if j >= 0:
            kids = top_block(j).split("\n    <shape ")[1:]
            k = int(g.group(2) or 0)
            blk = kids[k] if k < len(kids) else ""

    def prog_at(pos):
        body = blk[pos:]
        nxt = body.find('type="cyclestex">', body.find('type="cyclestex">') + 10)
        body = body[:nxt] if nxt > 0 else body
        pr = re.search(r'name="program" value="([^"]*)"', body)
        if not pr:
            return None, body
        rm = re.search(r'name="ramps" value="([^"]*)"', body)
        return encode_program(pr.group(1), rm.group(1) if rm else ""), body

    height = None
    for m in re.finditer(r'<texture name="height" type="cyclestex">', blk):
        off, body = prog_at(m.start())
        if off is not None:
            f = lambda n, d: float(re.search(rf'name="{n}" value="([^"]*)"', body).group(1)) if re.search(rf'name="{n}" value=', body) else d
            height = (off, f("bump_strength", 1.0), f("bump_distance", 1.0)); break
    leaves = []
    starts = [m.start() for m in re.finditer(LEAF, blk)]
    for a, b in zip(starts, starts[1:] + [len(blk)]):
        seg, found = blk[a:b], None
        for m in re.finditer(r'<texture name="(\w+)" type="(rgb2nir|cyclestex)">', seg):
            if m.group(1) not in REFL_SLOTS:
                continue
            rule = (-1.0, -1.0, 0.0)
            if m.group(2) == "rgb2nir":
                head = seg[m.start():m.start() + 4000]
                ff = lambda n, d: float(re.search(rf'name="{n}" value="([^"]*)"', head).group(1)) if re.search(rf'name="{n}" value=', head) else d
                rule = (ff("override", -1.0), ff("affine_a", -1.0), ff("affine_b", 0.0))
                if 'type="cyclestex"' not in head[:200]:
                    continue
            off, _ = prog_at(a + m.start())
            if off is not None:
                found = (off, rule); break
        leaves.append(found)
    return height, leaves


def is_ctex(d):
    return isinstance(d, dict) and (d.get("cyclestex") or any(k.startswith("nested.") and k != "nested.value" for k in d))


def spec4(d, default):
    """(4-lane constant, rgb texture, nir texture) of a spectrum parameter, in both bands."""
    global BAND
    if d is None:
        return [default] * 4, None, None
    keep = BAND
    BAND = "rgb"; c_rgb, t_rgb = spec(d)
    BAND = "nir"; c_nir, t_nir = spec(d)
    BAND = keep
    c = (list(np.broadcast_to(np.asarray(c_rgb, np.float32), (3,))) if c_rgb is not None else [default] * 3) + \
        [float(np.asarray(c_nir).ravel()[0]) if c_nir is not None else default]
    return [float(x) for x in c], t_rgb, t_nir


def onmat(node, emission, key, bsdf_id=""):
    """9 float4 rows: (type0, type1, weight (-1: texture), twosided), eta0, k0, refl0, (alpha0, alpha1, textured lobe, 0),
    eta1, k1, refl1, emission (RGBN). Types: TYPES. A lobe's reflectance texture goes in the material's base (RGB)
    and transmission (NIR) slots; the blend weight texture in its specular slot."""
    rows = np.zeros((12, 4), np.float32); rows[4, 2] = -1; rows[9, :3] = -1; rows[9, 3] = 1; extra = {}
    height, leaf_progs = ctex_list(bsdf_id, key)
    if height:
        rows[9, 2] = height[0]; rows[10, 3] = height[1]; rows[11, 3] = height[2]
    lobes, n = [], node
    while n:
        t = n.get("type")
        if t == "twosided":
            rows[0, 3] = 1; n = n.get("brdf_0")
        elif t in ("normalmap", "bumpmap", "unknown"):
            if t == "bumpmap" and isinstance(n.get("scale"), list):
                rows[9, 3] = n["scale"][0]
            n = n.get("nested_bsdf", n.get("bsdf_0"))
        elif t == "blendbsdf":
            w = n.get("weight")
            rows[0, 2] = w[0] if isinstance(w, list) else -1
            if isinstance(w, dict) and "bitmap" in w:
                extra["metallic_tex"] = texture(w["bitmap"], "linear")
            for c in (n["bsdf_0"], n["bsdf_1"]):
                while c and c.get("type") in ("twosided", "normalmap", "bumpmap", "unknown"):
                    c = c.get("brdf_0", c.get("nested_bsdf"))
                lobes.append(c or {})
            break
        else:
            lobes.append(n); break
    for k, lb in enumerate(lobes[:2]):
        t = lb.get("type"); b = 1 + 4 * k if k else 1
        rows[0, k] = TYPES.get(t, 1 if t else 0)
        e = lb.get("eta", [1.5]); kk = lb.get("k", [0.0])
        rows[b] = (e * 4)[:4] if len(e) == 1 else e[:4]
        rows[b + 1] = (kk * 4)[:4] if len(kk) == 1 else kk[:4]
        if t == "dielectric":  # the k row (unused by glass) carries specular_transmittance
            rows[b + 1] = spec4(lb.get("specular_transmittance"), 1.0)[0]
        a = lb.get("alpha", lb.get("alpha_u", [0.1]))
        if isinstance(a, dict) and "bitmap" in a:  # ponytail: a roughness texture as its mean; per-texel needs a slot
            t_a = np.load(SRC / "tex" / f"{a['bitmap']}.npy").astype(np.float32)
            rows[4, k] = float((t_a / 255.0 if t_a.max() > 1.5 else t_a).reshape(-1, t_a.shape[-1] if t_a.ndim == 3 else 1)[:, 0].mean())
        else:
            rows[4, k] = a[0] if isinstance(a, list) else 0.1
        r = lb.get("diffuse_reflectance", lb.get("reflectance", lb.get("specular_reflectance")))
        c, trgb, tnir = spec4(r, 0.5 if t in ("pplastic", "diffuse") else 1.0)
        rows[b + 2] = c
        if k < len(leaf_progs) and leaf_progs[k]:  # a Cycles node colour: the shader runs its program, rgb2nir's rule on it
            rows[9, k], rows[10 + k, :3] = leaf_progs[k][0], leaf_progs[k][1]
        if (trgb or tnir) and rows[4, 2] < 0:
            rows[4, 2] = k; extra["base_tex"] = trgb; extra["nir_tex"] = tnir
    if emission is not None:
        em = list(emission) + [0.0] * (4 - len(emission))
        rows[8] = em[:3] + [em[3] * EMIT_NIR.get(key, 0.0)]
    return rows, extra


meshes, mats = [], []
ON = []
for i, mm in enumerate(meta["meshes"]):
    if f"p{i}" not in geo:
        continue
    n = geo[f"n{i}"] if f"n{i}" in geo else None
    t = geo[f"t{i}"] if f"t{i}" in geo else None
    if n is not None and not np.isfinite(n).all():
        n = None  # NaN normals: Falcor computes its own
    if t is not None and (not np.isfinite(t).all() or np.ptp(t) == 0):
        t = None  # constant UVs crash assimp's tangent generation
    write_ply(OUT / "ply" / f"{i}.ply", np.nan_to_num(geo[f"p{i}"]), geo[f"f{i}"], n, t)
    if BAND == "rgbn":
        BAND = "rgb"; m = material(i, mm.get("bsdf"), mm.get("emission")); BAND = "rgbn"
        rows, extra = onmat(mm.get("bsdf"), mm.get("emission"), mm["key"], mm.get("bsdf_id", ""))
        # flags: 1 hidden from the camera (Mitsuba's helper lights: camera rays pass), 2 a shadow-pass pane (shadow rays
        # pass it, as the Mitsuba server's glass_shadow lets shadow_pass panes through; other glass blocks them)
        rows[4, 3] = (1.0 if mm.get("hidden") else 0.0) + (2.0 if mm["key"].startswith("shadowpass_") else 0.0)
        for kx in ("base_tex", "metallic_tex"):
            m.pop(kx, None)
        m.update({k: v for k, v in extra.items() if v}); ON.append(rows)
        if rows[0, 0] == 5 or rows[0, 1] == 5:
            m["transmission"] = 1.0  # non-opaque geometry: shadow rays may pass (OpticalNavPT's shadow any-hit)
        mats.append(m)
    else:
        mats.append(material(i, mm.get("bsdf"), mm.get("emission")))
    meshes.append({"i": i, "key": mm["key"]})
def trs(rows):
    """3x4 rows (rotation x scale, translation) -> (translation, Falcor euler (R = Rz Ry Rx), scale) per instance."""
    r = np.asarray(rows, np.float64).reshape(-1, 3, 4); a = r[:, :, :3]
    sc = np.linalg.norm(a, axis=1); R = a / sc[:, None, :]
    ey = -np.arcsin(np.clip(R[:, 2, 0], -1, 1)); ex = np.arctan2(R[:, 2, 1], R[:, 2, 2]); ez = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    return np.concatenate([r[:, :, 3], np.stack([ex, ey, ez], 1), sc], 1).tolist()
inst = [{"group": d["group"], "trs": trs(geo[d["rows"]])} for d in meta["instancers"]]
if ON:
    np.stack(ON).astype("<f4").tofile(OUT / "onmat.f32")
    np.asarray(PROG or [(0, 0, 0, 0)], "<f4").tofile(OUT / "ctprog.f32")
    np.asarray(RAMPS or [0.0] * 4, "<f4").tofile(OUT / "ctramps.f32")
    print(len(_prog_cache), "node programs,", len(PROG), "words,", len(RAMPS) // 1024, "ramps")
json.dump({"band": BAND, "meshes": meshes, "materials": mats, "instancers": inst, "env": meta.get("env"), "sun": meta.get("sun")},
          open(OUT / "falcor_scene.json", "w"))
print(len(meshes), "meshes,", len(_tex), "textures ->", OUT)
