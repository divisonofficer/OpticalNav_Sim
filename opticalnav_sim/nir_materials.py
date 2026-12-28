"""Near-infrared reflectance by material class (J6): what a near-infrared band sees of a surface, by what it is made of and
how bright it looks, instead of by its colour alone.

The renderer's near-infrared reflectance (mitsuba/rgb2nir.cpp) is a pseudo one made of the base colour,
``dot(max(c, 1 - c), [0.229, 0.587, 0.114])`` mapped onto ``nir_range``: it is 0.5 for a mid grey and 1 for both black and
white, so a black plastic reads as bright as white paper in the near-infrared. With the view field ``"nir_materials": true``
(and a server started with OPTICALNAV_NIR_MATERIALS=1) a diffuse (``pplastic``) surface takes the near-infrared reflectance of
its class instead: per pixel ``clip(a + b L + c (max(R, G, B) - L))`` over the texture's linear colour and its brightness L (a grey
surface is about as bright at 850 nm as it looks, a coloured one brighter: its dye or pigment seldom absorbs there; a fabric is
bright whatever its colour), or a constant (a leaf, a black plastic). A surface that is not a ``pplastic`` (a conductor, a glass) keeps the pseudo reflectance. Off (the default)
nothing changes.

A surface's class comes from the words of its object's id, its label and its Blender material's name (the scene's
``opticalnav-obj`` comments), its BSDF's kind and its base colour, by the rules in ``classify``; a diffuse surface no rule takes
is ``general``. The numbers are in data/nir_classes.json, made by tools/build_nir_table.py from public reflectance spectra
(USGS splib07, KLUM, the RGL material database, HyTexiLa: tools/nir_samples.py): ESTIMATES of what such a surface is, not measurements of this
simulator's materials; each class's ``source`` says how it was found.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import hssd_materials

_DATA = Path(__file__).parent / "data"
TABLE: dict[str, dict] = json.loads((_DATA / "nir_classes.json").read_text())
# by wavelength in nm (a view's "nir_nm"): 850 the JAI and most flashes, 940 the OAK-D Pro's; the same classes in both
TABLES: dict[int, dict[str, dict]] = {850: TABLE, 940: json.loads((_DATA / "nir_classes_940.json").read_text())}
AFFINE = tuple(c for c, t in TABLE.items() if "a" in t)       # NIR = a + b L + c (max - L)
CONSTANT = tuple(c for c, t in TABLE.items() if "const" in t)  # NIR = const
CLASSES = AFFINE + CONSTANT
SOURCE = {c: "ESTIMATE: " + t["source"] for c, t in TABLE.items()}
UNIFORM_PREFIX = "nir_cls_"   # nir_cls_<class>_a, _b, _c (affine classes), nir_cls_<class> (constants): shared uniforms, -1 / 0 when off
UNIFORMS = (tuple(f"{UNIFORM_PREFIX}{c}_{s}" for c in AFFINE for s in ("a", "b", "c")) + tuple(UNIFORM_PREFIX + c for c in CONSTANT))


COLOUR = True   # the rgb2nir build takes affine_c (the server sets it before it writes a scene's text); False: the line without its colour term


def uniform_values(on: int) -> dict[str, float]:
    """The shared uniforms' values: each class's line or constant at a wavelength of TABLES (True: 850 nm); 0: -1 (no override) and
    a = -1 (no line)."""
    out, table = {}, TABLES.get(int(on), TABLE)
    for c in AFFINE:
        out[f"{UNIFORM_PREFIX}{c}_a"] = float(table[c]["a"]) if on else -1.0
        out[f"{UNIFORM_PREFIX}{c}_b"] = float(table[c]["b"]) if on else 0.0
        out[f"{UNIFORM_PREFIX}{c}_c"] = float(table[c]["c"]) if on else 0.0
    for c in CONSTANT:
        out[UNIFORM_PREFIX + c] = float(table[c]["const"]) if on else -1.0
    return out


def refs(cls: str | None) -> str:
    """The rgb2nir wrapper's references for a class (its ``override`` or its ``affine_a``, ``affine_b``, ``affine_c``): '' for none."""
    if cls in AFFINE:
        return "".join(f'<ref name="affine_{s}" id="{UNIFORM_PREFIX}{cls}_{s}" />' for s in ("abc" if COLOUR else "ab"))
    if cls in CONSTANT:
        return f'<ref name="override" id="{UNIFORM_PREFIX}{cls}" />'
    return ""


# Keywords per class on the lower-case words of a surface's Blender material name and, only where that says nothing, of its object's id
# and label (a "kit_fabric_navy" on a plywood chair is a fabric, a "birch" trunk in a hedge wood); first class that matches wins, in
# this order ("white_painted_steel" is a paint, "walnut_shelf" wood, "tree_small_02_leaves" a plant). What matters most is plant and
# fabric against the rest: the other classes' lines are close to one another.
_RULES = (
    ("bark", ("bark", "trunk", "twig")),   # before plant and wood: "tree_small_02_trunk" is no leaf, and brighter than sawn wood
    ("plant", ("plant", "plants", "tree", "leaf", "leaves", "grass", "foliage", "shrub", "hedge", "bush", "ivy", "moss", "reed", "fern", "greenery", "lawn", "monocot")),
    ("paint", ("paint", "lacquer", "enamel", "coating", "powder_coat", "powdercoat")),
    ("wood", ("wood", "walnut", "oak", "timber", "plywood", "veneer", "maple", "birch", "pine", "bamboo", "parquet", "mdf", "cedar", "teak", "ash", "beech",
              "wenge", "zelkova")),
    ("fabric", ("fabric", "cloth", "carpet", "rug", "curtain", "upholster", "textile", "cushion", "sofa", "velvet", "linen", "felt", "wool", "cotton",
                "boucle", "mohair", "woven", "jute", "pouf", "blanket", "pillow", "duvet", "knit", "weave", "towel", "napkin", "denim",
                "mattress", "flax", "burlap", "drape", "throw")),
    ("mineral", ("concrete", "cement", "plaster", "stucco", "gypsum", "drywall", "limestone", "terrazzo", "stone", "brick", "marble",
                 "granite", "asphalt", "ceramic", "tile", "sandstone", "slate", "masonry",
                 "soil", "gravel", "terracotta", "porcelain", "stoneware", "pot", "planter", "planting")),
    ("metal", ("metal", "steel", "stainless", "aluminum", "aluminium", "iron", "brass", "copper", "chrome", "bronze", "zinc", "titanium")),
    ("paper", ("paper", "poster", "menu", "cardboard", "newspaper", "book", "magazine", "print")),
    ("plastic", ("plastic", "vinyl", "acrylic", "pvc", "abs", "polycarbonate", "rubber", "silicone", "foam")),
)
_PLASTIC_WORDS = ("plastic", "abs", "pvc", "vinyl", "rubber", "polypropylene", "pe_", "hdpe", "ldpe")


# keywords that must be a whole word (not the start of one: "book" is not "bookshelf", "ash" not "ashtray")
_EXACT = frozenset(("rug", "book", "ash", "oak", "pe", "abs", "pvc", "pine", "foam", "felt", "tile", "iron", "print", "menu", "stone", "plant", "plants", "reed", "pot", "throw"))
_IG = re.compile(r"(?:^|_)ig_(.+?)_v\d+_.*")   # Infinigen's "ig_<material>_v<n>_<object>": the material's part


def _words(*names: str) -> list[str]:
    return [t for n in names if n for t in re.split(r"[^a-z0-9]+", n.lower()) if t]


def _has(words: list[str], keys) -> bool:
    return any(w == k if k in _EXACT else w.startswith(k) for w in words for k in keys)


def _colour(bsdf_text: str):
    """The mean base colour (0..1) of a BSDF's text: its diffuse reflectance rgb, or the preview of a procedural one."""
    m = (re.search(r'<rgb name="diffuse_reflectance" value="([^"]*)"', bsdf_text)
         or re.search(r'<texture name="diffuse_reflectance".*?<rgb name="preview" value="([^"]*)"', bsdf_text, flags=re.S))
    if m is None:
        return None
    try:
        v = [float(x) for x in m.group(1).replace(",", " ").split()]
    except ValueError:
        return None
    return sum(v) / len(v) if v else None


def classify(shape_id: str, label: str, bsdf_text: str, material: str = "") -> str | None:
    """The class of a surface (a key of CLASSES) or None for a surface that keeps the pseudo reflectance: by the words of its
    Blender material's name, or of its object's id and label where that names no material, its BSDFs' kinds and its base
    colour. Only a ``pplastic`` takes a class (a conductor or a dielectric keeps the pseudo reflectance); a diffuse surface no keyword
    takes is ``general``. A dark surface called a plastic is a ``black_plastic`` (a constant: the USGS black plastics reflect 1-6 % at 850 nm)."""
    kinds = set(re.findall(r'<bsdf type="([a-z_]+)"', bsdf_text))
    if "pplastic" not in kinds:
        return None
    words, colour = _words(shape_id, label, material), _colour(bsdf_text)
    # Paint or a cable named black or dark reads as a black plastic (a rack's black paint and cables fitted 0.05-0.11 at 850 nm;
    # paint's line gives 0.17, general 0.23). Other black names stay as they were.
    named_black = colour is not None and colour <= 0.1 and ("black" in words or "dark" in words)
    hssd = hssd_materials.lookup(material)   # an HSSD material's name is a hash: its original name and object speak through the table
    if hssd and hssd[2]:
        return "black_plastic" if hssd[2] == "plastic" and colour is not None and colour <= 0.08 else hssd[2]
    ig = _IG.search(material)
    named = _words(ig.group(1) if ig else material)
    if not ig and not any(_has(named, keys) for _, keys in _RULES):   # an Infinigen name always says what it is made of
        # an object's "planting" or "herb pot" is mostly leaves, a material's own "planter" or "pot" is the vessel
        named = ["plant" if w == "planting" else w for w in words if w not in ("pot", "planter")]
    for cls, keys in _RULES:
        if _has(named, keys):
            if named_black and cls == "paint":
                return "black_plastic"
            if cls == "plastic" and colour is not None and colour <= 0.08:
                return "black_plastic"
            if cls == "paper" and colour is not None and colour >= 0.7:
                return "paper"
            return cls
    if colour is not None and colour <= 0.08 and _has(words, _PLASTIC_WORDS):
        return "black_plastic"
    return "black_plastic" if named_black and {"cable", "cables", "wire", "cord"} & set(words) else "general"


_SHAPE = re.compile(r'(\n  <shape type="[a-z_]+" id="([^"]+)">)(.*?)(\n  </shape>)', re.S)
_OBJ = re.compile(r'<!--opticalnav-obj:(\{.*?\})-->', re.S)


def labels(text: str) -> dict[str, tuple[str, str]]:
    """Object id -> (label, Blender material name), from the scene's ``opticalnav-obj`` comments."""
    out = {}
    for m in _OBJ.finditer(text):
        try:
            d = json.loads(m.group(1))
        except ValueError:
            continue
        if d.get("id"):
            out[d["id"]] = (str(d.get("label", "")), str(d.get("material", "")))
    return out


# a named BSDF at the scene's top level: its closing tags are indented as deep as its children's, so it ends where the next top-level element begins
_BSDF_DEF = re.compile(r'(\n  <bsdf id="([^"]+)" type="[a-z_]+">)(.*?)()(?=\n  <[a-z!])', re.S)


def assign(text: str) -> tuple[dict, dict]:
    """The classes of a scene file's surfaces: (shape id -> class, named BSDF id -> class). A shape with BSDFs of its own gets its
    class from them; a BSDF defined once and referenced by shapes (``<ref id=...>``, what a converted .blend with named materials
    writes) gets the class of the first shape that uses it (a Blender material has one name, its users share it), and so does
    each of its users. A class is None where the BSDF is no ``pplastic`` (kept pseudo)."""
    names = labels(text)
    defs = {m.group(2): m.group(3) for m in _BSDF_DEF.finditer(text)}
    by_shape, by_def = {}, {}
    for m in _SHAPE.finditer(text):
        sid, body = m.group(2), m.group(3)
        label, material = names.get(sid, ("", ""))
        cls = classify(sid, label, body, material)
        for rid in re.findall(r'<ref\b[^>]*\bid="([^"]+)"', body):
            if rid in defs:
                if rid not in by_def:
                    by_def[rid] = classify(sid, label, defs[rid], material)
                cls = cls or by_def[rid]
        by_shape[sid] = cls
    return by_shape, by_def
