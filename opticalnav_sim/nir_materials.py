"""Near-infrared reflectance by material class (J6): what a near-infrared band sees of a surface, by what it is made of
instead of by its colour.

The renderer's near-infrared reflectance (mitsuba/rgb2nir.cpp) is a pseudo one made of the base colour,
``dot(max(c, 1 - c), [0.229, 0.587, 0.114])`` mapped onto ``nir_range``: it is 0.5 for a mid grey and 1 for both black and
white, so a black plastic reads as bright as white paper in the near-infrared. A real black plastic returns 15 % of a
LiDAR's light, a white card 90 %. With the view field ``"nir_materials": true`` a surface that falls into a class below
takes that class's value for its near-infrared reflectance (the rgb2nir texture's ``override``); a surface in no class
keeps the pseudo one. Off (the default) nothing changes.

A surface's class comes from its object's id and label (the scene's names: ``stair_handrail_steel``, ``walnut_shelf``),
its BSDF's kind and its base colour, by the keyword rules in ``classify``. Every value is a vendor's figure for a
Lambertian-referenced reflectivity at an unstated wavelength: ESTIMATES, to be replaced by measured values (USGS spectral
library at 850 nm, a ToF camera's own measurements) as they come in; ``SOURCE`` says where each came from.
"""
from __future__ import annotations

import re

# class -> (NIR reflectance used, how it was found). Hesai's "reflectivity of common objects" page, section 2 (Definition):
# black cloth 2-3 %, black plastic 15 %, wood 20 %, newspaper 55 %, white cardboard 90 %; no wavelength given (a LiDAR's).
CLASSES: dict[str, float] = {
    "black_cloth": 0.03,
    "black_plastic": 0.15,
    "wood": 0.20,
    "paper": 0.55,
    "white_paper": 0.90,
}
SOURCE = {
    "black_cloth": "ESTIMATE: Hesai reflectivity table, black cloth 2-3 % (midpoint 2.5 %, rounded up), wavelength not stated",
    "black_plastic": "ESTIMATE: Hesai reflectivity table, black plastic 15 %, wavelength not stated",
    "wood": "ESTIMATE: Hesai reflectivity table, wood 20 %, wavelength not stated",
    "paper": "ESTIMATE: Hesai reflectivity table, newspaper 55 %, wavelength not stated",
    "white_paper": "ESTIMATE: Hesai reflectivity table, white cardboard 90 %, wavelength not stated",
}
UNIFORM_PREFIX = "nir_cls_"   # the shared uniforms (server.BAND_UNIFORMS): -1 off, the class's value on
UNIFORMS = tuple(UNIFORM_PREFIX + c for c in CLASSES)

_WOOD = ("wood", "walnut", "oak", "timber", "plywood", "veneer", "maple", "birch", "pine", "bamboo", "parquet")
_CLOTH = ("fabric", "cloth", "carpet", "rug", "curtain", "upholster", "textile", "cushion", "sofa")
_PAPER = ("paper", "poster", "print", "menu", "cardboard", "newspaper", "book", "magazine")
_NOT_PLASTIC = _WOOD + _CLOTH + _PAPER + ("metal", "steel", "glass", "pane", "ceramic", "plant", "tree", "leaf", "stone", "concrete")


def _words(*names: str) -> str:
    return " ".join(n.lower() for n in names if n)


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


def classify(shape_id: str, label: str, bsdf_text: str) -> str | None:
    """The class of a surface (a key of CLASSES) or None: by the words of its object's id and label, the kinds of its BSDFs
    and its base colour. Only a plastic or cloth BSDF (``pplastic``: what the converter makes of a Principled or diffuse
    material) takes a class; a conductor or a dielectric keeps the pseudo reflectance (a glossy metal is a mirror, not a
    diffuse value)."""
    kinds = set(re.findall(r'<bsdf type="([a-z_]+)"', bsdf_text))
    if "pplastic" not in kinds:
        return None
    words, colour = _words(shape_id, label), _colour(bsdf_text)
    if any(k in words for k in _WOOD):
        return "wood"
    if any(k in words for k in _PAPER):
        return "white_paper" if colour is not None and colour >= 0.7 else "paper"
    if any(k in words for k in _CLOTH):
        return "black_cloth" if colour is not None and colour <= 0.1 else None
    if colour is not None and colour <= 0.08 and not any(k in words for k in _NOT_PLASTIC):
        return "black_plastic"
    return None


_SHAPE = re.compile(r'(\n  <shape type="[a-z_]+" id="([^"]+)">)(.*?)(\n  </shape>)', re.S)
_OBJ = re.compile(r'<!--opticalnav-obj:(\{.*?\})-->', re.S)


def labels(text: str) -> dict[str, str]:
    """Object id -> label, from the scene's ``opticalnav-obj`` comments."""
    import json
    out = {}
    for m in _OBJ.finditer(text):
        try:
            d = json.loads(m.group(1))
        except ValueError:
            continue
        if d.get("id"):
            out[d["id"]] = str(d.get("label", ""))
    return out
