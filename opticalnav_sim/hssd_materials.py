"""HSSD's materials that leave out their metalness and roughness, filled in when a scene is loaded.

glTF reads a missing metallicFactor and roughnessFactor as 1 and 1, and 56 % of HSSD's materials miss them: rugs, leaves and sofas came
into the packs as rough bare metal (``roughconductor``, alpha 1), wrong in colour, polarization and near-infrared alike. The table
data/hssd_materials.json (tools/hssd_materials.py) holds what each such material is; ``fix`` rewrites the scene's text by it: a
non-metal becomes a ``pplastic`` of the same colour and the table's roughness, a real metal only gets its roughness. A copy that lost its
HSSD name (a scene's own "S91_bar_stool_...") is known by what the defaults leave: a bare conductor of roughness exactly 1, which no real
metal here has, under a name that says neither metal nor glass. The packs stay as they are. OPTICALNAV_HSSD_FIX=0 turns it off.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

ON = os.environ.get("OPTICALNAV_HSSD_FIX", "1") != "0"
_NAME = re.compile(r"HSSD_MAT::([0-9a-f]{12})[0-9a-f]*::(\d+)")
_CONDUCTOR = re.compile(r'<bsdf type="roughconductor">((?:(?!<bsdf|</bsdf>).)*)</bsdf>', re.S)
_DEFAULT_ALPHA = re.compile(r'<float name="alpha" value="(?:1|1\.0+|0\.99[5-9]\d*)" />')


# names that keep such a conductor: a metal, a pane, or Infinigen's "ir_..." (its own generator states what it means)
_KEEP = re.compile(r"^ir_|metal|steel|chrome|alumin|copper|brass|iron|gold|silver|zinc|nickel|bronze|mirror|foil|glass|water", re.I)
RENAMED_ROUGHNESS = 0.6   # hssd_blender_ir's for a material without evidence


@lru_cache(maxsize=1)
def _table() -> dict:
    return json.loads((Path(__file__).parent / "data" / "hssd_materials.json").read_text())


def lookup(material: str):
    """[metallic 0/1, roughness, near-infrared class or None] of an HSSD material's Blender name, or None: it states its own values."""
    m = _NAME.search(material or "") if ON else None
    return _table().get(m.group(1), {}).get(str(int(m.group(2)))) if m else None


def _colour_of(eta: str, k: str) -> str:
    """The base colour a converted metal's eta and k were made of: its reflectance at normal incidence, per channel."""
    out = []
    for n, x in zip((float(v) for v in eta.split()), (float(v) for v in k.split())):
        out.append(((n - 1) ** 2 + x * x) / ((n + 1) ** 2 + x * x))
    return " ".join(f"{min(max(v, 0.0), 1.0):.5f}" for v in out)


def bsdf(text: str, metallic: int, roughness: float) -> str:
    """A BSDF's text with its one conductor filled in. A blend of a metal and a plastic states a metalness: left alone."""
    if "blendbsdf" in text:
        return text

    def one(m):
        body = m.group(1)
        if metallic and _DEFAULT_ALPHA.search(body) is None:
            return m.group(0)
        body = _DEFAULT_ALPHA.sub(f'<float name="alpha" value="{max(roughness ** 2, 0.001):.6f}" />', body)
        if metallic:
            return f'<bsdf type="roughconductor">{body}</bsdf>'
        eta, k = (re.search(rf'<rgb name="{n}" value="([^"]*)" />', body) for n in ("eta", "k"))
        if 'name="specular_reflectance"' in body:
            body = body.replace('name="specular_reflectance"', 'name="diffuse_reflectance"')
        elif eta and k:
            body = body.replace(eta.group(0), f'<rgb name="diffuse_reflectance" value="{_colour_of(eta.group(1), k.group(1))}" />')
        else:
            return m.group(0)
        body = re.sub(r'\s*<rgb name="(?:eta|k)" value="[^"]*" />|\s*<string name="material" value="[^"]*" />', "", body)
        return f'<bsdf type="pplastic"><float name="int_ior" value="1.5" />{body}</bsdf>'
    return _CONDUCTOR.sub(one, text)


def _entry(material: str, shape_id: str, body: str):
    """What to fill in for a shape's or a BSDF's material, or None."""
    name = material or shape_id
    if "HSSD_MAT::" in name:
        return lookup(name)
    if _KEEP.search(name.removeprefix("group_")) or not any(_DEFAULT_ALPHA.search(c) for c in _CONDUCTOR.findall(body)):
        return None
    return [0, RENAMED_ROUGHNESS, None]


def fix(text: str) -> tuple[str, int]:
    """A scene's text with its HSSD materials filled in, and how many BSDFs changed."""
    if not ON or "roughconductor" not in text:
        return text, 0
    from . import nir_materials as nm   # it asks this module for classes
    names, count = nm.labels(text), 0
    refs: dict[str, str] = {}           # a BSDF defined once -> the material of its first user

    def shape(m):
        nonlocal count
        material = names.get(m.group(2), ("", ""))[1]
        for rid in re.findall(r'<ref\b[^>]*\bid="([^"]+)"', m.group(3)):
            refs.setdefault(rid, material or m.group(2))
        e = _entry(material, m.group(2), m.group(3))
        if e is None:
            return m.group(0)
        body = bsdf(m.group(3), e[0], e[1])
        count += body != m.group(3)
        return m.group(1) + body + m.group(4)

    def definition(m):
        nonlocal count
        whole = m.group(1) + m.group(3)
        plain = re.sub(r'<bsdf id="[^"]*" type=', "<bsdf type=", whole, count=1)   # an id on the outer BSDF hides a bare conductor
        e = _entry(refs.get(m.group(2), m.group(2)), "", plain)
        if e is None:
            return m.group(0)
        new = bsdf(plain, e[0], e[1])
        new = new.replace("<bsdf type=", f'<bsdf id="{m.group(2)}" type=', 1)
        count += new != whole
        return new
    text = nm._SHAPE.sub(shape, text)
    return nm._BSDF_DEF.sub(definition, text), count
