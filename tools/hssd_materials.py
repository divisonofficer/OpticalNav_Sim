#!/usr/bin/env python3
"""HSSD's materials that say nothing of their metalness or roughness -> opticalnav_sim/data/hssd_materials.json.

    PYTHONPATH=<robomituba>/modules/hssd_blender_ir/src python3 tools/hssd_materials.py --models <hssd-models> --hab <hssd-hab>

More than half of HSSD's materials leave metallicFactor and roughnessFactor out, and glTF's defaults are 1 and 1: a rug, a leaf or a sofa
becomes rough bare metal. robomituba's hssd_blender_ir decides such a material's values from its original name, the object's WordNet
label and its title (classify_material, the authority: nothing is decided twice here). This tool writes what the render server needs:

    {"<first 12 digits of the model's hash>": {"<material index>": [metallic 0/1, roughness, near-infrared class or null]}}

Left out, so left as they are: a material that states its values, a mirror or a glass, one with no evidence at all keeps [0, 0.6, null].
A part of a potted plant takes the plant class only by its own name, a texture, or a green colour: its pot carries the same label. So does
a chair's fabric: only a textile thing's (a rug, a curtain), a named or a textured part is one.
"""
import argparse
import json
import re
import struct
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opticalnav_sim import nir_materials as nm  # noqa: E402

FAMILY_CLASS = {"foliage": "plant", "wood": "wood", "fabric": "fabric", "plastic": "plastic", "paper": "paper", "rock": "mineral", "stone": "mineral",
                "ceramic": "mineral", "concrete": "mineral", "metal": "paint", "coated_metal_approx": "paint", "rubber": "plastic"}
TEXTILE = re.compile(r"rug|carpet|curtain|drape|pillow|cushion|towel|blanket|quilt|bedspread|bedclothes|mat\.n|throw|tapestry|hammock")
METAL_NAME = re.compile(r"chrome|metal|steel|alumin|copper|brass|iron|gold|silver|mirror|nickel|bronze", re.I)


def gltf(path: Path) -> dict:
    with path.open("rb") as f:
        head = f.read(20)
        return json.loads(f.read(struct.unpack("<I", head[12:16])[0]))


def entry(material: dict, record: dict):
    pbr = material.get("pbrMetallicRoughness", {})
    name = material.get("name") or ""
    if "metallicFactor" in pbr or "metallicRoughnessTexture" in pbr:
        return None
    if "roughnessFactor" in pbr:   # metalness alone left out: a polished plate, or real chrome by its name
        if METAL_NAME.search(name):
            return None
        metallic, rough, family, named = 0, pbr["roughnessFactor"], None, False
    else:
        rule = record["remediation"]["rule_id"]
        family = record.get("asset_surface_family") or (rule.split(".")[1] if rule.startswith(("name.", "metadata.")) else None)
        named = rule.startswith("name.") or record.get("family_evidence") == "material_name"
        metallic, rough = int(record["effective_mr"]["metallic"] > 0.5), record["effective_mr"]["roughness"]
    if "mirror" in name.lower() or (record["asset_metadata"] or {}).get("wnsynsetkey", "").startswith(("mirror", "wall_mirror")):
        return None
    if family == "glass":   # a "glass" with a picture on it is a framed print's face
        return [0, 0.4, "paper"] if "baseColorTexture" in pbr else None
    words = nm._words(re.sub(r"([a-z])([A-Z])", r"\1 \2", name))
    cls = next((c for c, keys in nm._RULES if nm._has([re.sub(r"\d+$", "", w) for w in words], keys)), None) or FAMILY_CLASS.get(family)
    if cls == "plant" and not named and "baseColorTexture" not in pbr:
        r, g, b = pbr.get("baseColorFactor", [1, 1, 1])[:3]
        cls = "plant" if g > r and g > b else None
    if cls == "fabric" and not named and "baseColorTexture" not in pbr and not TEXTILE.search((record["asset_metadata"] or {}).get("wnsynsetkey") or ""):
        cls = None   # a chair's label covers its legs too
    return [metallic, round(float(rough), 2), None if cls == "metal" else cls]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--hab", type=Path, required=True, help="has semantics/objects.csv and metadata/")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "opticalnav_sim" / "data" / "hssd_materials.json")
    args = ap.parse_args()
    from hssd_blender_ir.compiler import _object_metadata
    from hssd_blender_ir.pbr import classify_material
    labels, out, count, broken = _object_metadata(args.hab), {}, Counter(), 0
    for path in sorted((args.models / "objects").glob("*/*.glb")):
        if re.fullmatch(r"[0-9a-f]{40}", path.stem) is None:
            continue
        try:
            materials = gltf(path).get("materials", [])
        except (ValueError, struct.error, OSError):
            broken += 1
            continue
        for i, m in enumerate(materials):
            record = classify_material(scene_id="opticalnav", asset_id=path.stem, material_index=i, material=m, source_sha256="",
                                       asset_metadata=labels.get(path.stem))
            e = entry(m, record)
            count["materials"] += 1
            if e:
                if path.stem[:12] in out and out[path.stem[:12]].get("_") not in (None, path.stem):
                    raise SystemExit(f"two models share {path.stem[:12]}")
                out.setdefault(path.stem[:12], {"_": path.stem})[str(i)] = e
                count["filled in"] += 1
                count["metal" if e[0] else f"class {e[2]}"] += 1
    for v in out.values():
        del v["_"]
    args.out.write_text(json.dumps(out, separators=(",", ":"), sort_keys=True).replace("},", "},\n") + "\n")
    print(f"{len(out)} models, {dict(count)}, {broken} unreadable -> {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
