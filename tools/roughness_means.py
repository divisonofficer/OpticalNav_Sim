"""The mean of every procedural roughness (a cyclestex ``alpha``) of a converted scene over the surfaces that wear it.

    python3.10 tools/roughness_means.py packs/blend-cache/scenes/<scene> [...]

Writes roughness_means.json (a few KB) beside base.xml, which stays as it is. The render server reads it when it loads the scene: a view
with "rough_mean" then takes a roughness's mean and runs no program (server.roughness_means_text). The converter's ``preview`` is no
mean where the roughness comes from an image (0.25 for GYEONGGI14_03's steel tanks, whose mean is 0.10 to 0.12: they lost their
reflections). Needs a Mitsuba build with cyclestex on PYTHONPATH."""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opticalnav_sim.server import roughness_key  # noqa: E402

SAMPLES, MESHES = 20000, 4   # points a mesh, meshes a program


def means(folder: Path, mi) -> dict:
    root = ET.parse(folder / "base.xml").getroot()
    bsdfs = {b.get("id"): b for b in root.iter("bsdf") if b.get("id")}
    images = {t.get("id"): t for t in root if t.tag == "texture" and t.get("id")}

    def inline(xml: str) -> str:   # a program's images by reference, as nested textures
        def one(m):
            d = re.sub(r' id="[^"]+"', "", ET.tostring(images[m.group(2)]).decode().strip(), count=1)
            d = re.sub(r"^<texture", f'<texture name="{m.group(1)}"', d)
            return re.sub(r'(name="filename" value=")(?!/)', lambda k: k.group(1) + str(folder.resolve()) + "/", d)
        return re.sub(r'<ref name="(\w+)" id="([^"]+)"\s*/>', one, xml)

    worn: dict[str, list] = {}
    for shape in root.iter("shape"):
        ply = [c.get("value") for c in shape if c.get("name") == "filename" and str(c.get("value")).endswith(".ply")]
        for c in shape if ply else ():
            b = c if c.tag == "bsdf" else bsdfs.get(c.get("id")) if c.tag == "ref" else None
            for t in b.iter("texture") if b is not None else ():
                if t.get("type") == "cyclestex" and t.get("name") == "alpha":
                    worn.setdefault(ET.tostring(t).decode().strip(), []).append(ply[0])
    out = {}
    for xml, plys in worn.items():
        texture = mi.load_string(re.sub(r'^<texture name="alpha"', '<texture version="3.0.0"', inline(xml)))
        values = []
        for ply in plys[:MESHES]:
            mesh = mi.load_dict({"type": "ply", "filename": str(folder / ply)})
            rng = mi.PCG32(SAMPLES)
            ps = mesh.sample_position(0.0, mi.Point2f(rng.next_float32(), rng.next_float32()))
            si = mi.SurfaceInteraction3f(ps, [])
            si.uv, si.p, si.n, si.sh_frame, si.wi = ps.uv, ps.p, ps.n, mi.Frame3f(ps.n), mi.Vector3f(0, 0, 1)
            values.append(np.array(texture.eval_1(si)).ravel())
        ramps = re.search(r'name="ramps" value="([^"]*)"', xml)
        key = roughness_key(re.search(r'name="program" value="([^"]*)"', xml).group(1), ramps.group(1) if ramps else "")
        out[key] = round(float(np.concatenate(values).mean()), 5)
    return out


def main() -> None:
    import mitsuba as mi
    mi.set_variant("cuda_rgbn")
    for arg in sys.argv[1:]:
        folder = Path(arg)
        found = means(folder, mi)
        (folder / "roughness_means.json").write_text(json.dumps({"means": found}, indent=1) + "\n")
        print(f"{folder.name}: {len(found)} roughness programs")


if __name__ == "__main__":
    main()
