"""GYEONGGI14_03_r053: light from the lamps one sees, none from hidden lights.

The .blend lit the room with 30 lights no ray sees (light_hidden_*). Here their power goes to the fixtures beside them: the pendants'
bottom discs glow, the clamp spots get a glowing face in a dark tube as long as their 60 degree cone needs, the tank room's LED strips
take their area lights' power (x STRIPS: at full power they lit the tanks 1.2 to 1.5 times too bright). The five ceiling "fixture" lights and the "shelf LED"
have no fixture and go; so do the under-shelf light (its LED strip glows already) and the bulbs inside the closed pendants. A glowing
face of area A at W watts has the radiance W / (pi A), as Blender's area lights. Each new emitter gets an opticalnav-obj note, by which
the lighting scenarios find its role.

    python3 tools/visible_lamps.py <scene dir>      once, after tools/lower_pendants.py; again after a new conversion

The file before is kept as base.xml.before_visible_lamps."""
from __future__ import annotations

import json
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from math import pi, radians, tan
from pathlib import Path

import numpy as np

STRIPS, SPOT_R = 0.35, 0.045
BLACK = '    <bsdf type="diffuse">\n      <rgb name="reflectance" value="0.02 0.02 0.02" />\n    </bsdf>\n'


def shape(text: str, sid: str) -> str:
    m = re.search(r'  <shape type="ply" id="%s">.*?\n  </shape>' % re.escape(sid), text, re.S)
    assert m, f"no shape {sid}"
    return m.group(0)


def faces(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Area and normal of each triangle of a converter PLY."""
    h, _, d = path.read_bytes().partition(b"end_header\n")
    h = h.decode()
    nv, nf = (int(re.search(r"element %s (\d+)" % w, h).group(1)) for w in ("vertex", "face"))
    n = len(re.findall(r"property float", h.split("element face")[0]))
    v = np.frombuffer(d, "<f4", nv * n).reshape(nv, n)[:, :3]
    f = np.frombuffer(d[nv * n * 4:], np.dtype([("c", "u1"), ("i", "<i4", 3)]), nf)["i"]
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    a = np.linalg.norm(c, axis=1) / 2
    return a, c / np.maximum(2 * a, 1e-12)[:, None]


def convert(text: str, root: Path) -> tuple[str, Counter]:
    done, hidden, spots = Counter(), {}, []
    for m in list(re.finditer(r'  <!--opticalnav-obj:(\{[^\n]*\})-->\n  <shape type="\w+" id="(light_hidden_[^"]+)">.*?\n  </shape>\n', text, re.S)):
        note = json.loads(m.group(1))
        assert note["id"] == m.group(2)
        hidden[note["id"]] = note["metadata"]["light"]
        text = text.replace(m.group(0), "")
    mesh = lambda sid: faces(root / re.search(r'value="([^"]+\.ply)"', shape(text, sid)).group(1))
    glow = lambda level, colour: [round(level * c, 4) for c in colour]
    xml = lambda rad: '<rgb name="radiance" value="%s" />' % " ".join(f"{r:.4f}" for r in rad)

    def renote(sid: str, label: str, rad: list) -> None:
        nonlocal text
        m = re.search(r'<!--opticalnav-obj:(\{"id":"%s",[^\n]*\})-->' % re.escape(sid), text)
        note = json.loads(m.group(1))
        note.update(label=label, is_emitter=True, emitter_radiance=rad)
        text = text.replace(m.group(0), "<!--opticalnav-obj:" + json.dumps(note, separators=(",", ":")) + "-->")

    for lid, light in hidden.items():
        watts, colour = light["energy"], light["color"]
        if m := re.search(r"pendant_light_(\d+)$", lid):
            sid = f"r049_pendant_lamp_{m.group(1)}__part_0"
            area, normal = mesh(sid)
            assert (normal[:, 1] < -.99).all()
            rad, old = glow(watts / (pi * area.sum()), colour), shape(text, sid)
            head = re.match(r'  <shape [^\n]*\n[^\n]*\n', old).group(0)
            text = text.replace(old, head + BLACK + f'    <emitter type="area">\n      {xml(rad)}\n    </emitter>\n  </shape>')
            renote(sid, f"light:pendant lamp {m.group(1)}", rad)
            bulb = shape(text, f"r049_pendant_bulb_{m.group(1)}")
            text = text.replace(bulb, re.sub(r'\n    <emitter type="area">.*?</emitter>', "", bulb, flags=re.S))
            done["pendants"] += 1
        elif m := re.search(r"tank-room_area_(\d)$", lid):
            sid = "G3_r029_5000K_strip_diffuser_" + m.group(1)
            area, normal = mesh(sid)
            rad, old = glow(STRIPS * watts / (pi * area[normal[:, 1] < .5].sum()), colour), shape(text, sid)
            text = text.replace(old, re.sub(r'<rgb name="radiance" value="[^"]+" />', xml(rad), old))
            renote(sid, f"light:tank room LED strip {m.group(1)}", rad)
            done["strips"] += 1
        elif m := re.search(r"spot_light_(\d+)$", lid):
            p, d = (np.array(light[k])[[0, 2, 1]] for k in ("position", "direction"))      # plan (x, y, up) -> scene
            d = d / np.linalg.norm(d)
            end, at = p + 2 * SPOT_R / tan(radians(light["spot_size_deg"] / 2)) * d, p + d
            rad, sid = glow(watts / (4 * pi) / (pi * SPOT_R ** 2), colour), f"visible_spot_{m.group(1)}"   # the spot's W/sr on its axis
            note = json.loads(re.search(r'opticalnav-obj:(\{"id":"r049_pendant_lamp_00__part_0",[^\n]*\})-->', text).group(1))
            note.update(id=sid, label=f"light:clamp spot {m.group(1)}", material="", is_emitter=True, emitter_radiance=rad, metadata={})
            note["geometry"].update(center=light["position"][:2], size_m=[2 * SPOT_R] * 3, base_height_m=light["position"][2])
            c = lambda v: ", ".join(f"{q:.6f}" for q in v)
            point = lambda n, v: '    <point name="%s" x="%.6f" y="%.6f" z="%.6f" />\n' % (n, *v)
            spots.append("  <!--opticalnav-obj:" + json.dumps(note, separators=(",", ":")) + f'-->\n  <shape type="disk" id="{sid}">\n    <transform name="to_world">\n'
                         f'      <scale value="{SPOT_R}" />\n      <lookat origin="{c(p)}" target="{c(at)}" up="1, 0, 0" />\n    </transform>\n{BLACK}'
                         f'    <emitter type="area">\n      {xml(rad)}\n    </emitter>\n  </shape>\n  <shape type="cylinder" id="{sid}__tube">\n'
                         + point("p0", p) + point("p1", end) + f'    <float name="radius" value="{SPOT_R + .001:.3f}" />\n    <bsdf type="twosided">\n'
                         '      <bsdf type="diffuse">\n        <rgb name="reflectance" value="0.04 0.04 0.04" />\n      </bsdf>\n    </bsdf>\n  </shape>\n')
            done["spots"] += 1
        else:
            done["dropped"] += 1
    i = text.rindex("</scene>")
    text = text[:i] + "".join(spots) + text[i:]
    ET.fromstring(text)
    assert "light_hidden" not in text and dict(done) == {"pendants": 14, "strips": 3, "spots": 6, "dropped": 7}, done
    return text, done


if __name__ == "__main__":
    root = Path(sys.argv[1])
    path, keep = root / "base.xml", root / "base.xml.before_visible_lamps"
    assert not keep.exists(), "already done"
    text, done = convert(path.read_text(), root)
    shutil.copy2(path, keep)
    new = root / "base.xml.new"
    new.write_text(text)
    new.replace(path)
    print(dict(done))
