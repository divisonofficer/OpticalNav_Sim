"""HSSD materials without metalness or roughness are filled in at load (hssd_materials.py): text only, no render."""
import re

from opticalnav_sim import hssd_materials as hm, nir_materials as nm

RUG = "HSSD_MAT::003949689122aaaaaaaaaaaaaaaaaaaaaaaaaaaa::000"
OBJ = '<!--opticalnav-obj:{{"id":"{0}","label":"x","material":"{1}"}}-->'
METAL = '''<bsdf type="twosided">
      <bsdf type="roughconductor">
          {}
          <float name="alpha" value="1.000000" />
      </bsdf>
      </bsdf>'''
CONST = '<rgb name="eta" value="1.0 1.5 0.5" />\n          <rgb name="k" value="2.0 1.0 3.0" />'
TEX = '<string name="material" value="Al" />\n          <texture name="specular_reflectance" type="bitmap"><string name="filename" value="a.png" /></texture>'


def scene(material, inner, ref=False):
    body = '<ref id="m0" />' if ref else inner
    top = f'\n  <bsdf id="m0" type="twosided">{inner.split(">", 1)[1]}' if ref else ""
    return f'<scene>{top}\n  {OBJ.format("a", material)}\n  <shape type="ply" id="a">\n    {body}\n  </shape>\n</scene>'


def test_a_rug_is_no_metal():
    assert hm.lookup(RUG)[0] == 0 and hm.lookup(RUG)[2] == "fabric" and hm.lookup(RUG + ".001") == hm.lookup(RUG)
    for inner, colour in ((METAL.format(TEX), 'texture name="diffuse_reflectance"'), (METAL.format(CONST), 'rgb name="diffuse_reflectance"')):
        for ref in (False, True):
            out, n = hm.fix(scene(RUG, inner, ref))
            assert n == 1 and "roughconductor" not in out and colour in out and 'name="eta"' not in out and '"Al"' not in out, (ref, out)
            alpha = float(re.search(r'name="alpha" value="([^"]+)"', out).group(1))
            assert abs(alpha - hm.lookup(RUG)[1] ** 2) < 1e-4
            assert nm.assign(out)[0]["a"] == "fabric"


def test_the_colour_comes_back_from_eta_and_k():
    r = [((n - 1) ** 2 + k * k) / ((n + 1) ** 2 + k * k) for n, k in ((1.0, 2.0), (1.5, 1.0), (0.5, 3.0))]
    assert [float(v) for v in hm._colour_of("1.0 1.5 0.5", "2.0 1.0 3.0").split()] == [round(v, 5) for v in r]


def test_what_states_its_values_stays(monkeypatch):
    steel = scene("brushed_steel", METAL.format(CONST))
    assert hm.fix(steel) == (steel, 0)
    blend = scene(RUG, f'<bsdf type="blendbsdf">{METAL.format(CONST)}<bsdf type="pplastic"></bsdf></bsdf>')
    assert hm.fix(blend) == (blend, 0)
    copper = next(f"HSSD_MAT::{h}{'a' * 28}::{int(i):03d}" for h, v in hm._table().items() for i, e in v.items() if e[0])
    out, n = hm.fix(scene(copper, METAL.format(CONST)))
    assert n == 1 and "roughconductor" in out and 'value="1.000000"' not in out          # a real metal: its roughness only
    monkeypatch.setattr(hm, "ON", False)
    assert hm.fix(scene(RUG, METAL.format(CONST)))[1] == 0


def test_a_renamed_copy_is_known_by_the_defaults():
    for name in ("S91_bar_stool_target_1__part_2", "Shader3"):
        out, n = hm.fix(scene(name, METAL.format(TEX)))
        assert n == 1 and "roughconductor" not in out, name
    for name, alpha in (("brushed_steel", "1.000000"), ("ir_elev_frame", "1.000000"), ("wall_mirror", "1.000000"), ("S91_bar_stool", "0.300000")):
        text = scene(name, METAL.format(TEX).replace("1.000000", alpha))
        assert hm.fix(text) == (text, 0), name
