"""NIR reflectance by material class (nir_materials.py and its wiring in the server's scene text): no render."""
import pytest

from opticalnav_sim import nir_materials as nm
from opticalnav_sim import server as sv

PLASTIC = '<bsdf type="twosided"><bsdf type="pplastic"><rgb name="diffuse_reflectance" value="{}" /></bsdf></bsdf>'


def shape(sid, rgb, kind="pplastic"):
    body = PLASTIC.format(rgb) if kind == "pplastic" else f'<bsdf type="{kind}"><rgb name="specular_reflectance" value="{rgb}" /></bsdf>'
    return f'\n  <shape type="ply" id="{sid}">{body}\n  </shape>'


def scene(*shapes):
    return '<scene version="3.0.0">' + "".join(shapes) + "\n</scene>"


def test_classes_by_words_kind_and_colour():
    dark, light = PLASTIC.format("0.02 0.02 0.02"), PLASTIC.format("0.9 0.9 0.9")
    assert nm.classify("walnut_shelf", "", light) == "wood"
    assert nm.classify("chair_base", "", dark) == "black_plastic"
    assert nm.classify("chair_base", "", light) is None                       # a bright plastic: no class
    assert nm.classify("lounge_fabric", "", dark) == "black_cloth"
    assert nm.classify("lounge_fabric", "", light) is None                    # a light cloth: no figure for it
    assert nm.classify("menu_display", "", light) == "white_paper"
    assert nm.classify("newsprint_wall", "", PLASTIC.format("0.4 0.4 0.4")) == "paper"
    assert nm.classify("steel_rail", "", dark) is None                       # words that are not a plastic: kept out
    assert nm.classify("handrail", "", '<bsdf type="roughconductor"><rgb name="specular_reflectance" value="0.9 0.9 0.9" /></bsdf>') is None
    assert nm.classify("x", "ceramic cup", dark) is None


def test_every_class_has_a_value_and_a_source_marked_as_estimate():
    assert set(nm.CLASSES) == set(nm.SOURCE)
    assert all(0.0 < v <= 1.0 for v in nm.CLASSES.values())
    assert all(s.startswith("ESTIMATE") for s in nm.SOURCE.values())          # none is a measured value yet


def test_labels_are_read_from_the_scene_comments():
    t = '<!--opticalnav-obj:{"id":"a","type":"landmark","label":"merged:Dark_steel"}-->'
    assert nm.labels(t) == {"a": "merged:Dark_steel"}


def test_off_the_scene_text_has_no_override_and_no_class_uniforms(monkeypatch):
    monkeypatch.setattr(sv, "NIR_MATERIALS", False)
    text = sv.nir_scene_text(scene(shape("walnut_shelf", "0.3 0.2 0.1"), shape("wall", "0.9 0.9 0.9")))
    assert "override" not in text and text.count('type="rgb2nir"') == 2


def test_on_a_classified_shape_gets_the_class_uniform_and_the_rest_do_not(monkeypatch):
    monkeypatch.setattr(sv, "NIR_MATERIALS", True)
    text = sv.nir_scene_text(scene(shape("walnut_shelf", "0.3 0.2 0.1"), shape("wall", "0.9 0.9 0.9"), shape("rail", "0.9 0.9 0.9", "roughconductor")))
    assert text.count('type="rgb2nir"') == 3 and text.count('name="override"') == 1
    assert 'name="override" id="nir_cls_wood"' in text


def test_class_uniforms_are_minus_one_unless_the_view_asks():
    off, on = sv.Look().uniforms(), sv.Look(nir_materials=True).uniforms()
    for c, v in nm.CLASSES.items():
        assert off[nm.UNIFORM_PREFIX + c] == -1.0 and on[nm.UNIFORM_PREFIX + c] == pytest.approx(v)
