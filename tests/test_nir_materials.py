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


def test_classes_by_words_material_names_kind_and_colour():
    dark, light = PLASTIC.format("0.02 0.02 0.02"), PLASTIC.format("0.8 0.8 0.8")
    cases = [("", "", "oak.002", light, "wood"), ("", "", "stainless", light, "metal"), ("", "", "white_painted_steel", light, "paint"),
             ("", "tree_small_02_leaves", "", light, "plant"), ("", "", "Rush_reed_0", light, "plant"),
             ("", "", "Honed_limestone-chip_terrazzo_11301", light, "mineral"), ("", "", "SideTable:wood", light, "wood"),
             ("", "merged:r008_charcoal_grey_lounge_fabric", "r008_charcoal_grey_lounge_fabric", dark, "fabric"),
             ("", "", "r044_black_painted_metal_stool", dark, "black_plastic"), ("walnut_shelf", "", "", light, "wood"),
             ("", "", "black_plastic_cover", dark, "black_plastic"), ("dining_chair", "", "HSSD_MAT::0ff2", light, "general"),
             ("street_lamp", "", "", light, "general"), ("bookshelf", "", "", light, "general"),   # not "tree", "book"
             ("", "", "BD08_r126_dark_charcoal_showroom_finish", dark, "general"), ("menu_display", "", "", light, "paper")]
    for sid, label, material, bsdf, want in cases:
        assert nm.classify(sid, label, bsdf, material) == want, (sid, label, material)
    conductor = '<bsdf type="roughconductor"><rgb name="specular_reflectance" value="0.9 0.9 0.9" /></bsdf>'
    assert nm.classify("handrail", "", conductor, "stainless") is None          # not a pplastic: the pseudo reflectance stays


def test_table_comes_from_the_script_and_says_so():
    assert set(nm.AFFINE) >= {"general", "bark", "wood", "fabric", "plastic", "metal", "mineral", "paint", "paper"}
    assert set(nm.CONSTANT) == {"plant", "black_plastic"}
    assert all(0.0 <= t["a"] <= 0.6 and 0.0 < t["b"] < 1.8 for c, t in nm.TABLE.items() if c in nm.AFFINE)
    assert all(v.startswith("ESTIMATE") for v in nm.SOURCE.values()) and "Hesai" in nm.TABLE["black_plastic"]["source"]


def test_labels_read_object_label_and_material():
    t = '<!--opticalnav-obj:{"id":"a","type":"landmark","label":"merged:Dark_steel","material":"Dark_steel2"}-->'
    assert nm.labels(t) == {"a": ("merged:Dark_steel", "Dark_steel2")}


def test_off_the_scene_text_has_no_class_refs(monkeypatch):
    monkeypatch.setattr(sv, "NIR_MATERIALS", False)
    text = sv.nir_scene_text(scene(shape("walnut_shelf", "0.3 0.2 0.1"), shape("wall", "0.9 0.9 0.9")))
    assert "override" not in text and "affine" not in text and text.count('type="rgb2nir"') == 2


def test_on_a_diffuse_slot_gets_its_class_and_a_specular_slot_does_not(monkeypatch):
    monkeypatch.setattr(sv, "NIR_MATERIALS", True)
    text = sv.nir_scene_text(scene(shape("walnut_shelf", "0.3 0.2 0.1"), shape("wall", "0.9 0.9 0.9"),
                                   shape("rail", "0.9 0.9 0.9", "roughconductor"), shape("fern_pot", "0.2 0.4 0.2")))
    assert text.count('type="rgb2nir"') == 4
    assert 'id="nir_cls_wood_a"' in text and 'id="nir_cls_general_a"' in text and 'name="override" id="nir_cls_plant"' in text
    rail = text[text.index('id="rail"'):text.index('id="fern_pot"')]
    assert "affine" not in rail and "override" not in rail                    # a conductor: pseudo


def test_uniforms_are_off_unless_the_view_asks():
    off, on = sv.Look().uniforms(), sv.Look(nir_materials=True).uniforms()
    for c in nm.AFFINE:
        assert off[f"nir_cls_{c}_a"] == -1.0 and on[f"nir_cls_{c}_a"] == pytest.approx(nm.TABLE[c]["a"])
        assert off[f"nir_cls_{c}_c"] == 0.0 and on[f"nir_cls_{c}_c"] == pytest.approx(nm.TABLE[c]["c"])
    assert off["nir_cls_plant"] == -1.0 and on["nir_cls_plant"] == pytest.approx(nm.TABLE["plant"]["const"])


def test_paint_and_cables_named_black_are_black_plastic():
    of = lambda name, v: nm.classify(name, "", PLASTIC.format(f"{v} {v} {v}"))
    for name in ("black_paint", "cable_black", "dark_wire"):
        assert of(name, 0.05) == "black_plastic", name
    assert of("black_paint", 0.5) == "paint" and of("cable_black", 0.5) == "general"
    assert of("rack_dark_panel", 0.05) == "general"


def test_table_follows_the_measured_spectra():
    """What the public spectra say at 850 nm: black paint stays black, red paper is bright, black cloth is bright."""
    def nir(c, r, g, b):
        t, lum = nm.TABLE[c], 0.2126 * r + 0.7152 * g + 0.0722 * b
        return t["a"] + t["b"] * lum + t["c"] * (max(r, g, b) - lum)
    assert nir("paint", 0.03, 0.03, 0.03) < 0.1 and nir("general", 0.05, 0.05, 0.05) < 0.12
    assert nir("paper", 0.66, 0.11, 0.08) > 0.6 and nir("fabric", 0.03, 0.03, 0.03) > 0.4
    assert 0.65 < nir("paint", 0.8, 0.8, 0.8) < 0.9


def test_an_older_plugin_gets_no_colour_term(monkeypatch):
    assert 'name="affine_c"' in nm.refs("wood")
    monkeypatch.setattr(nm, "COLOUR", False)
    assert "affine_c" not in nm.refs("wood") and 'name="affine_b"' in nm.refs("wood")


def test_the_material_name_goes_before_the_object_name():
    of = lambda obj, mat, v=0.3: nm.classify(obj, obj, PLASTIC.format(f"{v} {v} {v}"), mat)
    assert of("Plywood_box_lounge_chair", "kit_fabric_navy_57162") == "fabric"
    assert of("mid_shrub_11__part_7", "shader_birch_mat.101") == "wood" and of("court_tree", "tree_small_02_trunk") == "bark"
    assert of("mid_shrub_11__part_2", "shader_leaf_new.044") == "plant"
    assert of("CS03_leaf_south_2", "A_neutral_steel_door_paint") == "paint"        # a door's leaf
    assert of("dark_brown_pot", "terracotta_planter") == "mineral"
    assert of("Book_3_3", "ig_velvet_v3_Book_3_3.008") == "fabric" and of("Book_4_1", "ig_leather_v4_Book_4_1") == "general"
    assert of("Bed", "ir_h2_duvet") == "fabric" and of("Bed", "ir_h2_throw_0") == "fabric" and of("Rack", "CS02_orange_cable_jacket") == "general"
    assert of("office_plant", "HSSD_MAT::31c1ec3c") == "plant"                      # a name that says nothing: the object's
    assert of("S110_planting_0_8_camellia", "HSSD_MAT::55c7921f") == "plant" and of("herb_pot", "HSSD_MAT::0ac10c43") == "general"


def test_the_wavelength_picks_the_table():
    assert all({c: set(t) & {"a", "b", "c", "const"} for c, t in tab.items()} == {c: set(t) & {"a", "b", "c", "const"} for c, t in nm.TABLE.items()}
               for tab in nm.TABLES.values())
    at = lambda v: sv.Look(nir_materials=v).uniforms()
    assert at(True) == at(850) and at(940) != at(850) and at(0)["nir_cls_wood_a"] == -1.0
    assert at(940)["nir_cls_wood_a"] == pytest.approx(nm.TABLES[940]["wood"]["a"])
    from opticalnav_sim import MatterSim
    sim = MatterSim.Simulator()
    with pytest.raises(ValueError):
        sim.setNirWavelength(900)
    sim.setNirWavelength(940)
    assert sim.nir_nm == 940


def test_daylight_is_dimmer_at_940_nm():
    assert sv.nir_levels({}) == sv.nir_levels({"nir_nm": 850}) == sv.NIR_DEFAULTS
    assert sv.nir_levels({"nir_nm": 940}) == {**sv.NIR_DEFAULTS, "daylight": 0.30}
    assert sv.nir_levels({"nir_nm": 940, "nir": {"daylight": 0.5}})["daylight"] == 0.5   # the view's own value wins
