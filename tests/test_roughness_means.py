"""A roughness program's mean in its place (server.roughness_means_text, cyclestex ``flat_value``)."""
import json
import os

import numpy as np
import pytest

from opticalnav_sim import server

PROGRAM = "opos 1 0 0 0 0 1 0 0 0 0 1 0;noise %0 3 5 0.5 2 0 1 0"
XML = (f'<scene version="3.0.0"><bsdf type="pplastic" id="a"><texture name="alpha" type="cyclestex"><string name="program" value="{PROGRAM}" />'
       f'<rgb name="preview" value="0.5 0.5 0.5" /></texture><texture name="diffuse_reflectance" type="cyclestex">'
       f'<string name="program" value="{PROGRAM}" /></texture></bsdf></scene>')


def test_only_roughness_with_a_known_mean_is_switched(tmp_path):
    assert server.roughness_means_text(XML, tmp_path) == (XML, 0)   # no file: the text as it is
    (tmp_path / "roughness_means.json").write_text(json.dumps({"means": {server.roughness_key(PROGRAM): 0.123}}))
    text, n = server.roughness_means_text(XML, tmp_path)
    assert n == 1 and text.count("flat_value") == 1 and 'name="flat_value" value="0.12300"' in text
    assert PROGRAM in text and text.index("flat_value") < text.index("diffuse_reflectance")
    (tmp_path / "roughness_means.json").write_text(json.dumps({"means": {"other": 0.1}}))
    assert server.roughness_means_text(XML, tmp_path) == (XML, 0)


def test_a_recording_of_its_own_and_only_where_asked():
    r = server.Resident.__new__(server.Resident)
    r.rgbn, r.unpolarized, r.flash_pdf, r.max_depth, r.rr_depth, r.caustics, r.split = True, True, server.FLASH_PDF, 0, 0, True, False
    exact = r._key(16, 8, 8, "active", None, 1.0)
    r.rough_mean = True
    assert r._key(16, 8, 8, "active", None, 1.0) == exact + ("rough_mean",)
    assert server.Look().rough_mean is False


def test_each_recording_is_traced_in_its_own_form(monkeypatch):
    r, seen = server.Resident.__new__(server.Resident), []
    monkeypatch.setattr(r, "render_passes", lambda *a: seen.append(os.environ["OPTICALNAV_CTEX_FLAT"]), raising=False)
    r._traced(True, 1), r._traced(False, 1)
    assert seen == ["1", "0"] and os.environ["OPTICALNAV_CTEX_FLAT"] == "0"


def test_the_plugin_switches_when_traced(monkeypatch):
    mi = pytest.importorskip("mitsuba")
    if "cuda_rgbn" not in mi.variants():
        pytest.skip("no cuda_rgbn variant")
    mi.set_variant("cuda_rgbn")
    try:
        plain = mi.load_dict({"type": "cyclestex", "program": PROGRAM})
        tex = mi.load_dict({"type": "cyclestex", "program": PROGRAM, "flat_value": 0.123})
    except RuntimeError as e:
        pytest.skip(str(e)[:80])
    import drjit as dr
    si = dr.zeros(mi.SurfaceInteraction3f, 64)
    si.p = mi.Point3f(dr.linspace(mi.Float, 0, 3, 64), 0.3, 0.7)
    want = np.array(plain.eval_1(si))
    assert want.std() > 0 and np.array_equal(np.array(tex.eval_1(si)), want)
    monkeypatch.setenv("OPTICALNAV_CTEX_FLAT", "1")
    assert np.array_equal(np.array(plain.eval_1(si)), want)   # no flat value: the program
    assert np.allclose(np.array(tex.eval_1(si)), 0.123)
