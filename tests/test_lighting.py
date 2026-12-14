"""Lighting roles and scenarios (opticalnav_sim/lighting.py)."""
import pytest

from opticalnav_sim import lighting as L


def note(lid, label, shape=None, material="", x=0.0):
    return {"id": lid, "label": label, "object": label, "material": material, "is_emitter": True,
            "emitter_shape": shape, "geometry": {"center": [x, 0.0]}}


NOTES = {n["id"]: n for n in (
    note("a", "R051 recessed ceiling diffuser", x=0), note("b", "R051 recessed ceiling diffuser.001", x=4),
    note("c", "R051 recessed ceiling diffuser.002", x=8), note("d", "Entry fir warm micro lamp.044"),
    note("e", "light:R054 pendant light"), note("f", "B6 r029 exit sign"), note("g", "R11 menu display"),
    note("h", "light:r009 outdoor daylight portal", "ceiling_panel"), note("i", "light:BD01 r003 booth key rose", "ceiling_panel"),
    note("j", "f0fa7f02f87161cdf2fe16cf7b99", "ceiling_panel"), note("k", "S9 r219 exit fir warm fill"))}


def test_roles_from_names():
    roles = L.classify(NOTES)
    assert [roles[k] for k in "abcdefghijk"] == ["main", "main", "main", "decor", "task", "sign", "display", "daylight",
                                                 "fill", "main", "fill"]
    assert L.classify({"s": note("s", "softbox")}, {"s": "fill"}) == {"s": "fill"}


def test_a_named_scenario_is_exact_and_needs_no_seed():
    roles = L.classify(NOTES)
    r = L.resolve("day_lights_off", roles, NOTES)
    assert r["daylight"] == 1.0 and r["off"] == [] and r["jitter"] == 0
    assert r["light_scale"]["a"] == 0 and r["light_scale"]["e"] == 0 and r["light_scale"]["d"] == 0
    assert "f" not in r["light_scale"] and "h" not in r["light_scale"]     # the exit sign and the daylight stay as they are
    assert L.resolve("night", roles, NOTES)["daylight"] == 0.0


def test_an_outage_keeps_the_signs_and_some_emergency_lights():
    roles = L.classify(NOTES)
    r = L.resolve("outage_night", roles, NOTES)
    assert r["light_scale"].get("f", 1.0) == 1.0
    assert r["emergency"] and all(roles[l] == "main" for l in r["emergency"])
    assert all(r["light_scale"][l] == pytest.approx(0.12) for l in r["emergency"])
    lit = [l for l in roles if r["light_scale"].get(l, 1.0) > 0]
    assert set(lit) == {"f"} | set(r["emergency"])


def test_random_is_reproducible_by_seed_and_varies_with_it():
    roles = L.classify(NOTES)
    a = L.resolve({"name": "random", "seed": 7}, roles, NOTES)
    assert a == L.resolve({"name": "random", "seed": 7}, roles, NOTES)
    names = {L.resolve({"name": "random", "seed": s}, roles, NOTES)["scenario"] for s in range(60)}
    assert len(names) >= 5
    with pytest.raises(ValueError):
        L.resolve("random", roles, NOTES)
    with pytest.raises(ValueError):
        L.resolve("disco", roles, NOTES)


def test_overrides():
    roles = L.classify(NOTES)
    r = L.resolve({"name": "normal", "levels": {"decor": 0}, "daylight": 0.3}, roles, NOTES)
    assert r["light_scale"] == {"d": 0.0, "h": 0.3} and r["daylight"] == 0.3
