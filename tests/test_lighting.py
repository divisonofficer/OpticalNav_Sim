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


def test_emergency_lights_are_strong_fixtures_with_both_sides():
    """A trim diffuser is no emergency light (GYEONGGI14_02's black outage frame); a panel's back stays on with it."""
    def lamp(lid, x, rad, size):
        n = note(lid, "ceiling light", x=x)
        n.update(emitter_radiance=[rad] * 3, geometry={"center": [x, 0.0], "size_m": [size, 0.01, size]})
        return n
    notes = {n["id"]: n for n in [lamp(f"panel_{i}", 3.0 * i, 4.0, 0.6) for i in range(8)]
             + [lamp(f"panel_{i}__back", 3.0 * i, 4.0, 0.6) for i in range(8)]
             + [lamp(f"trim_{i}", 3.0 * i + 1, 0.3, 0.25) for i in range(30)]}
    picked = L._emergency_pick(sorted(notes), notes, 0.25)
    assert picked and not any(p.startswith("trim") for p in picked)
    assert all((p + "__back") in picked for p in picked if not p.endswith("__back"))


def test_equal_lights_keep_their_own_radiance_parameters():
    """Mitsuba merges equal objects: two lights of one colour must not share one bandscale texture."""
    import re
    server = pytest.importorskip("opticalnav_sim.server")
    shape = '\n  <shape type="rectangle" id="{}">\n    <emitter type="area"><rgb name="radiance" value="2 1.5 1" /></emitter>\n  </shape>'
    text = server.band_lights_text('<scene version="3.0.0">' + shape.format("a") + shape.format("b") + "\n</scene>", {}, {})
    values = re.findall(r'<rgb name="nested" value="([^"]+)"', text)
    assert len(values) == 2 and values[0] != values[1]
    a, b = ([float(v) for v in x.split()] for x in values)
    assert all(abs(q / p - 1.0) < 1e-5 for p, q in zip(a, b))


def test_dim_evening_has_sky_light_without_the_sun():
    from opticalnav_sim import lighting

    roles = {"panel": "main", "pendant": "task", "strip": "decor"}
    out = lighting.resolve("dim_evening", roles)
    assert out["daylight"] == 0.01 and out["sun"] == 0.0 and out["light_scale"] == {"panel": 0.0, "pendant": 0.0003, "strip": 0.0015}
    assert "dim_evening" not in lighting.DEFAULT_MIX      # seeded draws stay as they were
    for name in lighting.SCENARIOS:      # every other scenario: the sun goes with the sky, as before
        r = lighting.resolve(name, roles)
        assert name == "dim_evening" or r["sun"] == r["daylight"]
    r = lighting.resolve({"name": "normal", "daylight": 0.3, "seed": 1}, roles)
    assert r["sun"] == r["daylight"] == 0.3
    assert lighting.resolve({"name": "dim_evening", "sun": 0.01}, roles)["sun"] == 0.01


def test_after_hours_leaves_a_few_dimmed_lights_and_no_daylight():
    from opticalnav_sim import lighting
    roles = {**{f"ceiling_{i}": "main" for i in range(12)}, "pendant": "task", "shelf": "decor", "exit": "sign"}
    out = lighting.resolve("after_hours", roles, {k: {"geometry": {"center": [i, 0], "size_m": [1, 0, 1]}, "emitter_radiance": [5, 5, 5]}
                                                  for i, k in enumerate(roles)})
    scale = out["light_scale"]
    assert out["daylight"] == 0 and scale["pendant"] == 0 and scale["shelf"] == 0.3 and "exit" not in scale
    on = [k for k in roles if roles[k] == "main" and scale[k] > 0]
    assert 1 <= len(on) <= 3 and all(scale[k] == 0.3 for k in on)
    assert "after_hours" not in lighting.DEFAULT_MIX      # seeded draws stay as they were
