"""glass_nee: light through thin glass keeps its brightness and tint; hidden lights and the sun, which no other sample brings, come through too."""
import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")
if "cuda_rgbn" not in mi.variants():
    pytest.skip("needs the patched CUDA build", allow_module_level=True)
mi.set_variant("cuda_rgbn")


def floor(glass_nee, tint, light, seed=0, tilt=0.0, spp=4096, surface=None, light_id="light", **options):
    T = mi.ScalarTransform4f
    bsdf = {"type": "dielectric", "int_ior": 1.5, "ext_ior": 1.0, "specular_transmittance": {"type": "rgb", "value": tint}}
    pane = T().translate([0, 0, 1]).rotate([1, 0, 0], tilt).scale([4, 4, 0.005])
    scene = {
        "type": "scene",
        "floor": {"type": "rectangle", "bsdf": surface or {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.5, 0.5, 0.5]}}},
        "pane": {"type": "cube", "to_world": pane, "bsdf": bsdf},
        light_id: light,
        "sensor": {"type": "perspective", "fov": 20, "to_world": T().look_at([0, -0.9, 0.5], [0, 0, 0], [0, 0, 1]),
                   "film": {"type": "hdrfilm", "width": 16, "height": 16, "rfilter": {"type": "box"}}},
    }
    it = mi.load_dict({"type": "path_nocaustics", "max_depth": 6, "rr_depth": 100, "caustics": True, "glass_nee": glass_nee, **options})
    img = np.array(mi.render(mi.load_dict(scene), integrator=it, spp=spp, seed=seed))[..., :3]
    return img.reshape(-1, 3).mean(0)


def area():
    T = mi.ScalarTransform4f
    return {"type": "rectangle", "to_world": T().translate([0.2, 0.3, 2]).rotate([1, 0, 0], 180).scale([0.7, 0.7, 1]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [4.0, 4.0, 4.0]}}}


@pytest.mark.parametrize("tint,tilt", [([1.0, 1.0, 1.0], 0.0), ([0.8, 0.5, 0.25], 0.0), ([0.8, 0.5, 0.25], 35.0)])
def test_light_through_glass_keeps_its_brightness_and_tint(tint, tilt):
    a, b = floor(False, tint, area(), 1, tilt), floor(True, tint, area(), 2, tilt)
    assert a.min() > 0.0
    np.testing.assert_allclose(b, a, rtol=0.03)


def test_glossy_metal_behind_glass_keeps_its_brightness_and_loses_noise():
    metal = {"type": "roughconductor", "alpha": 0.12}
    a, b = (np.array([floor(g, [0.8, 0.5, 0.25], area(), k, spp=64, surface=metal) for k in range(24)]) for g in (False, True))
    np.testing.assert_allclose(b.mean(0), a.mean(0), rtol=0.05)
    assert b.std(0).mean() < 1.05 * a.std(0).mean()


def test_a_hidden_light_and_the_sun_come_through_glass():
    lamp = floor(True, [0.8, 0.5, 0.25], area(), 1)
    hidden = floor(True, [0.8, 0.5, 0.25], area(), 2, light_id="light_hidden_spec_a", hidden_specular="light_hidden_spec_")
    np.testing.assert_allclose(hidden, lamp, rtol=0.03)
    d = np.array([0.1, 0.2, -1.0]); cos = 1 / np.linalg.norm(d)
    sun = {"type": "directional", "direction": d.tolist(), "irradiance": {"type": "rgb", "value": [5.0, 5.0, 5.0]}}
    seen = floor(True, [0.8, 0.5, 0.25], sun, 3, spp=256)
    clear = 0.5 / np.pi * 5.0 * cos * (1 - 0.04) ** 2      # two interfaces at about 4 % reflection
    # (the lamp's light mirrored between floor and pane adds a few per cent)
    np.testing.assert_allclose(seen, clear * np.array([0.8, 0.5, 0.25]) ** 2, rtol=0.08)
