"""glass_nee: light samples through thin glass must bring the light the BSDF samples would have found, tint included, and leave
directional lights stopped by glass as they are without it."""
import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")
if "cuda_rgbn" not in mi.variants():
    pytest.skip("needs the patched CUDA build", allow_module_level=True)
mi.set_variant("cuda_rgbn")


def floor(glass_nee, tint, light, seed=0, tilt=0.0, spp=4096):
    T = mi.ScalarTransform4f
    bsdf = {"type": "dielectric", "int_ior": 1.5, "ext_ior": 1.0, "specular_transmittance": {"type": "rgb", "value": tint}}
    pane = T().translate([0, 0, 1]).rotate([1, 0, 0], tilt).scale([4, 4, 0.005])
    scene = {
        "type": "scene",
        "floor": {"type": "rectangle", "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.5, 0.5, 0.5]}}},
        "pane": {"type": "cube", "to_world": pane, "bsdf": bsdf},
        "light": light,
        "sensor": {"type": "perspective", "fov": 20, "to_world": T().look_at([0, -0.9, 0.5], [0, 0, 0], [0, 0, 1]),
                   "film": {"type": "hdrfilm", "width": 16, "height": 16, "rfilter": {"type": "box"}}},
    }
    it = mi.load_dict({"type": "path_nocaustics", "max_depth": 6, "rr_depth": 100, "caustics": True, "glass_nee": glass_nee})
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


def test_directional_light_stays_stopped_by_glass():
    sun = {"type": "directional", "direction": [0.1, 0.2, -1.0], "irradiance": {"type": "rgb", "value": [5.0, 5.0, 5.0]}}
    a, b = floor(False, [1.0] * 3, sun, 1, spp=256), floor(True, [1.0] * 3, sun, 2, spp=256)
    np.testing.assert_allclose(b, a, atol=1e-4)
