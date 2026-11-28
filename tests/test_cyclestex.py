"""mitsuba/cyclestex.cpp: Blender's shader nodes evaluated as Cycles does. The reference values are Blender 4.2 Cycles
renders of a Noise Texture (Object coordinates, scale 1.6, detail 5.3, roughness 0.55, lacunarity 2.1, distortion 0.3,
colour output) on a plane at z = 0.3, read at pixel centres. Skipped without a Mitsuba build that has the plugin."""
from __future__ import annotations

import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")
dr = pytest.importorskip("drjit")

BLENDER = {
    3: [((-1.679688, 1.835938), (0.52874, 0.54093, 0.53483)), ((1.132812, 0.429688), (0.47487, 0.53304, 0.52708)),
        ((-1.914062, -1.914062), (0.37941, 0.45676, 0.49628)), ((0.007812, -0.007812), (0.49071, 0.60677, 0.47264)),
        ((1.304688, 1.414062), (0.48781, 0.57092, 0.546))],
    2: [((-1.679688, 1.835938), (0.63172, 0.57792, 0.45873)), ((1.132812, 0.429688), (0.46125, 0.42235, 0.53944)),
        ((-1.914062, -1.914062), (0.56598, 0.51693, 0.5724)), ((0.007812, -0.007812), (0.44819, 0.37034, 0.50099)),
        ((1.304688, 1.414062), (0.39082, 0.49686, 0.55321))],
}


@pytest.fixture(scope="module")
def variant():
    for v in ("cuda_rgbn", "cuda_rgb", "scalar_rgb"):
        if v in mi.variants():
            try:
                mi.set_variant(v)
                mi.load_dict({"type": "cyclestex", "program": "const 1"})
                return v
            except Exception:  # noqa: BLE001 - no GPU, or a build without the plugin
                continue
    pytest.skip("no Mitsuba variant with the cyclestex plugin")


def lookup(program: str, points, extra: dict | None = None) -> np.ndarray:
    tex = mi.load_dict({"type": "cyclestex", "program": program, **(extra or {})})
    out = []
    for p in points:   # one lookup each: the same code in scalar and vectorized variants
        si = dr.zeros(mi.SurfaceInteraction3f)
        si.p = mi.Point3f(*[float(v) for v in p])
        out.append(np.array(tex.eval_3(si)).ravel()[:3])
    return np.array(out)


@pytest.mark.parametrize("dims", [3, 2])
def test_noise_matches_cycles(variant, dims):
    pts = [(x, y, 0.3) for (x, y), _ in BLENDER[dims]]
    got = lookup(f"pos;affine %0 1.6 0 0 0 1.6 0 0 0 1.6 0 0 0;noise %1 {dims} 5.3 0.55 2.1 0.3 1 1", pts)
    want = np.array([c for _, c in BLENDER[dims]])
    assert np.abs(got - want).max() < 2e-3   # Blender's pixel filter spreads its samples a hair around the centre


def test_nodes_as_cycles_computes_them(variant):
    p = [(0.25, 0.5, 0.75)]
    # Map Range (linear, then smoothstep) and a clamp
    assert np.allclose(lookup("pos;sep %0 1;maprange %1 0 2 10 20 4 0", p), 12.5, atol=1e-5)
    assert np.allclose(lookup("pos;sep %0 1;maprange %1 0 1 0 1 4 2", p), 0.5, atol=1e-5)
    # Mix (multiply at fac 0.5) and Math (power of a negative base: an integer exponent only)
    assert np.allclose(lookup("pos;mix MULTIPLY 0.5 %0 [2,2,2] 0", p), [0.375, 0.75, 1.125], atol=1e-5)
    assert np.allclose(lookup("math POWER -2 3 0", p), -8, atol=1e-4)
    assert np.allclose(lookup("math POWER -2 0.5 0", p), 0, atol=1e-6)
    # Hue/Saturation/Value: hue +0.5 turns red to cyan
    assert np.allclose(lookup("hsv 1 1 1 1 [1,0,0]", p), [0, 1, 1], atol=1e-5)
    # a colour ramp: 256 entries, black to white, read halfway
    table = " ".join(f"{i / 255:.6f} {i / 255:.6f} {i / 255:.6f} 1" for i in range(256))
    assert np.allclose(lookup("ramp 0.5 0 1", p, {"ramps": table}), 0.5, atol=1e-4)
    # a missing colour attribute reads 0, as in Cycles; the Object coordinates fall back to the position
    assert np.allclose(lookup("attr nothing", p), 0)
    assert np.allclose(lookup("orco", p), p[0], atol=1e-6)
