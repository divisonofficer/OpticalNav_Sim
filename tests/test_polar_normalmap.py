"""Normal- and bump-mapped surfaces in polarized renders: the Stokes vector of a mapped plane equals that of a plane tilted
for real, however the mesh's tangent is turned; a twosided back face like a front one (mitsuba/polar_normalmap.patch, builds b17,
b18). GPU, the server's Mitsuba."""
import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")
SLOPE = np.radians(30)


@pytest.fixture(scope="module", autouse=True)
def variant():
    if "cuda_rgbn_polarized" not in mi.variants():
        pytest.skip("needs the cuda_rgbn_polarized build")
    mi.set_variant("cuda_rgbn_polarized")


def stokes(kind, spin):
    """S0, S1, S2 at the centre of a 30 degree slope toward +x; ``spin`` turns the mesh's dp_du, not the slope."""
    T = mi.ScalarTransform4f
    turn = T().rotate([0, 0, 1], spin)
    plastic = {"type": "pplastic", "diffuse_reflectance": {"type": "rgb", "value": 0.2}, "alpha": 0.3}
    a = np.radians(spin)
    plain = {"use_shadowing_function": False, "flip_invalid_normals": False, "b": plastic}
    if kind == "tilted":
        shape = {"type": "rectangle", "to_world": T().rotate([0, 1, 0], 30) @ turn, "bsdf": plastic}
    elif kind == "normalmap":
        n = np.array([np.sin(SLOPE) * np.cos(a), -np.sin(SLOPE) * np.sin(a), np.cos(SLOPE)])
        data = np.tile(((n + 1) / 2).astype(np.float32), (4, 4, 1))
        shape = {"type": "rectangle", "to_world": turn, "bsdf": {
            "type": "normalmap", "normalmap": {"type": "bitmap", "raw": True, "data": mi.TensorXf(data)}, **plain}}
    else:
        u = np.linspace(0, 1, 256, dtype=np.float32)
        U, V = np.meshgrid(u, u)
        h = -2 * np.tan(SLOPE) * (np.cos(a) * (U - .5) - np.sin(a) * (V - .5))
        shape = {"type": "rectangle", "to_world": turn, "bsdf": {
            "type": "bumpmap", "h": {"type": "bitmap", "raw": True, "wrap_mode": "clamp", "format": "variant",
                                     "data": mi.TensorXf(h[..., None].astype(np.float32))}, **plain}}
    scene = mi.load_dict({
        "type": "scene", "i": {"type": "stokes", "p": {"type": "path", "max_depth": 2}},
        "s": {"type": "perspective", "fov": 1, "to_world": T().look_at([-40, -80, 80], [0, 0, 0], [0, 0, 1]),
              "film": {"type": "hdrfilm", "width": 8, "height": 8, "rfilter": {"type": "box"}}},
        "l": {"type": "directional", "direction": [-0.5, -0.3, -0.8], "irradiance": {"type": "rgb", "value": 3}},
        "q": shape})
    img = np.array(mi.render(scene, spp=64, seed=1))
    names = scene.integrator().aov_names()
    off = img.shape[-1] - len(names)
    return np.array([img[3:5, 3:5, off + names.index(f"S{k}.R")].mean() for k in range(3)])


@pytest.mark.parametrize("kind", ["normalmap", "bumpmap"])
@pytest.mark.parametrize("spin", [0, 45, 90, 135])
def test_mapped_slope_is_polarized_like_a_tilted_one(kind, spin):
    got, want = stokes(kind, spin), stokes("tilted", spin)
    assert want[1] ** 2 + want[2] ** 2 > (0.02 * want[0]) ** 2   # polarized enough to tell
    np.testing.assert_allclose(got / got[0], want / want[0], atol=0.004)


def seen(shape, light):
    T = mi.ScalarTransform4f
    sun = {"type": "directional", "direction": [-0.5, -0.3, -0.8], "irradiance": {"type": "rgb", "value": 3}}
    area = {"type": "rectangle", "to_world": T().look_at([3, 2, 5], [0, 0, 0], [0, 0, 1]) @ T().scale([3, 3, 1]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": 2}}}
    scene = mi.load_dict({
        "type": "scene", "i": {"type": "stokes", "p": {"type": "path", "max_depth": 2}},
        "s": {"type": "perspective", "fov": 1, "to_world": T().look_at([-40, -80, 80], [0, 0, 0], [0, 0, 1]),
              "film": {"type": "hdrfilm", "width": 8, "height": 8, "rfilter": {"type": "box"}}},
        "l": sun if light == "sun" else area, "q": shape})
    img = np.array(mi.render(scene, spp=64 if light == "sun" else 65536, seed=1))
    names = scene.integrator().aov_names()
    off = img.shape[-1] - len(names)
    return np.array([img[3:5, 3:5, off + names.index(f"S{k}.R")].mean() for k in range(3)])


@pytest.mark.parametrize("light", ["sun", "area"])   # next event estimation only; BSDF sampling too
@pytest.mark.parametrize("turn", [0, 30])
def test_twosided_back_is_polarized_like_the_front(turn, light):
    """A plane turned over (its back toward the camera) is the same surface as one facing it."""
    T = mi.ScalarTransform4f
    plastic = {"type": "pplastic", "diffuse_reflectance": {"type": "rgb", "value": 0.2}, "alpha": 0.3}
    tilt = T().rotate([0, 1, 0], turn)
    front = seen({"type": "rectangle", "to_world": tilt, "bsdf": plastic}, light)
    back = seen({"type": "rectangle", "to_world": tilt @ T().rotate([1, 0, 0], 180),
                 "bsdf": {"type": "twosided", "b": plastic}}, light)
    np.testing.assert_allclose(back / back[0], front / front[0], atol=0.004)
