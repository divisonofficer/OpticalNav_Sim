"""The preview recipe's shortcuts give the image the plain recipe gives (stokes.rgb_preview, _despeckle)."""
import numpy as np

from opticalnav_sim import stokes


def despeckle_plain(img: np.ndarray, iterations: int = 3) -> np.ndarray:
    """The recipe as it was written first: every neighbour sum over the whole image."""
    out = np.clip(img.astype(np.float32), 0.0, 1.0)
    h, w = out.shape[:2]
    for _ in range(iterations):
        lum = out @ stokes.LUMA
        pad = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
        lpad = np.pad(lum, 1, mode="edge")
        acc = np.zeros_like(out)
        lacc = np.zeros((h, w), np.float32)
        for dy in range(3):
            for dx in range(3):
                if dx == 1 and dy == 1:
                    continue
                acc += pad[dy:dy + h, dx:dx + w]
                lacc += lpad[dy:dy + h, dx:dx + w]
        mean_lum = lacc / 8.0
        speckle = (lum < 0.08) & (mean_lum > lum + 0.10) & (mean_lum > 0.12)
        if not speckle.any():
            break
        out[speckle] = (acc / 8.0)[speckle]
    return np.clip(out, 0.0, 1.0)


def test_despeckle_at_the_speckles_only_is_the_plain_recipe():
    rng = np.random.default_rng(3)
    img = rng.uniform(0.2, 0.9, (48, 64, 3)).astype(np.float32)
    img[rng.integers(0, 48, 60), rng.integers(0, 64, 60)] = 0.0   # dark speckles, some of them neighbours, some on the border
    img[0, 0] = img[47, 63] = 0.0
    plain = despeckle_plain(img)
    assert (plain != np.clip(img, 0, 1)).any()                    # the recipe did repair some
    assert np.array_equal(stokes._despeckle(img), plain)
    clean = rng.uniform(0.2, 0.9, (48, 64, 3)).astype(np.float32)   # nothing dark: untouched
    assert np.array_equal(stokes._despeckle(clean), clean)


def test_preview_fills_invalid_pixels_from_the_context_and_skips_it_when_all_are_valid():
    rng = np.random.default_rng(4)
    rad = rng.uniform(0.01, 2.0, (48, 64, 3)).astype(np.float32)
    zero = np.zeros_like(rad)
    whole = stokes.rgb_preview(rad, rad, zero, zero)
    assert whole.shape == (48, 64, 3) and whole.dtype == np.uint8
    holed = rad.copy()
    holed[10:14, 20:25] = np.nan
    filled = stokes.rgb_preview(holed, holed, zero, zero)
    assert np.isfinite(filled).all() and filled[10:14, 20:25].min() > 0   # filled, not black


def test_a_view_asks_for_the_quick_preview_by_name():
    from opticalnav_sim import server

    assert server.Renderer._preview_of({}) is True and server.Renderer._preview_of({"preview": False}) is False
    assert server.Renderer._preview_of({"preview": "quick"}) == "quick"
    rad = np.random.default_rng(5).uniform(0.01, 2.0, (12, 16, 3)).astype(np.float32)
    quick = server.Renderer._finish("rgb", {"radiance": rad}, np.float16, "quick")
    assert np.array_equal(quick["rgb"], stokes.quick_preview(rad, percentile=0.995))
    assert "rgb" not in server.Renderer._finish("rgb", {"radiance": rad}, np.float16, False)


def test_a_heavy_scene_records_passes_of_16_samples():
    from opticalnav_sim import server

    r = server.Renderer.__new__(server.Renderer)
    r.freeze_spp = 64
    r.meta = {"light": {"converter": {"report": {"triangles": 4_000_000}}},
              "heavy": {"converter": {"report": {"triangles": 50_000_000}}}, "plain": {}}
    assert [r.scene_freeze_spp(s) for s in ("light", "heavy", "plain", "unknown")] == [64, 16, 64, 64]
    r.freeze_spp = 16
    assert r.scene_freeze_spp("heavy") == 16


def test_the_light_grid_visibility_is_computed_once_per_scene_and_grid(tmp_path, monkeypatch):
    from opticalnav_sim import server

    calls = []

    def fake(mi, scene, cells, cell, centre, radius, rays):
        calls.append(1)
        return np.full((len(cells), len(centre)), 0.5, np.float32)

    class Scene:
        def shapes(self):
            return [1, 2, 3]

    monkeypatch.setattr(server, "grid_visibility", fake)
    monkeypatch.setattr(server, "ABORT_FILE", tmp_path / "server_abort.json")
    cells, centre, radius = np.zeros((4, 3)), np.ones((2, 3)), np.array([1.0, -1.0])
    args = (None, Scene(), cells, 1.0, centre, radius, 8)
    a = server.grid_visibility_cached(*args, ["s/base.xml", [["base.xml", 10, 1]]])
    b = server.grid_visibility_cached(*args, ["s/base.xml", [["base.xml", 10, 1]]])
    assert len(calls) == 1 and np.array_equal(a, b)
    server.grid_visibility_cached(*args, ["s/base.xml", [["base.xml", 11, 2]]])         # the scene's files changed
    server.grid_visibility_cached(None, Scene(), cells, 1.0, centre + 1, radius, 8, ["s/base.xml", [["base.xml", 10, 1]]])   # a light moved
    assert len(calls) == 3
    server.grid_visibility_cached(*args, None)                                            # no stamp: no cache
    assert len(calls) == 4
    # the lights in another order (as a scene's emitters come from run to run): the same file, its columns put back
    calls.clear()
    monkeypatch.setattr(server, "grid_visibility", lambda mi, scene, cells, cell, centre, radius, rays:
                        (calls.append(1), np.tile(centre[:, 0].astype(np.float32), (len(cells), 1)))[1])
    c3, r3 = np.array([[3.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]]), np.array([1.0, 1.0, 1.0])
    first = server.grid_visibility_cached(None, Scene(), cells, 1.0, c3, r3, 8, ["t/base.xml", 1])
    again = server.grid_visibility_cached(None, Scene(), cells, 1.0, c3[[1, 2, 0]], r3, 8, ["t/base.xml", 1])
    assert len(calls) == 1 and np.array_equal(first[0], [3, 1, 2]) and np.array_equal(again[0], [1, 2, 3])
