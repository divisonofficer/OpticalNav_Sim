"""The light despeckle takes from a denoised picture's dots goes back as one gain (server.dot_gain), and the pass cap stays out of the denoiser's way."""
import numpy as np
import pytest

from opticalnav_sim import server


def _wall(seed=0, shape=(96, 128, 3)):
    return np.random.default_rng(seed).gamma(40.0, 1.0 / 40.0, shape).astype(np.float32)


def _dots(img, n=60, value=8.0, seed=1):
    out, rng = img.copy(), np.random.default_rng(seed)
    out[4 * rng.permutation(img.shape[0] // 4)[:12].repeat(5) + 1, 4 * rng.integers(0, img.shape[1] // 4, 60) + 1] = value
    return out


def test_small_dots_give_their_light_back():
    img = _dots(_wall())
    kept = server.despeckle(img)
    assert kept.mean() < 0.985 * img.mean()
    assert np.isclose((kept * server.dot_gain([(img, kept)])).mean(), img.mean(), rtol=1e-3)


def test_one_huge_dot_does_not_lift_the_picture():
    img = _wall()
    img[50, 50] = 1e7
    assert 1.0 <= server.dot_gain([(img, server.despeckle(img))]) <= 1.0 + server.DOT_SHARE * 1.001
    img[50, 50] = np.finfo(np.float32).max
    assert server.dot_gain([(img, server.despeckle(img))]) <= 1.0 + server.DOT_SHARE * 1.001


def test_nothing_taken_or_no_light_is_a_gain_of_one(monkeypatch):
    img = _wall()
    assert server.dot_gain([(img, img)]) == 1.0
    assert server.dot_gain([(0 * img, 0 * img)]) == 1.0
    monkeypatch.setattr(server, "DOT_SHARE", 0.0)
    dotted = _dots(img)
    assert server.dot_gain([(dotted, server.despeckle(dotted))]) == 1.0


def test_four_angles_share_one_gain():
    a = _dots(_wall())
    raw = [a, .5 * a, .7 * a, .8 * a]
    pairs = [(x, server.despeckle(x)) for x in raw]
    assert np.isclose(server.dot_gain(pairs, looks=4), server.dot_gain(pairs[:1]), rtol=2e-3)


@pytest.mark.parametrize("looks", [1, 4])
def test_the_gpu_gives_the_same_gain(looks):
    mi = pytest.importorskip("mitsuba")
    if "cuda_rgbn" not in getattr(mi, "variants", list)():
        pytest.skip("no cuda_rgbn variant in this Mitsuba")
    mi.set_variant("cuda_rgbn")
    try:
        (mi.Float([1.0, 2.0]) * 2).numpy()
    except Exception:  # noqa: BLE001 - no GPU
        pytest.skip("no CUDA")
    pairs = [(x, server.despeckle(x)) for x in (_dots(_wall(k), seed=k) for k in range(looks))]
    seen = [(mi.Float(a.mean(-1).ravel()), mi.Float((b.mean(-1) / a.mean(-1)).ravel())) for a, b in pairs]
    assert np.isclose(server.dot_gain_gpu(mi, seen, looks).numpy()[0], server.dot_gain(pairs, looks), rtol=1e-4)
