import numpy as np
import pytest

from opticalnav_sim import server


class Fake:
    """A Renderer's denoising calls, each with the guide it was given."""
    kernel_history = False

    def __init__(self):
        self.seen = []

    def _denoise(self, mode, img, guide=None, upscale=False):
        self.seen.append(guide)
        return img

    def _denoise_stokes(self, mode, s0, s1, s2, guide=None):
        self.seen.append(guide)
        return s0, s1, s2


@pytest.mark.parametrize("mode, channels", [("rgb", 3), ("polar", 15)])
def test_the_near_infrared_image_is_denoised_with_its_own_guide(mode, channels):
    """It had none: the wood wall and the floor of a day's near-infrared came out wrinkled, 64 spp 5.5 of 255 against 3.2 with it."""
    img = np.ones((4, 6, channels), np.float32)
    key = ("s", "base", mode, 6, 4, 60.0, 16, 0, True)
    r = Fake()
    outs, *_ = server.Renderer._assemble(r, key, [np.eye(4)], {0: [[img]], 1: [[img]]}, {}, 0.0, ["rgb guide"], ["nir guide"])
    assert sorted(r.seen) == ["nir guide", "rgb guide"]
    assert any(k.startswith("nir") for k in outs[0])
    r = Fake()      # a server without guides
    server.Renderer._assemble(r, key, [np.eye(4)], {0: [[img]], 1: [[img]]}, {}, 0.0)
    assert r.seen == [None, None]
