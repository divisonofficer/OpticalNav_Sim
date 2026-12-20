"""path_nocaustics analyzer_mosaic: one polarizer a pixel, as a polarization sensor has them, against whole Mueller matrices."""
import numpy as np
import pytest

from opticalnav_sim.hw import sensor
from opticalnav_sim.hw.optics import Intrinsics
from test_polar_first import mi, room  # noqa: F401 - fixtures

ANGLES = (90.0, 45.0, 135.0, 0.0)      # the IMX250MYR's 2 x 2
W, H, SPP = 96, 72, 64


def _film(mi, scene, **options):
    it = mi.load_dict({"type": "stokes", "reference_axis": mi.ScalarVector3f(0, 1, 0),
                       "integrator": {"type": "path_nocaustics", "max_depth": 8, "rr_depth": 64, "caustics": True, **options}})
    return np.array(mi.render(scene, integrator=it, spp=SPP, seed=4), np.float64)[..., -16:].reshape(H, W, 4, 4)


@pytest.mark.parametrize("contrast", [1.0, 0.9])
def test_every_pixel_has_its_own_polarizer(mi, room, contrast):      # noqa: F811
    """The same paths: each pixel's value is S0, S1, S2 seen through the polarizer of its place, in the sensor's own axes."""
    full = _film(mi, room)
    seen = _film(mi, room, analyzer_mosaic=" ".join(map(str, ANGLES)), analyzer_width=W, analyzer_spp=SPP, analyzer_contrast=contrast, analyzer_common=False)[:, :, 0]
    f = W / 2 / np.tan(np.radians(30.0))
    k = Intrinsics(W, H, f, f, (W - 1) / 2, (H - 1) / 2)
    m = np.array(room.sensors()[0].world_transform().matrix, np.float64).reshape(4, 4)
    turn = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)               # the scene is y up, hw's world z up
    optical = np.eye(4)                                                      # x right, y down, z forward
    optical[:3, :3] = turn @ np.stack([-m[:3, 0], -m[:3, 1], m[:3, 2]], 1)   # (a Mitsuba camera looks along +z with +x to its left)
    s1, s2 = sensor.to_sensor_frame(full[:, :, 1], full[:, :, 2], sensor.sensor_frame_rotation(k, optical))
    a = np.radians(2.0 * sensor.mosaic("polar_RGGB", H, W, ANGLES)[1])[..., None]
    want = 0.5 * (full[:, :, 0] + contrast * (np.cos(a) * s1 + np.sin(a) * s2))
    assert np.abs(full[:, :, 1:3]).max() > 0.05
    assert np.abs(seen - want).mean() < 2e-3 * want.mean() and np.abs(seen - want).max() < 0.02 * full[:, :, 0].max()


def test_common_random_numbers_take_the_noise_out_of_the_polarization(mi, room):      # noqa: F811
    """The four pixels of a block draw the same numbers: the light stays the same, what their difference shows is less noisy."""
    stokes = lambda seen: (seen[0::2, 1::2] - seen[1::2, 0::2], seen[1::2, 1::2] - seen[0::2, 0::2])      # 45 - 135, 0 - 90 degrees
    options = dict(analyzer_mosaic=" ".join(map(str, ANGLES)), analyzer_width=W, analyzer_spp=SPP)
    own, common = ([_film(mi, room, **options, analyzer_common=c)[:, :, 0] for _ in (0,)][0] for c in (False, True))
    full = _film(mi, room)
    assert common.mean() == pytest.approx(own.mean(), rel=0.01)
    smooth = np.s_[4:14, 14:30, :3]                                          # the back wall: light from all sides, next to no polarization
    noise = lambda seen: np.hypot(*(d[smooth].std() for d in stokes(seen)))
    assert noise(common) < 0.6 * noise(own), (noise(common), noise(own), full[8:28, 28:60, 1, :3].std())
