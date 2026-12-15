"""The iToF camera (hw.tof) on synthetic LiDAR pictures: no render server."""
import numpy as np
import pytest

from opticalnav_sim.hw import tof
from opticalnav_sim.hw.tof import C, ToFCamera


class Exact:
    """No shot or read noise: the tap means as they are."""

    def poisson(self, m):
        return m

    def normal(self, a, b, shape):
        return np.zeros(shape)


def cam(**kw):
    base = dict(read_noise_e=0.0, subpixels=1, ambient=False, width=8, height=8, hfov_deg=10.0, range_m=(0.1, 20.0),
                full_well_e=1e6, adc_bits=32)
    return ToFCamera(**{**base, **kw})


def wall(dist, c, ret=1.0):
    s = c.subpixels
    lid = np.zeros((8 * s, 8 * s, 6), np.float32)
    lid[..., 0], lid[..., 1] = dist, ret
    return c.simulate(lid, None, Exact())


def test_wall_distance():
    assert float(wall(2.0, cam(freqs_hz=(50e6,)))["range"].mean()) == pytest.approx(2.0, abs=1e-3)


def test_phase_wraps_past_the_range():
    # one frequency repeats every c / 2f (2.998 m at 50 MHz)
    assert float(wall(3.5, cam(freqs_hz=(50e6,)))["range"].mean()) == pytest.approx(3.5 - C / 1e8, abs=1e-3)


def test_two_frequencies_unwrap():
    assert tof.unambiguous_m((90e6, 72e6)) == pytest.approx(8.3275, abs=1e-3)   # Helios2's 8.3 m mode
    assert float(wall(7.0, cam(freqs_hz=(90e6, 72e6)))["range"].mean()) == pytest.approx(7.0, abs=1e-3)


def test_flying_pixel_at_an_edge():
    c = cam(freqs_hz=(20e6,), subpixels=2)
    lid = np.zeros((16, 16, 6), np.float32)
    lid[..., 1] = 1.0
    lid[:, :7, 0], lid[:, 7:, 0] = 1.0, 3.0     # pixel column 3 holds ray columns 6 (near) and 7 (far)
    r = c.simulate(lid, None, Exact())["range"]
    assert r[0, 0] == pytest.approx(1.0, abs=1e-3) and r[0, 5] == pytest.approx(3.0, abs=1e-3)
    assert 1.0 < float(r[0, 3]) < 3.0


def test_dim_and_saturated_pixels_are_invalid():
    dim = wall(2.0, cam(freqs_hz=(50e6,), signal_e_1m=100.0))          # amplitude under min_amplitude_e
    assert not dim["valid"].any() and (dim["range"] == 0).all()
    hot = wall(0.3, cam(freqs_hz=(50e6,), full_well_e=1e4, adc_bits=12))
    assert hot["saturated"].all() and not hot["valid"].any()


def test_noise_grows_with_distance():
    c = ToFCamera(subpixels=1, ambient=False, width=64, height=64, hfov_deg=10.0, range_m=(0.1, 20.0), mode="1.25m")
    rng = np.random.default_rng(0)
    sd = []
    for d in (1.5, 2.5):      # (a white wall under ~1 m saturates the default full well)
        lid = np.zeros((64, 64, 6), np.float32)
        lid[..., 0], lid[..., 1] = d, 1.0
        sd.append(float(c.simulate(lid, None, rng)["range"].std()))
    assert 0.0 < sd[0] < sd[1]


def test_models_and_registry():
    assert tof.LucidHelios2().freqs() == (90e6, 72e6)
    assert tof.LucidHelios2(mode="3m").freqs() == (50e6,)
    assert tof.AnalogADTF3175().width == 1024
    from opticalnav_sim.hw import config

    class Cfg:
        name = "test"
    spec = config.PARTS["tof"](Cfg, {"name": "tof", "type": "tof", "model": "Helios2", "params": {"mode": "5m"}})
    assert spec.freqs() == (120e6, 90e6) and "tof" in config.SENSOR_TYPES
    assert (spec.accumulates, spec.denoisable, spec.pool) == (False, False, "geometry")
    with pytest.raises(ValueError):
        config.PARTS["tof"](Cfg, {"name": "tof", "type": "tof", "model": "nope"})


def test_ambient_firefly_is_not_salt():
    c = cam(freqs_hz=(50e6,), read_noise_e=10.0, ambient_e=4000.0)
    lid = np.zeros((8, 8, 6), np.float32)
    lid[..., 0], lid[..., 1] = 2.0, 0.5
    amb = np.full((8, 8), 0.01)
    amb[4, 4] = 50.0                      # one firefly in the near-infrared render
    d = c.simulate(lid, amb, np.random.default_rng(0))
    assert d["valid"].all()
    assert abs(float(d["range"][4, 4]) - 2.0) < 0.05


def _phasor(c, paths):
    """The server's "phasor" of pixels lit by [(range_m, share of the return)]: share * (cos, sin) of 4 pi f r / c, and the total."""
    fs = c.freqs()
    ph = np.zeros((len(fs), 2, 8, 8))
    for i, f in enumerate(fs):
        for r, a in paths:
            ph[i, 0] += a * np.cos(4 * np.pi * f * r / C) / r**2 * 6.0
            ph[i, 1] += a * np.sin(4 * np.pi * f * r / C) / r**2 * 6.0
    return ph, sum(6.0 * a / r**2 for r, a in paths) * np.ones((8, 8))


def test_phasor_direct_matches_lidar():
    c = cam(freqs_hz=(50e6,), multipath=True)
    d = c.simulate(None, None, Exact(), _phasor(c, [(2.0, 1.0)]))
    assert float(d["range"].mean()) == pytest.approx(wall(2.0, cam(freqs_hz=(50e6,)))["range"].mean(), abs=1e-3)
    assert float(d["amplitude"].mean()) == pytest.approx(float(wall(2.0, cam(freqs_hz=(50e6,)))["amplitude"].mean()), rel=1e-3)


def test_phasor_multipath_reads_long():
    c = cam(freqs_hz=(50e6,), multipath=True)
    direct = float(c.simulate(None, None, Exact(), _phasor(c, [(1.0, 1.0)]))["range"].mean())
    corner = float(c.simulate(None, None, Exact(), _phasor(c, [(1.0, 0.7), (1.6, 0.3)]))["range"].mean())
    assert direct < corner < 1.6


def test_read_takes_the_ambient_as_every_nir_camera_does():
    """read() accepts the server's NIR lane as ``nir`` (unpolarized) or ``nir_s0`` (polarized view)."""
    from types import SimpleNamespace
    c = cam(freqs_hz=(50e6,), ambient=True)
    lid = np.zeros((8, 8, 6), np.float32)
    lid[..., 0], lid[..., 1] = 2.0, 1.0
    amb = np.full((8, 8), 0.1, np.float32)
    seen = []
    c.simulate = lambda lidar, ambient, rng, phasor=None: seen.append(ambient) or tof.ToFCamera.simulate(c, lidar, ambient, Exact())
    req = {"time": 0.0, "pose": np.eye(4)}
    for key in ("nir", "nir_s0"):
        c.read(None, SimpleNamespace(name="tof"), req, [{"lidar": lid}, {key: amb}])
    assert all(a is not None and a.shape == (8, 8) and np.allclose(a, 0.1) for a in seen) and len(seen) == 2


# --- mirror_composite: a pixel through a mirror or glass reads the object behind it and the surface itself ------------------
def _mirror_lidar(kind, first_m=1.0, rng=3.0, ret=0.4, cos=0.5, h=8, w=8, s=1):
    lid = np.zeros((h * s, w * s, 6), np.float32)
    lid[..., 0], lid[..., 1] = rng, ret
    lid[..., 3], lid[..., 4], lid[..., 5] = first_m, kind, cos
    return lid


def test_composite_off_is_the_object_alone_whatever_the_mirror_channels():
    base = cam(freqs_hz=(50e6,))
    with_mirror = _mirror_lidar(1.0)
    plain = with_mirror.copy()
    plain[..., 3:] = 0.0
    a = base.simulate(with_mirror, None, Exact())
    b = base.simulate(plain, None, Exact())
    for k in ("range", "amplitude", "valid", "taps"):
        assert np.array_equal(a[k], b[k])


def test_composite_on_changes_nothing_off_a_mirror():
    on, off = cam(freqs_hz=(50e6,), mirror_composite=True), cam(freqs_hz=(50e6,))
    lid = _mirror_lidar(0.0, first_m=0.0)
    for k in ("range", "amplitude", "taps"):
        assert np.array_equal(on.simulate(lid, None, Exact())[k], off.simulate(lid, None, Exact())[k])


def test_composite_pure_mirror_pixel_is_the_sum_of_its_phasors():
    c = cam(freqs_hz=(50e6,), mirror_composite=True, mirror_glint=False)
    lid = _mirror_lidar(1.0, first_m=1.0, rng=3.0, ret=0.4, cos=0.5)
    d = c.simulate(lid, None, Exact())
    f, k0 = 50e6, c.signal_e_1m
    comps = [(3.0, k0 * 0.4 / 9.0 * c.mirror_second_pass), (1.0, k0 * c.mirror_diffuse * 0.5 / 1.0)]
    z = sum(a * np.exp(1j * 4 * np.pi * f * r / C) for r, a in comps)
    want = (np.angle(z) % (2 * np.pi)) * C / (4 * np.pi * f)
    assert float(d["range"].mean()) == pytest.approx(want, abs=2e-3)
    assert float(d["amplitude"].mean()) == pytest.approx(0.5 * c.contrast * abs(z), rel=1e-2)   # decode: 2/K hypot(I, Q) of taps 1/2 (total + contrast Re)


def test_composite_glint_only_square_on_and_with_the_switch():
    lid_sq, lid_ob = _mirror_lidar(1.0, cos=0.999), _mirror_lidar(1.0, cos=0.5)
    on = cam(freqs_hz=(50e6,), mirror_composite=True)
    off = cam(freqs_hz=(50e6,), mirror_composite=True, mirror_glint=False)
    amp = lambda c, lid: float(c.simulate(lid, None, Exact())["amplitude"].mean())
    assert amp(on, lid_sq) > 5 * amp(off, lid_sq)     # the glint outshines the object behind and the diffuse surface
    assert amp(on, lid_ob) == pytest.approx(amp(off, lid_ob))   # not square on: no glint


def test_composite_mirror_edge_mixes_subrays():
    """A pixel with half its sub-rays through a mirror and half on a wall reads between them, and with the composite
    the mirror's own return is added to its half only."""
    c = cam(freqs_hz=(50e6,), subpixels=2, mirror_composite=True, mirror_glint=False)
    lid = _mirror_lidar(0.0, first_m=0.0, rng=2.0, ret=0.5, s=2)
    lid[:, 1::2, 3], lid[:, 1::2, 4], lid[:, 1::2, 5] = 1.0, 1.0, 0.5   # the right sub-columns of every pixel see a mirror
    d = c.simulate(lid, None, Exact())
    plain = cam(freqs_hz=(50e6,), subpixels=2).simulate(lid, None, Exact())
    assert not np.allclose(d["amplitude"], plain["amplitude"])
    assert float(d["valid"].mean()) == 1.0
