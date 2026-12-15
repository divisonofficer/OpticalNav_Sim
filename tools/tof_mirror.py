"""ToF through mirrors and glass: ToFCamera(mirror_composite) against the lidar's object alone and the path tracer's phasor.

    python tools/tof_mirror.py --url http://HOST:PORT --scene PH64 [--variant active_polar] [--size 320x240]

One view of the scene's first spawn pose: the lidar (all six channels), and the flash's phasors at the camera's modulation
frequencies (variant with a camera flash; ``active_polar`` by default). Printed, by the lidar's first_kind (0 no mirror or
glass in the way, 1 mirror, 2 glass), over the pixels that read valid with the amplitude at least 300 e- and a true range
under the unambiguous one: their number, the range's difference between (a) the lidar ToF (the object alone) and (b) the
composite, and (c) the path tracer's phasor ToF against each (the share more than 100 cm off). Nothing is written.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from anywhere

import numpy as np

from opticalnav_sim import hw
from opticalnav_sim.hw.tof import ToFCamera, unambiguous_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--variant", default="active_polar")
    ap.add_argument("--size", default="320x240")
    ap.add_argument("--spp", type=int, default=256)
    a = ap.parse_args()
    w, h = (int(v) for v in a.size.split("x"))
    world = hw.SimWorld(a.url, a.scene, a.variant, spp=a.spp)
    sp = world.spawn_points()
    pose = np.array(sp[0].matrix(), np.float64) if sp else np.eye(4)
    base = ToFCamera(ambient=False, width=w, height=h, range_m=(0.3, 30.0))
    comp = ToFCamera(ambient=False, width=w, height=h, range_m=(0.3, 30.0), mirror_composite=True)
    multi = ToFCamera(ambient=False, width=w, height=h, range_m=(0.3, 30.0), multipath=True)
    fs, s = base.freqs(), base.subpixels
    view = lambda **kw: world.scene_view(pose, kw.pop("width", w), kw.pop("height", h), base.hfov_deg, seed=1, **kw)
    lid, ph = world.client.render([view(renderer="lidar", width=w * s, height=h * s, spp=1),
                                   view(renderer="path", mode="polar", bands="nir", flash_band="nir", spp=a.spp, denoise=False,
                                        phasor={"freqs_hz": list(fs)})])
    lid = np.asarray(lid["lidar"], np.float32)
    rng = lambda: np.random.default_rng(1)
    d0, d1 = base.simulate(lid, None, rng()), comp.simulate(lid, None, rng())
    d2 = multi.simulate(None, None, rng(), (np.asarray(ph["phasor"], np.float64), np.asarray(ph["phasor_total"], np.float64)))
    true_r, kind = lid[::s, ::s, 0][:h, :w], lid[::s, ::s, 4][:h, :w]
    ok = d0["valid"] & d1["valid"] & d2["valid"] & (d0["amplitude"] >= 300) & (true_r > 0) & (true_r < unambiguous_m(fs))
    share = lambda x: f"{100 * float(np.mean(np.abs(x) > 1.0)):.1f}%"
    for k, name in ((0, "no mirror or glass"), (1, "mirror"), (2, "glass")):
        m = ok & (kind == k)
        if m.sum() < 10:
            print(f"[tof] {name}: {int(m.sum())} pixels")
            continue
        print(f"[tof] {name}: {int(m.sum())} pixels; composite - object alone: median {100 * float(np.median(d1['range'][m] - d0['range'][m])):+.1f} cm, "
              f"|d|>5cm {100 * float(np.mean(np.abs(d1['range'][m] - d0['range'][m]) > 0.05)):.1f}%, amplitude x{float(np.median(d1['amplitude'][m] / d0['amplitude'][m])):.2f} (p90 x{float(np.percentile(d1['amplitude'][m] / d0['amplitude'][m], 90)):.2f}); "
              f"|d|>100cm {share(d1['range'][m] - d0['range'][m])}; phasor ToF off by >100cm from the object alone {share(d2['range'][m] - d0['range'][m])}, "
              f"from the composite {share(d2['range'][m] - d1['range'][m])}")


if __name__ == "__main__":
    main()
