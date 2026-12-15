"""IMU from poses (hw.imu_spline) and the event photoreceptor's low-pass (events.EventSpec.cutoff_hz), through the render server.

    python tools/imu_event_lowpass.py --url http://HOST:PORT --scene PH64 [--variant base] [--frames 24] [--size 160x120]

A camera moves along a hand-made smooth path (a sway and a yaw, known in closed form) and renders one frame a world tick
(0.02 s) at the pose of that tick, through the server (path tracer, 32 spp, luminance of the colour image). Printed:

1. the IMU: the same IMU read (a) by ``Imu.read`` on the tick's last three poses (what a world gives) and (b) by
   ``Imu.read_series`` at 200 Hz from the poses of the ticks, each against the path's own acceleration and rate. Errors are
   the rms of the noise-free parts (accel_true, gyro_true) against the closed form, over the span both cover.
2. the events of the frames, with cutoff_hz = 0 (as always), 300 and 30 Hz: the count, and each pixel's first event against
   its first event with cutoff 0.
Nothing is written. The renders are plain views of the scene: no phasor, no transient.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from anywhere, without PYTHONPATH

import numpy as np
from scipy.spatial.transform import Rotation as R

from opticalnav_sim import hw
from opticalnav_sim.hw import Spec, Transform, events, sensing

DT = 0.02


def path(t, base):
    """Pose at time t: base moved by a sway (x) and a yaw, with the analytic acceleration and rate (in the body frame)."""
    a, w1, b, w2 = 0.05, 2 * math.pi * 1.5, 0.15, 2 * math.pi * 0.8
    pos = np.array([a * math.sin(w1 * t), 0.0, 0.0])
    yaw = b * math.sin(w2 * t)
    m = np.eye(4)
    m[:3, :3] = base[:3, :3] @ R.from_euler("z", yaw).as_matrix()
    m[:3, 3] = base[:3, 3] + base[:3, :3] @ pos
    acc_w = base[:3, :3] @ np.array([-a * w1 ** 2 * math.sin(w1 * t), 0.0, 0.0]) + np.array([0, 0, sensing.G])
    f = m[:3, :3].T @ acc_w
    w = np.array([0.0, 0.0, b * w2 * math.cos(w2 * t)])
    return m, f, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--variant", default="base")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--size", default="160x120")
    ap.add_argument("--spp", type=int, default=32)
    a = ap.parse_args()
    width, height = (int(v) for v in a.size.split("x"))
    world = hw.SimWorld(a.url, a.scene, a.variant, dt=DT, spp=a.spp)
    sp = world.spawn_points()
    start = np.array(sp[0].matrix(), np.float64) if sp else np.eye(4)

    # --- the IMU
    body = world.spawn(Spec(), at=Transform())
    imu = world.spawn(sensing.Imu(rate_hz=200.0), attach_to=body)
    times, poses, truth = [], [], []
    for k in range(a.frames):
        m, f, w = path(k * DT, np.eye(4))
        times.append(k * DT)
        poses.append(m)
        truth.append((f, w))
    out = imu.spec.read_series(imu, times, poses)
    tf = np.array([path(t, np.eye(4))[1] for t in out["t"]])
    tw = np.array([path(t, np.eye(4))[2] for t in out["t"]])
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
    print(f"[imu] read_series 200 Hz from {a.frames} poses at {1 / DT:g} Hz: accel rms error {rms(out['accel_true'] - tf):.4f} m/s^2, "
          f"gyro rms error {rms(out['gyro_true'] - tw):.5f} rad/s (the path's peak: {np.abs(tf[:, 0]).max():.2f} m/s^2, {np.abs(tw[:, 2]).max():.3f} rad/s)")
    # the tick's own estimate: last three poses (the world's IMU)
    est = [sensing.Imu.motion([(times[i - 2 + j], poses[i - 2 + j]) for j in range(3)]) for i in range(2, len(times))]
    ef = np.array([e[0] for e in est]); ew = np.array([e[1] for e in est])
    tf2 = np.array([path(times[i], np.eye(4))[1] for i in range(2, len(times))]); tw2 = np.array([path(times[i], np.eye(4))[2] for i in range(2, len(times))])
    print(f"[imu] Imu.read's last-three-poses estimate, at the ticks: accel rms error {rms(ef - tf2):.4f}, gyro rms error {rms(ew - tw2):.5f}")

    # --- the events
    frames = []
    for k in range(a.frames):
        m, _, _ = path(k * DT, start)
        view = world.scene_view(m, width, height, 69.0, seed=k, spp=a.spp, renderer="path", mode="rgb", denoise=False)
        out_k = world.client.render([view])[0]
        rgb = np.asarray(out_k.get("rgb", out_k.get("radiance")), np.float64)
        frames.append(rgb[..., :3] @ np.array([0.2126, 0.7152, 0.0722]) / (255.0 if rgb.max() > 2 else 1.0))
    base = None
    for cutoff in (0.0, 300.0, 30.0):
        spec = events.EventSpec(contrast_on=0.25, contrast_off=0.25, cutoff_hz=cutoff, white=float(np.percentile(frames[0], 99)))
        st = events.start(frames[0], 0.0, spec, seed=1)
        ev, _ = events.emulate(frames[1:], [DT * (k + 1) for k in range(len(frames) - 1)], st, spec)
        line = f"[events] cutoff {cutoff:g} Hz: {len(ev)} events"
        first = np.full(width * height, np.inf)
        np.minimum.at(first, ev["y"].astype(np.int64) * width + ev["x"], ev["t"])
        if base is None:
            base = first
        else:   # the pixels that have an event with and without the filter: the first one's time, later
            both = np.isfinite(first) & np.isfinite(base)
            line += (f"; {int(both.sum())} pixels with a first event in both, it comes {1e3 * float(np.median(first[both] - base[both])):+.2f} ms"
                     f" later (median; p90 {1e3 * float(np.percentile(first[both] - base[both], 90)):+.2f})")
        print(line)


if __name__ == "__main__":
    main()
