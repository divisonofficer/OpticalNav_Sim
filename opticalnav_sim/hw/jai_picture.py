"""What a JAI Fusion camera puts out of a render, for a policy that is driven by it: ``JaiPictures()(radiance, nir)``.

A render reply with ``"mode": "rgb", "bands": "both"`` has the light of both channels, linear: ``radiance`` (H x W x 3) and ``nir`` (H x W).
Here it goes the camera's way, in its order: the light on the full sensor (2048 x 1536 for the FS-3200D), each channel's own auto exposure,
shot and read noise, gain, the 10-bit converter, the colour channel's Bayer pattern and its interpolation, gamma, 8 bits; then the picture is
scaled down to the size asked for, as a robot does before its model. Scaling averages 16 sensor pixels into one of a 512 x 384 picture: there
the noise is about a quarter of the sensor's, and what darkness leaves is the black level and the gain's end more than grain.

Published (FS-3200D-10GE datasheet): master gain 0 .. +24 dB, gamma 0.45 .. 1.0, shutter per channel. Assumed: the black level (16 of 1023,
hw.cameras.JAI_BLACK) and the longest exposure, 30 ms, a driving robot's. Pass a robot's own settings when they are known."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np

from . import config, isp, sensor as sensor_model


def _resize(a: np.ndarray, width: int, height: int, how) -> np.ndarray:
    from PIL import Image
    planes = a[..., None] if a.ndim == 2 else a
    out = np.stack([np.asarray(Image.fromarray(planes[..., k].astype(np.float32), mode="F").resize((width, height), how)) for k in range(planes.shape[-1])], -1)
    return out[..., 0] if a.ndim == 2 else out


class JaiPictures:
    """``camera``: "jai_fs3200d" or "jai_fs1600d". ``exposure`` / ``nir_exposure``: ExposureControl settings (None: the camera's in hw.cameras).
    ``black_level``: a share of the converter's range. ``noise`` off leaves gain limits, black level and gamma. ``full_sensor`` off puts one
    sensor pixel under each rendered one (a crop at 1:1: four times the grain at 512 x 384, not what a scaled-down frame looks like). ``veil``:
    the lens's stray light, an even haze of this share of the picture's mean in each colour. 0 by default (none); a real FS-1600D's darkest
    patches bound it at 3.2 % (colour) and 1.7 to 3.8 % (near-infrared), about 0.02 is a fair guess.
    ``light``: the light the sensors collect, of what the simulator's free scale gives them (sensor.RESPONSIVITY); 1 by default. The lab's
    FS-1600D in its office took 0.056 of it (0.047 to 0.070 over 19 stops, against the office's twin; its lens's f-number is not known), so at
    one exposure a real picture has some 4 times the grain where the light is the noise."""

    def __init__(self, camera: str = "jai_fs3200d", exposure: dict | None = None, nir_exposure: dict | None = None, black_level: float | None = None,
                 gamma: float = 0.45, noise: bool = True, full_sensor: bool = True, unit: int = 0, veil: float = 0.0, light: float = 1.0):
        spec = config.CAMERAS[camera]()
        if black_level is not None:
            spec = dataclasses.replace(spec, sensor=dataclasses.replace(spec.sensor, black_level=black_level),
                                       nir_sensor=dataclasses.replace(spec.nir_sensor, black_level=black_level))
        if light != 1.0:
            spec = dataclasses.replace(spec, sensor=dataclasses.replace(spec.sensor, sensitivity=spec.sensor.sensitivity * light),
                                       nir_sensor=dataclasses.replace(spec.nir_sensor, sensitivity=spec.nir_sensor.sensitivity * light))
        self.specs = (spec, spec.nir_spec())
        self.limits = (dict(spec.exposure if exposure is None else exposure), dict(spec.nir_exposure if nir_exposure is None else nir_exposure))
        self.gamma, self.noise, self.full_sensor, self.unit, self.veil = float(gamma), bool(noise), bool(full_sensor), int(unit), float(veil)

    def __call__(self, radiance: np.ndarray, nir: np.ndarray, seed: int = 0, size: tuple | None = None) -> dict:
        """``rgb`` (h x w x 3) and ``nir`` (h x w), uint8, at ``size`` (width, height; None: the render's): the camera's 8-bit output. ``rgb_linear``
        and ``nir_linear``, float32: the same exposures before gamma, the black level taken off, 1 at saturation: for a policy that tone-maps
        by itself (NIRNav's nir_tonemap wants its near-infrared so). ``exposure``: each channel's time and gain. The auto exposure is the settled one of this very frame (a step of a discrete policy leaves it seconds). ``seed``:
        another for every frame, the same again for a frame repeated."""
        from PIL import Image
        radiance, nir = (np.clip(np.nan_to_num(np.asarray(a, np.float32), nan=0.0, posinf=6e4), 0.0, None) for a in (radiance, nir))
        if radiance.ndim != 3 or nir.ndim != 2 or radiance.shape[:2] != nir.shape:
            raise ValueError(f"radiance H x W x 3 and nir H x W of one render, got {radiance.shape} and {nir.shape}")
        h, w = nir.shape
        size = size or (w, h)
        out, told = {}, {}
        for k, (name, light) in enumerate((("rgb", radiance), ("nir", nir))):
            spec = self.specs[k]
            H, W = h, w
            if self.full_sensor:   # the sensor's width, the picture's own shape
                W = spec.sensor.width
                H = 2 * round(W * h / w / 2)
                light = np.maximum(_resize(light, W, H, Image.BILINEAR), 0.0)
            if self.veil:
                light = light + np.float32(self.veil) * light.mean((0, 1))
            if k == 0:
                rows, cols = np.indices((H, W), sparse=True)
                light = light[rows, cols, sensor_model.mosaic(spec.sensor.cfa, H, W)[0]]
            frame = SimpleNamespace(s0=None, intrinsics=None, pose=None, time=0.0)
            t, gain = sensor_model.ExposureControl(**self.limits[k]).settle(frame, spec, light)
            raw = sensor_model.expose(frame, spec, t, gain, noise=self.noise, vignette=False, seed=[int(seed), k], light=light, unit=2 * self.unit + k)
            v = raw.data.astype(np.float32) / np.float32(raw.white)   # the black level stays in: the camera's own output
            if k == 0:
                v = isp.demosaic(v, raw.cfa, "malvar")
            pic = np.rint(np.clip(v, 0.0, 1.0) ** self.gamma * 255.0)
            black = raw.black / raw.white
            linear = (v - black) / (1.0 - black)   # noise below zero kept until the pixels are averaged: cut first, the dark came out grey
            if (W, H) != tuple(size):
                pic, linear = np.rint(_resize(pic, size[0], size[1], Image.BOX)), _resize(linear, size[0], size[1], Image.BOX)
            out[name], out[name + "_linear"] = np.clip(pic, 0, 255).astype(np.uint8), np.clip(linear, 0.0, 1.0).astype(np.float32)
            told[name] = {"exposure_ms": round(1e3 * t, 3), "gain_db": round(gain, 2),
                          "level": sensor_model.ExposureControl().level(frame, spec, t, gain, light)}
        return {**out, "exposure": told}
