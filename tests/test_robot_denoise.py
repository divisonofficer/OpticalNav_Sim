"""A robot camera's clean render is denoised in the unpolarized (rgb) mode too: its mean goes to the denoiser as ``radiance``."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opticalnav_sim import robot_view  # noqa: E402


class _Client:
    def __init__(self):
        self.sent = []

    def denoise(self, images):
        self.sent.append(sorted(images))
        if "s0" in images and not {"s1", "s2"} <= set(images):   # what the server does with a lone s0
            raise RuntimeError("render server 400 on /v1/denoise: KeyError: 's1'")
        return {k: np.zeros_like(v) for k, v in images.items()}


def _outs(keys, n=2):
    return [{k: np.ones((4, 4, 3), np.float32) for k in keys} for _ in range(n)]


def test_unpolarized_mean_is_denoised_as_radiance():
    client = _Client()
    out = robot_view._mean_of(client, _outs(["radiance"]), 16.0, True)
    assert client.sent == [["radiance"]]
    assert float(out["radiance"].max()) == 0.0          # the denoised picture, not the noisy mean


def test_polarized_mean_is_denoised_as_stokes():
    client = _Client()
    out = robot_view._mean_of(client, _outs(["s0", "s1", "s2"]), 16.0, True)
    assert client.sent == [["s0", "s1", "s2"]] and float(out["s0"].max()) == 0.0


def test_denoise_off_sends_nothing():
    client = _Client()
    robot_view._mean_of(client, _outs(["radiance"]), 16.0, False)
    assert client.sent == []
