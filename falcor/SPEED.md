# OpticalNavPT speed (r136 135 deg, 640x480, RTX 3090 alone, 2026-12-21)

| step | ms/spp |
|---|---|
| start (full materials, bump every vertex, interpreted node programs) | 61-65 |
| bump only on camera / delta paths (`rd.lastPdf == 0`; `OPTICALNAV_DEBUG=14` = every vertex as Mitsuba) | 42.4 |
| node programs generated as straight code (`tools/ctgen.py`, run by falcor_render.py; `OPTICALNAV_CTGEN=0` = interpreter) | 32.7 |
| Mitsuba cuda_rgbn (NIR lane traced, RGB saved), same GPU (tools/bench.sh) | 29.7 |

- Bump change: mean brightness 0.05% off, difference image is noise only; equal-time noise ~1.4x better.
- ctgen: 98.4% pixels identical to the interpreter, mean equal.
- Equal time RGB relMSE (own references): Falcor 256 spp 8.6 s 0.059 vs Mitsuba 256 spp 7.6 s 0.077;
  Falcor 64 spp 2.5 s 0.25 vs Mitsuba 64 spp 2.0 s 0.77. Both trace RGB and NIR in one pass. Peak VRAM 3.7 vs 8.1-9.0 GB.
- Tried and reverted: one shadow ray per vertex (uniform light-type pick): 33% faster per spp but 2.3x (RGB) / 9x (NIR) noise.
- Cost study modes (OPTICALNAV_DEBUG): 10 grey Lambertian, 11 no textures/programs, 12 no bump, 13 no colour programs.

![Mitsuba and Falcor at equal time](img/equal_time_mi_falcor.jpg)

![Bump at every vertex against camera and delta paths only](img/bump_partial.jpg)
