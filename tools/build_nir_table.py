#!/usr/bin/env python3
"""Near-infrared reflectance by material class from public reflectance spectra (tools/nir_samples.py's CSV) ->
opticalnav_sim/data/nir_classes.json (small: a table per class).

    python3 tools/build_nir_table.py samples.csv [--nm 850] [--out opticalnav_sim/data/nir_classes.json]
    python3 tools/build_nir_table.py samples.csv --nm 940 --out opticalnav_sim/data/nir_classes_940.json

Per class NIR = a + b L + c (max(R, G, B) - L), over the linear base colour's luminance L: a dye or a pigment that colours a surface
seldom absorbs at 850 nm, so a coloured surface is about as bright there as its brightest channel or brighter, and a grey one as it looks.
``general`` is fitted on every sample but the fabrics, each dataset weighing the same, by absolute error (outliers count little); a class
on its own samples plus K = 20 made of the general fit. Fabric stands apart: most dyes, black ones too, are clear at 850 nm, so a fabric
is bright there whatever its colour (NIR = a + b L of its own samples; the colour term did not help on a left-out dataset). Vegetation and black plastics are constants (medians), whatever their brightness.
Prints the check that chose the form: every dataset predicted by a table that never saw it, next to the brightness alone.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

K = 20
CONSTANT = ("plant",)
# Bark: no public sample here. Its level (NIR at its usual colour: L, max - L) is fitted on 10 outdoor viewpoints of a real 850 nm camera
# against the same scene's render (TWIN_OD01, 5 bark materials), relative to the scene's overall brightness; on 6 other viewpoints it
# about halved bark's error. The slopes are general's, so that a bark keeps its texture.
BARK, BARK_COLOUR = 0.435, (0.181, 0.037)
BLACK_PLASTIC = re.compile(r"^(Plastic|Polystyrene).*black", re.I)


def design(rgb, colour=True):
    lum = rgb @ [0.2126, 0.7152, 0.0722]
    return np.c_[np.ones(len(lum)), lum, (rgb.max(1) - lum) * colour]


def fit(x, y, w):
    """Least absolute error (3 % soft), by reweighting; the small ridge leaves a column of zeros at 0."""
    q = w / w.mean()
    for _ in range(60):
        beta = np.linalg.solve((x * q[:, None]).T @ x + 1e-6 * np.eye(3), (x * q[:, None]).T @ y)
        q = w / w.mean() / np.maximum(np.abs(y - x @ beta), 0.03)
    return beta


def table(cls, dataset, x, y):
    """{class: (a, b, c)} with ``general``."""
    hard = cls != "fabric"
    w = np.array([1.0 / max(np.sum(hard & (dataset == d)), 1) for d in dataset])
    out = {"general": fit(x[hard], y[hard], w[hard])}
    lum = np.repeat(np.linspace(0, 0.9, 10), 2)
    prior = np.c_[np.ones(20), lum, np.tile([0.0, 0.4], 10) * (x[:, 2].max() > 0)]
    for c in sorted(set(cls) - {"general"}):
        i = cls == c
        if c == "fabric":
            w = np.array([1.0 / np.sum(i & (dataset == d)) for d in dataset[i]])
            out[c] = fit(x[i] * [1, 1, 0], y[i], w)
        elif i.sum() >= 4:
            out[c] = fit(np.r_[x[i], prior], np.r_[y[i], prior @ out["general"]], np.r_[np.ones(i.sum()), np.full(20, K / 20)])
    return out


def predict(t, cls, x):
    return np.clip(np.sum(np.array([t.get(c, t["general"]) for c in cls]) * x, 1), 0.01, 0.98)


def stops(p, y):
    return np.abs(np.log2((p + 0.02) / (y + 0.02)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--nm", type=int, default=850, choices=(850, 940))
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "opticalnav_sim" / "data" / "nir_classes.json")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.csv)))
    col = f"R{args.nm}"
    lines = [r for r in rows if r["cls"] not in CONSTANT]
    cls, dataset = np.array([r["cls"] for r in lines]), np.array([r["dataset"] for r in lines])
    rgb, y = np.array([[float(r[k]) for k in "RGB"] for r in lines]), np.array([float(r[col]) for r in lines])

    print("left-out dataset: median |log2| (stops), brightness alone -> with colour")
    x1, x = design(rgb, False), design(rgb)
    for d in sorted(set(dataset)):
        t = dataset != d
        e = [stops(predict(table(cls[t], dataset[t], m[t], y[t]), cls[~t], m[~t]), y[~t]) for m in (x1, x)]
        print(f"  {d:10s} n {np.sum(~t):4d}  {np.median(e[0]):.2f} -> {np.median(e[1]):.2f}   "
              + ", ".join(f"{c} {np.median(e[0][cls[~t] == c]):.2f} -> {np.median(e[1][cls[~t] == c]):.2f}" for c in sorted(set(cls[~t]))))

    out, names = {}, "+".join(sorted(set(dataset)))
    for c, beta in table(cls, dataset, x, y).items():
        i = cls != "fabric" if c == "general" else cls == c
        out[c] = {"n": int(i.sum()), "a": beta[0], "b": beta[1], "c": beta[2], "sd": float(np.std(y[i] - np.clip(x[i] @ beta, 0, 1))),
                  "source": f"{'+'.join(sorted(set(dataset[i])))} spectra at {args.nm} nm, {i.sum()} samples"
                            + ("" if c in ("general", "fabric") else f" and the general fit as K={K} more")}
        assert out[c]["a"] >= 0, (c, "a negative a means 'no line' to rgb2nir")
    veg = [float(r[col]) for r in rows if r["cls"] == "plant"]
    out["plant"] = {"n": len(veg), "const": float(np.median(veg)), "source": f"USGS green foliage and grass, median at {args.nm} nm over {len(veg)} samples"}
    blk = [float(r[col]) for r in rows if r["dataset"] == "USGS" and BLACK_PLASTIC.search(r["sample"])]
    out["black_plastic"] = {"n": len(blk), "const": float(np.median(blk)), "hesai": 0.15,
                            "source": f"USGS black plastics, median at {args.nm} nm over {len(blk)} samples; Hesai's table says 15 % for black plastic "
                                      "(wavelength not stated): the two differ, USGS is used"}
    g = out["general"]
    out["bark"] = {"n": 5, "a": BARK - g["b"] * BARK_COLOUR[0] - g["c"] * BARK_COLOUR[1], "b": g["b"], "c": g["c"], "sd": 0.1,
                   "source": "level: a real 850 nm camera outdoors (TWIN_OD01), 5 bark materials over 10 viewpoints; slopes: general's"
                             + ("" if args.nm == 850 else "; not measured at this wavelength")}
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"{names} -> {args.out}")
    for c, t in out.items():
        print(f"  {c:14s} n {t['n']:4d}  " + (f"{t['a']:.3f} + {t['b']:.3f} L + {t['c']:.3f} (max - L)  sd {t['sd']:.3f}" if "a" in t else f"{t['const']:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
