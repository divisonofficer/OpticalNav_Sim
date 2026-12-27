#!/usr/bin/env python3
"""Public reflectance spectra -> one CSV of samples (dataset, class, sample, linear sRGB, R850, R940) for build_nir_table.py.

    python3 tools/nir_samples.py samples.csv --usgs <ASCIIdata_splib07a dir> --klum <KLUM_library dir> --rgl rgl.json --hytexila <dir>

* USGS splib07a (public domain, doi:10.5066/F7RR1WDJ): everyday artificial materials and coatings, green foliage.
* KLUM (GPL-2.0, github.com/rebeccailehag/KLUM_library): facade, ground and roof materials. KLUM_spectra.csv, KLUM_metadata.csv.
* RGL (CC0, rgl.epfl.ch/materials): measured BRDFs; the JSON holds pi f(45 deg -> 0 deg) every 10 nm, 400-990 nm ({name: {"spec": [...]}}).
* HyTexiLa (color.univ-lille.fr, Khan et al. 2018): textiles and wood; one JSON per image, [mean, p10, p50, p90] for each of its 186 bands.

Any may be left out. The samples stay outside the repository; the table made from them is in it. The colour is the sample's under D65
(CIE 1931, Wyman et al. 2013's fit) as linear sRGB, clipped to 0..1: what a renderer's base colour is.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

NM = np.arange(400, 701, 10.0)
D65 = np.array([82.75, 91.49, 93.43, 86.68, 104.86, 117.01, 117.81, 114.86, 115.92, 108.81, 109.35, 107.80, 104.79, 107.69, 104.41, 104.05,
                100, 96.33, 95.79, 88.69, 90.01, 89.60, 87.70, 83.29, 83.70, 80.03, 80.21, 82.28, 78.28, 69.72, 71.61])


def _g(mean, below, above):
    return np.exp(-0.5 * ((NM - mean) / np.where(NM < mean, below, above)) ** 2)


CMF = np.stack([1.056 * _g(599.8, 37.9, 31.0) + 0.362 * _g(442.0, 16.0, 26.7) - 0.065 * _g(501.1, 20.4, 26.2),
                0.821 * _g(568.8, 46.9, 40.5) + 0.286 * _g(530.9, 16.3, 31.1),
                1.217 * _g(437.0, 11.8, 36.0) + 0.681 * _g(459.0, 26.0, 13.8)]) * D65
CMF /= CMF.sum(1, keepdims=True)
XYZ_TO_RGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]]) * [0.95047, 1.0, 1.08883]

USGS_WAVES = {"ASD": "splib07a_Wavelengths_ASD_*.txt", "BECK": "splib07a_Wavelengths_BECK_*.txt"}  # not AVIRIS: forests from the air
USGS_CLASSES = [  # first match wins
    ("wood", re.compile(r"^(Wood|Plywood|Particle_Board|Strand_Board|Cedar)", re.I)),
    ("paper", re.compile(r"^(Paper|Cardboard|Tar_Paper|Roofing_Felt)", re.I)),
    ("fabric", re.compile(r"(Fabric|Carpet|Webbing|Burlap|Pile)", re.I)),
    ("plastic", re.compile(r"^(Plastic|Polystyrene|Fiberglass)", re.I)),
    ("metal", re.compile(r"^(Aluminum|Galvanized|Sheet_Metal|Rusted_Tin|Coated_Steel|Painted_Aluminum)", re.I)),
    ("mineral", re.compile(r"^(Concrete|Brick|Cinder_Block|Asphalt|Terra_Pozzuoli)", re.I)),
]
NOT_EVERYDAY = re.compile(r"(Oil|Oiled|Oxide|Cyanide|Chloride|Nitrate|Sulfate|Sulfide|Acid|Montmorill|Vermiculite|Powder|Ammonium|"
                          r"Kerogen|Slime|Sludge|Debris|Dust|Spectralon|Malachite|Lazurite|Verdigris)", re.I)
# green foliage and grass only: not rangeland or marsh mixtures (soil, litter, water), lichen, flowers, dried grass
NOT_FOLIAGE = re.compile(r"(Rangeland|Marsh|Lichen|Flower|Antigorite|dry|Dry|NPV|Stonwll|Cactus|senesc)")
# a finish whose colour is interference or metal flakes, a reference tile, or no surface of a room
RGL_LEFT_OUT = re.compile(r"irid|spectralon|leaf|sunflower|metallic|aurora|cc_")


def row(dataset, cls, sample, w, r):
    """One sample's row, or None: a spectrum that misses a band, or reflects more than it gets (its scale is wrong)."""
    w, r = np.asarray(w, float), np.asarray(r, float)
    ok = np.isfinite(r) & (r >= 0)
    w, r = w[ok], r[ok]
    if len(w) < 2 or w.min() > 450 or w.max() < 940 or np.interp(850, w, r) > 1 or np.interp(940, w, r) > 1:
        return None
    rgb = np.clip(XYZ_TO_RGB @ (CMF @ np.interp(NM, w, r)), 0, 1)
    return dict(dataset=dataset, cls=cls, sample=sample, R=rgb[0], G=rgb[1], B=rgb[2], R850=np.interp(850, w, r), R940=np.interp(940, w, r))


def usgs(root: Path):
    values = lambda p: np.array([float(v) for v in p.read_text(errors="replace").split("\n")[1:] if v.strip()])
    waves = {k: values(next(root.glob(p))) * 1000 for k, p in USGS_WAVES.items()}
    for chapter in ("A_ArtificialMaterials", "C_Coatings", "V_Vegetation"):
        for f in sorted((root / f"Chapter{chapter}").glob("splib07a_*.txt")):
            s = f.stem[len("splib07a_"):]
            kind = next((k for k in waves if f"_{k}" in s), None)
            if kind is None or (NOT_FOLIAGE if chapter[0] == "V" else NOT_EVERYDAY).search(s):
                continue
            r = values(f)
            if len(r) != len(waves[kind]):
                continue
            cls = "plant" if chapter[0] == "V" else next((c for c, p in USGS_CLASSES if p.search(s)), "paint" if chapter[0] == "C" else "general")
            yield row("USGS", cls, s, waves[kind], r)


def klum(root: Path):
    meta = {r["index"]: r for r in csv.DictReader(open(root / "KLUM_metadata.csv", encoding="utf-8-sig"))}
    lines = [ln.rstrip(";").split(",") for ln in (root / "KLUM_spectra.csv").read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    w = np.array([float(x) for x in lines[1][1:] if x.strip()])
    for ln in lines[2:]:
        m = meta[ln[0].strip('"')]
        r = np.array([float(x) if x.strip() else np.nan for x in ln[1:len(w) + 1]]) / 100
        cls = "paint" if "aint" in m["subclass"] else {"Wood": "wood", "Metal": "metal"}.get(m["class"], "mineral")
        yield row("KLUM", cls, f'{m["index"]} {m["subclass"].strip()} {m["color"]}', w, r)


def rgl(path: Path):
    for name, v in json.loads(path.read_text()).items():
        if RGL_LEFT_OUT.search(name) is None:
            cls = "fabric" if "felt" in name or "satin" in name else "paper" if "paper" in name or name == "cardboard" else "paint"
            yield row("RGL", cls, name, 400 + 10.0 * np.arange(len(v["spec"])), v["spec"])


def hytexila(root: Path):
    for f in sorted(root.glob("*.json")):
        s = np.array(json.loads(f.read_text()))
        yield row("HyTexiLa", "fabric" if "textile" in f.stem else "wood", f.stem, 405.37 + (995.83 - 405.37) / 185 * np.arange(len(s)), s[:, 0])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    sources = (usgs, klum, rgl, hytexila)
    for f in sources:
        ap.add_argument(f"--{f.__name__}", type=Path)
    args = ap.parse_args()
    got = [r for f in sources if getattr(args, f.__name__) for r in f(getattr(args, f.__name__))]
    rows = [r for r in got if r]
    with args.out.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} samples, {len(got) - len(rows)} left out -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
