#!/usr/bin/env python3
"""Near-infrared reflectance by material class from the USGS spectral library v7 samples (a CSV of one row per sample: R850,
the 740-1000 nm mean, the visible 450-650 nm mean) -> opticalnav_sim/data/nir_classes.json (small: a table per class).

    python3 tools/build_nir_table.py usgs_nir_samples.csv [--out opticalnav_sim/data/nir_classes.json]

Per class a least-squares line NIR = a + b L over the samples' visible mean L (an artificial material's NIR reflectance rises with
its visible brightness, but not alike: a dyed dark fabric is bright at 850 nm, a carbon-black plastic dark). A class with few
samples is pulled to the ``general`` line, (n fit + K general) / (n + K), K = 20. Vegetation is a constant (its median
R850), whatever its brightness. The samples are not in the repository (the CSV is made from the USGS files: public domain,
Kokaly et al. 2017, doi:10.3133/ds1035); the table is.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

K = 20.0
# class -> (chapters, sample-name pattern); first match wins, in this order. ``general``: every artificial material and coating
# that is an everyday surface (not a powder, a chemical, an oil or a mineral-in-solution: those are not what a room is made of).
CLASSES = [
    ("wood", re.compile(r"^(Wood|Plywood|Particle_Board|Strand_Board|Cedar)", re.I)),
    ("paper", re.compile(r"^(Paper|Cardboard|Tar_Paper|Roofing_Felt)", re.I)),
    ("fabric", re.compile(r"(Fabric|Carpet|Webbing|Burlap|Pile)", re.I)),
    ("plastic", re.compile(r"^(Plastic|Polystyrene|Fiberglass)", re.I)),
    ("metal", re.compile(r"^(Aluminum|Galvanized|Sheet_Metal|Rusted_Tin|Coated_Steel|Painted_Aluminum)", re.I)),
    ("mineral", re.compile(r"^(Concrete|Brick|Cinder_Block|Asphalt|Terra_Pozzuoli)", re.I)),
]
_NOT_EVERYDAY = re.compile(r"(Oil|Oiled|Oxide|Cyanide|Chloride|Nitrate|Sulfate|Sulfide|Acid|Montmorill|Vermiculite|Powder|Ammonium|"
                           r"Kerogen|Slime|Sludge|Debris|Dust|Spectralon|Malachite|Lazurite|Verdigris)", re.I)


def fit(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 3 or np.ptp(x) < 1e-6:
        return None
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b), float(np.std(y - (a + b * x), ddof=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "opticalnav_sim" / "data" / "nir_classes.json")
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(args.csv))]
    art = [r for r in rows if r["chapter"] in ("A_ArtificialMaterials", "C_Coatings")]
    # green foliage and grass only: not rangeland or marsh mixtures (soil, litter, water), lichen, flowers, dried grass
    _not_foliage = re.compile(r"(Rangeland|Marsh|Lichen|Flower|Antigorite|dry|Dry|NPV|Stonwll|Cactus|senesc)")
    veg = [float(r["R850"]) for r in rows if r["chapter"] == "V_Vegetation" and not _not_foliage.search(r["sample"])]
    groups: dict[str, list] = {c: [] for c, _ in CLASSES}
    groups["paint"] = [r for r in art if r["chapter"] == "C_Coatings"]
    general = []
    for r in art:
        name = r["sample"]
        for c, pat in CLASSES:
            if pat.search(name):
                groups[c].append(r)
                break
        if r["chapter"] == "A_ArtificialMaterials" and _NOT_EVERYDAY.search(name) is None:
            general.append(r)
    general += groups["paint"]
    xy = lambda rs: ([float(r["Rvis_450_650"]) for r in rs], [float(r["R850"]) for r in rs])
    g = fit(*xy(general))
    table = {"general": {"n": len(general), "a": g[0], "b": g[1], "sd": g[2], "source": "USGS splib07 A+C everyday samples"}}
    for c, rs in groups.items():
        f = fit(*xy(rs))
        if f is None:
            continue
        n = len(rs)
        a = (n * f[0] + K * g[0]) / (n + K)
        b = (n * f[1] + K * g[1]) / (n + K)
        table[c] = {"n": n, "a": a, "b": b, "sd": f[2], "raw_a": f[0], "raw_b": f[1], "k": K,
                    "source": f"USGS splib07, least-squares line over {n} samples shrunk to general with K={K:g}"}
    table["plant"] = {"n": len(veg), "const": float(np.median(veg)), "source": f"USGS splib07 green foliage and grass, median R850 over {len(veg)} samples"}
    blk = [float(r["R850"]) for r in art if re.match(r"^(Plastic|Polystyrene)", r["sample"]) and re.search(r"black", r["sample"], re.I)]
    table["black_plastic"] = {"n": len(blk), "const": float(np.median(blk)), "hesai": 0.15,
                              "source": f"USGS splib07 black plastics (ABS pipe, LDPE, PETE, pipe), median R850 over {len(blk)} samples; "
                                        "Hesai's table says 15 % for black plastic (wavelength not stated): the two differ, USGS is used"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    print({c: (t["n"], round(t.get("a", t.get("const", 0)), 3), round(t.get("b", 0), 3)) for c, t in table.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
