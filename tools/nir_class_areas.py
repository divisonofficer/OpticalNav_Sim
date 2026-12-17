#!/usr/bin/env python3
"""Which share of a scene's view falls into which near-infrared material class (nir_materials.py), on the CPU.

    python3 tools/nir_class_areas.py SCENE_DIR [--size 160x120] [--out areas.npz]

Every spawn point of the scene from four headings, a 90 degree pinhole, one ray per pixel (Mitsuba ``scalar_rgb``): the shape it
hits gives its class by the rules of nir_materials.classify on that shape's id, label, Blender material and BSDF. Prints the
pixel share per class (``unclassified``: a shape that is not a diffuse ``pplastic``, which keeps the pseudo reflectance; ``unknown``:
a hit shape the scene file has no entry for, e.g. merged meshes) and saves the per-pixel class index of each view.
"""
from __future__ import annotations

import argparse
import collections
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mitsuba as mi  # noqa: E402

from cpu_check import load_scene  # noqa: E402  (sets the scalar_rgb variant)
from opticalnav_sim import frames, nir_materials  # noqa: E402


def shape_classes(base_xml: str) -> dict:
    return {sid: cls or "unclassified" for sid, cls in nir_materials.assign(base_xml)[0].items()}


def class_map(scene, classes: dict, c2w, width: int, height: int, hfov_deg: float = 90.0, order=None):
    """Per-pixel class (an index into ``order``) of a view; -1 where nothing is hit."""
    origin, target, up = frames.lookat(c2w)
    sensor = mi.load_dict({"type": "perspective", "fov": hfov_deg,
                           "to_world": mi.ScalarTransform4f.look_at(origin=origin, target=target, up=up),
                           "film": {"type": "hdrfilm", "width": width, "height": height}})
    out = np.full((height, width), -1, np.int8)
    for y in range(height):
        for x in range(width):
            ray, _ = sensor.sample_ray(0.0, 0.5, mi.Point2f((x + 0.5) / width, (y + 0.5) / height), mi.Point2f(0.5, 0.5))
            si = scene.ray_intersect(ray)
            if si.is_valid():
                out[y, x] = order.index(classes.get(si.shape.id(), "unknown"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_dir", type=Path)
    ap.add_argument("--size", default="160x120")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    import json
    w, h = (int(v) for v in args.size.split("x"))
    meta = json.loads((args.scene_dir / "scene.json").read_text())
    classes = shape_classes((args.scene_dir / "base.xml").read_text())
    order = list(nir_materials.CLASSES) + ["unclassified", "unknown"]
    scene = load_scene(args.scene_dir, optimize=False)
    maps, count = [], collections.Counter()
    for sp in meta["spawn"]:
        for k in range(4):
            c2w = frames.camera_at_position(sp["position"], math.radians(float(sp.get("heading_deg", 0.0)) + 90 * k), 0.0,
                                            meta["camera"]["mount"])
            m = class_map(scene, classes, c2w, w, h, order=order)
            maps.append(m)
            count.update(m[m >= 0].tolist())
    total = sum(count.values())
    print(f"{args.scene_dir.name}: {len(maps)} views, {total} pixels")
    for i, n in count.most_common():
        print(f"  {order[i]:14s} {100.0 * n / total:5.1f} %")
    if args.out:
        np.savez_compressed(args.out, maps=np.stack(maps), order=np.array(order))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
