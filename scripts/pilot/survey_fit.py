#!/usr/bin/env python3
"""How well the outlines of a dataset follow the lines of the 1/1000 survey map.

  survey_fit.py DATASET [DATASET ...]

This is NOT an independent check for layers that were moved onto that map (layers.py does so): there it
only shows how completely that worked. It is a fair outside check for the old project. The survey map is
from 2020, so buildings that are newer count as misses for every dataset. Only the pilot circle is used.
"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from shapely import get_coordinates, segmentize
from shapely.geometry import Point
from shapely.ops import unary_union

from pilot.common import config as cfgmod
from pilot.common import tiles
from pilot.common.atomic import write_json
from pilot.common.crs import load_center
from pilot.common.dataset import Dataset, require_private
from pilot.vector.classes import topo_masks

REACH_M = 5.0


def distances(lines, ink, raster, step=0.5):
    """Distance in metres from points along the lines to the nearest ink pixel, capped at REACH_M."""
    far = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5) * raster.metres_per_pixel
    xy = get_coordinates(segmentize(lines, step))
    c, r = (np.floor(v).astype(int) for v in raster.to_pixels(*xy.T))
    ok = (c >= 0) & (r >= 0) & (c < ink.shape[1]) & (r < ink.shape[0])
    return np.minimum(far[r[ok], c[ok]], REACH_M)


def summary(d):
    return {"points": len(d), "within_0.3m": round(float((d <= 0.3).mean()), 4), "within_0.6m": round(float((d <= 0.6).mean()), 4),
            "within_1m": round(float((d <= 1.0).mean()), 4), "median_m": round(float(np.median(d)), 3)}


def fit(ds, raster, center):
    masks = topo_masks(raster.array)
    circle = Point(center.x - ds.offset[0], center.y - ds.offset[1]).buffer(center.radius - 5)
    out = {}
    walls = unary_union([g.buffer(0) for _, g in ds.shapes("buildings")]).boundary.intersection(circle)
    out["outer_walls"] = summary(distances(walls, masks["black"], raster))
    kerbs = unary_union([g.buffer(0) for _, g in ds.shapes("road_surface")]).boundary.intersection(circle)
    out["kerbs"] = summary(distances(kerbs, masks["black"] | masks["red"], raster))
    return out


def main(argv=None, root=cfgmod.ROOT):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", type=Path, nargs="+")
    args = ap.parse_args(argv)
    ws = cfgmod.Workspace(cfgmod.load(), root)
    center = load_center(ws.center)
    report = {}
    for path in args.datasets:
        ds = Dataset.load(path)
        report[ds.id] = fit(ds, tiles.load_layer(ws.raw / "nlsc/topo1k", ds.offset), center)
        for kind, v in report[ds.id].items():
            print(f"{ds.id:30} {kind:12} median {v['median_m']:.2f} m, within 0.6 m {v['within_0.6m']:.0%}")
    write_json(require_private(ws.work / "qa/survey_fit.json", root), report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
