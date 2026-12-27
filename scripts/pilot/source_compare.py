#!/usr/bin/env python3
"""How far do the map sources disagree with each other, pair by pair? No result of ours is used as a referee.

  source_compare.py      -> data/local/p1/qa/source_compare.json and a table

Outlines of single sources are laid over the line work of the others. For each pair two numbers are given: the
common shift (one offset for the whole area) and what is left after it (median and 95 % of the edges).
The raw electronic-map outline is used here, before layers.py moves it onto the 1/1000 map.
"""
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from shapely.geometry import Point, Polygon

from pilot.common import config as cfgmod
from pilot.common import osm, tiles
from pilot.common.atomic import read_json, write_json
from pilot.common.crs import load_center
from pilot.common.dataset import Dataset, require_private
from pilot.vector import classes, coverage


def ring_edges(polygons, least=3.0):
    """[(start, end)] of edges of at least `least` metres."""
    out = []
    for p in polygons:
        c = np.asarray(p.exterior.coords)[:, :2]
        out += [(a, b) for a, b in zip(c, c[1:]) if np.hypot(*(b - a)) >= least]
    return out


def mask_edges(mask, raster, least_px=12, tol=1.2):
    """Straight edges of a class mask in metres, without any other source."""
    cov = coverage.Coverage(mask.astype(np.int32), tol)
    out = []
    for lines in cov.fitted:
        for ln in lines:
            if ln.n >= least_px:
                ends = np.array([ln.c - ln.u * ln.n / 2, ln.c + ln.u * ln.n / 2])
                x, y = raster.to_metres(*ends.T)
                out.append((np.array([x[0], y[0]]), np.array([x[1], y[1]])))
    return out


def offsets(edges, ink, raster, reach=4.0, step=0.1, support=0.55):
    """For each edge, the sideways distance to a drawn line that runs along it: rows (nx, ny, offset, length)."""
    soft = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))).astype(np.float32)
    s = np.arange(-reach, reach + step / 2, step)
    out = []
    for a, b in edges:
        n = float(np.hypot(*(b - a)))
        u = (b - a) / n
        nrm = np.array([-u[1], u[0]])
        t = np.arange(0.3, n - 0.3, 0.25)
        p = a + t[:, None, None] * u + s[None, :, None] * nrm
        c, r = raster.to_pixels(p[..., 0].ravel(), p[..., 1].ravel())
        c, r = np.floor(c).astype(int), np.floor(r).astype(int)
        if c.min() < 0 or r.min() < 0 or c.max() >= ink.shape[1] or r.max() >= ink.shape[0]:
            continue
        v = soft[r, c].reshape(len(t), -1).mean(0)
        best = v - 0.02 * np.abs(s)
        k = int(np.argmax(best))
        if v[k] < support:
            continue
        same = np.flatnonzero(v >= v[k] - 0.05)
        same = same[np.abs(s[same] - s[k]) < 0.6]
        out.append((*nrm, float(s[same].mean()), n))
    return np.array(out).reshape(-1, 4)


def summary(rows, tried):
    """Common shift by robust least squares, and what is left."""
    if len(rows) < 10:
        return {"edges": tried, "matched": len(rows)}
    a, d, n = rows[:, :2], rows[:, 2], rows[:, 3]
    w, x = n.copy(), np.zeros(2)
    for _ in range(15):
        x = np.linalg.lstsq(a * np.sqrt(w)[:, None], d * np.sqrt(w), rcond=None)[0]
        w = n / (1 + (np.abs(d - a @ x) / 0.3) ** 2)
    left = np.abs(d - a @ x)
    order = np.argsort(left)
    cum = np.cumsum(n[order]) / n.sum()
    q = lambda f: round(float(left[order][int(np.searchsorted(cum, f))]), 2)
    raw = np.abs(d)
    o2 = np.argsort(raw)
    return {"edges": tried, "matched": len(rows), "matched_share": round(len(rows) / tried, 2), "shift_x_m": round(float(x[0]), 2),
            "shift_y_m": round(float(x[1]), 2), "left_median_m": q(0.5), "left_p95_m": q(0.95),
            "raw_median_m": round(float(raw[o2][int(np.searchsorted(np.cumsum(n[o2]) / n.sum(), 0.5))]), 2)}


def main(root=cfgmod.ROOT):
    ws = cfgmod.Workspace(cfgmod.load(), root)
    center = load_center(ws.center)
    offset = Dataset.load(ws.work / "layers/current").offset
    names = ("topo1k", "emap_plain", "emap_filled", "building_split")
    m = dict(zip(names, tiles.align([tiles.load_layer(ws.raw / "nlsc" / n, offset) for n in names])))
    ref = m["topo1k"]
    masks = classes.topo_masks(ref.array)
    cls, _ = classes.classify(m["emap_plain"].array, m["emap_filled"].array)
    emap_b, emap_r = cls == classes.BUILDING, cls == classes.ROAD

    def edge_ink(mask):
        return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)) > 0
    split = m["building_split"].array[:, :, 3] > 40
    circle = Point(center.x - offset[0], center.y - offset[1]).buffer(center.radius + 100)

    def near(edges):
        return [e for e in edges if circle.contains(Point((e[0] + e[1]) / 2))]
    emap_edges = near(mask_edges(emap_b, ref))
    road_edges = near(mask_edges(emap_r, ref))
    ways = osm.load(ws.raw / "osm/osm.json", offset)
    osm_edges = near(ring_edges([p for p in osm.buildings(ways).values() if isinstance(p, Polygon)]))
    pairs = {
        "building: EMAP -> topo1k": (emap_edges, masks["black"]),
        "building: EMAP -> BUILDX": (emap_edges, split),
        "building: OSM -> topo1k": (osm_edges, masks["black"]),
        "building: OSM -> EMAP": (osm_edges, edge_ink(emap_b)),
        "building: OSM -> BUILDX": (osm_edges, split),
        "road edge: EMAP -> topo1k": (road_edges, masks["black"] | masks["red"]),
    }
    old = ws.work / "qa/old_dataset"
    if (old / "dataset.json").exists():
        ds = Dataset.load(old)
        d = np.array(ds.offset) - np.array(offset)
        e = near([(a + d, b + d) for a, b in ring_edges([g for _, g in ds.shapes("buildings")])])
        pairs["building: old project -> topo1k"], pairs["building: old project -> EMAP"] = (e, masks["black"]), (e, edge_ink(emap_b))
    if (ws.raw / "nlsc/landuse_traffic").exists():
        here = len(list((ws.raw / "nlsc/landuse_traffic").glob("block_*.json")))
        if here >= len(list((ws.raw / "nlsc/topo1k").glob("block_*.json"))):
            lu = tiles.align([tiles.load_layer(ws.raw / "nlsc/landuse_traffic", offset), ref])[0].array[:, :, 3] > 127
            pairs["road edge: land use -> topo1k"] = (near(mask_edges(lu, ref)), masks["black"] | masks["red"])
            pairs["road edge: land use -> EMAP"] = (near(mask_edges(lu, ref)), edge_ink(emap_r))
            both, either = (lu & emap_r).sum(), (lu | emap_r).sum()
            extra = {"emap_road_on_transport_land": round(float(both / emap_r.sum()), 3), "transport_land_drawn_as_road": round(float(both / lu.sum()), 3),
                     "iou": round(float(both / either), 3)}
        else:
            extra = {"land_use": f"{here} blocks only"}
    else:
        extra = {}
    out = {}
    for name, (edges, ink) in pairs.items():
        out[name] = summary(offsets(edges, ink, ref), len(edges))
        print(f"{name:36}", json.dumps(out[name]))
    out["areas"] = extra
    print(extra)
    write_json(require_private(ws.work / "qa/source_compare.json", root), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
