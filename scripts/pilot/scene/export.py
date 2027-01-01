"""Layers -> one scene file that Blender can read without any GIS library.

    .venv/bin/python scripts/pilot/scene/export.py [--out data/local/p1/scenes/mvp]

Reads layers/refined (everything) and layers/refined_area (the approved area); buildings outside the area are
only backdrop. Writes scene.npz (ground, road, kerb, paint) and scene.json (buildings, poles, shots, checks).
Private: coordinates and NLSC outlines, so the output must stay in a git-ignored folder.

Known simplifications of this first version: one box per building (no arcades, podiums or roof houses), no
viaduct decks, no wires, signs or trees, poles of one assumed height, a kerb of one assumed height.
"""
import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pilot.common import config as cfgmod  # noqa: E402
from pilot.common.atomic import read_json, write_json  # noqa: E402
from pilot.common.dataset import Dataset, require_private  # noqa: E402
from pilot.scene import drape  # noqa: E402
from pilot.vector import heights  # noqa: E402

STEP, MARGIN = 10.0, 60.0
SMOOTH = 15.0                   # metres; the 20 m terrain and single spot heights leave waves that no street has
KERB, PAINT = 0.12, 0.02        # assumed kerb height; paint above the road so that the two never flicker
SKIRT = 0.5                     # walls go this far into the ground, so that no gap shows on a slope
POLE_H, POLE_R = 10.0, 0.15     # assumed; no source gives pole heights


def terrain(ws, offset, bounds):
    ground = heights.Ground(ws.raw / "dem20/dem20.zip", bounds, offset, margin=MARGIN + 60)
    ground.spots = np.array(read_json(ws.work / "layers/current/extra/spot_heights.json")["ground"]).reshape(-1, 3)
    x0, y0 = (math.floor((v - MARGIN) / STEP) * STEP for v in bounds[:2])
    cols, rows = (math.ceil((v + MARGIN - o) / STEP) + 1 for v, o in zip(bounds[2:], (x0, y0)))
    z = [[ground.at(x0 + c * STEP, y0 + r * STEP)[0] for c in range(cols)] for r in range(rows)]
    z = cv2.GaussianBlur(np.array(z, np.float64), (0, 0), SMOOTH / STEP, borderType=cv2.BORDER_REPLICATE)
    return drape.Terrain(x0, y0, STEP, z)


def building(p, g, ter, inside):
    g = orient(shapely.make_valid(g) if not g.is_valid else g)
    rings = [[[round(v, 3) for v in xy[:2]] for xy in r.coords[:-1]] for r in (g.exterior, *g.interiors)]
    low = float(ter.at(shapely.get_coordinates(g)).min())
    xy = shapely.get_coordinates(shapely.get_parts(shapely.constrained_delaunay_triangles(g))).reshape(-1, 4, 2)[:, :3]
    a, b = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    turn = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0
    xy[turn] = xy[turn][:, ::-1]
    base = float(p["base_z"])
    source = next((e for e in p["provenance"] if e["attribute"] == "height"), {})
    return {"id": p["building_id"], "area": inside, "rings": rings, "roof": np.round(xy, 3).tolist(),
            "bottom": round(min(low, base) - SKIRT, 3), "base": base, "top": round(base + p["height"], 3),
            "floors": p["floors"], "structure": p["structure"], "height_from": source.get("method"),
            "height_confidence": source.get("confidence")}


def checks(polys, road, ter, builds):
    """Gates G1, G2 and G4 of docs/04 for this scene."""
    tree, both = shapely.STRtree(polys), 0.0
    i, j = tree.query(polys, predicate="intersects")
    k = i < j
    if k.any():
        arr = np.array(polys, dtype=object)
        both = float(shapely.area(shapely.intersection(arr[i[k]], arr[j[k]])).sum())
    gap = [b["bottom"] - float(ter.at(shapely.get_coordinates(p)).min()) for b, p in zip(builds, polys)]
    return {"G1_building_on_road_m2": round(float(sum(shapely.area(shapely.intersection(np.array(polys, dtype=object), road)))), 3),
            "G2_building_on_building_m2": round(both, 3), "G4_floating_buildings": sum(v > 0 for v in gap),
            "top_not_above_ground": sum(b["top"] <= b["base"] for b in builds)}


def shots(ws, area, links, polys, ter, fps):
    """Camera paths as data (docs/04, part 5), so that the same move can be rendered again in another style."""
    x0, y0, x1, y1 = area.bounds
    cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 0.72
    z = float(ter.at([(cx, cy)])[0])
    out, n = [], 10 * fps
    out.append({"name": "orbit", "lens_mm": 35, "keys": [
        {"at": [cx + r * math.cos(a), cy + r * math.sin(a), z + 430], "look": [cx, cy, z]}
        for a in (math.radians(-120 + 70 * i / (n - 1)) for i in range(n))]})
    solid = unary_union(polys)
    shapely.prepare(solid)

    def drive(name, line, up, ahead, drop, seconds, clear):
        k = seconds * fps
        pts = [line.interpolate(i / (k + 1), normalized=True) for i in range(k)]
        if min(solid.distance(p) for p in pts) < clear:
            return None
        keys = []
        for i, p in enumerate(pts):
            d = i / (k + 1) * line.length + ahead
            q = line.interpolate(d)
            if d > line.length:  # keep the last direction beyond the end
                e, f = line.interpolate(line.length - 1), line.interpolate(line.length)
                q = Point(f.x + (f.x - e.x) * (d - line.length), f.y + (f.y - e.y) * (d - line.length))
            g, h = (float(v) for v in ter.at([(p.x, p.y), (q.x, q.y)]))
            keys.append({"at": [p.x, p.y, g + up], "look": [q.x, q.y, h + up - drop]})
        return {"name": name, "lens_mm": 24, "keys": keys}

    def smooth(line):
        pts = [line.interpolate(d) for d in np.arange(0, line.length, 5)]
        c = np.array([(p.x, p.y) for p in pts])
        w = np.ones(9) / 9
        pad = np.vstack([np.repeat(c[:1], 4, 0), c, np.repeat(c[-1:], 4, 0)])
        return LineString(np.column_stack([np.convolve(pad[:, i], w, "valid") for i in (0, 1)]))

    def stretch(classes, longest, clear):
        """The part of a wide road inside the area with most building front beside it."""
        best = None
        for p, g in links:
            if p["road_class"] != "road" or p["highway"] not in classes:
                continue
            for part in shapely.get_parts(g.intersection(area)):
                if part.geom_type != "LineString":
                    continue
                for s in np.arange(0, max(1, part.length - longest), 25):
                    piece = shapely.ops.substring(part, s, s + longest)
                    if piece.length < longest * 0.8:
                        continue
                    line = smooth(piece)
                    if solid.distance(line) < clear:
                        continue
                    score = solid.intersection(line.buffer(30)).area
                    if best is None or score > best[0]:
                        best = (score, line)
        return best and best[1]
    for name, classes, longest, up, ahead, drop, clear in (
            ("avenue", ("primary", "secondary", "tertiary"), 170, 18, 70, 9, 3), ("street", ("residential", "tertiary", "unclassified"), 90, 1.7, 30, 0, 1.5)):
        line = stretch(classes, longest, clear)
        shot = line and drive(name, line, up, ahead, drop, 10, clear)
        if shot:
            out.append(shot)
    return out


def main(argv=None, root=cfgmod.ROOT):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/local/p1/scenes/mvp")
    ap.add_argument("--fps", type=int, default=24)
    args = ap.parse_args(argv)
    ws = cfgmod.Workspace(cfgmod.load(), root)
    out = require_private(Path(root) / args.out / "scene.json", root).parent
    out.mkdir(parents=True, exist_ok=True)
    ds, cut = Dataset.load(ws.work / "layers/refined"), Dataset.load(ws.work / "layers/refined_area")
    area = shapely.geometry.shape(next(f["geometry"] for f in read_json(ws.work / "area/area.geojson")["features"]
                                       if f["properties"]["role"] == "area"))
    mine = {p["building_id"] for p, _ in cut.features("buildings")}
    shapes = ds.shapes("buildings")
    polys = [g for _, g in shapes]
    road = unary_union([g for _, g in ds.shapes("road_surface")])
    ter = terrain(ws, ds.offset, unary_union([*polys, road]).bounds)
    builds = [building(p, g, ter, p["building_id"] in mine) for p, g in shapes]
    arrays = {}
    arrays["road_v"], arrays["road_f"] = drape.surface(road, ter)
    arrays["ground_v"], arrays["ground_f"] = drape.surface(ter.box.difference(road), ter, KERB)
    arrays["kerb_v"], arrays["kerb_f"] = drape.kerb(road.boundary, ter, KERB)
    for color in ("white", "yellow"):
        paint = [g for p, g in ds.shapes("markings") if p["color"] == color]
        arrays[f"paint_{color}_v"], arrays[f"paint_{color}_f"] = drape.surface(unary_union(paint), ter, PAINT)
    np.savez_compressed(out / "scene.npz", **arrays)
    found = checks(polys, road, ter, builds)
    poles = [[p["pole_id"], g.x, g.y, float(ter.at([(g.x, g.y)])[0])] for p, g in ds.shapes("poles")]
    write_json(out / "scene.json", {
        "fps": args.fps, "pole": {"height": POLE_H, "radius": POLE_R, "assumed": True}, "poles": poles, "buildings": builds,
        "shots": shots(ws, area, cut.shapes("road_links"), polys, ter, args.fps), "checks": found}, indent=None)
    print({**found, "buildings": len(builds), "in_area": len(mine), **{k: len(v) for k, v in arrays.items() if k.endswith("_f")}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
