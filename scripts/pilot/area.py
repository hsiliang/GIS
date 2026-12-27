#!/usr/bin/env python3
"""Work out the pilot area: the circle, grown to whole building groups (plan C.2).

  area.py --buildings DATASET_OR_OSM.json --network OSM.json [--road DATASET] [--trial]

Without --road there is no real road surface yet. That is only allowed with
--trial: roads are then centre line plus typical width, and the result is
written to area/trial/ and marked low confidence.

Exit code: 0 done, 3 stopped because the user must decide (step 5).
All output is private and stays under data/local/.
"""
import argparse
import math
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import shapely
import shapely.affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping
from shapely.ops import unary_union

from pilot.common import config as cfgmod
from pilot.common import osm
from pilot.common.atomic import canonical_json, sha256_file, sha256_text, write_json
from pilot.common.crs import CRS, frame_origin, load_center
from pilot.common.dataset import Dataset, feature, require_private

CIRCLE_SEGMENTS = 64  # per quarter circle


def _parts(g):
    return [p for p in getattr(g, "geoms", [g]) if not p.is_empty]


def _polygons(g):
    return [p for p in _parts(g) if p.geom_type == "Polygon"]


def _solid(g):
    return Polygon(g.exterior) if g.geom_type == "Polygon" else unary_union([Polygon(p.exterior) for p in _polygons(g)])


# --- step 3: building groups ---------------------------------------------------------------------

def separated(a, b, gap, road, lines, line_tree):
    """Is there a road or lane in the narrow space between two buildings?"""
    space = a.buffer(gap).intersection(b.buffer(gap)).difference(unary_union([a, b]))
    if space.is_empty:
        return False
    if any(lines[i].intersection(space).length > 0 for i in line_tree.query(space, predicate="intersects")):
        return True
    return road.intersection(space).area > 0.5 * space.area


def building_groups(buildings, road, lines, touch, gap):
    """Connected sets of buildings, as sorted lists of keys. `buildings` is {key: polygon}."""
    keys = sorted(buildings)
    shapes = [buildings[k] for k in keys]
    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tree, line_tree = shapely.STRtree(shapes), shapely.STRtree(lines)
    for i, j in sorted(map(tuple, tree.query(shapes, predicate="dwithin", distance=gap).T.tolist())):
        if i < j and find(i) != find(j):
            if (shapes[i].distance(shapes[j]) <= touch
                    or not separated(shapes[i], shapes[j], gap, road, lines, line_tree)):
                parent[max(find(i), find(j))] = min(find(i), find(j))
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(find(i), []).append(k)
    return sorted(groups.values())


# --- step 6: ground around a group ---------------------------------------------------------------

def _road_reach(p, direction, road, walls, reach):
    """Distance from a wall point to the far kerb of the first road ahead. None: no road before `reach`
    or another building stands in the way. The second value tells if the reach limit cut the road."""
    ray = LineString([p, (p[0] + direction[0] * reach, p[1] + direction[1] * reach)])
    origin = Point(p)
    hits = sorted((origin.distance(s), s) for s in _parts(ray.intersection(road)) if s.geom_type == "LineString")
    if not hits:
        return None, False
    near, first = hits[0]
    if near > 0.05 and LineString([p, ray.interpolate(near)]).intersection(walls).length > 0.05:
        return None, False
    far = max(math.dist(p, c) for c in first.coords)
    return far, far >= reach - 1e-6


def ground_for_group(group, road, others, reach, step):
    """The group plus the strip out to the opposite kerb of each road next to it.

    Rays leave every outer wall at right angles, one per `step` metres. Neighbouring rays span a
    quad; at a convex corner a triangle closes the fan. Returns (polygon, number of capped rays).
    """
    pieces, capped = [group], 0
    near = group.buffer(reach + 1)
    road, walls = road.intersection(near), unary_union([others, group]).intersection(near).buffer(-0.01)
    if road.is_empty:
        return group, 0
    for poly in _polygons(group):
        ring = shapely.geometry.polygon.orient(poly).exterior.simplify(0.01)
        last_tip = first_tip = None
        for a, b in zip(ring.coords, ring.coords[1:]):
            length = math.dist(a, b)
            normal = ((b[1] - a[1]) / length, -(b[0] - a[0]) / length)
            n = max(1, math.ceil(length / step))
            previous = None
            for k in range(n + 1):
                p = (a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)
                far, cap = _road_reach(p, normal, road, walls, reach)
                capped += cap
                tip = (p[0] + normal[0] * far, p[1] + normal[1] * far) if far is not None else None
                if previous and tip:
                    pieces.append(Polygon([previous[0], previous[1], tip, p]))
                if k == 0:
                    if last_tip and tip:
                        pieces.append(Polygon([p, last_tip, tip]))
                    first_tip = first_tip or (p, tip)
                previous = (p, tip) if tip else None
            last_tip = previous[1] if previous else None
        if last_tip and first_tip and first_tip[1]:
            pieces.append(Polygon([first_tip[0], last_tip, first_tip[1]]))
    return unary_union([p.buffer(0) for p in pieces if p.area > 0]), capped


# --- step 7: where roads and decks end ------------------------------------------------------------

def linear_ends(ways, area, piers, cfg):
    """End point of every road and deck that leaves the area.

    Ground: the next junction, or road_extension_m past the edge, whichever comes first.
    Elevated: the next pier or expansion joint, at most elevated_extension_m. Without pier data the
    maximum is used and the end is marked needs_pier_data.
    """
    use = Counter(n for w in ways if w.highway for n in set(w.nodes))
    out = []
    for w in ways:
        if not w.highway:
            continue
        for sense, coords, nodes in (("forward", w.coords, w.nodes), ("backward", w.coords[::-1], w.nodes[::-1])):
            line = LineString(coords)
            along = [line.project(Point(c)) for c in coords]
            outside = line.difference(area)
            for piece in _parts(outside):
                start = min(line.project(Point(piece.coords[0])), line.project(Point(piece.coords[-1])))
                if start < 1e-6:
                    continue  # the way itself starts outside; the other direction handles it
                left = line.length - start
                if w.ground:
                    limit = min(cfg["road_extension_m"], left)
                    stops = [d - start for d, n in zip(along, nodes) if d - start > 1e-6 and use[n] > 1]
                    reason = "distance" if left >= cfg["road_extension_m"] else "end_of_line"
                    if stops and min(stops) <= limit:
                        limit, reason = min(stops), "junction"
                else:
                    limit, reason = min(cfg["elevated_extension_m"], left), "needs_pier_data"
                    if piers is not None:
                        stops = [d for p in piers if p.distance(line) < 5 and 0 < (d := line.project(p) - start) <= limit]
                        limit, reason = (min(stops), "pier") if stops else (limit, "no_pier_within_limit")
                out.append({"way": w.id, "sense": sense, "kind": "ground" if w.ground else "elevated",
                            "beyond_edge_m": round(limit, 3), "reason": reason,
                            "point": line.interpolate(start + limit)})
    return sorted(out, key=lambda e: (e["way"], e["sense"], e["point"].x, e["point"].y))


# --- the whole of C.2 -----------------------------------------------------------------------------

def _clean(g, grid):
    """Snap to the output grid and put rings and parts in one fixed order: same input, same bytes."""
    g = shapely.set_precision(g, grid)
    polys = _polygons(g)
    return shapely.normalize(MultiPolygon(polys) if len(polys) != 1 else polys[0])


def compute(center_xy, radius, buildings, road, ways, cfg, piers=None):
    """Return {"status", "report", "area", "context", "groups", "ends"}. Geometry is in the caller's frame."""
    circle = Point(center_xy).buffer(radius, quad_segs=CIRCLE_SEGMENTS)
    lines = [w.line for w in ways if w.highway and w.ground]
    groups = building_groups(buildings, road, lines, cfg["touch_tol_m"], cfg["group_gap_m"])
    chosen, over = [], []
    # Step 4: one pass over the groups that touch the circle. No growing from group to group.
    for members in groups:
        shape = unary_union([buildings[k] for k in members])
        if not shape.intersects(circle):
            continue
        past = max(math.dist(c, center_xy) for p in _polygons(shape) for c in p.exterior.coords) - radius
        chosen.append((members, shape, max(0.0, past)))
        if past > cfg["max_group_overshoot_m"]:
            over.append({"members": members, "reaches_past_circle_m": round(past, 1), "area_m2": round(shape.area, 1)})

    everything = unary_union([buildings[k] for k in sorted(buildings)])
    pieces, capped = [circle], 0
    for members, shape, past in chosen:
        pieces.append(shape)
        # Groups deeper inside than the reach cannot add ground outside the circle.
        far = max(math.dist(c, center_xy) for p in _polygons(shape) for c in p.exterior.coords)
        if far > radius - cfg["ground_reach_m"]:
            others = everything.difference(shape.buffer(0.01))
            ground, c = ground_for_group(shape, road, others, cfg["ground_reach_m"], cfg["ground_ray_step_m"])
            pieces.append(ground)
            capped += c
    area = _solid(unary_union(pieces))
    r = cfg["closing_m"]
    area = _solid(area.buffer(r).buffer(-r).union(area))
    area = _clean(area, cfg["round_m"])
    ratio = area.area / circle.area

    why = []
    if over:
        why.append("group_reaches_too_far")
    if ratio > cfg["max_area_ratio"]:
        why.append("area_ratio_too_large")
    report = {
        "status": "needs_user_decision" if why else "ok", "reasons": why,
        "area_ratio": round(ratio, 4), "groups": len(chosen), "buildings": sum(len(m) for m, *_ in chosen),
        "groups_past_circle": sum(p > 0 for *_, p in chosen),
        "largest_reach_past_circle_m": round(max((p for *_, p in chosen), default=0.0), 1),
        "over_limit_groups": over, "ground_rays_capped": capped, "area_parts": len(_polygons(area)),
        "parameters": cfg,
    }
    return {"status": report["status"], "report": report, "area": area, "circle": circle,
            "context": _clean(area.buffer(cfg["context_ring_m"]).difference(area), cfg["round_m"]),
            "groups": [m for m, *_ in chosen], "ends": linear_ends(ways, area, piers, cfg)}


def to_geojson(result, provisional):
    """One canonical FeatureCollection. Equal results give equal text, so equal hashes."""
    tag = {"static_class": "fixed", "confidence": "low" if provisional else "derived"}
    feats = [feature(mapping(result["area"]), role="area", **tag), feature(mapping(result["context"]), role="context", **tag)]
    for e in result["ends"]:
        info = {k: v for k, v in e.items() if k != "point"}
        feats.append(feature(mapping(shapely.set_precision(e["point"], 0.001)), role="line_end", **info, **tag))
    return {"type": "FeatureCollection", "features": feats}


def load_buildings(path, offset):
    """{key: polygon} from a dataset folder or an Overpass extract, in the frame of `offset`."""
    if Path(path).is_dir():
        ds = Dataset.load(path)
        dx, dy = ds.offset[0] - offset[0], ds.offset[1] - offset[1]
        return {p["building_id"]: shapely.affinity.translate(g, dx, dy).buffer(0) for p, g in ds.shapes("buildings")}
    return osm.buildings(osm.load(path, offset))


def load_road(path, offset):
    ds = Dataset.load(path)
    dx, dy = ds.offset[0] - offset[0], ds.offset[1] - offset[1]
    return shapely.affinity.translate(unary_union([g.buffer(0) for _, g in ds.shapes("road_surface")]), dx, dy)


def main(argv=None, root=cfgmod.ROOT):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=cfgmod.DEFAULT)
    ap.add_argument("--buildings", type=Path, required=True)
    ap.add_argument("--network", type=Path, required=True)
    ap.add_argument("--road", type=Path)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args(argv)
    if not args.road and not args.trial:
        ap.error("no road surface given; use --trial for a low-confidence estimate")
    config = cfgmod.load(args.config)
    ws = cfgmod.Workspace(config, root)
    center = load_center(ws.center)
    offset = frame_origin(center)  # a whole kilometre, never the centre itself
    ways = osm.load(args.network, offset)
    cfg = config["area"]
    road = load_road(args.road, offset) if args.road else osm.road_surface_estimate(ways, cfg["fallback_road_width_m"])
    result = compute((center.x - offset[0], center.y - offset[1]), center.radius,
                     load_buildings(args.buildings, offset), road, ways, cfg)

    out = require_private(ws.work / ("area/trial" if args.trial else "area"), root)
    geo = {**to_geojson(result, args.trial), "frame": {"crs": CRS, "offset": list(offset)}}
    files = {"center": ws.center, "config": args.config, "network": args.network}
    for name, path in (("buildings", args.buildings), ("road", args.road)):
        if path:
            files |= {f"{name}/{f.name}": f for f in sorted(path.glob("*.*json"))} if path.is_dir() else {name: path}
    report = {**result["report"], "trial": args.trial, "area_sha256": sha256_text(canonical_json(geo)),
              "groups_members": result["groups"], "inputs": {k: sha256_file(p) for k, p in files.items()}}
    final, held = out / "area.geojson", out / "area.held.geojson"
    stopped = result["status"] != "ok"
    # A stopped run must not leave an area file that later steps could mistake for an approved one.
    (final if stopped else held).unlink(missing_ok=True)
    write_json(held if stopped else final, geo, indent=None)
    write_json(out / "area_report.json", report)
    print(f"area: {result['status']}{' (trial, low confidence)' if args.trial else ''}; details in "
          f"{(out / 'area_report.json').relative_to(root)}")
    if stopped:
        print("stopped: " + ", ".join(result["report"]["reasons"]) + ". The user must decide; nothing was cut.")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
