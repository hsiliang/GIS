"""Metric definitions for score.py. Pure functions: geometry in, plain numbers out.

Every function returns a flat {name: value} dict. None means "not measured",
never "fine". Lengths are metres, areas square metres, shares 0 to 1.
"""
import math
from collections import Counter

import numpy as np
from shapely import STRtree, contains_xy, prepare
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

EPS = 1e-6


def _parts(g):
    return [p for p in getattr(g, "geoms", [g]) if not p.is_empty]


def _rings(polygons):
    return [r for p in polygons for r in (p.exterior, *p.interiors)]


def _edges(coords):
    """Edge vectors, lengths and headings of a closed ring; zero-length edges removed."""
    q = np.asarray(coords, float)[:, :2]
    d = np.diff(q, axis=0)
    length = np.hypot(*d.T)
    keep = length > EPS
    d, length = d[keep], length[keep]
    return length, np.degrees(np.arctan2(d[:, 1], d[:, 0]))


def _turns(heading):
    """Signed change of direction from each edge to the next, in (-180, 180]."""
    return (np.roll(heading, -1) - heading + 180) % 360 - 180


def zigzags(ring, simplify_m, turn_deg, max_edge_m):
    """Two turns in a row, opposite in sign, both sharper than turn_deg, joined by an edge shorter
    than max_edge_m, after simplifying the ring. Returns (count, ring length, vertices)."""
    r = ring.simplify(simplify_m)
    if len(r.coords) < 5:
        return 0, 0.0, 0
    length, heading = _edges(r.coords)
    t = _turns(heading)
    following = np.roll(t, -1)
    hit = (t * following < 0) & (np.abs(t) > turn_deg) & (np.abs(following) > turn_deg)
    return int((hit & (np.roll(length, -1) < max_edge_m)).sum()), float(length.sum()), len(length)


def outline_quality(rings, cfg):
    n = short = zig = verts = 0
    total = 0.0
    for r in rings:
        length, _ = _edges(r.coords)
        n += len(length)
        short += int((length < cfg["short_edge_m"]).sum())
        z, metres, v = zigzags(r, **cfg["zigzag"])
        zig, total, verts = zig + z, total + metres, verts + v
    if not n:
        return {"edges": 0, "short_edge_share": None, "zigzag_per_100m": None, "vertices_per_100m": None}
    return {"edges": n, "short_edge_share": short / n, "zigzag_per_100m": 100 * zig / total if total else 0.0,
            "vertices_per_100m": 100 * verts / total if total else 0.0}


def axis_shares(rings, tolerances):
    """Share of edge length that lies within a tolerance of the building's own main axis
    (length-weighted mean direction, modulo 90 degrees)."""
    inside, total = Counter(), 0.0
    for r in rings:
        length, heading = _edges(r.coords)
        axis = math.degrees(np.angle((length * np.exp(4j * np.radians(heading))).sum())) / 4
        off = np.abs((heading - axis + 45) % 90 - 45)
        total += length.sum()
        for tol in tolerances:
            inside[tol] += length[off <= tol].sum()
    return [float(inside[t] / total) if total else None for t in tolerances]


def building_metrics(features, road, cfg):
    raw = [Polygon(g["coordinates"][0], g["coordinates"][1:]) for _, g in features]
    polys = [p.buffer(0) for p in raw]
    within2, within5 = axis_shares([p.exterior for p in raw], (cfg["axis_tol_deg"], 5.0))
    quality = outline_quality(_rings([x for p in polys for x in _parts(p)]), cfg)
    # Short edges are counted on the outline as delivered, before any repair.
    edge_lengths = [_edges(r.coords)[0] for r in _rings(raw)]
    all_edges = np.concatenate(edge_lengths) if edge_lengths else np.array([])
    quality["edges"] = len(all_edges)
    quality["short_edge_share"] = float((all_edges < cfg["short_edge_m"]).mean()) if len(all_edges) else None
    tree, overlaps, area = STRtree(polys), 0, 0.0
    for i, j in sorted(map(tuple, tree.query(polys, predicate="intersects").T)):
        if i < j:
            a = polys[i].intersection(polys[j]).area
            if a > cfg["overlap_m2"]:
                overlaps, area = overlaps + 1, area + a
    clockwise = sum(not p.exterior.is_ccw for p in raw)
    floors = [p["floors"] for p, _ in features]
    heights = [p["height"] for p, _ in features]
    same = {round(h, 2) for h, f in zip(heights, floors) if f == cfg["same_floor_check"] and h is not None}
    per_floor = [h / f for h, f in zip(heights, floors) if h is not None and f]
    out = {"count": len(raw), "invalid": sum(not p.is_valid for p in raw),
           "tall_count": sum(f is not None and f >= cfg["tall_floors"] for f in floors),
           "on_axis_share": within2, "within_5deg_share": within5, **quality,
           "mixed_winding": min(clockwise, len(raw) - clockwise),
           "overlap_pairs": overlaps, "overlap_m2": area,
           "missing_height": sum(h is None for h in heights),
           "same_floor_count": sum(f == cfg["same_floor_check"] for f in floors),
           "same_floor_distinct_heights": len(same),
           "floor_height_median_m": float(np.median(per_floor)) if per_floor else None,
           "with_storefront": sum(bool(p.get("storefront")) for p, _ in features)}
    if road is not None:
        out["on_road_m2"] = unary_union(polys).intersection(road).area
    return out


def wall_metrics(features):
    """Exposed wall, from each edge's recorded neighbour. None if neighbours are not recorded."""
    if not features or any("edge_neighbours" not in p for p, _ in features):
        return {"exposed_m2": None, "exposed_faces": None, "above_lower_neighbour": None, "uncovered_party_edges": None}
    height = {p["building_id"]: p["height"] for p, _ in features}
    solid = {p["building_id"]: Polygon(g["coordinates"][0], g["coordinates"][1:]).buffer(0) for p, g in features}
    if any(h is None for h in height.values()):
        return {"exposed_m2": None, "exposed_faces": None, "above_lower_neighbour": None, "uncovered_party_edges": None}
    area = 0.0
    faces = above = uncovered = 0
    for p, g in features:
        ring = g["coordinates"][0]
        if len(p["edge_neighbours"]) != len(ring) - 1:
            raise ValueError("edge_neighbours must have one entry per outline edge")
        for a, b, other in zip(ring, ring[1:], p["edge_neighbours"]):
            length = math.dist(a[:2], b[:2])
            up = p["height"] - height.get(other, 0.0)
            if up > 0:
                area, faces = area + length * up, faces + 1
            above += other in height and up > 0.5
            if other is not None and length > 0.8:
                shared = LineString([a[:2], b[:2]]).intersection(solid[other].buffer(0.35)) if other in solid else None
                uncovered += shared is None or shared.length / length < 0.95
    return {"exposed_m2": area, "exposed_faces": faces, "above_lower_neighbour": above,
            "uncovered_party_edges": uncovered}


def network_edges(ways, circle, cfg):
    """Road links between junctions, wholly inside the circle. Parallel links between the same
    two nodes count once."""
    use = Counter(n for w in ways for n in set(w.nodes))
    links = {}
    for w in ways:
        if w.highway == "service" and w.tags.get("service") in ("parking_aisle", "driveway"):
            continue
        start = 0
        for i in range(1, len(w.coords)):
            if use[w.nodes[i]] > 1 or i == len(w.coords) - 1:
                line = LineString(w.coords[start:i + 1])
                if circle.contains(line) and line.length > cfg["min_edge_m"]:
                    links[frozenset((w.nodes[start], w.nodes[i]))] = line
                start = i
    return list(links.values())


def network_metrics(ways, road, center_xy, radius, cfg):
    """Does the road surface let you drive every link that the reference network has?"""
    circle = Point(center_xy).buffer(radius - cfg["inset_m"])
    grown = road.buffer(cfg["inside_tol_m"])
    inside, total = Counter(), Counter()
    for w in ways:
        part = w.line.intersection(circle)
        if not part.is_empty:
            total[w.highway] += part.length
            inside[w.highway] += part.intersection(grown).length
    links = network_edges(ways, circle, cfg)
    comps = [g for g in _parts(road.buffer(-cfg["clear_halfwidth_m"])) if g.area > cfg["min_component_m2"]]
    split = missing = off = 0
    tree, near_road = STRtree(comps), road.buffer(cfg["off_tol_m"])
    for line in links:
        a = line.interpolate(cfg["end_offset_m"])
        b = line.interpolate(line.length - cfg["end_offset_m"])
        if not comps:
            missing += 1
        else:
            # An end can touch several components; the link is joined if any one holds both ends.
            i, j = tree.nearest(a), tree.nearest(b)
            if comps[i].distance(a) > cfg["end_search_m"] or comps[j].distance(b) > cfg["end_search_m"]:
                missing += 1
            else:
                split += i != j
        off += any(p.length > cfg["off_run_m"] for p in _parts(line.difference(near_road)))
    all_m = sum(total.values())
    return {"links": len(links), "split": split, "endpoint_missing": missing, "off_surface_links": off,
            "inside_share": sum(inside.values()) / all_m if all_m else None,
            "inside_share_by_class": {k: inside[k] / v for k, v in sorted(total.items()) if v}}


def pole_metrics(poles, buildings, road, wires, cfg):
    pts = [g for _, g in poles]
    built = unary_union(buildings)
    out = {"count": len(pts), "in_building": sum(built.contains(p) for p in pts),
           "near_building": sum(built.distance(p) < cfg["near_building_m"] for p in pts)}
    if road is not None:
        on = [bool(road.contains(p)) for p in pts]
        out["on_road"] = sum(on)
        out["on_road_unregistered"] = sum(o and not p.get("registered_exception") for o, (p, _) in zip(on, poles))
    if wires is not None and pts:
        tree = STRtree(pts)
        used = {int(tree.nearest(Point(end))) for _, w in wires for end in (w.coords[0], w.coords[-1])
                if pts[tree.nearest(Point(end))].distance(Point(end)) <= cfg["wire_attach_m"]}
        out["without_wire"] = len(pts) - len(used)
    return out


def _z_at(line, point):
    return line.interpolate(line.project(point)).z


def wire_metrics(wires, buildings, poles, cfg):
    """In plan for 2D wires. A 3D wire that passes above the known roof does not count as crossing."""
    solids = [g for _, g in buildings]
    tree = STRtree(solids)
    crossing = 0
    for p, w in wires:
        if p.get("service_drop"):
            continue
        cut = 0.0
        for i in tree.query(w, predicate="intersects"):
            info = buildings[i][0]
            for piece in _parts(w.intersection(solids[i])):
                if w.has_z and None not in (info["base_z"], info["height"]):
                    top = info["base_z"] + info["height"]
                    if min(_z_at(w, Point(c[:2])) for c in piece.coords) > top:
                        continue
                cut += piece.length
        crossing += cut > cfg["wire_cross_m"]
    gaps = []
    for p, w in wires:
        if "attach" in p and w.has_z:
            gaps += [math.dist(w.coords[0], p["attach"][0]), math.dist(w.coords[-1], p["attach"][1])]
    out = {"count": len(wires), "cross_building": crossing, "with_height": sum(w.has_z for _, w in wires),
           # One wire without a known attachment point makes the whole check "not measured".
           "attach_gap_max_m": max(gaps) if wires and len(gaps) == 2 * len(wires) else None}
    if poles:
        pts = STRtree([g for _, g in poles])
        ends = [Point(c) for _, w in wires for c in (w.coords[0], w.coords[-1])]
        out["dangling_ends"] = sum(poles[pts.nearest(e)][1].distance(e) > cfg["wire_attach_m"] for e in ends)
    return out


class Deck:
    def __init__(self, props, geometry):
        self.line = LineString(geometry["coordinates"])
        self.left, self.right = props["left"], props["right"]
        if not len(self.left) == len(self.right) == len(geometry["coordinates"]):
            raise ValueError("deck edges and centre line must have the same number of points")
        quads = [Polygon([a[:2], b[:2], d[:2], c[:2]]).buffer(0.01) for a, b, c, d in
                 zip(self.left, self.right, self.left[1:], self.right[1:])]
        self.plan = unary_union(quads)

    def end(self, k):
        return Point(self.line.coords[k]), LineString([self.left[k][:2], self.right[k][:2]])


def deck_metrics(features, road, ways, center_xy, radius, cfg):
    decks = [Deck(p, g) for p, g in features]
    if not decks:
        return {"count": 0}
    inner, gaps, steps, loose = radius - cfg["end_inset_m"], [], [], 0
    for i, d in enumerate(decks):
        for k in (0, -1):
            tip, edge = d.end(k)
            if math.dist(tip.coords[0][:2], center_xy) > inner:
                continue  # cut by the edge of the area
            joints = []
            for j, other in enumerate(decks):
                if j != i:
                    dz = abs(_z_at(other.line, Point(tip.x, tip.y)) - tip.z)
                    if dz < cfg["same_level_m"]:
                        joints.append((edge.distance(other.plan), dz))
            on_ground = road is not None and abs(tip.z) < cfg["ground_z_m"] and road.distance(tip) < 0.3
            if joints and (min(joints)[0] <= 1.0 or not on_ground):
                gap, dz = min(joints)
                gaps.append(gap)
                steps.append(dz)
            elif not on_ground:
                loose += 1
    out = {"count": len(decks), "joint_gap_max_m": max(gaps, default=None), "joint_step_max_m": max(steps, default=None),
           "loose_ends": loose}
    if ways is not None:
        circle = Point(center_xy).buffer(radius - cfg["bridge_inset_m"])
        plan = unary_union([d.plan for d in decks]).buffer(cfg["cover_tol_m"])
        total, covered = Counter(), Counter()
        for w in ways:
            part = w.line.intersection(circle)
            if not part.is_empty:
                total[w.highway] += part.length
                covered[w.highway] += part.intersection(plan).length
        out["bridge_cover_by_class"] = {k: covered[k] / v for k, v in sorted(total.items()) if v}
    return out


def pole_source_metrics(points, buildings, road, reach_m=10):
    """How raw pole coordinates fit a drawing, and whether one common shift would repair them."""
    built, xy = unary_union(buildings), np.array(points, float).reshape(-1, 2)
    prepare(built)
    prepare(road)

    def clashes(dx, dy):
        x, y = (xy + (dx, dy)).T
        return int(contains_xy(built, x, y).sum()), int(contains_xy(road, x, y).sum())

    span = range(-reach_m, reach_m + 1)
    in_building, on_road = clashes(0, 0)
    return {"count": len(xy), "in_building": in_building, "on_road": on_road, "clashes": in_building + on_road,
            "clashes_best_shift": min(sum(clashes(dx, dy)) for dx in span for dy in span)}


# --- error against the frozen holdout set -------------------------------------------------------

def _summary(errors, unmatched):
    e = np.abs(np.array(errors, float))
    out = {"n": len(e) + unmatched, "unmatched": unmatched}
    if len(e):
        out |= {"rmse_m": float(np.sqrt((e ** 2).mean())), "p95_m": float(np.percentile(e, 95)),
                "median_m": float(np.median(e)), "max_m": float(e.max())}
    return out


def corners(polygon, simplify_m=0.1, min_turn=20):
    """Real corners only, so that a ragged outline cannot score well by having many vertices."""
    out = []
    for r in _rings(_parts(polygon)):
        c = np.asarray(r.simplify(simplify_m).coords)[:-1]
        d = np.roll(c, -1, 0) - c
        t = _turns(np.degrees(np.arctan2(d[:, 1], d[:, 0])))
        out += [Point(p) for p, turn in zip(np.roll(c, -1, 0), t) if abs(turn) > min_turn]
    return out


def road_width_at(road, a, b, reach):
    """Width of the road surface along the line a-b, at the middle of a-b."""
    ax, ay, bx, by = *a, *b
    length = math.dist(a, b)
    ux, uy = (bx - ax) / length, (by - ay) / length
    cut = LineString([(ax - ux * reach, ay - uy * reach), (bx + ux * reach, by + uy * reach)]).intersection(road)
    mid = Point((ax + bx) / 2, (ay + by) / 2)
    pieces = [p for p in _parts(cut) if p.geom_type == "LineString" and p.distance(mid) < 0.05]
    return pieces[0].length if pieces else None


def truth_metrics(checks, layers, cfg):
    """{kind: summary}. `layers` maps layer names to [(properties, geometry)] or None."""
    by_kind = {}
    for c in checks:
        by_kind.setdefault(c["kind"], []).append(c)
    out, reach = {}, cfg["search_m"]
    buildings, road = layers.get("buildings"), layers.get("road")
    for kind, items in sorted(by_kind.items()):
        errors, unmatched = [], 0
        if kind == "pole" and layers.get("poles") is not None:
            pts = [g for _, g in layers["poles"]]
            pairs = sorted((Point(c["points"][0]).distance(p), i, j) for i, c in enumerate(items)
                           for j, p in enumerate(pts))
            seen, used = set(), set()
            for d, i, j in pairs:
                if d <= cfg["pole_search_m"] and i not in seen and j not in used:
                    seen.add(i)
                    used.add(j)
                    errors.append(d)
            out[kind] = _summary(errors, len(items) - len(errors))
            continue
        if kind == "building_corner" and buildings is not None:
            pts = [p for _, g in buildings for p in corners(g)]
            tree = STRtree(pts)
            measure = lambda c, at: (d if pts and (d := pts[tree.nearest(at)].distance(at)) <= reach else None)
        elif kind == "curb" and road is not None:
            measure = lambda c, at: (d if (d := road.boundary.distance(at)) <= reach else None)
        elif kind == "road_width" and road is not None:
            def measure(c, at):
                a, b = c["points"]
                w = road_width_at(road, a, b, reach)
                return None if w is None else w - c.get("value", math.dist(a, b))
        elif kind == "height" and buildings is not None:
            def measure(c, at):
                hs = [p["height"] for p, g in buildings if p["height"] is not None and g.contains(at)]
                return min((h - c["value"] for h in hs), key=abs, default=None)
        elif kind == "deck_z" and layers.get("decks") is not None:
            decks = [Deck(p, g) for p, g in layers["decks"]]

            def measure(c, at):
                zs = [_z_at(d.line, at) for d in decks if d.plan.contains(at)]
                return min((z - c["value"] for z in zs), key=abs, default=None)
        else:
            continue  # the dataset lacks this layer: not measured
        for c in items:
            e = measure(c, Point(c["points"][0]))
            if e is None:
                unmatched += 1
            else:
                errors.append(e)
        out[kind] = _summary(errors, unmatched)
    return out
