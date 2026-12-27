"""Task T14, network part: keep connected what is connected.

The electronic map draws lanes with gaps where a yard, a deck or a private stretch crosses them. A gap
is not evidence that the road ends. Every stretch of the reference network (OSM) that leaves the drawn
surface is judged: bridged between the real road ends, or listed with the reason why not. Bridged
stretches are always marked as inferred, so nobody mistakes them for surveyed kerbs.
"""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

PRIVATE = ("parking_aisle", "driveway", "drive-through", "emergency_access")


def _parts(g):
    return [p for p in getattr(g, "geoms", [g]) if not p.is_empty]


def _lines(g):
    return [p for p in _parts(g) if p.geom_type == "LineString"]


def _direction(line, at, step=0.5):
    a, b = line.interpolate(max(0, at - step)), line.interpolate(min(line.length, at + step))
    d = math.hypot(b.x - a.x, b.y - a.y)
    return (b.x - a.x) / d, (b.y - a.y) / d


def section(line, at, surface, reach, off=3.0):
    """Where the surface lies across the line at distance `at`: (left, right) signed offsets, or None."""
    p, (ux, uy) = line.interpolate(at), _direction(line, at)
    ray = LineString([(p.x + uy * reach, p.y - ux * reach), (p.x - uy * reach, p.y + ux * reach)])
    best = None
    for s in _lines(ray.intersection(surface)):
        t = sorted((c[0] - p.x) * -uy + (c[1] - p.y) * ux for c in (s.coords[0], s.coords[-1]))
        gap = max(0.0, t[0], -t[1])
        if best is None or gap < best[0]:
            best = (gap, t[0], t[1])
    return None if best is None or best[0] > off else best[1:]


def _end_width(line, at, surface, cfg, default):
    """Offsets of the road at a gap's end; a chord that runs along a crossing street is no width."""
    s = section(line, at, surface, cfg["section_reach_m"], cfg["beside_m"])
    if s is None:
        return None
    # Too wide: the chord runs along a crossing street. Much too narrow: a deck or roof hides part of the road.
    if s[1] - s[0] > cfg["widest_fill_m"] or s[1] - s[0] < 0.5 * default:
        half = default / 2
        mid = min(max(0.0, s[0] + half), s[1] - half) if s[1] - s[0] > default else (s[0] + s[1]) / 2
        return mid - half, mid + half
    return s


def strip(line, a, b, ends):
    """Surface along line[a..b] whose edges run straight from one end's offsets to the other's."""
    inner = sorted(d for d in (line.project(Point(c)) for c in line.coords) if a + 0.3 < d < b - 0.3)
    at, rows = [a, *inner, b], []
    for d in at:
        f = (d - a) / (b - a)
        lo, hi = (ends[0][k] * (1 - f) + ends[1][k] * f for k in (0, 1))
        p, (ux, uy) = line.interpolate(d), _direction(line, d)
        rows.append(((p.x - uy * hi, p.y + ux * hi), (p.x - uy * lo, p.y + ux * lo)))
    # Piece by piece: one long outline would fold over itself at a sharp bend.
    return unary_union([Polygon([l0, l1, r1, r0]).buffer(0) if Polygon([l0, l1, r1, r0]).is_valid
                        else shapely.MultiPoint([l0, l1, r1, r0]).convex_hull
                        for (l0, r0), (l1, r1) in zip(rows, rows[1:])])


def gaps(line, surface, cfg):
    """Stretches [a, b] of the line without road beside them, longer than gap_min_m.

    Reference lines are often drawn a few metres off, so being off the surface is not yet a gap: there
    must be no road within beside_m across the line either.
    """
    near = surface.intersection(line.buffer(cfg["beside_m"] + 1))
    n = max(2, math.ceil(line.length))
    at = np.linspace(0, line.length, n + 1)
    shapely.prepare(near)
    free = [not near.dwithin(line.interpolate(d), 0.05) and
            section(line, float(d), near, cfg["beside_m"], cfg["beside_m"]) is None for d in at]
    out, start = [], None
    for d, f in zip([*at, None], [*free, False]):
        if f and start is None:
            start = d
        elif not f and start is not None:
            end = line.length if d is None else d
            if end - start >= cfg["gap_min_m"]:
                out.append([max(0.0, start - at[1]) if start > 0 else 0.0, end])
            start = None
    return out


def dead_ends(surface, widths=(2.0, 12.0)):
    """Straight caps where a lane stops: (left corner, right corner, outward direction, width)."""
    out = []
    # Holes count too: a lane that stops inside a block ends on the block's ring. Oriented holes run
    # clockwise, so for them as well the outside of the road is to the right.
    rings = [r for poly in _parts(surface) for q in [shapely.geometry.polygon.orient(poly)] for r in (q.exterior, *q.interiors)]
    for ring in rings:
        ring = ring.simplify(0.4)
        c = np.asarray(ring.coords)[:-1]
        n = len(c)
        for i in range(n):
            p, a, b, q = c[i - 1], c[i], c[(i + 1) % n], c[(i + 2) % n]
            w = math.dist(a, b)
            if not widths[0] <= w <= widths[1] or min(math.dist(p, a), math.dist(b, q)) < 2.5:
                continue
            u1, u2 = (a - p) / math.dist(p, a), (b - q) / math.dist(b, q)  # both point out of the lane
            cap = (b - a) / w
            # The outside is to the right of a -> b.
            if u1 @ u2 > 0.9 and abs(u1 @ cap) < 0.5 and (cap[0] * u1[1] - cap[1] * u1[0]) < 0:
                d = u1 + u2
                out.append((a, b, d / math.hypot(*d), w))
    return out


def facing_ends(surface, buildings, cfg):
    """Pairs of dead ends that look at each other over a short free space: likely one lane drawn in two pieces."""
    ends, solid = dead_ends(surface), unary_union(buildings) if buildings else Polygon()
    fills, records, used = [], [], set()
    pairs = []
    for i, (a, b, d, w) in enumerate(ends):
        for j, (e, f, g, v) in enumerate(ends[:i]):
            m, k = (a + b) / 2, (e + f) / 2
            gap = math.dist(m, k)
            if 0.5 < gap <= cfg["facing_max_m"]:
                u = (k - m) / gap
                if d @ u > 0.9 and g @ -u > 0.9:
                    pairs.append((gap, i, j))
    for gap, i, j in sorted(pairs):
        if i in used or j in used:
            continue
        a, b, _, w = ends[i]
        e, f, _, v = ends[j]
        shape = Polygon([a, b, e, f])
        shape = (shape if shape.is_valid else unary_union([Polygon([a, b, e, f]).convex_hull])).buffer(0.05, join_style="mitre")
        blocked = shape.intersection(solid).area / shape.area
        rec = {"way": None, "highway": None, "length_m": round(gap, 2), "width_m": round((w + v) / 2, 2),
               "in_building_share": round(blocked, 3), "at": [round(x, 1) for x in ((a + b + e + f) / 4).tolist()],
               "decision": "check_building_on_road" if blocked > cfg["blocked_share"] else "facing_ends_bridged"}
        records.append(rec)
        used |= {i, j}
        if blocked <= cfg["blocked_share"]:
            fills.append(shape.difference(solid) if blocked else shape)
    return fills, records


def free_corridor(run, surface, solid, default, cfg):
    """The lane next to a reference line that was drawn over the houses.

    The line is moved sideways until a strip between the houses is free and meets the drawn road at
    one end at least. Returns (polygon, sideways move, width), or None: then a person must look.
    """
    if run.length < 4:
        return None
    best = None
    for move in sorted((s * d / 2 for d in range(1, 15) for s in (-1, 1)), key=abs):
        line = run.offset_curve(move)
        if line.geom_type != "LineString" or line.length < 0.5 * run.length:
            continue
        core = line.buffer(0.9, cap_style="flat")
        if core.intersection(solid).area > 0.05 * core.area:
            continue
        a, b = (np.asarray(line.coords[k]) for k in (0, -1))
        longer = LineString([a + (a - np.asarray(line.coords[1])) / math.dist(a, line.coords[1]) * 5, *line.coords[1:-1],
                             b + (b - np.asarray(line.coords[-2])) / math.dist(b, line.coords[-2]) * 5])
        if min(Point(c).distance(surface) for c in (a, b)) > 5:
            continue
        # Free width on each side, measured every metre; the 20th percentile ignores single gaps between houses.
        sides = []
        for sign in (-1, 1):
            free = []
            for d in np.arange(0.5, line.length, 1.0):
                p, (ux, uy) = line.interpolate(d), _direction(line, d)
                ray = LineString([(p.x, p.y), (p.x - sign * uy * default, p.y + sign * ux * default)])
                hit = ray.intersection(solid)
                free.append(default if hit.is_empty else Point(p).distance(hit))
            sides.append(float(np.percentile(free, 20)))
        width = min(sum(sides), default)
        if width >= 1.8 and (best is None or width > best[2] + 0.5):
            lo, hi = sides
            over = max(0.0, lo + hi - width) / 2
            shape = strip(longer, 0, longer.length, ((-(lo - over), hi - over),) * 2)
            best = (shape.difference(solid.buffer(cfg["wall_clear_m"], join_style="mitre")), move, round(width, 2))
    if best is None:
        return None
    parts = [p for p in _parts(best[0]) if p.geom_type == "Polygon"]
    main = max(parts, key=lambda p: p.area)
    return main, best[1], best[2]


def fill_gaps(ways, surface, buildings, widths, cfg):
    """Returns (polygons that join the network, one record per gap). `ways` are ground-level roads."""
    solid = unary_union(buildings) if buildings else Polygon()
    shapely.prepare(solid)
    records, fills = [], []
    for w in ways:
        line = w.line
        if line.length < 1:
            continue
        default = cfg["link_width_m"] if w.highway.endswith("_link") else widths.get(w.highway, widths["default"])
        for a, b in gaps(line, surface, cfg):
            run = shapely.ops.substring(line, a, b)
            rec = {"way": w.id, "from_m": round(a, 2), "to_m": round(b, 2), "length_m": round(b - a, 2),
                   "highway": w.highway}
            records.append(rec)
            mid = line.interpolate((a + b) / 2)
            rec["at"] = [round(mid.x, 1), round(mid.y, 1)]
            in_building = run.intersection(solid).length / run.length
            rec["in_building_share"] = round(in_building, 3)
            if w.tags.get("service") in PRIVATE or w.tags.get("access") in ("private", "no"):
                rec["decision"] = "left_out_private"
                continue
            if in_building > cfg["blocked_share"]:
                lane = free_corridor(run, surface, solid, default, cfg)
                if lane is None:
                    rec["decision"] = "check_building_on_road"
                    continue
                shape, rec["moved_m"], rec["width_m"] = lane
                rec["decision"] = "bridged_beside_line"
                fills.append(shape)
                continue
            step = cfg["overlap_m"]
            first = _end_width(line, max(0, a - step), surface, cfg, default) if a > step else None
            last = _end_width(line, min(line.length, b + step), surface, cfg, default) if b < line.length - step else None
            rec["joined_ends"] = (first is not None) + (last is not None)
            standard = (-default / 2, default / 2)
            ends = (first or last or standard, last or first or standard)
            a2, b2 = (a - step if first else a), (b + step if last else b)
            shape = strip(line, a2, b2, ends).difference(solid.buffer(cfg["wall_clear_m"], join_style="mitre"))
            keep = [p for p in _parts(shape) if p.geom_type == "Polygon" and p.distance(run) < 0.5 and p.area > 1]
            if not keep:
                rec["decision"] = "check_no_room"
                continue
            shape = unary_union(keep)
            rec["decision"] = "bridged" if rec["joined_ends"] == 2 else "extended"
            rec["width_m"] = round(shape.area / (b2 - a2), 2)
            rec["width_from"] = "road_ends" if first or last else "class_default"
            fills.append(shape)
    return fills, records


def merge(surface, fills, buildings, cfg):
    """One surface without specks, slits or overlap with buildings."""
    whole = unary_union([surface, *fills])
    r = cfg["close_m"]
    # Close hairline slits between a fill and the drawn road, only near the fills.
    if fills:
        zone = unary_union(fills).buffer(2 * r)
        closed = whole.buffer(r, join_style="mitre").buffer(-r, join_style="mitre").intersection(zone)
        whole = unary_union([whole, closed])
    if buildings:
        whole = whole.difference(unary_union(buildings))
    parts = [p for p in _parts(whole) if p.geom_type == "Polygon" and p.area >= cfg["speck_m2"]]
    return [Polygon(p.exterior, [h for h in p.interiors if Polygon(h).area >= 1.0]) for p in parts]


def drop_short_edges(polygon, least, tol):
    """Remove vertices that make an edge shorter than `least` if the outline moves by less than `tol`."""
    def ring(r):
        c = [tuple(p) for p in r.coords[:-1]]
        i = 0
        while i < len(c) and len(c) > 4:
            a, b = c[i], c[(i + 1) % len(c)]
            if math.dist(a, b) < least:
                before, after = c[i - 1], c[(i + 2) % len(c)]
                da = LineString([before, b]).distance(Point(a))
                db = LineString([a, after]).distance(Point(b))
                if min(da, db) <= tol:
                    del c[i if da <= db else (i + 1) % len(c)]
                    i = max(0, i - 1)
                    continue
            i += 1
        return c
    out = Polygon(ring(polygon.exterior), [ring(r) for r in polygon.interiors])
    return out if out.is_valid else polygon


def segment_table(ways, surface, fills, kerb_support, cfg):
    """Per reference road: share on drawn surface, share inferred, width along it, and a confidence word."""
    inferred = unary_union(fills) if fills else Polygon()
    out = []
    for w in ways:
        line = w.line
        if line.length < 1:
            continue
        on = line.intersection(surface.buffer(cfg["on_surface_tol_m"])).length / line.length
        guess = line.intersection(inferred).length / line.length if fills else 0.0
        ws = []
        for d in np.arange(2, max(2.1, line.length - 2), 4):
            s = section(line, float(d), surface, cfg["section_reach_m"])
            if s and s[1] - s[0] < cfg["section_reach_m"] * 1.5:
                ws.append(s[1] - s[0])
        support = kerb_support(line)
        word = "low" if on < 0.8 or guess > 0.5 else "inferred" if guess > 0.02 or support < 0.5 else "measured"
        out.append({"way": w.id, "highway": w.highway, "length_m": round(line.length, 2), "on_surface": round(on, 3),
                    "inferred_share": round(guess, 3), "width_median_m": round(float(np.median(ws)), 2) if ws else None,
                    "kerb_on_survey_line": round(support, 3), "confidence": word})
    return out
