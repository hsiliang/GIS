"""Consistency check of the road markings: what traffic rules and common sense exclude, counted over all streets.

Every rule looks only at the finished drawing (shapes and codes), the road surface, the houses and the road network, so
the same check runs on any build and does not trust what the drawing code believed. Each finding is a place to look at,
not proof of an error: where a real street breaks a rule, the finding stays and the count says so.
"""
import math
from collections import Counter, defaultdict

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

RULES = {
    "lane_touches_centre": "lane line closer than 0.6 m to a centre line",
    "lane_on_both_sides": "one lane line that lies on both sides of the centre line",
    "wrong_side": "arrow or stop line on the left of the centre line, seen by its traffic",
    "against_traffic": "arrow against the direction of a one-way street",
    "lane_in_crosswalk": "lane line inside a crosswalk",
    "lane_in_junction": "lane line in the middle of a junction with four or more arms",
    "lane_narrow": "less than 2.5 m between two lines that bound a lane",
    "lane_wide": "more than 4.5 m between two lines with no line between them",
    "arrow_off_centre": "arrow more than 0.6 m beside the middle of its lane",
    "off_the_road": "more than a tenth of a marking outside the carriageway",
    "under_building": "marking under a building",
    "overlap": "two different markings on the same place",
    "crosswalk_partial": "crosswalk over less than 70 % of the carriageway",
    "duplicate": "the same marking drawn twice",
}
LANE = ("lane_dashed", "no_lane_change", "fast_slow_divider", "reversible_lane")
CENTRE = ("centre_double_solid", "centre_dashed", "no_passing_one_side")
NARROW, WIDE = 2.5, 4.5
BESIDE = ("no_stopping", "no_parking", "parking_car", "parking_scooter", "bus_bay", "lettering")  # belong to the kerb


def axis(g):
    """(unit vector of the long side, long, short) of the smallest rectangle round a shape."""
    with np.errstate(all="ignore"):
        r = shapely.get_coordinates(shapely.minimum_rotated_rectangle(g))
    if len(r) < 4:
        return (1.0, 0.0), g.length, 0.0
    a, b = r[1] - r[0], r[2] - r[1]
    la, lb = float(np.hypot(*a)), float(np.hypot(*b))
    v, long, short = (a / la, la, lb) if la >= lb else (b / lb, lb, la)
    return (float(v[0]), float(v[1])), long, short


def arrow_direction(g):
    """Where an arrow points: one end is a point, the other the blunt end of the shaft."""
    (ux, uy), long, _ = axis(g)
    c = shapely.minimum_rotated_rectangle(g).centroid
    ends = []
    for s in (1, -1):
        e = LineString([(c.x + s * ux * (long / 2 - 0.06), c.y + s * uy * (long / 2 - 0.06)), (c.x + s * ux * (long / 2 + 1), c.y + s * uy * (long / 2 + 1))])
        ends.append(g.intersection(e.buffer(3, cap_style="flat")).area)
    s = 1 if ends[0] < ends[1] else -1
    return ux * s, uy * s


class _Across:
    """What lies beside a point, measured across a direction."""
    def __init__(self, shapes):
        self.shapes, self.tree = shapes, shapely.STRtree(shapes) if shapes else None

    def offsets(self, p, u, reach, turn=35):
        """[(signed distance (left positive), index)] of lines that run about parallel to u."""
        if self.tree is None:
            return []
        n = (-u[1], u[0])
        ray, out = LineString([(p.x - n[0] * reach, p.y - n[1] * reach), (p.x + n[0] * reach, p.y + n[1] * reach)]), []
        for i in self.tree.query(ray, predicate="intersects"):
            v = axis(self.shapes[i])[0]
            if abs(u[0] * v[0] + u[1] * v[1]) < math.cos(math.radians(turn)):
                continue
            c = ray.intersection(self.shapes[i]).centroid
            out.append(((c.x - p.x) * n[0] + (c.y - p.y) * n[1], int(i)))
        return sorted(out)


class Middle:
    """The centre line of a street, also in the gaps that it leaves at side streets and crosswalks."""
    def __init__(self, shapes):
        rows = [shapely.get_coordinates(shapely.segmentize(g.exterior, 2.0)) for g in shapes if g.geom_type == "Polygon" and not g.is_empty]
        self.p = np.vstack(rows) if rows else np.zeros((0, 2))

    def offset(self, q, u, reach=30.0, side=9.0):
        """Distance of the centre line to the left of q (negative: to the right), or None."""
        d = self.p - (q.x, q.y)
        a, b = d @ np.array(u), d @ np.array((-u[1], u[0]))
        ok = (np.abs(b) < side) & (np.abs(a) < reach)
        here = ok & (np.abs(a) < 2.5)
        if here.any():
            return float(np.median(b[here]))
        ends = []
        for s in (1, -1):
            m = ok & (a * s > 0)
            if not m.any():
                return None
            i = np.flatnonzero(m)[np.argmin(np.abs(a[m]))]
            ends.append((abs(float(a[i])), float(b[i])))
        (a1, b1), (a2, b2) = ends
        return None if abs(b1 - b2) > 2.5 else (b1 * a2 + b2 * a1) / (a1 + a2)


def check(markings, ways, road, solid):
    """[{"rule", "at", "code", "detail"}]. markings: [(properties, polygon)]; ways: roads of the network; solid: houses."""
    found, by = [], defaultdict(list)
    for p, g in markings:
        by[p["code"]].append((p, g))

    def hit(rule, g, code, detail=""):
        c = g.centroid
        found.append({"rule": rule, "at": [round(c.x, 1), round(c.y, 1)], "code": code, "detail": detail})

    def of(codes):
        return [x for c in codes for x in by.get(c, [])]
    lanes, yellow = of(LANE), of(CENTRE)
    # A dashed line has gaps: bridge them, so that a marking beside a gap still meets the line.
    dashes = [g for p, g in by.get("centre_dashed", [])]
    solid_y = [g for p, g in yellow if p["code"] != "centre_dashed"]
    centre = _Across([g.envelope if g.is_empty else g for g in solid_y + [_longer(g, 3.2) for g in dashes]])
    middle = Middle([g for _, g in yellow])
    centre_u = unary_union(centre.shapes) if centre.shapes else Point()
    streets = [w for w in ways if w.highway not in ("service", "footway", "path", "steps", "cycleway")]
    street_tree = shapely.STRtree([w.line for w in streets]) if streets else None

    def street_at(p, u, reach=14):
        """(way, direction of the way there) of the nearest street that runs along u; with two carriageways beside
        each other one that runs the same way is preferred."""
        best = None
        for i in (street_tree.query(p.buffer(reach)) if street_tree is not None else []):
            w = streets[i]
            d = w.line.distance(p)
            s = w.line.project(p)
            a, b = w.line.interpolate(max(0, s - 2)), w.line.interpolate(min(w.line.length, s + 2))
            n = math.hypot(b.x - a.x, b.y - a.y) or 1
            v = ((b.x - a.x) / n, (b.y - a.y) / n)
            same = u[0] * v[0] + u[1] * v[1]
            d += 6 if same < 0 and w.tags.get("oneway") == "yes" else 0
            if d < reach and abs(same) > 0.85 and (best is None or d < best[0]):
                best = (d, w, v)
        return best and best[1:]

    def other_way(p, q, u):
        """Do p and q lie on two one-way carriageways of opposite directions?"""
        sign = []
        for x in (p, q):
            i = street_tree.nearest(x) if street_tree is not None else None
            if i is None or streets[i].tags.get("oneway") != "yes":
                return False
            line = streets[i].line
            s = line.project(x)
            a, b = line.interpolate(max(0, s - 2)), line.interpolate(min(line.length, s + 2))
            sign.append((b.x - a.x) * u[0] + (b.y - a.y) * u[1] > 0)
        return sign[0] != sign[1]

    # 1, 2: lane lines and the centre line
    sides = defaultdict(set)
    for p, g in lanes:
        d = g.distance(centre_u)
        u = axis(g)[0]
        s = street_at(g.centroid, u)
        if s and s[0].tags.get("oneway") == "yes":
            continue
        u = s[1] if s else u
        o = middle.offset(g.centroid, u)
        if d < 0.6 or o is not None and abs(o) < 0.6:
            hit("lane_touches_centre", g, p["code"], f"{min(d, abs(o) if o is not None else d):.2f} m")
        if o is not None and abs(o) > 0.3:
            sides[p["group"]].add((1 if o > 0 else -1, round(g.centroid.x, 1), round(g.centroid.y, 1)))
    for group, seen in sides.items():
        for s in (1, -1):
            if len({q[0] for q in seen}) == 2 and sum(q[0] == s for q in seen) <= sum(q[0] == -s for q in seen):
                q = next(q for q in seen if q[0] == s)
                found.append({"rule": "lane_on_both_sides", "at": [q[1], q[2]], "code": "lane_dashed", "detail": group})
                break

    # crosswalks as areas
    groups = defaultdict(list)
    for p, g in by.get("crosswalk_ladder", []):
        groups[p["group"]].append(g)
    walks = {k: unary_union(v).convex_hull for k, v in groups.items()}
    walk_list = list(walks.values())
    walk_u = unary_union([w.buffer(-0.1) for w in walk_list]) if walk_list else Point()

    # 3: side of the traffic. Stop lines: their traffic goes to the crosswalk in front.
    for p, g in by.get("arrow", []):
        u = arrow_direction(g)
        s = street_at(g.centroid, u)
        one = s and s[0].tags.get("oneway") == "yes"
        o = None if one else middle.offset(g.centroid, u)
        if o is not None:
            if o < 0:  # the centre line must be to the left
                hit("wrong_side", g, "arrow", f"centre line {o:.1f} m")
        if one and u[0] * s[1][0] + u[1] * s[1][1] < 0:
            hit("against_traffic", g, "arrow", f"way {s[0].id}")
    for p, g in by.get("stop_line", []):
        (vx, vy), long, _ = axis(g)
        front = min(walk_list, key=g.distance, default=None)
        if front is None or g.distance(front) > 7:
            continue
        u = (-vy, vx)
        if (front.centroid.x - g.centroid.x) * u[0] + (front.centroid.y - g.centroid.y) * u[1] < 0:
            u = (vy, -vx)
        s = street_at(g.centroid, u)
        if s and s[0].tags.get("oneway") == "yes":
            continue
        ends = []
        for back in (3.0, 6.0, 10.0):
            q = Point(g.centroid.x - u[0] * back, g.centroid.y - u[1] * back)
            o = middle.offset(q, u, 12.0, 10.0)
            ends += [] if o is None else [o]
        if ends:
            o = min(ends, key=abs)
            over = -o + long / 2  # how far the line reaches over the centre line to the left
            if o < 0 or over > 1.0 and over < long:
                hit("wrong_side", g, "stop_line", f"{over:.1f} m over the centre line")

    # 4: crosswalks and junctions
    uses = Counter(n for w in streets for n in w.nodes) + Counter(n for w in streets for n in w.nodes[1:-1])
    place = {n: Point(p) for w in streets for n, p in zip(w.nodes, w.coords)}
    hearts = unary_union([place[n].buffer(2.5) for n, k in uses.items() if k >= 4]) if place else Point()
    for p, g in lanes:
        if g.intersection(walk_u).area > 0.15 * min(g.area, 0.4):
            hit("lane_in_crosswalk", g, p["code"])
        if g.intersects(hearts):
            hit("lane_in_junction", g, p["code"])

    ground = road.buffer(0.05)
    shapely.prepare(ground)
    # 5: widths of lanes, 6: arrows in the middle
    lines = [(p, g) for p, g in lanes + yellow]
    beside = _Across([_longer(g, 3.2) if p["code"] in ("lane_dashed", "centre_dashed") else g for p, g in lines])
    for p, g in lanes:
        u, long, _ = axis(g)
        if long < 1.5 or p["code"] == "fast_slow_divider":
            continue
        mids = [g.centroid] if long < 6 else [Point(g.centroid.x + u[0] * k, g.centroid.y + u[1] * k) for k in np.arange(-long / 2 + 2, long / 2 - 1.9, 10)]
        for m in mids:
            near = [o for o, i in beside.offsets(m, u, 9.0, 15) if lines[i][0].get("group") != p.get("group")]
            c = middle.offset(m, u)  # the centre line counts where it is interrupted, too
            near += [] if c is None or any(abs(c - o) < 1.0 for o in near) else [c]
            for side in (1, -1):
                o = min((abs(q) for q in near if q * side > 0), default=None)
                if o is None:
                    continue
                there = Point(m.x - side * o * u[1], m.y + side * o * u[0])
                if o < NARROW:
                    hit("lane_narrow", Point(m), p["code"], f"{o:.2f} m")
                elif o > WIDE and LineString([m, there]).within(ground) and not other_way(m, there, u):
                    hit("lane_wide", Point(m), p["code"], f"{o:.2f} m")
    for p, g in by.get("arrow", []):
        u = arrow_direction(g)
        m = shapely.minimum_rotated_rectangle(g).centroid
        near = [o for o, _ in beside.offsets(m, u, 5.5, 20)]
        left, right = min((o for o in near if o > 0), default=None), max((o for o in near if o <= 0), default=None)
        if left is not None and right is not None and left - right < 5.0 and abs(left + right) / 2 > 0.6:
            hit("arrow_off_centre", g, "arrow", f"{(left + right) / 2:+.2f} m")

    # 7: outside the road, under houses
    for p, g in markings:
        if p["code"] in BESIDE and p["code"] != "lettering":
            continue
        if g.area > 0 and g.difference(road).area > 0.1 * g.area:
            hit("off_the_road", g, p["code"])
        if g.area > 0 and g.intersection(solid).area > 0.1 * g.area:
            hit("under_building", g, p["code"])

    # 8, 10: one on another
    shapes, tree = [g for _, g in markings], shapely.STRtree([g for _, g in markings])
    loose = {"junction_guide", "no_stopping", "no_parking"}
    told = set()
    for i, j in zip(*tree.query(shapes, predicate="intersects")):
        if i >= j:
            continue
        (p, g), (q, h) = markings[i], markings[j]
        if p.get("group") == q.get("group") or p["code"] in loose or q["code"] in loose:
            continue
        if g.intersection(h).area < (0.3 if p["code"] == q["code"] and p["code"].startswith("parking_") else 0.02):  # rows of stalls share a line
            continue
        key = (p.get("group"), q.get("group"))
        if key in told:
            continue
        told.add(key)
        hit("duplicate" if p["code"] == q["code"] else "overlap", g.intersection(h), p["code"], q["code"])
    names = list(walks)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if (a, b) not in told and (b, a) not in told and walks[a].intersection(walks[b]).area > 0.3 * min(walks[a].area, walks[b].area):
                hit("duplicate", walks[a].intersection(walks[b]), "crosswalk_ladder", "crosswalk_ladder")

    # 9: crosswalks from kerb to kerb
    for group, bars in groups.items():
        if len(bars) < 2:
            continue
        v = max((axis(b) for b in bars), key=lambda a: a[1])[0]
        n = (-v[1], v[0])
        c = walks[group].centroid
        r = [(b.centroid.x - c.x) * n[0] + (b.centroid.y - c.y) * n[1] for b in bars]
        ray = LineString([(c.x - n[0] * 30, c.y - n[1] * 30), (c.x + n[0] * 30, c.y + n[1] * 30)]).intersection(road)
        part = min(shapely.get_parts(ray), key=lambda q: q.distance(c), default=None)
        if part is None or part.length > 32:
            continue
        # crosswalks of two carriageways follow each other in one line
        all_bars = unary_union([w.buffer(0.7) for w in walk_list if w.distance(c) < 30])
        share = max((max(r) - min(r) + 1.2), part.intersection(all_bars).length) / part.length
        if share < 0.7:
            hit("crosswalk_partial", walks[group], "crosswalk_ladder", f"{share:.0%}")
    return found


def _longer(g, more):
    """A dash made longer at both ends, as a thin bar."""
    (ux, uy), long, _ = axis(g)
    c, h = g.centroid, long / 2 + more
    return LineString([(c.x - ux * h, c.y - uy * h), (c.x + ux * h, c.y + uy * h)]).buffer(0.05)


def count(found):
    """{rule: number of places} for all rules, zeros included."""
    n = Counter(f["rule"] for f in found)
    return {r: n.get(r, 0) for r in RULES}
