"""Where lamps, signs, pedestrian signals and bus stops stand. Pure geometry, no heights.

Every thing has "seen": photo (read from a video, `local/street_things.json`), map (open data has it at this place)
or rule (open data says that the street is one-way, lit, named ...; the place follows from the sign rules).
"""
import math

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import Point

from . import roads

MAIN = ("primary", "secondary", "tertiary")
EVERY = 30.0        # m between lamps of one side; the walk video shows 19 to 32 m
CLEAR = 0.6         # m from the kerb to the post (sign rules article 18: 0.5 to 2 m)


def beside(line, s, side, road, solid, clear=CLEAR, reach=22.0):
    """(x, y) just off the road at distance s, on the side -1 (right) or +1 (left); None at mouths and houses."""
    sec = roads.section(line, s, road, reach, 5)
    if sec is None:
        return None
    o = sec[1] + clear if side > 0 else sec[0] - clear
    if abs(o) > reach - 1:
        return None
    p, (ux, uy) = line.interpolate(s), roads._direction(line, s)
    at = Point(p.x - uy * o, p.y + ux * o)
    if solid.intersects(at.buffer(0.3)) or road.intersects(at.buffer(0.25)):
        return None
    return at.x, at.y


def clear_spot(at, road, solid, most=2.5):
    """The nearest place off the road and out of houses; None beyond `most` metres. Feet read in a video are good to about 0.5 m."""
    spots = [Point(at), *(Point(at[0] + r * math.cos(a), at[1] + r * math.sin(a)) for r in np.arange(0.2, most, 0.2) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False))]
    q = next((q for q in spots if not road.intersects(q.buffer(0.1)) and not solid.intersects(q.buffer(0.1))), None)
    return None if q is None else (q.x, q.y)


def settled(rows, road, solid):
    """Rows that were read from a video, moved to a clear spot; those without one are left out."""
    return [{**r, "at": at} for r in rows if (at := clear_spot(r["at"], road, solid))]


def far_from(at, others, least):
    return all(math.dist(at, o) >= least for o in others)


def lamps(ways, road, solid, seen, keep_out, every=EVERY):
    """Lamp posts on both sides of main streets, in turn. seen: posts read from a video; keep_out: their zone."""
    out = [{"at": tuple(p["at"]), "over": tuple(p["over"]), "seen": "photo"} for p in seen]
    for w in ways:
        if w.highway not in MAIN or w.line.length < 20:
            continue
        sides = (-1,) if w.tags.get("oneway") == "yes" else (-1, 1)
        for side in sides:
            s = every * (0.25 if side < 0 else 0.75)
            while s < w.line.length - 3:
                at = beside(w.line, s, side, road, solid)
                if at and not keep_out.contains(Point(at)) and far_from(at, [o["at"] for o in out], every * 0.45):
                    ux, uy = roads._direction(w.line, s)
                    out.append({"at": at, "over": (uy * side, -ux * side), "seen": "rule"})
                    s += every
                else:
                    s += 3
    return out


def lamps_on_poles(poles, posts, road, every=26.0):
    """In lanes the lamp hangs on a power pole. Which poles carry one is not known: every 26 m one is taken."""
    out, near = [], [p["at"] for p in posts]
    for x, y in sorted(poles):
        if not far_from((x, y), near, 20) or not far_from((x, y), [o["at"] for o in out], every):
            continue
        q = shapely.ops.nearest_points(road, Point(x, y))[0]
        inside = [(math.cos(a), math.sin(a)) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
        # towards the middle of the lane: the direction that stays on the road longest
        length = [next((r for r in np.arange(1, 12, 0.5) if not road.contains(Point(q.x + c * r, q.y + s * r))), 12) for c, s in inside]
        cut = [min(n, 2.5) + min(length[(i + 8) % 16], 0.5) for i, n in enumerate(length)]
        best = [i for i, c in enumerate(cut) if c == max(cut)]
        if max(length) < 2:
            continue
        v = np.sum([inside[i] for i in best], axis=0)
        n = math.hypot(*v)
        v = v / n if n > 0.3 else inside[best[0]]
        out.append({"at": (x, y), "over": (float(v[0]), float(v[1])), "seen": "rule"})
    return out


def crosswalk_ends(bars, road, solid, most=6.0):
    """Both ends of a crosswalk, off the road: [(x, y), towards the other end]. bars: its white polygons."""
    bar = max(bars, key=lambda g: g.area)
    c = shapely.get_coordinates(bar.minimum_rotated_rectangle)[:4]
    a, b = c[1] - c[0], c[2] - c[1]
    u = min((a, b), key=lambda v: math.hypot(*v))
    u = u / math.hypot(*u)
    xy = shapely.get_coordinates(shapely.union_all(bars))
    t, mid = xy @ u, xy.mean(0)
    v = np.array([-u[1], u[0]])
    out = []
    for sign in (1, -1):
        far = (t.max() - mid @ u) if sign > 0 else (mid @ u - t.min())
        for side in (2.3, -2.3, 3.2, -3.2):  # beside the walkers, not before them
            found = None
            for extra in np.arange(0.3, most, 0.25):
                p = mid + u * sign * (far + extra) + v * side
                if not road.intersects(Point(p).buffer(0.3)):
                    found = None if solid.intersects(Point(p).buffer(0.25)) else p
                    break
            if found is not None:
                out.append((tuple(map(float, found)), (float(-u[0] * sign), float(-u[1] * sign))))
                break
    return out


def one_way_signs(ways, road, solid):
    """One-way plate where a one-way street starts, no-entry disc at its end for those who come the wrong way."""
    out = []
    for w in ways:
        if w.tags.get("oneway") != "yes" or w.highway in ("primary", "trunk", "motorway") or w.highway.endswith("_link") or w.line.length < 25:
            continue
        for near_end, face, code in ((False, 1, "one_way"), (True, -1, "no_entry")):
            for d in range(4, 16, 2):
                s = w.line.length - d if near_end else d
                at = beside(w.line, s, -face, road, solid)
                if at:
                    ux, uy = roads._direction(w.line, s)
                    out.append({"at": at, "towards": (-ux * face, -uy * face), "plates": [code], "seen": "rule"})
                    break
    return out


def speed_signs(ways, road, solid):
    out = []
    for w in ways:
        v = w.tags.get("maxspeed", "")
        if not v.isdigit() or w.highway not in (*MAIN, "residential") or w.line.length < 60:
            continue
        for d in range(20, 50, 4):
            at = beside(w.line, d, -1, road, solid)
            if at and far_from(at, [o["at"] for o in out], 60):
                ux, uy = roads._direction(w.line, d)
                out.append({"at": at, "towards": (-ux, -uy), "plates": [f"limit:{v}"], "seen": "rule"})
                break
    return out


def name_plates(ways, road, solid, least=18.0):
    """Name of a side street at its mouth, where it meets a street of a higher class."""
    rank = {k: i for i, k in enumerate(("primary", "secondary", "tertiary", "residential", "unclassified", "service"))}
    at_node = {}
    for w in ways:
        for n in set(w.nodes):
            at_node.setdefault(n, []).append(w)
    out = []
    for w in ways:
        name = w.tags.get("name")
        if not name or w.line.length < 15 or w.highway not in rank:
            continue
        for n, start in ((w.nodes[0], True), (w.nodes[-1], False)):
            over = [x for x in at_node[n] if x.tags.get("name") not in (None, name) and rank.get(x.highway, 9) < rank[w.highway]]
            if not over:
                continue
            for d in range(4, 20, 2):
                s = min(d, w.line.length) if start else max(0.0, w.line.length - d)
                at = beside(w.line, s, 1 if start else -1, road, solid)
                if at and far_from(at, [o["at"] for o in out], least):
                    ux, uy = roads._direction(w.line, s)
                    k = -1 if start else 1
                    out.append({"at": at, "towards": (ux * k, uy * k), "plates": [f"name:{name}"], "seen": "rule"})
                    break
    return out


def bus_stops(points, road, solid, ways, most=6.0):
    """points: [(x, y)] of open data, moved to the nearest place off the road."""
    out = []
    for x, y in points:
        p = Point(x, y)
        if not far_from((x, y), [o["at"] for o in out], 8):
            continue
        spots = [p, *(Point(x + r * math.cos(a), y + r * math.sin(a)) for r in np.arange(0.5, most, 0.5) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False))]
        q = next((q for q in spots if not road.intersects(q.buffer(0.4)) and not solid.intersects(q.buffer(0.3)) and q.distance(road) < 3), None)
        if q is None:
            continue
        line = min((w.line for w in ways), key=lambda g: g.distance(q))
        ux, uy = roads._direction(line, line.project(q))
        out.append({"at": (q.x, q.y), "towards": (-ux, -uy), "plates": ["bus"], "seen": "map"})
    return out


def apart(things, others, least=1.2):
    """Leaves out things that would stand in a post that is already there."""
    out, taken = [], [tuple(o) for o in others]
    for t in things:
        if far_from(t["at"], taken, least):
            taken.append(tuple(t["at"]))
            out.append(t)
    return out


def middles(nodes, near=22.0):
    """Junctions from the signal nodes of a map: nodes that lie close together are one."""
    groups = []
    for p in nodes:
        mine = [g for g in groups if min(math.dist(p, q) for q in g) < near]
        groups = [g for g in groups if g not in mine] + [[tuple(p), *[q for g in mine for q in g]]]
    return [tuple(np.mean(g, axis=0)) for g in groups]


def mast(at, towards, arm, side):
    """A signal pole that was seen, in the form of signals.place. side: +1 if the arm reaches to the left of a driver who faces the lamps."""
    (x, y), (tx, ty) = at, towards
    n = math.hypot(tx, ty)
    tx, ty = tx / n, ty / n
    lx, ly = ty * side, -tx * side  # the driver looks along -towards; his left is (ty, -tx)
    end = (x + lx * arm, y + ly * arm)
    axis = int(round(math.degrees(math.atan2(-ty, -tx)) / 90)) % 2
    return {"at": (x, y), "arm": end, "face": "seen", "group": axis,
            "heads": [{"at": (x + lx * (arm - 0.7), y + ly * (arm - 0.7)), "towards": (tx, ty), "code": "vehicle_3h", "bottom": 5.2}]}
