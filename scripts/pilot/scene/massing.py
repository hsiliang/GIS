"""One building as a few plain volumes: wings of other heights, stair houses, rooftop additions, parapets, arcades.

Every volume is a polygon pushed up from z0 to z1. The ground plan of the volumes together is the outline, so
what holds for the outline (not on the road, not in the neighbour) holds for them. `why` says where a volume
comes from: map (storey areas of the 1/1000 map), photo (orthophoto), count (only the official storey count),
street (arcade seen on this street in the user's video), assumed (decoration, no evidence).
"""
import math
import random

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

PARAPET_H, PARAPET_T = 1.0, 0.15
ADDITION_H, STAIR_H = 2.6, 2.7
ARCADE_DEPTH, COLUMN = 3.0, 0.5      # depth: usual arcades are 3.0 to 3.6 m; not measured here
TANK_R, TANK_H = 0.55, 1.5


def parts_of(g, least=1.0):
    return [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area >= least]


def opened(g, d=0.4):
    """Without tongues thinner than 2 d."""
    return g.buffer(-d, join_style="mitre").buffer(d, join_style="mitre").intersection(g)


def volume(polygon, z0, z1, wall, roof, why, colour=None, under=False):
    return {"polygon": polygon, "z0": z0, "z1": z1, "wall": wall, "roof": roof, "why": why, "colour": colour, "under": under}


def no_slivers(bodies, least=6.0):
    """Join every body smaller than `least` to the one it shares most wall with, and take over its height.
    Nothing of the outline is lost, and no narrow tower is left standing where two maps disagree by a little."""
    bodies = sorted(bodies, key=lambda b: b[0].area)
    while len(bodies) > 1 and bodies[0][0].area < least:
        small = bodies.pop(0)
        near = [small[0].buffer(0.02).intersection(b[0]).area for b in bodies]
        k = near.index(max(near))
        g, z, f = bodies[k]
        if max(near) <= 0:
            return [*bodies, small]
        joined = unary_union([g, small[0]])
        whole = parts_of(joined.buffer(0.01, join_style="mitre").buffer(-0.01, join_style="mitre"), 0.0)
        bodies[k] = (whole[0] if len(whole) == 1 else joined, z, f)
        if bodies[k][0].geom_type != "Polygon":  # touches in a point only
            bodies[k:k + 1] = [(p, z, f) for p in parts_of(bodies[k][0], 0.0)]
            if min(b[0].area for b in bodies) <= small[0].area:
                return bodies
        bodies.sort(key=lambda b: b[0].area)
    return bodies


def wings(outline, areas, main, top, base):
    """Split the outline by storey areas [(polygon, storeys)]: ([(polygon, top, storeys)], [(stair house, top)])."""
    storey = (top - base) / main
    low, stairs = [], []
    for g, f in areas:
        g = unary_union(parts_of(opened(g), 5.0))
        if g.is_empty or f == main:
            continue
        if f > main and g.area < 0.3 * outline.area and f - main <= 3:
            stairs += [(p.intersection(outline), top + (f - main) * STAIR_H) for p in parts_of(g, 5.0)]
        elif f > main or g.area > 8:
            low.append((g, f))
    # The storey areas are cut from the map image, the outline was squared: grow them over the thin seams between.
    grown = [(g.buffer(0.6, join_style="mitre").intersection(outline), f) for g, f in low]
    rest = opened(outline.difference(unary_union([g for g, _ in grown]))) if grown else outline
    if grown and rest.area < 0.15 * outline.area:
        return [(outline, top, main)], stairs
    left, out = outline.difference(rest), []
    for g, f in sorted(grown, key=lambda v: -v[0].area):
        mine = left.intersection(g)
        left = left.difference(mine)
        out += [(p, base + max(3.0, f * storey) if f > 1 else base + min(3.6, storey + 0.4), f) for p in parts_of(mine, 0.0)]
    return no_slivers([(p, top, main) for p in parts_of(unary_union([rest, *parts_of(left, 0.0)]), 0.0)] + out), stairs


def front_edges(outline, streets, road, solid, reach=9.0, least=3.0):
    """Walls that face one of the given street lines with nothing built between."""
    out, c = [], list(outline.exterior.coords)
    ccw = outline.exterior.is_ccw
    for a, b in zip(c, c[1:]):
        length = math.dist(a, b)
        if length < least:
            continue
        u = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
        n = (u[1], -u[0]) if ccw else (-u[1], u[0])
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        look = LineString([(m[0] + n[0] * 0.3, m[1] + n[1] * 0.3), (m[0] + n[0] * 30, m[1] + n[1] * 30)])
        near = [s for s in streets if s.intersects(look)]
        if not near or road.distance(shapely.Point(m)) > reach:
            continue
        at = look.intersection(near[0]).centroid
        if solid.intersection(LineString([look.coords[0], (at.x, at.y)])).length > 0.3:
            continue
        s = near[0].project(at)
        p, q = near[0].interpolate(max(0, s - 3)), near[0].interpolate(min(near[0].length, s + 3))
        d = math.hypot(q.x - p.x, q.y - p.y)
        if d and abs((q.x - p.x) * u[0] + (q.y - p.y) * u[1]) / d > 0.85:
            out.append((a, b, n))
    return out


def arcade(polygon, edges, depth=ARCADE_DEPTH):
    """(open strip, [column polygons]) behind the front walls of one ground floor, or None."""
    strips, columns = [], []
    for a, b, n in edges:
        length = math.dist(a, b)
        u = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
        strips.append(Polygon([a, b, (b[0] - n[0] * depth, b[1] - n[1] * depth), (a[0] - n[0] * depth, a[1] - n[1] * depth)]))
        count = max(1, math.ceil(length / 5.5))
        for i in range(count + 1):
            t = COLUMN / 2 + (length - COLUMN) * i / count
            m = (a[0] + u[0] * t - n[0] * COLUMN / 2, a[1] + u[1] * t - n[1] * COLUMN / 2)
            h = COLUMN / 2
            columns.append(Polygon([(m[0] + u[0] * p * h + n[0] * q * h, m[1] + u[1] * p * h + n[1] * q * h) for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
    strip = unary_union(strips).intersection(polygon)
    if strip.area < 4 or opened(polygon.difference(strip)).area < 0.35 * polygon.area:
        return None
    return strip, [c for c in columns if polygon.buffer(0.05).contains(c)]


def stepped(vols, tanks, a, b, n, depth, z):
    """The same volumes with the strip of `depth` behind the wall a-b cut off at height z: a low shop front with the
    house standing back behind it. n: outward normal of the wall."""
    strip = Polygon([(p[0] + n[0] * k, p[1] + n[1] * k) for p, k in ((a, 0.5), (b, 0.5), (b, -depth), (a, -depth))])
    out = []
    for v in vols:
        if v["z1"] <= z + 0.01 or not v["polygon"].intersects(strip):
            out.append(v)
            continue
        out += [{**v, "polygon": p} for p in parts_of(v["polygon"].difference(strip), 0.05)]
        if v["z0"] < z - 0.01:
            out += [{**v, "polygon": p, "z1": z} for p in parts_of(v["polygon"].intersection(strip), 0.05)]
    return out, [t for t in tanks if t[2] <= z or not strip.buffer(TANK_R).contains(shapely.Point(t[:2]))]


def hollowed(vols, a, b, n, depth, floor, head, columns=True):
    """The same volumes with the ground floor behind the wall a-b open to the street, `depth` deep and up to the
    height `head`: arcade or recessed shop front as a video shows it, whatever the building's size or storeys."""
    strip = Polygon([(p[0] + n[0] * k, p[1] + n[1] * k) for p, k in ((a, 0.5), (b, 0.5), (b, -depth), (a, -depth))])
    out, hole, bottom = [], [], floor
    for v in vols:
        if v["z0"] >= min(head, v["z1"]) - 0.01 or v["z0"] > floor + 0.5 or not v["polygon"].intersects(strip):
            out.append(v)
            continue
        out += [{**v, "polygon": p} for p in parts_of(v["polygon"].difference(strip), 0.05)]
        mine = parts_of(v["polygon"].intersection(strip), 0.05)
        hole, bottom = hole + mine, min(bottom, v["z0"])
        if v["z1"] > head + 0.05:
            out += [{**v, "polygon": p, "z0": head, "why": "street", "under": True} for p in mine]
    out += [volume(p, bottom, floor + 0.15, "walk", "walk", "street") for p in hole]
    if columns and hole:
        found = arcade(unary_union([v["polygon"] for v in vols if v["z0"] <= floor + 0.5]), [(a, b, n)], depth)
        out += [volume(c, bottom, head, "column", "column", "street") for c in (found[1] if found else [])]
    return out


def raise_building(ident, outline, base, bottom, height, storeys, structure, areas, roof, rooftop, edges):
    """List of volumes and tanks for one building. `roof` is the record of roofs.read or None."""
    top, light = base + height, structure == "metal" or (storeys is None and height < 6)
    plain = (roof or {}).get("colour")
    sheet = (roof or {}).get("sheet")
    if light:
        return [volume(outline, bottom, top, "sheet", "sheet_roof", "map", (roof or {}).get("sheet_colour") or plain)], []
    main = storeys or max(1, round(height / 3.2))
    storey = height / main
    sure = 2.4 <= storey <= (6.0 if main == 1 else 4.6)  # otherwise the height is not that of the map's storeys
    bodies, stairs = wings(outline, areas if sure else [], main, top, base)
    out, tanks, free = [], [], None
    for g, z, f in bodies:
        why = "map"
        opening = arcade(g, edges) if edges and f >= 2 and z - base >= 5.5 and main <= 14 else None
        if opening:
            head = base + min(3.9, max(3.0, storey))
            out += [volume(p, bottom, head, "wall", "roof", why, plain) for p in parts_of(g.difference(opening[0]), 0.3)]
            out.append(volume(g, head, z, "wall", "roof", "street", plain, under=True))
            out += [volume(p, bottom, base + 0.15, "walk", "walk", "street") for p in parts_of(opening[0], 0.3)]
            out += [volume(c, bottom, head, "column", "column", "street") for c in opening[1]]
        else:
            out.append(volume(g, bottom, z, "wall", "roof", why, plain))
        if f == main and z == top and (free is None or g.area > free.area):
            free = g
    extra = None
    if free is not None and free.area > 25 and 2 <= main <= 9:
        house = unary_union([p for p, _ in stairs]) if stairs else Polygon()
        # Green, blue or red is sheet metal. Grey or white may also be a coated flat roof: then the count decides.
        if sheet and roof["where"] is not None and (sheet != "light" or rooftop):
            extra, why, colour = roof["where"].intersection(free), "photo", roof["sheet_colour"]
        elif rooftop:  # counted but not seen: a grey cover over somewhat more than half of the roof
            box = free.minimum_rotated_rectangle
            c = np.asarray(box.exterior.coords)
            k = 0 if math.dist(c[0], c[1]) > math.dist(c[1], c[2]) else 1
            a, b, d = c[k], c[k + 1], c[k + 2]
            m0, m1 = a + (b - a) * 0.55, d + (a - b) * 0.45
            extra, why, colour = Polygon([a, m0, m1, c[(k + 3) % 4]]).intersection(free), "count", [0.36, 0.37, 0.37]
        if extra is not None:
            extra = unary_union(parts_of(opened(extra.buffer(-0.25, join_style="mitre").difference(house.buffer(0.02))), 8.0))
            out += [volume(p, top, top + ADDITION_H, "sheet", "sheet_roof", why, colour) for p in parts_of(extra, 8.0)]
            extra = None if extra.is_empty else extra
    for g, z in stairs:
        out.append(volume(g, top, z, "wall_plain", "roof", "map", plain))
    for g, z, f in bodies:
        if g.area < 15 or (f == 1 and main > 1):
            continue
        ring = g.difference(g.buffer(-PARAPET_T, join_style="mitre"))
        if z == top and extra is not None:
            ring = ring.difference(extra)
        out += [volume(p, z, z + PARAPET_H, "wall_plain", "wall_plain", "assumed") for p in parts_of(ring, 0.1)]
    dice = random.Random(ident)
    places = [(g, z) for g, z in stairs if g.area >= 7] or ([(free, top)] if free is not None and extra is None and 2 <= main <= 8 and dice.random() < 0.5 else [])
    for g, z in places[:2]:
        p = g.buffer(-TANK_R - 0.3)
        if p.is_empty:
            continue
        q = p.representative_point()
        tanks.append([round(q.x, 2), round(q.y, 2), round(z, 2)])
    return out, tanks
