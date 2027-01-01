"""Viaducts: ribbons along the OpenStreetMap bridge lines, at the heights the 1/1000 map prints on the decks.

Spot heights that lie well above the terrain belong to a deck. The map shows only what is visible from above, so a
spot belongs to the highest way (layer tag) under it. Between spots a deck bends as little as possible; where a
bridge way meets a way on the ground it comes down to the ground. Deck thickness, parapets and piers are assumed.
"""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point

LANE, SHOULDER = 3.5, 1.2
THICK, WALL_H, PIER_R = 1.6, 0.9, 0.9
CLASSES = {"motorway", "trunk", "motorway_link", "trunk_link", "primary", "secondary", "tertiary", "unclassified", "residential"}


def number(text, default):
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


def bridges(ways, box):
    return [w for w in ways if w.highway in CLASSES and w.tags.get("bridge", "no") != "no" and w.line.length > 8 and w.line.intersects(box)]


def width(w):
    lanes = number(w.tags.get("lanes"), 1 if w.highway.endswith("_link") else 2)
    return lanes * LANE + 2 * SHOULDER


def solve(chosen, ways, spots, ground, step=10.0):
    """{way id: [(x, y, z)]} every `step` metres. ground(x, y) -> terrain height; spots: [(x, y, z)]."""
    index, points, chains = {}, [], {}

    def node(key, x, y):
        if key not in index:
            index[key] = len(points)
            points.append((x, y))
        return index[key]
    for w in chosen:
        chain = []
        for n, (a, b) in enumerate(zip(w.coords, w.coords[1:])):
            chain.append(node(w.nodes[n], *a))
            count = max(1, round(math.dist(a, b) / step))
            chain += [node((w.id, n, i), a[0] + (b[0] - a[0]) * i / count, a[1] + (b[1] - a[1]) * i / count) for i in range(1, count)]
        chain.append(node(w.nodes[-1], *w.coords[-1]))
        chains[w.id] = chain
    p = np.array(points)
    floor = np.array([ground(x, y) for x, y in points])
    rows, rhs = [], []

    def add(weight, terms, value):
        row = np.zeros(len(p))
        for i, c in terms:
            row[i] += c * weight
        rows.append(row)
        rhs.append(value * weight)
    joined = {}
    for w in chosen:
        for n in (w.nodes[0], w.nodes[-1]):
            joined.setdefault(n, set()).add(w.id)
    mine = {w.id for w in chosen}
    down = {n for w in ways if w.highway and w.id not in mine and w.tags.get("bridge", "no") == "no" and w.highway not in ("footway", "path", "steps", "cycleway") for n in w.nodes}
    fixed = 0
    for n in joined:
        if n in down:
            i = index[n]
            add(5.0, [(i, 1)], floor[i])
            fixed += 1
    used = 0
    for x, y, z in spots:
        q = Point(x, y)
        near = [w for w in chosen if w.line.distance(q) <= width(w) / 2 + 1.5]
        if not near:
            continue
        w = max(near, key=lambda w: (number(w.tags.get("layer"), 1), -w.line.distance(q)))
        c = chains[w.id]
        d = np.hypot(p[c, 0] - x, p[c, 1] - y)
        add(3.0, [(c[int(np.argmin(d))], 1)], z)
        used += 1
    for w in chosen:
        c = chains[w.id]
        for i in c:  # weak: without any spot a deck lies about 6.5 m per layer above the ground
            add(0.03, [(i, 1)], floor[i] + 6.5 * max(1.0, number(w.tags.get("layer"), 1)))
        for i, j, k in zip(c, c[1:], c[2:]):
            add(6.0, [(i, 1), (j, -2), (k, 1)], 0.0)
        for i, j in zip(c, c[1:]):
            add(0.6, [(i, 1), (j, -1)], 0.0)
    ends = {}
    for w in chosen:  # bend little across the joint of two ways as well
        c = chains[w.id]
        if len(c) > 1:
            ends.setdefault(c[0], []).append(c[1])
            ends.setdefault(c[-1], []).append(c[-2])
    for i, others in ends.items():
        for a in range(len(others)):
            for b in range(a + 1, len(others)):
                u, v = p[others[a]] - p[i], p[others[b]] - p[i]
                if np.dot(u, v) < -0.8 * np.hypot(*u) * np.hypot(*v):
                    add(6.0, [(others[a], 1), (i, -2), (others[b], 1)], 0.0)
    z = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    z = np.maximum(z, floor + 0.05)
    return {w.id: np.column_stack([p[chains[w.id]], z[chains[w.id]]]) for w in chosen}, {"ways": len(chosen), "spots_used": used, "ends_on_ground": fixed}


def ribbon(path, half):
    """(vertices, quads): deck top, sides, underside and two parapets along a 3D path."""
    xy, z = path[:, :2], path[:, 2]
    t = np.gradient(xy, axis=0)
    t /= np.hypot(*t.T)[:, None] + 1e-9
    n = np.column_stack([-t[:, 1], t[:, 0]])
    section = [(half, -THICK), (half, WALL_H), (half - 0.25, WALL_H), (half - 0.25, 0.0), (-half + 0.25, 0.0), (-half + 0.25, WALL_H),
               (-half, WALL_H), (-half, -THICK), (-half * 0.6, -THICK - 0.5), (half * 0.6, -THICK - 0.5)]
    k = len(section)
    verts = [(x + a * o, y + b * o, h + up) for (x, y), (a, b), h in zip(xy, n, z) for o, up in section]
    faces, top = [], []
    for i in range(len(xy) - 1):
        for j in range(k):
            faces.append((i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j))
            top.append(j == 3)
    return np.array(verts), np.array(faces), np.array(top)


def build(ways, box, spots, ground, blocked, every=32.0):
    """{"verts", "faces", "top", "piers": [(x, y, z0, z1)]}, record. blocked: where no pier may stand (roads, houses)."""
    chosen = bridges(ways, box)
    if not chosen:
        return None, {"ways": 0}
    paths, record = solve(chosen, ways, spots, ground)
    shapely.prepare(blocked)
    shapely.prepare(box)
    verts, faces, top, piers, count, lows = [], [], [], [], 0, 0
    for w in chosen:
        path = paths[w.id]
        inside = shapely.contains_xy(box, path[:, 0], path[:, 1])
        if inside.sum() < 2:
            continue
        a, b = np.flatnonzero(inside)[[0, -1]]
        path = path[a:b + 1]
        half = width(w) / 2
        v, f, t = ribbon(path, half)
        faces.append(f + count)
        verts.append(v)
        top.append(t)
        count += len(v)
        line, at = LineString(path[:, :2]), every / 2
        while at < line.length:
            for shift in (0, 4, -4, 8, -8, 12, -12):  # a pier on a road moves along the deck, or is left out
                q = line.interpolate(min(max(at + shift, 1), line.length))
                if not blocked.intersects(q.buffer(PIER_R + 0.3)):
                    z = float(np.interp(line.project(q), np.r_[0, np.cumsum(np.hypot(*np.diff(path[:, :2], axis=0).T))], path[:, 2]))
                    g = ground(q.x, q.y)
                    if z - THICK - g > 2.5:
                        piers.append((round(q.x, 2), round(q.y, 2), round(g - 0.5, 2), round(z - THICK - 0.3, 2)))
                    break
            else:
                lows += 1
            at += every
    record["piers"], record["piers_left_out"] = len(piers), lows
    return {"verts": np.vstack(verts), "faces": np.vstack(faces), "top": np.concatenate(top), "piers": piers}, record
