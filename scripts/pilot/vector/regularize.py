"""Square up building outlines, but only as far as the maps cannot tell the difference.

An edge of length L that was read from a map with pixels of 0.27 m can be turned by about 0.27/L without
contradicting the map. Only edges inside that limit are turned onto the main axis of their building; a wall
that is really oblique stays oblique. Corners are shared by neighbours and are moved once for all of them, so
rows of houses stay closed. Every change is recorded per building, and the input is left as it is.
"""
import math

import numpy as np
import shapely
from shapely.geometry import Polygon


def _angle(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


def _off(angle, axis):
    """Signed difference to the nearest of the two directions of an axis pair, radians."""
    return (angle - axis + math.pi / 4) % (math.pi / 2) - math.pi / 4


def main_axis(ring):
    c = np.asarray(ring, float)
    d = np.diff(c, axis=0)
    z = (np.hypot(*d.T) * np.exp(4j * np.arctan2(d[:, 1], d[:, 0]))).sum()
    return float(np.angle(z)) / 4


def axis_share(ring, axis=None, tol_deg=2.0):
    """Share of the outline length within tol_deg of the main axis: the scorer's measure for one ring."""
    axis = main_axis(ring) if axis is None else axis
    c = np.asarray(ring, float)
    n = [math.dist(a, b) for a, b in zip(c, c[1:])]
    on = [m for m, a, b in zip(n, c, c[1:]) if abs(math.degrees(_off(_angle(a, b), axis))) <= tol_deg]
    return sum(on) / sum(n) if sum(n) else 0.0


def _blocks(shapes):
    """Groups of buildings that share corners."""
    parent = {k: k for k in shapes}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    first = {}
    for k, p in shapes.items():
        for r in (p.exterior, *p.interiors):
            for v in r.coords[:-1]:
                j = first.setdefault(v, k)
                parent[find(k)] = find(j)
    out = {}
    for k in shapes:
        out.setdefault(find(k), []).append(k)
    return [sorted(v) for _, v in sorted(out.items())]


def _solve(points, rules, stiff):
    """Least squares: stay near the start; the two ends of each ruled edge get the same offset across the axis."""
    n = len(points)
    a, b = np.eye(2 * n), points.ravel().copy()
    for i, j, nx, ny in rules:
        for r, vr in ((2 * i, nx), (2 * i + 1, ny), (2 * j, -nx), (2 * j + 1, -ny)):
            for c, vc in ((2 * i, nx), (2 * i + 1, ny), (2 * j, -nx), (2 * j + 1, -ny)):
                a[r, c] += stiff * vr * vc
    return np.linalg.solve(a, b).reshape(n, 2)


def _rebuild(shapes, index, moved):
    """Polygons from the moved corners, and the corners of every polygon that got a fault."""
    new, bad = {}, set()
    for k, p in shapes.items():
        rings = [[tuple(moved[index[v]]) for v in r.coords] for r in (p.exterior, *p.interiors)]
        new[k] = Polygon(rings[0], rings[1:])
        if not new[k].is_valid or abs(new[k].area - p.area) > 0.1 * p.area + 1:
            bad.add(k)
    keys = [k for k in new if k not in bad]
    solid = [new[k] for k in keys]
    for i, j in shapely.STRtree(solid).query(solid, predicate="intersects").T.tolist():
        if i < j and solid[i].intersection(solid[j]).area > shapes[keys[i]].intersection(shapes[keys[j]]).area + 1e-3:
            bad |= {keys[i], keys[j]}
    return new, {index[v] for k in bad for r in (shapes[k].exterior, *shapes[k].interiors) for v in r.coords[:-1]}


def square_block(shapes, limit=0.30, pixel=0.27, widest_deg=8.0, stiff=400.0, least_share=0.55):
    """shapes: {id: Polygon} of one block. Returns ({id: Polygon}, {id: record})."""
    index, points = {}, []
    for p in shapes.values():
        for r in (p.exterior, *p.interiors):
            for v in r.coords[:-1]:
                if v not in index:
                    index[v] = len(points)
                    points.append(v)
    points = np.array(points, float)
    # Axis of each building; a building within 2 degrees of its block's axis takes the block's.
    axes = {k: main_axis(p.exterior.coords) for k, p in shapes.items()}
    z = sum(p.exterior.length * np.exp(4j * axes[k]) for k, p in shapes.items())
    whole = float(np.angle(z)) / 4
    record = {}
    for k, p in shapes.items():
        near = abs(math.degrees(_off(axes[k], whole))) <= 2.0 and len(shapes) > 1
        if near:
            axes[k] = whole
        record[k] = {"share_before": round(axis_share(p.exterior.coords), 4), "axis_from": "block" if near else "building",
                     "regular": axis_share(p.exterior.coords, None, 5.0) >= least_share}
    owners = {}
    for k, p in shapes.items():
        for r in (p.exterior, *p.interiors):
            for u, v in zip(r.coords, r.coords[1:]):
                owners.setdefault(tuple(sorted((index[u], index[v]))), []).append(k)
    rules = {}
    for (i, j), ks in owners.items():
        ks = [k for k in ks if record[k]["regular"]]
        n = math.dist(points[i], points[j])
        if not ks or n < 0.3:
            continue
        ax = axes[max(ks, key=lambda k: shapes[k].area)]
        off = _off(_angle(points[i], points[j]), ax)
        # Both ends may be wrong by one pixel; beyond that the slant is real.
        if abs(math.degrees(off)) > widest_deg or abs(math.sin(off)) * n > 2 * pixel:
            continue
        d = _angle(points[i], points[j]) - off
        rules[i, j] = (-math.sin(d), math.cos(d))
    result = dict(shapes) if not rules else None
    far = np.zeros(len(points))
    for _ in range(60 if rules else 0):
        moved = _solve(points, [(i, j, *nv) for (i, j), nv in rules.items()], stiff)
        far = np.hypot(*(moved - points).T)
        if rules and far.max() > limit:
            # Take back the rules around the corners that would move too far, the worst first.
            bad = set(np.flatnonzero(far > max(limit, 0.8 * far.max())).tolist())
        else:
            new, bad = _rebuild(shapes, index, np.round(moved, 3))
            if not bad:
                result = new
                break
        drop = [e for e in rules if bad & set(e)] or list(rules)
        for e in sorted(drop, key=lambda e: -abs(np.dot(points[e[0]] - points[e[1]], rules[e])))[:max(1, len(drop) // 3)]:
            del rules[e]
        if not rules:
            result, far = dict(shapes), np.zeros(len(points))
            break
    if result is None:
        return dict(shapes), {k: {**r, "share_after": r["share_before"], "edges_turned": 0, "largest_move_m": 0.0,
                                  "result": "unchanged_fault"} for k, r in record.items()}
    new = result
    for k, p in new.items():
        ids = [index[v] for r in (shapes[k].exterior, *shapes[k].interiors) for v in r.coords[:-1]]
        turned = sum(k in owners[e] for e in rules)
        record[k] |= {"share_after": round(axis_share(p.exterior.coords), 4), "edges_turned": turned,
                      "largest_move_m": round(float(far[ids].max()), 3),
                      "result": "squared" if turned else "unchanged_irregular" if not record[k]["regular"] else "unchanged"}
    return new, record


def square_all(shapes, **options):
    """{id: Polygon} -> ({id: Polygon}, {id: record}), block by block; a block with a fault stays as it was."""
    out, records = {}, {}
    for block in _blocks(shapes):
        new, rec = square_block({k: shapes[k] for k in block}, **options)
        out |= new
        records |= rec
    return out, records
