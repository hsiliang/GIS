"""Overhead wires between neighbouring poles. Pole places come from maps; which poles are joined is inferred:
neighbours along the same street, 12 to 55 m apart, with no house in between. Heights and sag are assumed."""
import math

import numpy as np
import shapely
from shapely.geometry import LineString

# (sideways offset, height above the foot, sag as a share of the span)
STRANDS = ((-0.7, 9.7, 0.018), (0.0, 9.9, 0.018), (0.7, 9.7, 0.018), (0.12, 7.2, 0.022), (-0.12, 6.4, 0.028), (0.1, 6.1, 0.03))


def join(poles, lines, solid, near=14.0, low=12.0, high=55.0):
    """Index pairs of poles. poles: [(x, y)], lines: street lines, solid: building outlines."""
    points = [shapely.Point(p) for p in poles]
    tree, rows = shapely.STRtree(lines), {}
    for i, p in enumerate(points):
        k = int(tree.nearest(p))
        if lines[k].distance(p) <= near:
            s = lines[k].project(p)
            a, b = lines[k].interpolate(max(0, s - 1)), lines[k].interpolate(min(lines[k].length, s + 1))
            side = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x) > 0
            rows.setdefault((k, side), []).append((s, i))
    shapely.prepare(solid)
    out = []
    for row in rows.values():
        row.sort()
        for (_, i), (_, j) in zip(row, row[1:]):
            if low <= points[i].distance(points[j]) <= high and not solid.intersects(LineString([points[i], points[j]])):
                out.append((i, j))
    return out


def strands(poles, pairs, steps=10):
    """[[(x, y, z), ...]] one hanging curve per strand. poles: [(x, y, z of the foot)]"""
    out = []
    for i, j in pairs:
        a, b = np.array(poles[i], float), np.array(poles[j], float)
        d = math.dist(a[:2], b[:2])
        n = np.array([-(b[1] - a[1]), b[0] - a[0]]) / d
        t = np.linspace(0, 1, steps + 1)
        for off, height, sag in STRANDS:
            xy = a[:2] + np.outer(t, b[:2] - a[:2]) + n * off
            z = a[2] + t * (b[2] - a[2]) + height - 4 * sag * d * t * (1 - t)
            out.append(np.column_stack([xy, z]).round(3).tolist())
    return out
