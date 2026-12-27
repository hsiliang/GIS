"""Is there really a way through? Asked of the 1/1000 survey map, which neither made the road surface topology
(electronic map) nor the reference network (OSM). Used to judge gaps and failed links without going in a circle:
OSM says where to look, the survey map decides.
"""
import heapq
import math

import cv2
import numpy as np
from shapely.geometry import LineString

STEPS = [(dr, dc, math.hypot(dr, dc)) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]


def cheapest(cost, start, goal):
    """Dijkstra on a small grid; cost per pixel, inf = closed. Returns the pixels of the path or None."""
    h, w = cost.shape
    best = np.full((h, w), np.inf)
    before = {}
    best[start] = 0
    heap = [(0.0, start)]
    while heap:
        d, (r, c) = heapq.heappop(heap)
        if (r, c) == goal:
            path = [goal]
            while path[-1] != start:
                path.append(before[path[-1]])
            return path[::-1]
        if d > best[r, c]:
            continue
        for dr, dc, n in STEPS:
            y, x = r + dr, c + dc
            if 0 <= y < h and 0 <= x < w and cost[y, x] < np.inf:
                e = d + n * cost[y, x]
                if e < best[y, x]:
                    best[y, x], before[y, x] = e, (r, c)
                    heapq.heappush(heap, (e, (y, x)))
    return None


def way_through(a, b, ink, solid, raster, corridor=8.0, clear=0.45, line_cost=40.0):
    """Best way from a to b (shapely points, metres) inside a corridor.

    ink: line work of the survey map; solid: mask of buildings (closed). Pixels nearer than `clear` metres to a
    building are closed as well. Crossing a drawn line is possible but expensive, since lettering, kerbs and
    walls look alike. Returns {"open": bool, "lines_crossed", "detour"} or {"open": False, "why"}.
    """
    line = LineString([a, b])
    if line.length < 0.5:
        return {"open": True, "lines_crossed": 0, "detour": 1.0}
    px = raster.metres_per_pixel
    x, y = raster.to_pixels(*np.array([a.coords[0][:2], b.coords[0][:2]]).T)
    pad = int(corridor / px) + 3
    c0, r0 = int(min(x)) - pad, int(min(y)) - pad
    c1, r1 = int(max(x)) + pad + 1, int(max(y)) + pad + 1
    if c0 < 0 or r0 < 0 or r1 > ink.shape[0] or c1 > ink.shape[1]:
        return {"open": False, "why": "outside_the_map"}
    cut = slice(r0, r1), slice(c0, c1)
    p, q = (int(y[0]) - r0, int(x[0]) - c0), (int(y[1]) - r0, int(x[1]) - c0)
    away = cv2.distanceTransform((~solid[cut]).astype(np.uint8), cv2.DIST_L2, 5) * px
    cost = np.where(ink[cut], line_cost, 1.0)
    lane = np.zeros(cost.shape, np.uint8)
    cv2.line(lane, p[::-1], q[::-1], 1, 1)
    far = cv2.distanceTransform(1 - lane, cv2.DIST_L2, 5) * px
    cost[(away < clear) | (far > corridor)] = np.inf
    ends = []
    for r, c in (p, q):  # an end that lies in a wall may start from the nearest free pixel close by
        rr, cc = np.nonzero(np.isfinite(cost))
        if not len(rr):
            return {"open": False, "why": "built_over"}
        d = np.hypot(rr - r, cc - c)
        k = int(np.argmin(d))
        if d[k] * px > 4:
            return {"open": False, "why": "built_over"}
        ends.append((int(rr[k]), int(cc[k])))
    path = cheapest(cost, *ends)
    if path is None:
        return {"open": False, "why": "built_over"}
    on = [bool(ink[cut][r, c]) for r, c in path]
    crossed = sum(1 for i, v in enumerate(on) if v and (i == 0 or not on[i - 1]))
    length = sum(math.dist(s, t) for s, t in zip(path, path[1:])) * px
    return {"open": True, "lines_crossed": crossed, "detour": round(length / line.length, 2)}


def judge(record):
    """One word for a passage: open, line_across (a gate, kerb or wall is drawn) or closed."""
    if not record["open"]:
        return "closed"
    return "open" if record["lines_crossed"] == 0 else "line_across"
