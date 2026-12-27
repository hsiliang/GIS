"""Utility poles: where the 1/1000 map draws them, and which open-data pole each one is.

The Taipower file says that a pole exists, its number and its kind; its coordinates are several metres off.
The 1/1000 map draws poles as a small ring with two short strokes on opposite sides, turned along the street.
That reading of the symbol was not taken from a legend but tested: such rings lie within 4 m of a Taipower
pole about eight times as often as rings moved at random (docs/05). Moving a pole off the road is not a
correction, so a pole without a drawn symbol is either kept where nothing contradicts it, or left out and listed.
"""
import math

import cv2
import numpy as np
from shapely.geometry import Point
from shapely.ops import nearest_points

RING = np.array([[c == "#" for c in r] for r in ".###. #...# #...# #...# .###.".split()])
HOLE = np.zeros((5, 5), bool)
HOLE[1:4, 1:4] = True
# The 24 pixels around the ring, in order.
AROUND = [(-1, c) for c in range(-1, 6)] + [(r, 5) for r in range(0, 6)] + [(5, c) for c in range(4, -2, -1)] + \
         [(r, -1) for r in range(4, -1, -1)]


def _runs(flags):
    """[(first, length)] of set flags on a closed circle."""
    n = len(flags)
    if all(flags):
        return [(0, n)]
    if not any(flags):
        return []
    start = flags.index(False)
    out, j = [], 0
    while j < n:
        if flags[(start + j) % n]:
            e = j
            while e + 1 < n and flags[(start + e + 1) % n]:
                e += 1
            out.append(((start + j) % n, e - j + 1))
            j = e + 1
        else:
            j += 1
    return out


def _angle(run):
    """Direction from the ring's middle to the middle of a run, degrees."""
    first, length = run
    pts = [AROUND[(first + i) % len(AROUND)] for i in range(length)]
    return math.degrees(math.atan2(2 - sum(p[0] for p in pts) / length, sum(p[1] for p in pts) / length - 2))


def find_symbols(ink):
    """[{"x", "y", "clean"}] in pixels (middle of the ring). clean: exactly the two opposite strokes; otherwise
    another line touches the ring as well, and the symbol needs a second witness."""
    k = ink.astype(np.float32)
    on = cv2.matchTemplate(k, RING.astype(np.float32), cv2.TM_CCORR)
    inside = cv2.matchTemplate(k, HOLE.astype(np.float32), cv2.TM_CCORR)
    out = []
    for y, x in np.argwhere((on > RING.sum() - 0.5) & (inside < 0.5)).tolist():
        if y < 1 or x < 1 or y + 6 > ink.shape[0] or x + 6 > ink.shape[1]:
            continue
        runs = _runs([bool(ink[y + r, x + c]) for r, c in AROUND])
        if len(runs) < 2 or len(runs) > 4:
            continue
        pair = any(abs((_angle(a) - _angle(b) + 180) % 360 - 180) > 135 and max(a[1], b[1]) <= 3
                   for i, a in enumerate(runs) for b in runs[:i])
        if pair:
            out.append({"x": x + 2.5, "y": y + 2.5, "clean": len(runs) == 2})
    return out


def common_shift(points, symbols, half=6.0, reach=8.0, cell=0.5):
    """Middle of the error of the open-data points: (dx, dy, points with a symbol in the box, the same by chance).

    The offsets fill a square of about 12 m evenly (measured, docs/05): the coordinates were made from a map code
    of about 10 m. So the test is a box, not a bell curve."""
    p, s = np.asarray(points, float).reshape(-1, 2), np.asarray(symbols, float).reshape(-1, 2)
    if not len(p) or not len(s):
        return 0.0, 0.0, 0, 0.0
    d = s[None] - p[:, None]
    span = np.arange(-reach, reach + cell / 2, cell)

    def hits(dx, dy):
        return int((np.abs(d - (dx, dy)).max(2) <= half).any(1).sum())
    count = np.array([[hits(dx, dy) for dx in span] for dy in span])
    # Many shifts are equally good; take the middle of the best ones.
    j, i = np.nonzero(count >= count.max() * 0.985)
    dx, dy = float(span[i].mean()), float(span[j].mean())
    far = [hits(dx + 40 * math.cos(t), dy + 40 * math.sin(t)) for t in np.arange(0, 2 * math.pi, math.pi / 6)]
    return dx, dy, hits(dx, dy), float(np.mean(far))


def pair(points, symbols, half):
    """One-to-one pairs inside the error box, nearest first: [(point index, symbol index, distance)]"""
    p, s = np.asarray(points, float).reshape(-1, 2), np.asarray(symbols, float).reshape(-1, 2)
    if not len(p) or not len(s):
        return []
    d = s[None] - p[:, None]
    inside, d = np.abs(d).max(2) <= half, np.hypot(d[..., 0], d[..., 1])
    out, a, b = [], set(), set()
    for i, j in zip(*np.unravel_index(np.argsort(d, axis=None), d.shape)):
        if inside[i, j] and i not in a and j not in b:
            a.add(i)
            b.add(j)
            out.append((int(i), int(j), float(d[i, j])))
    return out


def clash(p, road, solids, wall_gap):
    """"road", "building" or None."""
    if solids.distance(p) < wall_gap:
        return "building"
    return "road" if road.contains(p) else None


def beside_kerb(middle, half, road, solids, wall_gap, kerb_gap, step=0.5):
    """A place inside the error box that a pole can have: off the road, clear of walls, as near to a kerb as
    kerb_gap allows, then as near to the middle of the box as possible. None if there is none."""
    best = None
    for dy in np.arange(-half, half + step / 2, step):
        for dx in np.arange(-half, half + step / 2, step):
            q = Point(middle.x + dx, middle.y + dy)
            if clash(q, road, solids, wall_gap):
                continue
            off = road.boundary.distance(q)
            rank = (round(max(0.0, abs(off - kerb_gap) - 0.35), 1), math.hypot(dx, dy))
            if best is None or rank < best[0]:
                best = (rank, q)
    return best and best[1]


def resolve(points, symbols, road, solids, half=6.0, shift=None, wall_gap=0.3, kerb_gap=0.3, nudge=1.2, verge=2.5):
    """Decide the place of every open-data pole. Returns ([record per point], [indexes of unused symbols]).

    symbols: [(x, y, clean)]. `road` is the paved area from wall to wall; poles really stand in its outer strip,
    in front of the houses, where no kerb is drawn. So a drawn pole within `verge` metres of the edge is right as
    it is, and it is the road generator that must keep the driving lanes clear of it.
    record: {"at": Point or None, "decision", "confidence", "was": clash of the raw coordinate, "moved_m",
    "depth_m": how far inside the paved area}. Decisions:
      map_symbol          the drawn pole, off the paved area
      map_symbol_verge    the drawn pole, in the outer strip of the paved area
      map_symbol_nudged   drawn up to `nudge` metres inside a wall; set just outside it
      map_symbol_deep     drawn farther inside the road or a building: left out, a person must look
      beside_kerb         no symbol; the best free place in the error box
      left_out            no symbol and no free place in the error box
    """
    shift = shift or common_shift(points, [s[:2] for s in symbols], half)[:2]
    middle = [Point(x + shift[0], y + shift[1]) for x, y in points]
    found = {i: j for i, j, _ in pair([(m.x, m.y) for m in middle], [s[:2] for s in symbols], half + 0.5)}
    out = []
    for i, ((x, y), m) in enumerate(zip(points, middle)):
        rec, depth = {"was": clash(Point(x, y), road, solids, wall_gap)}, 0.0
        if i in found:
            sx, sy, clean = symbols[found[i]]
            q, word = Point(sx, sy), "measured" if clean else "inferred"
            if solids.distance(q) < 0.05:
                edge = solids.boundary.interpolate(solids.boundary.project(q)) if solids.boundary.geom_type == "LineString" \
                    else nearest_points(solids.boundary, q)[0]
                far = math.dist((edge.x, edge.y), (q.x, q.y))
                step = 0.2 / far if solids.contains(q) and far > 1e-6 else 0
                q2 = Point(edge.x + (edge.x - q.x) * step, edge.y + (edge.y - q.y) * step)
                if far <= nudge and not solids.contains(q2):
                    q, rec["decision"], word = q2, "map_symbol_nudged", "inferred"
                else:
                    q, rec["decision"], word = None, "map_symbol_deep", "low"
            if q is not None and road.contains(q):
                depth = road.boundary.distance(q)
                if depth > verge:
                    q, rec["decision"], word = None, "map_symbol_deep", "low"
                else:
                    rec.setdefault("decision", "map_symbol_verge")
            rec.setdefault("decision", "map_symbol")
        else:
            q, word = beside_kerb(m, half, road, solids, wall_gap, kerb_gap), "low"
            rec["decision"] = "beside_kerb" if q else "left_out"
        rec |= {"at": q, "confidence": word, "depth_m": round(depth, 2),
                "moved_m": None if q is None else round(math.dist((x, y), (q.x, q.y)), 2)}
        out.append(rec)
    return out, sorted(set(range(len(symbols))) - set(found.values()))
