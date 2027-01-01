"""Lane lines read from orthophotos, dash by dash.

A dashed line has 4 m of paint every 10 m (articles 181, 182). One dash is only 10 cm wide and hardly shows at 27 cm a
pixel, but a bright streak of the right length with others 10 m before and behind it is no accident. So: find
streaks along the street, join those that keep the 10 m beat, and keep chains of at least three. Each dash stays where
it was seen; dashes hidden by a vehicle or shade between two seen ones are filled in and counted separately.
"""
import math

import cv2
import numpy as np
import shapely

DASH, PERIOD = 4.0, 10.0
STEP, ACROSS = 0.25, 0.10


def straight_view(raster, line, half):
    """Grey picture along the line (STEP m a column, ACROSS m a row; row 0 is `half` to the left)."""
    s = np.arange(0, line.length, STEP)
    at = lambda q: shapely.get_coordinates(shapely.line_interpolate_point(line, np.clip(q, 0, line.length)))  # noqa: E731
    d = at(s + 3) - at(s - 3)
    d /= np.hypot(*d.T)[:, None] + 1e-9
    off = np.arange(half, -half, -ACROSS)[:, None]
    p = at(s)
    x, y = p[:, 0] - d[:, 1] * off, p[:, 1] + d[:, 0] * off
    u, v = raster.to_pixels(x, y)
    img = cv2.remap(raster.array.astype(np.float32), np.float32(u - 0.5), np.float32(v - 0.5), cv2.INTER_LINEAR)
    return img, p, d


def streaks(grey, least=0.9):
    """[(along m, row, strength)] of bright marks DASH long; strength in units of the noise nearby."""
    k = round(DASH / STEP)
    wide = lambda m: cv2.boxFilter(grey, -1, (1, m), borderType=cv2.BORDER_REPLICATE)  # noqa: E731
    centre = wide(3)
    gap = round(0.55 / ACROSS)
    shift = lambda a, n: np.roll(a, n, 0)  # noqa: E731
    ridge = centre - np.maximum(shift(centre, gap), shift(centre, -gap))  # brighter than both sides
    on = cv2.blur(ridge, (k, 1), borderType=cv2.BORDER_REPLICATE)
    ends = np.minimum(np.roll(cv2.blur(ridge, (8, 1)), -(k // 2 + 6), 1), np.roll(cv2.blur(ridge, (8, 1)), k // 2 + 6, 1))
    score = on - np.maximum(ends, 0)
    level = cv2.blur(np.abs(ridge), (161, 31)) + 0.6
    score = score / level
    peak = cv2.dilate(score, np.ones((9, k), np.uint8))
    rows, cols = np.nonzero((score >= peak - 1e-6) & (score > least))
    edge = gap + 2
    return [(c * STEP, r, float(score[r, c])) for r, c in zip(rows, cols) if edge < r < grey.shape[0] - edge and k / 2 < c < grey.shape[1] - k / 2]


def chains(marks, shortest=3, beat=0.9, drift=0.35, holes=2):
    """Groups of marks that keep the beat: [[(along, row, strength)]], strongest first, each mark used once."""
    marks = sorted(marks)
    a = np.array(marks).reshape(-1, 3)
    best, prev = a[:, 2].copy(), np.full(len(a), -1)
    for j in range(len(a)):
        for i in range(j - 1, -1, -1):
            d = a[j, 0] - a[i, 0]
            if d > PERIOD * (holes + 1) + 1.5:
                break
            n = round(d / PERIOD)
            if n < 1 or abs(d - n * PERIOD) > beat or abs(a[j, 1] - a[i, 1]) * ACROSS > drift * n:
                continue
            value = best[i] + a[j, 2] - 2.0 * (n - 1) - abs(d - n * PERIOD)
            if value > best[j]:
                best[j], prev[j] = value, i
    used, out = set(), []
    for j in np.argsort(-best):
        chain, i = [], int(j)
        while i >= 0 and i not in used:
            chain.append(i)
            i = int(prev[i])
        if len(chain) >= shortest:
            used.update(chain)
            out.append([marks[i] for i in reversed(chain)])
    return out


def dashes(line, rasters, half):
    """Dashed white lines along a way: [{"middles": [(x, y)], "directions", "seen": [bool], "flight"}]."""
    found = []
    for name, raster in rasters.items():
        grey, place, ahead = straight_view(raster, line, half)
        if grey.shape[1] < 30 / STEP:
            continue
        for chain in chains(streaks(grey)):
            at, rows, seen = [chain[0][0]], [chain[0][1]], [True]
            for s, r, _ in chain[1:]:
                n = round((s - at[-1]) / PERIOD)
                s0, r0 = at[-1], rows[-1]
                for m in range(1, n):
                    at.append(s0 + (s - s0) * m / n)
                    rows.append(r0 + (r - r0) * m / n)
                    seen.append(False)
                at.append(s)
                rows.append(r)
                seen.append(True)
            col = np.clip(np.round(np.array(at) / STEP).astype(int), 0, len(place) - 1)
            off = half - np.array(rows) * ACROSS
            d = ahead[col]
            mid = place[col] + np.column_stack([-d[:, 1], d[:, 0]]) * off[:, None]
            # direction of the line itself, from its neighbours
            way = np.gradient(mid, axis=0)
            way /= np.hypot(*way.T)[:, None]
            found.append({"middles": mid, "directions": way, "offsets": off, "seen": seen, "flight": name, "strength": sum(c[2] for c in chain)})
    found.sort(key=lambda f: -f["strength"])
    keep = []
    for f in found:  # the same line seen in another flight, or from the next way
        g = shapely.LineString(f["middles"])
        if all(g.distance(shapely.LineString(k["middles"])) > 1.2 or _beside(f, k) for k in keep):
            keep.append(f)
    return keep


def _beside(f, k):
    line = shapely.LineString(k["middles"])
    return float(np.median(shapely.distance(shapely.points(f["middles"]), line))) > 1.5


def draw(chain, width=0.1):
    out = []
    for (x, y), (ux, uy) in zip(chain["middles"], chain["directions"]):
        out.append(shapely.Polygon([(x + s * ux * DASH / 2 - t * uy * width / 2, y + s * uy * DASH / 2 + t * ux * width / 2)
                                    for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
    return out


def turned(a, b):
    """Angle between two directions, degrees, 0..90."""
    return math.degrees(math.acos(min(1.0, abs(float(a[0] * b[0] + a[1] * b[1])))))
