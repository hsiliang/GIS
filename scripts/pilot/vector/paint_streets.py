"""Markings of whole streets, read by eye in straightened photo strips and written down in street coordinates.

A street is a line; a place on it is (s, o): metres along the line, metres to the left of it. Reading a street in
these coordinates keeps lane lines parallel and makes the direction of the traffic follow from the side of the centre
line (Taiwan drives on the right), so an arrow cannot point against its lane. The readings are private
(local/paint_seen.json, key "streets"); this module only knows how to draw them.

One mark is one text, a letter and numbers:
  C c L n F G  s o s o ...        centre double, centre dashed, lane dashed, no lane change, fast/slow, guide line
  X  s left right length [skew]   crosswalk over this street (skew: metres along per metre to the left)
  Z  s1 s2 o length               crosswalk over a side street, its bars lie across this street
  S  s o1 o2                      stop line
  B  front back o1 o2             waiting area for scooters; T s1 s2 o1 o2 box for the two-stage turn
  A  kind tip o                   arrow
  Y  s1 s2 o1 o2                  yellow box;  U s1 s2 o  bus bay, o = its line on the side of the lanes
  W  text s1 s2 o                 yellow words or figures;  P s1 s2 o  row of car stalls
"""
import math

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from ..common import standards
from . import markings, paint_shapes

LINES = {"C": "centre_double_solid", "c": "centre_dashed", "L": "lane_dashed", "n": "no_lane_change", "F": "fast_slow_divider", "G": "junction_guide"}
SNAP = 0.5           # a line read by eye may be moved this far to the ridge in the photo
DASH, PERIOD = 4.0, 10.0


class Street:
    def __init__(self, record):
        self.line, self.oneway = LineString(record["line"]), bool(record["oneway"])
        self.marks = [parse(m) for m in record["marks"]]
        self.centre = sorted((s, o) for m in self.marks if m[0] in "Cc" for s, o in m[1])
        s = [v for m in self.marks for v in _stations(m)]
        self.span = (max(0.0, min(s) - 2), min(self.line.length, max(s) + 2))

    def at(self, s, o):
        """Map coordinates; the direction is taken over 8 m, as in the strips that were read."""
        s, o = np.broadcast_arrays(np.atleast_1d(np.asarray(s, float)), np.asarray(o, float))
        go = lambda q: shapely.get_coordinates(shapely.line_interpolate_point(self.line, np.clip(q, 0, self.line.length)))  # noqa: E731
        d = go(s + 4) - go(s - 4)
        d /= np.hypot(*d.T)[:, None] + 1e-9
        return go(s) + np.column_stack([-d[:, 1], d[:, 0]]) * o[:, None]

    def middle(self, s):
        """Offset of the centre line at s; None on a one-way street."""
        if self.oneway or not self.centre:
            return None
        return float(np.interp(s, *zip(*self.centre)))

    def heading(self, s, o):
        """+1 if the traffic at (s, o) runs along the line, -1 against it."""
        m = self.middle(s)
        return 1 if m is None or o < m else -1

    def towards(self, s, o, sign=None):
        a, b = self.at([s - 1, s + 1], o)
        u = (b - a) / np.hypot(*(b - a)) * (sign or self.heading(s, o))
        return float(u[0]), float(u[1])

    def half(self, s, o1, o2):
        """The two ends of something across the lanes of one direction, cut at the centre line."""
        m = self.middle(s)
        if m is None:
            return o1, o2
        return (min(o1, m), min(o2, m)) if (o1 + o2) / 2 < m else (max(o1, m), max(o2, m))

    def corridor(self, half=7.0):
        return shapely.ops.substring(self.line, *self.span).buffer(half, cap_style="flat")

    def quad(self, s1, s2, o1, o2):
        """Corners: front right, front left, back left, back right for traffic that runs towards s1."""
        return [tuple(p) for p in self.at([s1, s1, s2, s2], [o1, o2, o2, o1])]


def parse(text):
    w = text.split()
    k, rest = w[0], w[1:]
    if k in LINES:
        v = list(map(float, rest))
        if len(v) < 4 or len(v) % 2 or any(b <= a for a, b in zip(v[::2], v[2::2])) and k != "G":
            raise ValueError(f"line must run forward: {text}")
        return k, list(zip(v[::2], v[1::2]))
    need = {"X": (4, 5), "Z": (4,), "S": (3,), "B": (4,), "T": (4,), "Y": (4,), "U": (3,), "P": (3,), "A": (3,), "W": (4,)}[k]
    if len(rest) not in need:
        raise ValueError(f"wrong number of values: {text}")
    return (k, rest[0], *map(float, rest[1:])) if k in "AW" else (k, *map(float, rest))


def _stations(m):
    if m[0] in LINES:
        return [s for s, _ in m[1]]
    return list(m[1:3]) if m[0] in "ZBTYUP" else [m[2]] if m[0] == "A" else list(m[2:4]) if m[0] == "W" else [m[1]]


# --- fitting to the photo ------------------------------------------------------------------------

def strip(street, sheet, a, b, across=0.05, half=1.2, step=0.25, path=None):
    """Paint index along a path (s -> o): rows = s, columns = distance to the left of the path."""
    index, raster = sheet
    s = np.arange(a, b, step)
    off = np.arange(-half, half + across / 2, across)
    base = np.interp(s, *zip(*path))
    xy = [street.at(s, base + o) for o in off]
    u, v = raster.to_pixels(np.column_stack([p[:, 0] for p in xy]), np.column_stack([p[:, 1] for p in xy]))
    return cv2.remap(index, np.float32(u - 0.5), np.float32(v - 0.5), cv2.INTER_LINEAR, borderValue=0), s, off


def snapped(street, path, sheet, window=24.0):
    """The path moved sideways onto the ridge of paint, smoothly and by at most SNAP."""
    a, b = path[0][0], path[-1][0]
    if sheet is None or b - a < 8:
        return path
    img, s, off = strip(street, sheet, a, b, path=path)
    k = int(window / 0.25) | 1
    soft = cv2.blur(cv2.GaussianBlur(img, (0, 0), 2, sigmaY=0.01), (1, min(k, 2 * len(s) + 1)), borderType=cv2.BORDER_REPLICATE)
    soft = soft - 0.25 * (off / SNAP) ** 2
    near = np.abs(off) <= SNAP + 1e-6
    best = off[near][np.argmax(soft[:, near], 1)]
    best = np.where(soft[:, near].max(1) > 0.12, best, np.nan)
    if np.isnan(best).all():
        return path
    ok = ~np.isnan(best)
    best = np.interp(s, s[ok], best[ok])
    pad = np.pad(best, 40, mode="edge")
    best = np.convolve(pad, np.hanning(81) / np.hanning(81).sum(), "same")[40:-40]
    every = np.unique(np.r_[np.arange(0, len(s), 16), len(s) - 1])
    o = np.interp(s, *zip(*path)) + best
    return [(float(s[i]), float(o[i])) for i in every]


def dash_places(along, step=0.25, stiff=0.35):
    """[(start, strength)] of 4 m dashes with the legal beat of 10 m that fit a brightness profile best."""
    n, d = len(along), int(DASH / step)
    if n <= d:
        return []
    c = np.r_[0, np.cumsum(along)]
    mean = lambda i, j: (c[np.clip(j, 0, n)] - c[np.clip(i, 0, n)]) / np.maximum(np.clip(j, 0, n) - np.clip(i, 0, n), 1)  # noqa: E731
    i = np.arange(n - d + 1)
    score = mean(i, i + d) - 0.5 * (mean(i - 8, i - 2) + mean(i + d + 2, i + d + 8))
    beats = np.arange(round((PERIOD - 0.75) / step), round((PERIOD + 0.75) / step) + 1)
    best, back = score.copy(), np.full(len(i), -1)
    first = round(PERIOD / step)
    for q in range(len(i)):
        p = q - beats
        ok = p >= 0
        if ok.any():
            v = best[p[ok]] - stiff * ((beats[ok] * step - PERIOD) ** 2)
            m = int(np.argmax(v))
            if q >= first or v[m] > 0:
                best[q], back[q] = score[q] + v[m], p[ok][m]
    q = len(i) - 1 - int(np.argmax(best[::-1][:first]))
    out = []
    while q >= 0:
        out.append((q * step, float(score[q])))
        q = back[q]
    return out[::-1]


def _piece(street, path, a, b):
    s = np.unique(np.r_[a, [q for q, _ in path if a < q < b], np.arange(a, b, 2.0), b])
    return LineString(street.at(s, np.interp(s, *zip(*path))))


# --- drawing -------------------------------------------------------------------------------------

def draw(street, white=None, yellow=None, rules=None):
    """[(code, [polygons], seen, colour or None, method)] of one street. white, yellow: (paint index, raster)."""
    rules = rules or standards.load("road_markings")
    out, stops = [], []

    def put(code, polygons, seen="photo", colour=None, method="street_strip_read_by_eye"):
        polygons = [p for p in polygons if p is not None and not p.is_empty]
        if polygons:
            out.append((code, polygons, seen, colour, method))
            if code not in ("junction_guide", "lane_dashed", "no_lane_change", "fast_slow_divider", "centre_double_solid", "centre_dashed"):
                stops.append(unary_union(polygons).convex_hull)
    size = lambda c, k: paint_shapes.size(c, k, rules)  # noqa: E731
    for m in street.marks:
        k = m[0]
        if k == "X":
            _, s, left, right, length, *skew = m
            skew = skew[0] if skew else 0.0
            mid, mo = s + skew * (left + right) / 2, (left + right) / 2
            p = street.at(mid, mo)[0]
            put("crosswalk_ladder", markings.draw_crosswalk(p, street.towards(mid, mo, 1), left - right, max(2.0, length), None, rules, skew))
        elif k == "Z":
            _, a, b, o, length = m
            p, u = street.at((a + b) / 2, o)[0], street.towards((a + b) / 2, o, 1)
            put("crosswalk_ladder", markings.draw_crosswalk(p, (-u[1], u[0]), b - a, max(2.0, length), None, rules))
        elif k == "S":
            put("stop_line", [LineString(street.at([m[1], m[1]], list(street.half(*m[1:])))).buffer(size("stop_line", "line_width") / 2, cap_style="flat")])
        elif k == "B":
            _, front, back, o1, o2 = m
            o1, o2 = street.half((front + back) / 2, o1, o2)
            back = front + math.copysign(min(6.0, max(2.5, abs(back - front))), back - front)
            put("scooter_stop_box", [paint_shapes.stop_box(street.quad(front, back, o1, o2), rules)])
            mid, mo = (front + back) / 2, (o1 + o2) / 2
            wide, n = abs(o1 - o2), 1 if abs(o1 - o2) < 7.5 else 2   # the photos show one symbol in the middle
            at = [mo + (i - (n - 1) / 2) * wide / n for i in range(n)]
            put("scooter_stop_box", [paint_shapes.symbol("motorcycle", street.at(mid, o)[0], street.towards(mid, o, 1 if front > back else -1), rules) for o in at],
                "rule", None, "symbol_of_the_figure")
        elif k == "T":
            put("scooter_turn_box", [paint_shapes.outline(street.quad(*m[1:]), size("scooter_turn_box", "line_width"))])
        elif k == "A":
            _, kind, tip, o = m
            put("arrow", [paint_shapes.arrow(kind, street.at(tip, o)[0], street.towards(tip, o), rules)])
        elif k == "Y":
            put("yellow_box", [paint_shapes.yellow_box(street.quad(*m[1:]), rules)])
        elif k == "U":
            _, a, b, o = m
            m0 = street.middle((a + b) / 2)
            side = -1 if o < (0 if m0 is None else m0) else 1  # the bay lies between its line and the kerb
            put("bus_bay", [paint_shapes.outline(street.quad(a, b, o, o + side * 2.5), size("bus_bay", "line_width"))])
            mid, mo = (a + b) / 2, o + side * 1.25
            put("lettering", paint_shapes.lettering("公車停靠區", street.at(mid, mo)[0], street.towards(mid, mo), 1.0, min(2.0, (b - a - 1.0) / 5 - 0.4), True, 0.4))
        elif k == "W":
            _, text, a, b, o = m
            along = not text.isdigit()
            mid = (a + b) / 2
            long = (b - a - (len(text) - 1)) / len(text) if along else b - a
            put("lettering", paint_shapes.lettering(text, street.at(mid, o)[0], street.towards(mid, o), 1.0, min(2.5, max(1.8, long)), along, 1.0), colour="yellow")
        elif k == "P":
            _, a, b, o = m
            p, q = street.at([a, b], o)
            put("parking_car", [paint_shapes.stalls(tuple(p), tuple(q), size("parking_car", "stall_width"), size("parking_car", "stall_length"), size("parking_car", "line_width"))])
    block = unary_union([g.buffer(0.3) for g in stops]) if stops else Polygon()
    shapely.prepare(block)
    for m in street.marks:
        if m[0] not in LINES:
            continue
        code, path = LINES[m[0]], m[1]
        if m[0] == "G":
            put(code, markings.draw_line(code, LineString(street.at(*zip(*path))), rules))
            continue
        path = snapped(street, path, yellow if m[0] in "Cc" else white)
        if m[0] not in "Lc":
            line = _piece(street, path, path[0][0], path[-1][0])
            put(code, [q for part in shapely.get_parts(line.difference(block)) if part.geom_type == "LineString" and part.length > 1.0 for q in markings.draw_line(code, part, rules)])
            continue
        sheet, a, b = (yellow if m[0] == "c" else white), path[0][0], path[-1][0]
        if sheet is None:
            places = [(q, 0.0) for q in np.arange(0, b - a - DASH + 0.01, PERIOD)]
        else:
            img, s, off = strip(street, sheet, a, b, path=path)
            mid = np.abs(off) < 0.16
            places = dash_places(img[:, mid].mean(1) - np.maximum(img[:, off < -0.5].mean(1), img[:, off > 0.5].mean(1)))
        good, hidden = [], []
        for q, strength in places:
            piece = _piece(street, path, a + q, min(b, a + q + DASH))
            if piece.length < 2.5 or piece.intersects(block):
                continue
            (good if strength > 0.25 else hidden).append(markings.draw_line("lane_dashed", piece, rules)[0])
        put(code, good)
        put(code, hidden, "rule", None, "beat_of_10_m_between_seen_dashes")
    return out


def stop_items(street):
    """Stop lines as records of points, for the signals (paint_plan.approaches_of_lines)."""
    return [{"code": "stop_line", "points": [[round(float(v), 2) for v in p] for p in street.at([m[1], m[1]], [m[2], m[3]])]} for m in street.marks if m[0] == "S"]


def load(records):
    return [Street(r) for r in records]


def read(streets, bars, direction, share=0.3):
    """Does this crosswalk, found by the detector, cross a street that was read as a whole? Then the reading decides.
    direction: that of the traffic over the bars."""
    mids = [b.centroid for b in bars]
    for st in streets:
        zone = st.corridor(9.0)
        inside = [p for p in mids if zone.contains(p)]
        if len(inside) > share * len(mids):
            u = st.towards(st.line.project(inside[len(inside) // 2]), 0.0, 1)
            if abs(u[0] * direction[0] + u[1] * direction[1]) > 0.7:
                return True
    return False


def add_wear(features, white, yellow):
    """Writes "wear" (0 fresh .. 1 gone) to markings that a photo shows: how much weaker their paint stands out than
    that of the best tenth of the same code. An estimate: shade, blur and repairs look like wear too."""
    rows = {}
    for f in features:
        p = f["properties"]
        sheet = {"white": white, "yellow": yellow}.get(p["color"])
        if sheet is None or p["seen"] != "photo" or p["code"] in ("junction_guide", "lettering"):
            continue
        g = shapely.geometry.shape(f["geometry"])
        q = shapely.get_coordinates(shapely.segmentize(g, 0.5))
        x, y = g.representative_point().coords[0]
        q = np.vstack([q, (x, y)])
        u, v = sheet[1].to_pixels(q[:, 0], q[:, 1])
        got = cv2.remap(sheet[0], np.float32(u - 0.5)[None], np.float32(v - 0.5)[None], cv2.INTER_LINEAR, borderValue=0)
        rows.setdefault(p["code"], []).append((f, float(got.mean())))
    for items in rows.values():
        best = max(float(np.percentile([v for _, v in items], 90)), 0.2)
        for f, v in items:
            f["properties"]["wear"] = round(float(np.clip(1 - v / best, 0, 0.9)), 2)
