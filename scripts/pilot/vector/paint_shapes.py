"""Markings that are not a line along the road: arrows, boxes, bays, lettering; and straight paint found in a drone mosaic.

Sizes come from data/standards where a rule gives them. Turn arrows are built from the arcs in the figure of article
188; symbols and the letters that a figure shows are outlines in data/standards ("shapes"); other letters come from a
bold system font, stretched along the road (the rules allow bold or adapted letters).
"""
import math
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from ..common import standards
from . import markings

FONTS = ("/System/Library/Fonts/STHeiti Medium.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")


def size(code, key, table=None):
    return standards.number(standards.marking(code, table)["params"][key])


def place(shape, tip, towards):
    """Shape drawn with its front at the origin and looking along +x -> on the map."""
    return affinity.translate(affinity.rotate(shape, math.degrees(math.atan2(towards[1], towards[0])), origin=(0, 0)), tip[0], tip[1])


def _arc(cx, cy, r, x0, x1, n=14):
    """Points on the upper right quarter of a circle (y down) from x0 to x1, evenly spaced along the arc."""
    a, b = (math.acos(min(1.0, max(-1.0, (x - cx) / r))) for x in (x0, x1))
    return [(cx + r * math.cos(t), cy - r * math.sin(t)) for t in np.linspace(a, b, n)]


def _side_head(shaft_left, outer_end, drop, p):
    """Left-turning head and its curved neck in the figure's frame (x right, y down, metres): article 188, figure 2.
    shaft_left: left edge of the shaft below the curve; outer_end: x where the outer arc ends."""
    barb = p["width"] - p["shaft_width"] - 0.55                       # 45 cm: from the point to the back of the head
    neck = p["radius_inner"]
    bow = drop + 2.30                                                 # both arcs start upright at this height
    ci, co = shaft_left - neck, shaft_left + p["shaft_width"] - p["radius_outer"]
    return [(p["head_width"], drop), (0.0, drop + p["head_tip_to_back"]), (barb, drop + p["head_length"]),
            *_arc(ci, bow, neck, barb, shaft_left)], _arc(co, bow, p["radius_outer"], outer_end, barb)


def _straight_head(x, a, length):
    w, s, n = a["width"] / 2, a["shaft_width"] / 2, a["notch"]
    return Polygon([(x, 0), (x + w, length), (x + s, length - n), (x - s, length - n), (x - w, length)])


def arrow_figure(kind, table=None):
    """One arrow as the figures of article 188 draw it: x to the right, y from the front end back, metres."""
    t = (table or standards.load("road_markings"))["arrows"]
    get = lambda k: {n: v["value"] for n, v in t[k].items()}  # noqa: E731
    a, c = get("straight"), get("turn")
    if kind == "straight":
        x = a["width"] / 2
        return unary_union([_straight_head(x, a, a["head_length"]), shapely.box(x - a["shaft_width"] / 2, a["head_length"] - a["notch"], x + a["shaft_width"] / 2, a["length"])])
    left = c["width"] - c["shaft_width"]                              # 100 cm: point of the head to the shaft
    if kind in ("right", "straight_right"):
        g = arrow_figure(kind.replace("right", "left"), table)
        return affinity.scale(g, -1, 1, origin=((g.bounds[0] + g.bounds[2]) / 2, 0))
    if kind == "left":
        inner, outer = _side_head(left, left + c["shaft_width"], 0.0, c)
        return Polygon([*inner, (left, c["length"]), (left + c["shaft_width"], c["length"]), *outer])
    if kind == "left_right":
        g = get("left_and_right")
        inner, outer = _side_head(left, g["width"] / 2, 0.0, c)
        half = Polygon([*inner, (left, g["length"]), (g["width"] / 2, g["length"]), *outer])
        return unary_union([half, affinity.scale(half, -1, 1, origin=(g["width"] / 2, 0))])
    b = get("straight_and_turn" if kind == "straight_left" else "all_directions")
    x = left + b["base_width"] - c["shaft_width"] / 2 if kind == "straight_left" else b["width"] / 2   # axis of the straight arrow
    head = b["head_length"]
    inner, outer = _side_head(left, x - c["shaft_width"] / 2, head + 0.10, c)
    parts = [_straight_head(x, {**a, "width": b.get("straight_head_width", a["width"])}, head), shapely.box(x - c["shaft_width"] / 2, head - a["notch"], x + c["shaft_width"] / 2, b["length"])]
    side = Polygon([*inner, (left, b["length"]), (x, b["length"]), (x, outer[0][1]), *outer])
    parts.append(side)
    if kind == "all":
        parts.append(affinity.scale(side, -1, 1, origin=(x, 0)))
    elif kind != "straight_left":
        raise ValueError(f"unknown arrow {kind}")
    return unary_union(parts)


def arrow(kind, tip, towards, table=None):
    """straight, left, right, left_right, straight_left, straight_right or all; `tip` is the front end, in the middle
    of the arrow's width."""
    g = arrow_figure(kind, table)
    x0, _, x1, _ = g.bounds
    return place(affinity.affine_transform(g, [0, -1, -1, 0, 0, (x0 + x1) / 2]), tip, towards)


def glyph(name, table=None):
    """Outline of a symbol or letter of the standards table: x right, y up from its lower left corner, metres; or None."""
    d = (table or standards.load("road_markings")).get("shapes", {}).get(name)
    if d is None:
        return None
    g = Polygon()
    for ring in d["rings"]:                                           # a ring inside another is a hole
        g = g.symmetric_difference(Polygon([tuple(map(float, q.split(","))) for q in ring.split()]).buffer(0))
    return g


def symbol(name, middle, towards, table=None):
    """Symbol of the standards table in its own size, upright for the traffic that moves `towards`."""
    g = glyph(name, table)
    w, h = (table or standards.load("road_markings"))["shapes"][name]["size_m"]
    return place(affinity.affine_transform(g, [0, 1, -1, 0, -h / 2, w / 2]), middle, towards)


def stop_box(corners, table=None):
    """Waiting area for scooters: broad bars in front and behind, thin sides. corners: front, front, back, back."""
    p, (a, b, c, d) = Polygon(corners), corners
    cross, side = size("scooter_stop_box", "front_width", table), size("scooter_stop_box", "side_width", table)
    bars = [LineString(e).buffer(w, cap_style="square") for e, w in (((a, b), cross), ((c, d), cross), ((b, c), side), ((d, a), side))]
    return unary_union(bars).intersection(p)


def outline(corners, width):
    """Closed outline whose outer side runs through the corners."""
    p = Polygon(corners)
    return p.difference(p.buffer(-width, join_style="mitre"))


def yellow_box(corners, table=None):
    """Border with a lattice at 45 degrees to its longest side; the lattice of a larger box is wider (1 to 5 m)."""
    p = Polygon(corners)
    border, inner = (size("yellow_box", k, table) for k in ("border_width", "inner_width"))
    short = min(math.dist(corners[i], corners[i + 1]) for i in range(len(corners) - 1))
    gap = next(float(g) for most, g in ((3, 1), (9, 2), (12, 3), (15, 4), (math.inf, 5)) if short < most)   # TPE-53000
    a, b = max(zip(corners, [*corners[1:], corners[0]]), key=lambda e: math.dist(*e))
    turn = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    c, r = p.centroid, max(math.dist(p.centroid.coords[0], q) for q in corners) + gap
    bars = []
    for lean in (45, 135):
        for k in range(-int(r // gap) - 1, int(r // gap) + 2):
            bars.append(affinity.rotate(shapely.box(c.x - r, c.y + k * gap - inner / 2, c.x + r, c.y + k * gap + inner / 2), turn + lean, origin=c))
    return unary_union([outline(corners, border), unary_union(bars).intersection(p)])


def stalls(a, b, depth, pitch, width):
    """Row of bays: front line a-b, the bays lie to the right of it, `depth` deep."""
    length = math.dist(a, b)
    n = max(1, int(length // pitch))
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    at = lambda s, d: (a[0] + ux * s + uy * d, a[1] + uy * s - ux * d)  # noqa: E731
    lines = [LineString([at(0, 0), at(n * pitch, 0)]), LineString([at(0, depth), at(n * pitch, depth)])]
    lines += [LineString([at(k * pitch, 0), at(k * pitch, depth)]) for k in range(n + 1)]
    return unary_union([g.buffer(width / 2, cap_style="square") for g in lines])


def _font_letter(c, px=160):
    """Letter of a bold font in a unit square (x right, y up), or None without a font."""
    from PIL import Image, ImageDraw, ImageFont
    font = next((f for f in FONTS if Path(f).exists()), None)
    if font is None:
        return None
    im = Image.new("L", (px + 40, px + 40))
    ImageDraw.Draw(im).text((px / 2 + 20, px / 2 + 20), c, 255, ImageFont.truetype(font, px), anchor="mm")
    contours, tree = cv2.findContours(np.uint8(np.array(im) > 127) * 255, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    rings = [Polygon(r[:, 0]).buffer(0) if len(r) > 3 else None for r in contours]
    body = [rings[k] for k in range(len(rings)) if rings[k] and tree[0][k][3] < 0]
    holes = [rings[k] for k in range(len(rings)) if rings[k] and tree[0][k][3] >= 0]
    g = unary_union(body).difference(unary_union(holes)).simplify(1.2)
    return affinity.affine_transform(g, [1 / px, 0, 0, -1 / px, -20 / px, 1 + 20 / px])


def letter(c, wide, long, table=None):
    """One letter, wide x long metres, lower left corner at the origin: from the official figure if there is one."""
    d = (table or standards.load("road_markings")).get("shapes", {}).get(c)
    if d is not None:
        return affinity.scale(glyph(c, table), wide / d["size_m"][0], long / d["size_m"][1], origin=(0, 0))
    g = _font_letter(c)
    return None if g is None else affinity.scale(g, wide, long, origin=(0, 0))


def lettering(text, middle, towards, wide=1.0, long=2.5, along=False, gap=None, table=None):
    """Words on the road for traffic that moves `towards`. Beside each other from left to right, or `along` the road:
    then the first letter is the farthest (article 150). wide, long: size of one letter; gap: between letters."""
    figures = text.isdigit()
    wide = wide / 2 if figures else wide                               # article 179: two figures fill the width of one letter
    gap = gap if gap is not None and not figures else 0.1 if figures else 0.15 * wide
    out = []
    for i, c in enumerate(text):
        g = letter(c, wide - (gap if figures else 0), long, table)
        if g is None:
            return []
        o = i - (len(text) - 1) / 2
        w = wide - (gap if figures else 0)
        g = affinity.affine_transform(g, [0, 1, -1, 0, -long / 2, w / 2])
        out.append(place(affinity.translate(g, -o * (long + gap) if along else 0, 0 if along else -o * (w + gap)), middle, towards))
    return out


def item(d, table=None):
    """[(code, polygon)] of one record of local/paint_seen.json."""
    code, p = d["code"], d.get("points")
    if code == "crosswalk_ladder":
        (x0, y0), (x1, y1) = p
        w = math.dist(*p)
        across = ((x1 - x0) / w, (y1 - y0) / w)
        return [(code, b) for b in markings.draw_crosswalk(((x0 + x1) / 2, (y0 + y1) / 2), (across[1], -across[0]), w, d.get("length", 2.5), table=table)]
    if code == "stop_line":
        return [(code, LineString(p).buffer(size(code, "line_width", table) / 2, cap_style="flat"))]
    if code == "scooter_stop_box":
        return [(code, stop_box([tuple(q) for q in p], table))]
    if code == "scooter_turn_box":
        return [(code, outline(p, size(code, "line_width", table)))]
    if code == "yellow_box":
        return [(code, yellow_box([tuple(q) for q in p], table))]
    if code == "arrow":
        return [(code, arrow(d["kind"], d["tip"], d["towards"], table))]
    if code == "parking_scooter":
        return [(code, stalls(*p, size(code, "stall_length", table), size(code, "stall_width", table), size(code, "line_width", table)))]
    if code == "bus_bay":
        return [(code, outline(p, size(code, "line_width", table)))]
    if code == "lettering":
        wide = d.get("height", 1.0)
        return [(code, g) for g in lettering(d["text"], d["middle"], d["towards"], wide, d.get("long", 1.6 * wide), d.get("along", False), table=table)]
    return [(code, g) for g in markings.draw_line(code, LineString(p), table)]


def strokes(image, cell, west, north, zone, colour, thick=0.45, least=1.5):
    """Straight painted lines in a mosaic seen from above: [LineString]. Wide areas of the colour (vehicles, roofs) are
    left out. zone: where paint may be."""
    f = cv2.GaussianBlur(image, (0, 0), 0.7)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(int)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if colour == "yellow":
        gold = (f[..., 1].astype(np.float32) + f[..., 2]) / 2 - f[..., 0]
        m = (h >= 12) & (h <= 36) & (gold - cv2.blur(gold, (31, 31)) > 14) & (v > 90)
    else:
        m = ((h <= 8) | (h >= 170)) & (s > 60) & (v > 60)
    inside = np.zeros(image.shape[:2], np.uint8)
    for g in shapely.get_parts(zone):
        if g.geom_type == "Polygon":
            for ring, value in ((g.exterior, 1), *((r, 0) for r in g.interiors)):
                c = shapely.get_coordinates(ring)
                cv2.fillPoly(inside, [np.int32(np.column_stack([(c[:, 0] - west) / cell, (north - c[:, 1]) / cell]))], value)
    m = cv2.morphologyEx(np.uint8(m) & inside, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    k = round(thick / cell) | 1
    solid = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = m & ~(cv2.dilate(solid, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0)
    found = cv2.HoughLinesP(np.uint8(m) * 255, 0.5, np.pi / 360, 14, minLineLength=least / cell, maxLineGap=0.9 / cell)
    if found is None:
        return []
    rows = np.asarray(found).reshape(-1, 4) + 0.5
    lines = sorted((LineString([(west + a * cell, north - b * cell), (west + c * cell, north - d * cell)]) for a, b, c, d in rows), key=lambda g: -g.length)
    keep = []
    for g in lines:
        rest = g
        for o in keep:
            if g.distance(o) < 0.3 and _turn(g, o) < 12:
                rest = rest.difference(o.buffer(0.32, cap_style="flat"))
        rest = max(shapely.get_parts(rest), key=lambda q: q.length, default=None)
        if rest is not None and rest.length >= least:
            keep.append(rest)
    return keep


def _turn(a, b):
    (ax, ay), (bx, by) = (np.subtract(g.coords[-1], g.coords[0]) for g in (a, b))
    return math.degrees(math.acos(min(1.0, abs(ax * bx + ay * by) / (math.hypot(ax, ay) * math.hypot(bx, by)))))
