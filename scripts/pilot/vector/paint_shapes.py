"""Markings that are not a line along the road: arrows, boxes, bays, lettering; and straight paint found in a drone mosaic.

Sizes come from data/standards where a rule gives them. The curves of turn arrows and the shape of letters are only
in the figures of the rules and are approximated here.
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


def arrow(kind, tip, towards, table=None):
    """straight, left, right, straight_left or straight_right; `tip` is the front end."""
    if kind == "straight":
        return markings.draw_arrow("straight", tip, towards, table)
    t = {k: v["value"] for k, v in (table or standards.load("road_markings"))["arrows"]["turn"].items()}
    half = t["shaft_width"] / 2
    both = kind.startswith("straight_")
    bend = -t["length"] + 2.2 if both else -1.6
    path = LineString([(-t["length"], 0), (bend, 0), *[(bend + 0.9 * math.sin(a), 0.75 * (1 - math.cos(a))) for a in np.linspace(0.2, 1.0, 5)]])
    (x0, y0), (x1, y1) = path.coords[-2], path.coords[-1]
    n = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / n, (y1 - y0) / n
    w, long = t["head_width"] / 2, t["head_tip_to_back"] + 0.25
    head = Polygon([(x1 - uy * w, y1 + ux * w), (x1 + ux * long, y1 + uy * long), (x1 + uy * w, y1 - ux * w)])
    g = unary_union([path.buffer(half, cap_style="flat"), head])
    if both:
        g = unary_union([g, markings.draw_arrow("straight", (0, 0), (1, 0), table)])
    if kind.endswith("right"):
        g = affinity.scale(g, 1, -1, origin=(0, 0))
    return place(g, tip, towards)


def outline(corners, width):
    """Closed outline whose outer side runs through the corners."""
    p = Polygon(corners)
    return p.difference(p.buffer(-width, join_style="mitre"))


def yellow_box(corners, table=None):
    """Border with a lattice at 45 degrees to its longest side."""
    p = Polygon(corners)
    border, inner, gap = (size("yellow_box", k, table) for k in ("border_width", "inner_width", "inner_spacing"))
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


def lettering(text, middle, towards, height=1.6, stretch=1.6, along=False):
    """Words on the road, read in the direction `towards`. along: letters follow each other along the road."""
    from PIL import Image, ImageDraw, ImageFont
    font = next((f for f in FONTS if Path(f).exists()), None)
    if font is None:
        return []
    px, out = 160, []
    f = ImageFont.truetype(font, px)
    for i, c in enumerate(text):
        im = Image.new("L", (px + 40, px + 40))
        ImageDraw.Draw(im).text((px / 2 + 20, px / 2 + 20), c, 255, f, anchor="mm")
        contours, tree = cv2.findContours(np.uint8(np.array(im) > 127) * 255, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        rings = [Polygon(r[:, 0]).buffer(0) if len(r) > 3 else None for r in contours]
        body = [rings[k] for k in range(len(rings)) if rings[k] and tree[0][k][3] < 0]
        holes = [rings[k] for k in range(len(rings)) if rings[k] and tree[0][k][3] >= 0]
        g = unary_union(body).difference(unary_union(holes)).simplify(1.2)
        k = height / px
        # picture right = right of the reader, picture down = towards the reader
        g = affinity.affine_transform(g, [0, -k * stretch, -k, 0, (px / 2 + 20) * k * stretch, (px / 2 + 20) * k])
        o = (i - (len(text) - 1) / 2) * 1.15
        g = affinity.translate(g, o * height * stretch if along else 0, 0 if along else -o * height)
        out.append(place(g, middle, towards))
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
    if code in ("scooter_stop_box", "scooter_turn_box"):
        return [(code, outline(p, 0.15))]
    if code == "yellow_box":
        return [(code, yellow_box([tuple(q) for q in p], table))]
    if code == "arrow":
        return [(code, arrow(d["kind"], d["tip"], d["towards"], table))]
    if code == "parking_scooter":
        return [(code, stalls(*p, size(code, "stall_length", table), size(code, "stall_width", table), size(code, "line_width", table)))]
    if code == "bus_bay":
        return [(code, outline(p, 0.15))]
    if code == "lettering":
        return [(code, g) for g in lettering(d["text"], d["middle"], d["towards"], d.get("height", 1.4), along=d.get("along", False))]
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
