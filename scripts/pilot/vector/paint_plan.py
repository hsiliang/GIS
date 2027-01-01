"""All paint beyond the centre lines, in order of trust: what was read by eye, what detectors find in photos and in the
drone mosaic, and the red kerb lines that the traffic rules ask for near junctions."""
import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from ..common import standards
from . import markings, paint_lanes, paint_shapes, paint_sites

NEW_BARS = 10.0          # crosswalks that no map has need stronger bars; 23 of 389 plain road sections reach this
NEAR_JUNCTION = 10.0     # no stopping within 10 m of a junction (Road Traffic Management and Penalty Act, article 55)
METHODS = {"ortho_2024": ("nlsc/ortho_2024", "read_by_eye"), "walk video": ("video/m3", "road_mosaic_read_by_eye"), "drone video": ("video/m1", "ground_mosaic_read_by_eye")}


def by_eye(items, rules):
    """[(code, [polygons], colour, (source, method))]"""
    out = []
    for d in items:
        parts = paint_shapes.item(d, rules)
        colour = d.get("color")
        out.append((d["code"], [g for _, g in parts], colour, METHODS[d["from"]]))
    return out


def hull(polygons, room=0.4):
    return unary_union(polygons).convex_hull.buffer(room)


def confirmed(sites):
    """Crosswalks to draw: mapped ones as judged, others only with strong bars that form one band."""
    return [c for c in sites if c["seen"] != "none" and (not isinstance(c["node"], str) or c["seen"] == "photo" and c["length"] and c["strength"] >= NEW_BARS)]


def bars_of(c, rules):
    gap = min(0.8, max(0.4, c["period"] - 0.4)) if c["period"] else None
    bars = markings.draw_crosswalk(c["middle"], c["direction"], c["width"] - 0.6, c["length"], gap, rules, c["skew"], c["phase"])
    return markings.within(bars, c["middle"], c["direction"], c["span"]) if c["span"] else bars


def in_front(c, a, rules):
    """[(code, polygon)] stop line and scooter box that `paint_sites.approach` saw in front of crosswalk c."""
    if not a or not a["stop"] or a["reach"][1] - a["reach"][0] < 2.0:
        return []
    u = np.array(c["direction"]) * a["towards"]
    at = lambda back: tuple(np.array(c["middle"]) - u * back)  # noqa: E731
    right, left = a["reach"]
    out = [("stop_line", markings.draw_stop_line(at(a["stop"]), u, left, right, rules))]
    if a["box"]:
        n = np.array([-u[1], u[0]])
        corners = [tuple(np.array(at(b)) + n * o) for b, o in ((a["stop"], left), (a["stop"], right), (a["box"], right), (a["box"], left))]
        out.append(("scooter_stop_box", paint_shapes.outline(corners, 0.15)))
    return out


def lanes(ways, rasters, road, taken, centre, half=11.0):
    """Dashed lane lines seen dash by dash; not on the centre line, nor across anything already drawn."""
    wide = {"primary", "secondary", "tertiary", "primary_link", "secondary_link", "unclassified"}
    inner, out, used = road.buffer(-0.3), [], []
    shapely.prepare(inner)
    yellow, block = unary_union(centre).buffer(0.9), unary_union(taken) if taken else Point()
    for w in ways:
        if w.highway not in wide or w.line.length < 35:
            continue
        for c in paint_lanes.dashes(w.line, rasters, half):
            polys = paint_lanes.draw(c)
            ok = [inner.contains(p) and not p.intersects(block) and p.intersection(yellow).area < 0.5 * p.area and all(p.distance(q) > 1.0 for q in used) for p in polys]
            if sum(ok) < 3 or np.mean(ok) < 0.5:
                continue
            good = [p for p, k in zip(polys, ok) if k]
            used += good
            out.append({"polygons": [(p, s) for p, s, k in zip(polys, c["seen"], ok) if k], "flight": c["flight"], "way": w.id})
    return out


def kerb_lines(junctions, road, taken, reach, rules):
    """Red lines along the road edge near junctions. junctions: [(x, y, half width of the road there)]."""
    w, back = (standards.number(standards.marking("no_stopping", rules)["params"][k]) for k in ("line_width", "from_edge"))
    near = unary_union([Point(x, y).buffer(h + reach) for x, y, h in junctions])
    edge = road.buffer(-back, join_style="mitre").boundary.intersection(near)
    out = []
    for g in shapely.get_parts(shapely.line_merge(edge) if edge.geom_type == "MultiLineString" else edge):
        if g.geom_type == "LineString" and g.length > 2.5:
            out.append(g.difference(unary_union(taken)) if taken else g)
    return [p for g in out for q in shapely.get_parts(g) if q.geom_type == "LineString" and q.length > 1.5
            for p in [LineString(q.coords).buffer(w / 2, cap_style="flat", join_style="mitre")]]


def approaches_of_lines(items, lights, least=4.0):
    """Traffic streams from stop lines read by eye: they point across the line to the signals that are nearest.
    Short lines are waiting bays inside the junction."""
    out = []
    for n, d in enumerate(items):
        if d["code"] != "stop_line" or not lights:
            continue
        a, b = np.array(d["points"][0], float), np.array(d["points"][1], float)
        long, mid = float(np.hypot(*(b - a))), (a + b) / 2
        if long < least:
            continue
        near = [q for q in lights if q.distance(Point(mid)) < 40]
        if not near:
            continue
        to = np.mean([(q.x, q.y) for q in near], axis=0) - mid
        u = np.array([-(b - a)[1], (b - a)[0]]) / long
        u = u if u @ to > 0 else -u
        out.append({"middle": mid.round(2).tolist(), "direction": u.round(4).tolist(), "node": f"eye:{n}"})
    return out
