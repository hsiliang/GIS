"""Facts about the outside sources (plan A.2, C.1, D.2): how much they cover, how well they fit."""
import csv
import math

from shapely.geometry import Point
from shapely.ops import polygonize, unary_union

from . import metrics
from .common import osm

# The set the recorded block test used. trunk and motorway count as block edges too.
BLOCK_STREETS = {"residential", "tertiary", "unclassified", "primary", "secondary", "living_street", "trunk", "motorway"}
BLOCK_WITH_SERVICE = BLOCK_STREETS | {"service", "trunk_link", "tertiary_link", "primary_link"}


def osm_stats(ways, buildings, xy, radius, inset=20):
    circle, inner = Point(xy).buffer(radius), Point(xy).buffer(radius - inset)
    near = [w for w in ways if w.highway and w.line.intersects(circle)]
    mapped = [p for p in osm.buildings(ways).values() if inner.contains(p)]
    out = {"highways": len(near), "with_lanes": sum("lanes" in w.tags for w in near),
           "with_width": sum("width" in w.tags for w in near), "buildings_inside": len(mapped)}
    if buildings:
        built = unary_union(buildings).intersection(inner)
        out["building_cover"] = built.intersection(unary_union(mapped)).area / built.area if built.area else None
    return out


def block_stats(ways, xy, radius):
    """What 'take every whole street block that the circle touches' would cost (plan C.1)."""
    circle, out, reach = Point(xy).buffer(radius), {}, 0.0
    for name, kinds in (("with_service", BLOCK_WITH_SERVICE), ("no_service", BLOCK_STREETS)):
        lines = unary_union([w.line for w in ways if w.highway in kinds])
        blocks = [b for b in polygonize(lines) if b.area > 50 and b.intersects(circle)]
        area = unary_union([circle, *blocks])
        out[f"{name}_ratio"] = area.area / circle.area
        reach = max([reach, *(math.dist(p, xy) for g in metrics._parts(area) for p in g.exterior.coords)])
    return {**out, "max_reach_m": reach}


def read_poles(path):
    """[(easting, northing)] in EPSG:3826. Rows without usable numbers are counted, not hidden."""
    pts, bad = [], 0
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                x, y = float(row["TWD_97_X"]), float(row["TWD_97_Y"])
            except (TypeError, ValueError):
                bad += 1
                continue
            if math.isfinite(x) and math.isfinite(y):
                pts.append((x, y))
            else:
                bad += 1
    return pts, bad


def _positive(text):
    try:
        return float(text) > 0
    except (TypeError, ValueError):
        return False


def permit_stats(path, district):
    """Filled-in fields and usable values are counted apart: the file also uses 0 for 'unknown'."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    chosen = [r for r in rows if district in (r["building_site"] or "") + (r["house_address"] or "")]
    out = {"rows": len(rows), "selected": len(chosen)}
    for name, field in (("height", "building_height"), ("floors", "number_of_stories")):
        out[f"with_{name}"] = sum(bool((r[field] or "").strip()) for r in chosen)
        out[f"usable_{name}"] = sum(_positive(r[field]) for r in chosen)
    return out


def collect(ws, settings, ds, ways, center):
    """Everything that can be computed from the files present; an absent file gives an absent section."""
    xy = (center.x - ds.offset[0], center.y - ds.offset[1])
    buildings = [g.buffer(0) for _, g in ds.shapes("buildings")]
    road = unary_union([g.buffer(0) for _, g in ds.shapes("road_surface")])
    out = {}
    if ways:
        out = {"osm": osm_stats(ways, buildings, xy, center.radius), "blocks": block_stats(ways, xy, center.radius)}
    poles = ws.raw / "taipower_poles/poles.csv"
    if poles.exists():
        pts = [(x - ds.offset[0], y - ds.offset[1]) for x, y in read_poles(poles)[0]]
        near = [p for p in pts if math.dist(p, xy) < center.radius]
        out["pole_source"] = metrics.pole_source_metrics(near, buildings, road)
        inner = [p for p in near if math.dist(p, xy) < center.radius - 20]
        test = metrics.pole_source_metrics(inner, buildings, road)
        out["pole_source"]["shift_test_r480"] = [test["clashes"], test["clashes_best_shift"]]
    permits = ws.raw / "building_permits/permits.csv"
    if permits.exists() and settings.get("district"):
        out["permits"] = permit_stats(permits, settings["district"])
    return out
