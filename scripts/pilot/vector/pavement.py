"""Kerbs read from the street: where the carriageway ends, the strip for scooters and plants, and the walkway.

The electronic map has one outline per street. Where a video shows the real kerb (`local/kerb_seen.json`, private),
the outline is moved there. An automatic search in the orthophotos was tried and dropped: it found kerbs no more
often than in the middle of the road (docs/06).
"""
import shapely
from shapely.geometry import LineString
from shapely.ops import unary_union

from . import roads

WALK = 5.0      # m behind the kerb that are looked at; houses end the walkway earlier
GIVE = 4.0      # m before the kerb that belong to the carriageway even if the map says otherwise


def _side(edge, side, far, near=0.0):
    """Band beside a line. side: where the pavement lies, seen along the line."""
    sign = 1 if side == "left" else -1
    band = edge.buffer(sign * far, single_sided=True, join_style="mitre")
    return band.difference(edge.buffer(sign * near, single_sided=True, join_style="mitre")) if near else band


def polygons(g, least=0.3):
    return [p for p in roads._parts(g) if p.geom_type == "Polygon" and p.area > least]


def apply(road, items, solid):
    """(new road surface, {"strip": [...], "walkway": [...]}). Each item: edge (points), side, strip_m."""
    strips, walks = [], []
    for d in items:
        edge = LineString(d["edge"])
        behind, before = _side(edge, d["side"], WALK), _side(edge, d["side"], -GIVE)
        # only a gap between the kerb and the drawn road is filled, never ground beyond a street
        fill = unary_union([p for p in polygons(before.difference(road), 0.05) if p.distance(edge) < 0.05])
        road = unary_union([road, fill.difference(solid)]).difference(behind)
        strip = _side(edge, d["side"], d["strip_m"]) if d["strip_m"] else None
        if strip is not None:
            strips.append(strip)
        walks.append(behind.difference(strip) if strip is not None else behind)
    strip = unary_union(strips).difference(unary_union([solid, road])) if strips else shapely.Polygon()
    walk = unary_union(walks).difference(unary_union([solid, road, strip])) if walks else shapely.Polygon()
    road = unary_union(polygons(road.buffer(-0.02).buffer(0.02, join_style="mitre"), 4))
    return road, {"strip": polygons(strip), "walkway": polygons(walk)}
