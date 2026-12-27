"""Read an Overpass JSON extract (out geom) into metres, relative to an offset."""
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from .atomic import read_json
from .crs import to_tm2

DRIVABLE = {"service", "residential", "tertiary", "unclassified", "primary", "secondary", "living_street",
            "tertiary_link", "primary_link", "secondary_link"}
FAST = {"motorway", "trunk", "motorway_link", "trunk_link"}
LEVEL_TAGS = ("bridge", "tunnel", "layer")  # any of these tags: the way is not at ground level


class Way:
    def __init__(self, element, offset):
        self.id, self.nodes, self.tags = element["id"], element.get("nodes", []), element.get("tags", {})
        self.coords = []
        for p in element["geometry"]:
            x, y = to_tm2(p["lon"], p["lat"])
            self.coords.append((x - offset[0], y - offset[1]))
        self.highway = self.tags.get("highway")

    @property
    def ground(self):
        return not any(k in self.tags for k in LEVEL_TAGS)

    @property
    def line(self):
        return LineString(self.coords)


def load(path, offset):
    data = read_json(path)
    if "elements" not in data or data.get("remark"):
        raise ValueError("not a complete Overpass answer")
    ways = [Way(e, offset) for e in data["elements"] if e["type"] == "way" and len(e.get("geometry", [])) > 1]
    return sorted(ways, key=lambda w: w.id)


def roads(ways, ground=True):
    if ground:
        return [w for w in ways if w.highway in DRIVABLE and w.ground]
    return [w for w in ways if w.highway and w.tags.get("bridge", "no") != "no"]


def buildings(ways):
    """{source key: polygon} for closed building ways. Building relations are not read."""
    out = {}
    for w in ways:
        if w.tags.get("building", "no") != "no" and len(w.coords) > 3 and w.coords[0] == w.coords[-1]:
            p = Polygon(w.coords).buffer(0)
            if p.area > 0:
                out[f"osm:way/{w.id}"] = p
    return out


def road_surface_estimate(ways, widths):
    """Centre line plus typical width. LOW CONFIDENCE: only until the real road surface exists."""
    parts = []
    for w in ways:
        if w.ground and w.highway in DRIVABLE | FAST:
            width = widths.get(w.highway.removesuffix("_link"), widths["default"])
            parts.append(w.line.buffer(width / 2, cap_style="flat", join_style="round"))
    return unary_union(parts)
