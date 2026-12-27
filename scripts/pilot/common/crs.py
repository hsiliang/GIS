"""Coordinates. Everything metric is EPSG:3826; no hand-written degree lengths.

Nothing here prints a coordinate, and error messages never contain one.
"""
import math

from pyproj import Transformer

from .atomic import read_json
from .schema import validate

CRS = "EPSG:3826"
_TO_TM2 = Transformer.from_crs(4326, 3826, always_xy=True)
_TO_WGS = Transformer.from_crs(3826, 4326, always_xy=True)


def to_tm2(lon, lat):
    return _TO_TM2.transform(lon, lat)


def to_wgs84(x, y):
    return _TO_WGS.transform(x, y)


class Center:
    """The private centre. repr is redacted so it cannot leak through a log or traceback."""

    def __init__(self, x, y, radius):
        self.x, self.y, self.radius = x, y, radius

    def __repr__(self):
        return "Center(<private>)"

    @property
    def xy(self):
        return (self.x, self.y)


def load_center(path):
    data = validate(read_json(path), "center")
    c = data["center_wgs84"]
    x, y = to_tm2(c["lon"], c["lat"])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("the centre cannot be projected to EPSG:3826")
    return Center(x, y, float(data["radius_m"]))


def frame_origin(center, grid=1000):
    """Scene origin (plan C.3): south-west corner of the centre's 1 km square, not the centre."""
    return (math.floor(center.x / grid) * grid, math.floor(center.y / grid) * grid)


def fetch_bbox(center, margin, step=0.01):
    """WGS84 (south, west, north, east) for outside queries, rounded outwards (plan C.2 step 2)."""
    r = center.radius + margin
    pts = [to_wgs84(center.x + dx * r, center.y + dy * r) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    lons, lats = zip(*pts)
    n = round(1 / step)
    return (
        math.floor(min(lats) * n) / n,
        math.floor(min(lons) * n) / n,
        math.ceil(max(lats) * n) / n,
        math.ceil(max(lons) * n) / n,
    )
