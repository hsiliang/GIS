"""Web Mercator tile arithmetic and the stitched blocks of map images that fetch/tiles.py stores.

A block is one tile of a coarse zoom (block_zoom), stored as a single PNG at the fetch zoom.
Pixel positions become EPSG:3826 metres through pyproj; nothing uses a hand-written scale.
"""
import math

import numpy as np
from PIL import Image

from .atomic import read_json, sha256_file
from .crs import _TO_TM2, to_wgs84

TILE = 256


def lonlat_to_pixel(lon, lat, z):
    """Global pixel coordinates (x right, y down) at zoom z."""
    n = TILE * 2 ** z
    lat = np.radians(lat)
    return (np.asarray(lon) + 180) / 360 * n, (1 - np.arcsinh(np.tan(lat)) / math.pi) / 2 * n


def pixel_to_lonlat(x, y, z):
    n = TILE * 2 ** z
    return np.asarray(x) / n * 360 - 180, np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * np.asarray(y) / n))))


def blocks(center, reach_m, block_zoom):
    """Every block that touches the square of half-width `reach_m`, nearest to the middle first.

    Asking for whole blocks of a full rectangle keeps the requests from outlining the pilot circle.
    """
    pts = [to_wgs84(center.x + dx * reach_m, center.y + dy * reach_m) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    px, py = lonlat_to_pixel(*np.array(pts).T, block_zoom)
    x0, x1 = int(px.min() // TILE), int(px.max() // TILE)
    y0, y1 = int(py.min() // TILE), int(py.max() // TILE)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return sorted(((x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)),
                  key=lambda b: (math.hypot(b[0] - cx, b[1] - cy), b))


class Raster:
    """Stitched blocks of one layer. Array index [row, col]; row 0 / col 0 is global pixel (x0, y0)."""

    def __init__(self, array, x0, y0, z, offset, missing=0):
        self.array, self.x0, self.y0, self.z, self.offset, self.missing = array, x0, y0, z, tuple(offset), missing

    def to_metres(self, cols, rows):
        """Pixel-corner coordinates (pixel centres are +0.5) to metres in the frame of `offset`."""
        lon, lat = pixel_to_lonlat(np.asarray(cols, float) + self.x0, np.asarray(rows, float) + self.y0, self.z)
        x, y = _TO_TM2.transform(lon, lat)
        return np.asarray(x) - self.offset[0], np.asarray(y) - self.offset[1]

    def to_pixels(self, x, y):
        lon, lat = to_wgs84(np.asarray(x, float) + self.offset[0], np.asarray(y, float) + self.offset[1])
        px, py = lonlat_to_pixel(lon, lat, self.z)
        return px - self.x0, py - self.y0

    @property
    def metres_per_pixel(self):
        h, w = self.array.shape[:2]
        x, y = self.to_metres([w / 2, w / 2 + 100], [h / 2, h / 2])
        return float(math.hypot(x[1] - x[0], y[1] - y[0]) / 100)


def load_layer(folder, offset, mode="RGBA"):
    """Stitch every stored block of a layer. Blocks that are not there stay transparent (or 0)."""
    records = sorted(folder.glob("block_*.json"))
    if not records:
        raise FileNotFoundError("no stored blocks for this layer")
    recs = [read_json(r) for r in records]
    z = {r["zoom"] for r in recs}
    if len(z) != 1:
        raise ValueError("blocks of different zooms in one layer")
    z = z.pop()
    size = TILE * 2 ** (z - recs[0]["block_zoom"])
    bx, by = [r["block"][0] for r in recs], [r["block"][1] for r in recs]
    w, h = (max(bx) - min(bx) + 1) * size, (max(by) - min(by) + 1) * size
    channels = len(Image.new(mode, (1, 1)).getbands())
    out = np.zeros((h, w, channels) if channels > 1 else (h, w), np.uint8)
    for path, r in zip(records, recs):
        image = path.with_suffix(".png")
        if sha256_file(image) != r["sha256"]:
            raise ValueError("a stored map block does not match its record; fetch it again")
        with Image.open(image) as im:
            a = np.asarray(im.convert(mode))
        c, q = (r["block"][0] - min(bx)) * size, (r["block"][1] - min(by)) * size
        out[q:q + size, c:c + size] = a
    return Raster(out, min(bx) * size, min(by) * size, z, offset, sum(len(r["missing"]) for r in recs))


def align(rasters):
    """Crop rasters of one zoom to their common area, so that equal indexes are the same ground."""
    if len({r.z for r in rasters}) != 1:
        raise ValueError("rasters of different zooms cannot be aligned")
    x0, y0 = max(r.x0 for r in rasters), max(r.y0 for r in rasters)
    x1 = min(r.x0 + r.array.shape[1] for r in rasters)
    y1 = min(r.y0 + r.array.shape[0] for r in rasters)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("the layers do not overlap")
    return [Raster(r.array[y0 - r.y0:y1 - r.y0, x0 - r.x0:x1 - r.x0], x0, y0, r.z, r.offset, r.missing) for r in rasters]
