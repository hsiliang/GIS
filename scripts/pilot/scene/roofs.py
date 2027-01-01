"""What covers each roof, read from the newest orthophoto: colour, and where a sheet-metal roof lies.

A roof is drawn away from its outline by ground shift + lean * height (vector/relief.py), so the outline is
moved there first. Only classes, one colour and a simplified outline are kept; no photo pixel enters the scene.
"""
import math

import cv2
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Polygon

KINDS = ("green", "blue", "red", "light")


def classes(rgb):
    """Image of 0 (bare, other), 1..4 (KINDS), 255 (too dark to say). Shade is bluish, so dark blue is not a roof.

    The limits come from samples of this photo: sunlit bare concrete has a value near 105, green sheet a hue of
    50 to 80, grey and white sheet (or a bright coating, which looks the same) a value above 150."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0), cv2.COLOR_RGB2HSV).astype(int)
    h, s, v = hsv[:, :, 0] * 2, hsv[:, :, 1] / 255, hsv[:, :, 2]
    out = np.zeros(v.shape, np.uint8)
    out[v >= 150] = 4
    out[(h >= 46) & (h < 170) & (s >= 0.115) & (v >= 125)] = 1
    out[(h >= 170) & (h < 255) & (s >= 0.22) & (v >= 130)] = 2
    out[((h < 18) | (h > 335)) & (s >= 0.28) & (v >= 90)] = 3
    out[v < 70] = 255
    return out


class Photo:
    def __init__(self, raster, flight, factor):
        self.raster, self.flight, self.factor = raster, flight, factor
        self.rgb = np.ascontiguousarray(raster.array[:, :, :3])
        self.cls = classes(self.rgb)

    def shift(self, x, y, height):
        ground, lean, _ = self.flight.at(x, y)
        return ground + lean * height * self.factor

    def under(self, polygon, height):
        """(x, y in map metres, class, rgb) of the pixels of a roof, or None."""
        c = polygon.centroid
        dx, dy = self.shift(c.x, c.y, height)
        g = affinity.translate(polygon.buffer(-0.35), dx, dy)
        if g.is_empty:
            return None
        x0, y0, x1, y1 = g.bounds
        (c0, c1), (r1, r0) = (np.round(v).astype(int) for v in self.raster.to_pixels([x0, x1], [y0, y1]))
        r0, r1, c0, c1 = r0 - 1, r1 + 2, c0 - 1, c1 + 2
        if r0 < 0 or c0 < 0 or r1 > self.rgb.shape[0] or c1 > self.rgb.shape[1]:
            return None
        rr, cc = np.mgrid[r0:r1, c0:c1]
        x, y = self.raster.to_metres(cc.ravel() + 0.5, rr.ravel() + 0.5)
        ok = shapely.contains_xy(g, x, y)
        if ok.sum() < 12:
            return None
        return x[ok] - dx, y[ok] - dy, self.cls[r0:r1, c0:c1].ravel()[ok], self.rgb[r0:r1, c0:c1].reshape(-1, 3)[ok]


BALANCE = (0.93, 1.0, 1.10)  # the photo is warm: white roofs measure about 232, 218, 194
CONCRETE = [0.16, 0.155, 0.15]


def linear(rgb, gain=0.8):
    """Photo colour to a plausible surface colour (scene-linear). The photo holds sunlight, hence the gain."""
    v = np.clip(np.asarray(rgb, float) * BALANCE / 255, 0, 1)
    v = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4) * gain
    return [round(float(c), 3) for c in np.clip(v, 0.02, 0.8)]


def straight_cut(polygon, x, y, hit, least=0.3):
    """The part of the roof, cut off by one straight line along its axes, that fits the hit pixels best.

    Returns (polygon, agreement 0..1). Real sheet roofs end at a straight edge; a traced pixel blob would not."""
    box = polygon.minimum_rotated_rectangle
    if box.geom_type != "Polygon":
        return polygon, 0.0
    p = np.asarray(box.exterior.coords)[:3]
    best = (float(hit.mean()), None)  # the whole roof: every pixel that is no hit counts against it
    for a, b in ((p[0], p[1]), (p[1], p[2])):
        length = math.hypot(*(b - a))
        if length < 2:
            continue
        u = (b - a) / length
        t = ((x - a[0]) * u[0] + (y - a[1]) * u[1]) / length
        for f in np.arange(least, 0.96, 0.05):
            for side, inside in ((0, t <= f), (1, t >= 1 - f)):
                both = (inside & hit).sum() / max(1, (inside | hit).sum())
                if both > best[0] + 0.03:
                    best = (float(both), (a, u, length, f, side))
    if best[1] is None:
        return polygon, best[0]
    a, u, length, f, side = best[1]
    n, far = np.array([-u[1], u[0]]), 500
    s0, s1 = (-far, f * length) if side == 0 else ((1 - f) * length, far)
    half = Polygon([a + u * s + n * w for s, w in ((s0, -far), (s1, -far), (s1, far), (s0, far))])
    got = max(shapely.get_parts(polygon.intersection(half)), key=lambda g: g.area)
    return (got if got.geom_type == "Polygon" else polygon), best[0]


def read(photo, polygon, height):
    """{"colour", "sheet": kind or None, "share", "where": polygon or None, "fit"} or None if it cannot be seen."""
    got = photo.under(polygon, height)
    if got is None:
        return None
    x, y, cls, rgb = got
    lit = cls != 255
    if lit.mean() < 0.35:
        return None
    x, y, cls, rgb = x[lit], y[lit], cls[lit], rgb[lit]
    count = np.bincount(cls, minlength=5)[1:5] / len(cls)
    k = int(np.argmax(count))
    out = {"colour": None, "sheet": None, "share": round(float(count[k]), 2), "where": None, "fit": 0.0}
    bare = cls == 0
    seen = np.median(rgb[bare] if bare.mean() > 0.2 else rgb, axis=0)
    # Darker than this, or bluish without being blue sheet, is shade: that is the colour of the sky, not of the roof.
    shade = seen.max() < 92 or (seen[2] > seen[0] * 1.02 and seen.max() < 165)
    out["colour"] = CONCRETE if shade else linear(seen)
    if count[k] >= 0.25:
        hit = cls == k + 1
        where, fit = straight_cut(polygon, x, y, hit)
        if fit >= 0.45:
            out.update(sheet=KINDS[k], where=where, fit=round(fit, 2), sheet_colour=linear(np.median(rgb[hit], axis=0)))
    return out
