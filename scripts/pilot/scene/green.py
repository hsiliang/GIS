"""Plants in the newest orthophoto: green ground, single trees and shrubs, planted strips in the middle of roads.

Only outlines, positions and sizes are kept. A crown in a photo taken from above hides what is below it, so a
green area under trees is assumed to be planted; grass and trees are told apart by how rough they look.
"""
import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union


def mask(rgb):
    """Plants: more green than red and blue together explain, not as bright as sheet roofs."""
    f = cv2.GaussianBlur(rgb, (0, 0), 1.2).astype(np.float32)
    r, g, b = f[:, :, 0] * 0.93, f[:, :, 1], f[:, :, 2] * 1.10  # balance as in roofs.py
    m = (((2 * g - r - b) / (r + g + b + 1) > 0.045) & (g > 28) & (g < 150)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def rough(rgb, m, size=25):
    """Crowns have light and shade, mown grass has not. Samples here: woods 0.11 to 0.15, grass 0.02 to 0.05 (pixel
    spread over mean brightness, among plant pixels only)."""
    gray, w = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), m.astype(np.float32)
    n = cv2.blur(w, (size, size)) + 1e-4
    mean = cv2.blur(gray * w, (size, size)) / n
    return np.sqrt(np.maximum(0, cv2.blur(gray * gray * w, (size, size)) / n - mean ** 2)) / (mean + 1) > 0.08


def draw(raster, polygons, shape):
    """Polygons (map metres) as a mask."""
    out = np.zeros(shape, np.uint8)
    for g in polygons:
        for p in shapely.get_parts(g):
            if p.geom_type != "Polygon" or p.is_empty:
                continue
            rings = [np.column_stack(raster.to_pixels(*np.asarray(r.coords)[:, :2].T)).round().astype(np.int32) for r in (p.exterior, *p.interiors)]
            if len(rings) == 1:
                cv2.fillPoly(out, rings, 1)
                continue
            lo = np.maximum(rings[0].min(0), 0)
            hi = np.minimum(rings[0].max(0) + 1, [shape[1], shape[0]])
            if (hi <= lo).any():
                continue
            one = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
            cv2.fillPoly(one, [r - lo.astype(np.int32) for r in rings], 1)  # even-odd: holes stay empty
            out[lo[1]:hi[1], lo[0]:hi[0]] |= one
    return out


def outlines(raster, m, least, simple):
    """Mask -> polygons in map metres, holes kept."""
    found, tree = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    rings = {}
    for i, c in enumerate(found):
        if len(c) >= 4:
            x, y = raster.to_metres(c[:, 0, 0] + 0.5, c[:, 0, 1] + 0.5)
            rings[i] = np.column_stack([x, y])
    out = []
    for i, r in rings.items():
        if tree[0][i][3] < 0:
            p = Polygon(r).buffer(0)
            holes = [Polygon(rings[j]).buffer(0) for j in rings if tree[0][j][3] == i]
            holes = [h for h in holes if h.area > least]
            p = p.difference(unary_union(holes)) if holes else p
            out += [q for q in shapely.get_parts(p.simplify(simple).buffer(0)) if q.geom_type == "Polygon" and q.area >= least]
    return out


def trees(raster, m, px, spacing=4.6):
    """[(x, y, crown radius)]: in every square of the mask the place farthest from its edge."""
    d = cv2.distanceTransform(cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1] * px
    rng, n = np.random.default_rng(7), max(2, round(spacing / px))
    rows, cols = m.shape[0] // n, m.shape[1] // n
    want = np.minimum(d[:rows * n, :cols * n], 3.0) + rng.uniform(0, 0.6, (rows * n, cols * n)) * (d[:rows * n, :cols * n] > 0.7)
    cells = want.reshape(rows, n, cols, n).swapaxes(1, 2).reshape(rows, cols, n * n)
    k = cells.argmax(2)
    rr, cc = np.arange(rows)[:, None] * n + k // n, np.arange(cols)[None] * n + k % n
    size = d[rr, cc]
    ok = size > 0.7
    x, y = raster.to_metres(cc[ok] + 0.5, rr[ok] + 0.5)
    r = np.minimum(size[ok] + 0.4, 3.2) * rng.uniform(0.8, 1.1, ok.sum())
    return np.column_stack([x, y, r]).round(2).tolist()


def read(raster, road, roofs, beside):
    """{"green": [polygons off the road], "planters": [polygons on the road], "trees": [(x, y, radius)]}

    roofs: building outlines and where the photo draws their roofs; beside: px margin around them."""
    rgb, px = np.ascontiguousarray(raster.array[:, :, :3]), raster.metres_per_pixel
    m = mask(rgb)
    solid = draw(raster, roofs, m.shape)
    m[cv2.dilate(solid, np.ones((beside, beside), np.uint8)) > 0] = 0
    on_road = draw(raster, [road], m.shape)
    inner = cv2.distanceTransform(on_road, cv2.DIST_L2, 5) * px
    middle = (m & (inner > 3.0)).astype(np.uint8)
    middle = cv2.morphologyEx(middle, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    planters = []
    for p in outlines(raster, middle, 25.0, 0.6):
        box = p.minimum_rotated_rectangle
        e = np.asarray(box.exterior.coords)
        long, wide = sorted((np.hypot(*(e[1] - e[0])), np.hypot(*(e[2] - e[1]))), reverse=True)
        if long > 15 and p.area / long < 7:  # long and narrow: a strip, not a crown that hangs over
            planters.append(p.intersection(road))
    strip = draw(raster, planters, m.shape) if planters else np.zeros_like(m)
    off = ((m > 0) & (on_road == 0)).astype(np.uint8)
    green = outlines(raster, cv2.morphologyEx(off, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) & (on_road == 0), 12.0, 0.5)
    wood = (((off > 0) & rough(rgb, m)) | ((m > 0) & (strip > 0))).astype(np.uint8)
    wood = cv2.morphologyEx(wood, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) & ((off > 0) | (strip > 0))
    return {"green": green, "planters": planters, "trees": trees(raster, wood.astype(np.uint8), px)}
