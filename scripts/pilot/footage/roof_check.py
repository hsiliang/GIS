"""Find building roofs in many posed video frames at once: height above ground and shift of the outline.

Same idea as vector/relief.py, but every frame has its own full camera, and a pixel is a few centimetres instead
of 27. For a trial height every frame is laid flat onto that level (a "plane sweep"); at the true height the roof
edges of all frames fall on the same place, and there the outline fits.
"""
import cv2
import numpy as np

from ..vector import relief
from . import georef


class Patch:
    """A square piece of ground, x east and y north, seen as an image with row 0 at the north edge."""

    def __init__(self, bounds, margin, cell):
        self.x0, self.y1, self.cell = bounds[0] - margin, bounds[3] + margin, cell
        self.w = int(np.ceil((bounds[2] + margin - self.x0) / cell))
        self.h = int(np.ceil((self.y1 - bounds[1] + margin) / cell))

    def to_pixels(self, xy):
        xy = np.asarray(xy, float)
        return np.column_stack([(xy[:, 0] - self.x0) / self.cell, (self.y1 - xy[:, 1]) / self.cell])


def lay_flat(frame, patch, z, size, coarse=8, least_seen=0.5):
    """The frame's picture on the level z (0 where it sees nothing), or None if it sees too little of the patch.

    frame: (rotation, centre, camera, grey picture). The mapping is computed on a coarse grid and interpolated."""
    rot, centre, camera, gray = frame
    c, r = np.meshgrid(np.arange(0, patch.w + coarse, coarse), np.arange(0, patch.h + coarse, coarse))
    world = np.column_stack([patch.x0 + (c.ravel() + 0.5) * patch.cell, patch.y1 - (r.ravel() + 0.5) * patch.cell, np.full(c.size, z)])
    u, v = georef.project(world, rot, centre, camera, size)
    if np.isfinite(u).mean() < least_seen:
        return None
    u, v = np.nan_to_num(u, nan=-1e4), np.nan_to_num(v, nan=-1e4)
    m = cv2.warpAffine(np.dstack([u.reshape(c.shape), v.reshape(c.shape)]).astype(np.float32),
                       np.float32([[1 / coarse, 0, 0], [0, 1 / coarse, 0]]), (patch.w, patch.h),
                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return cv2.remap(gray, m[:, :, 0], m[:, :, 1], cv2.INTER_LINEAR)


def _walls(ring, patch):
    pts, nrm = relief.outline_points(patch.to_pixels(np.asarray(ring, float)[:, :2]), least=1.5 / patch.cell, trim=0.4 / patch.cell)
    return pts, nrm, np.round(np.degrees(np.arctan2(nrm[:, 1], nrm[:, 0])) % 180, 1) if len(nrm) else np.empty(0)


def level_score(pts, nrm, turn, frames, patch, z, size, reach, need=3, top=3.0):
    """Score map [dy, dx] of the outline at one level, averaged over the frames that see it. None if too few do."""
    seen, count, across = 0, 0.0, {t: 0.0 for t in np.unique(turn)}
    for f in frames:
        flat = lay_flat(f, patch, z, size)
        if flat is None:
            continue
        seen += 1
        gx, gy = relief.edge_field(flat, 1.2)
        inside = cv2.erode((flat > 0).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
        gx, gy, count = gx * inside, gy * inside, count + inside
        for t in across:
            nx, ny = (float(v) for v in nrm[turn == t][0])
            across[t] = across[t] + np.minimum(np.abs(gx * nx + gy * ny), top)
    if seen < need:
        return None
    col, row = np.floor(pts[:, 0]).astype(int), np.floor(pts[:, 1]).astype(int)
    out = np.zeros((2 * reach + 1,) * 2, np.float32)
    for t, a in across.items():
        k = turn == t
        a = np.where(count >= need, a / np.maximum(count, 1), 0)  # a wall that too few frames see counts as unseen
        x0, x1, y0, y1 = col[k].min(), col[k].max() + 1, row[k].min(), row[k].max() + 1
        at = np.zeros((y1 - y0, x1 - x0), np.float32)
        np.add.at(at, (row[k] - y0, col[k] - x0), 1)
        out += cv2.matchTemplate(np.float32(a[y0 - reach:y1 + reach, x0 - reach:x1 + reach]), at, cv2.TM_CCORR)
    return out / len(pts)


def locate(ring, ground_z, frames, size, heights=(3.0, 56.0), reach_m=2.0, cell=0.12, need=3, about=None):
    """{"height", "dx", "dy", "score", "clear"} or None. dx, dy: from the outline to the seen roof, metres.

    clear: distance to the best answer that is more than 2 m of height away, in units of the spread over heights.
    `about`: only look within 4 m of this height."""
    reach = int(round(reach_m / cell))
    xy = np.asarray(ring, float)[:, :2]
    patch = Patch((*xy.min(0), *xy.max(0)), reach_m + 1.0, cell)
    pts, nrm, turn = _walls(ring, patch)
    if len(pts) < 60:
        return None

    def at(h):
        s = level_score(pts, nrm, turn, frames, patch, ground_z + h, size, reach, need)
        if s is None:
            return None
        dx, dy, _ = relief.peak(s, reach)
        return float(s.max()), h, dx * cell, -dy * cell
    lo, hi = heights if about is None else (max(heights[0], about - 4), min(heights[1], about + 4))
    rows = [r for h in np.arange(lo, hi + .01, 0.6) if (r := at(h))]
    if len(rows) < 5:
        return None
    best = max(rows)
    s, hs = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    far = np.abs(hs - best[1]) > 2.0
    clear = float((best[0] - s[far].max()) / (s.std() + 1e-6)) if far.any() else 0.0
    fine = [r for h in np.arange(best[1] - 0.6, best[1] + .61, 0.15) if (r := at(h))]
    v, h, dx, dy = max(fine)
    return {"height": round(float(h), 2), "dx": round(float(dx), 3), "dy": round(float(dy), 3), "score": round(v, 3), "clear": round(clear, 2),
            "at_limit": bool(max(abs(dx), abs(dy)) > reach_m - 2 * cell or h <= lo + .1 or h >= hi - .1)}


def wall_offsets(ring, z, frames, size, reach_m=1.2, cell=0.06, need=3):
    """Per wall at a known roof level: how far outwards (metres, ring counter-clockwise) the picture edge lies.

    [{"wall", "length", "offset", "clear"}]; clear compares with the best edge more than 0.3 m away."""
    c = np.asarray(ring, float)[:, :2]
    patch, out = Patch((*c.min(0), *c.max(0)), reach_m + 1.0, cell), []
    flats = [f for f in (lay_flat(f, patch, z, size, least_seen=0.98) for f in frames) if f is not None]
    if len(flats) < need:
        return out
    fields = [relief.edge_field(f, 1.2) for f in flats]
    for k, (a, b) in enumerate(zip(c, c[1:])):
        n = float(np.hypot(*(b - a)))
        if n < 2.0:
            continue
        u = (b - a) / n
        outward = np.array([u[1], -u[0]])
        t = np.arange(0.4, n - 0.4, cell)
        steps = np.arange(-reach_m, reach_m + cell / 2, cell)
        p = a + t[:, None, None] * u + steps[None, :, None] * outward
        q = patch.to_pixels(p.reshape(-1, 2)).astype(np.float32) - 0.5
        mx, my = q[:, 0].reshape(len(t), -1), q[:, 1].reshape(len(t), -1)
        s = np.mean([np.minimum(np.abs(cv2.remap(gx, mx, my, cv2.INTER_LINEAR) * float(outward[0]) - cv2.remap(
            gy, mx, my, cv2.INTER_LINEAR) * float(outward[1])), 3.0).mean(0) for gx, gy in fields], axis=0)
        j = int(np.argmax(s))
        far = np.abs(steps - steps[j]) > 0.3
        out.append({"wall": k, "length": round(n, 2), "offset": round(float(steps[j]), 2),
                    "clear": round(float((s[j] - s[far].max()) / (s.std() + 1e-6)), 2)})
    return out


def cloud_height(polygon, points, ground_z, inset=0.8, least=25, bin_m=0.4):
    """Height of the main roof level inside an outline from reconstructed points, or None.

    The main level is the fullest height band of points at least 2.5 m above the ground (points on walls, plants
    and tanks spread over many bands). {"height", "points", "share"}: share of the points within 0.5 m of it."""
    import shapely
    core = polygon.buffer(-inset)
    if core.is_empty:
        return None
    x0, y0, x1, y1 = core.bounds
    p = points[(points[:, 0] > x0) & (points[:, 0] < x1) & (points[:, 1] > y0) & (points[:, 1] < y1)]
    p = p[shapely.contains_xy(core, p[:, 0], p[:, 1])]
    z = p[:, 2] - ground_z
    z = z[z > 2.5]
    if len(z) < least:
        return None
    count, edge = np.histogram(z, np.arange(2.5, z.max() + 2 * bin_m, bin_m))
    pair = count[:-1] + count[1:] if len(count) > 1 else count
    k = int(np.argmax(pair))
    level = float(np.median(z[(z >= edge[k]) & (z <= edge[min(k + 2, len(edge) - 1)])]))
    return {"height": round(level, 2), "points": int(len(z)), "share": round(float((np.abs(z - level) < 0.5).mean()), 2)}
