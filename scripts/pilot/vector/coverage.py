"""Label image -> polygons made of straight, fitted edges. Neighbours share the very same edge.

Pixel outlines are never delivered (plan B row 1). Every boundary between two labels is one arc. An arc is
cut where its direction changes, a line is fitted to each stretch, and corners are where fitted lines meet.
An arc is fitted once and used by both sides, so there can be neither gap nor overlap between neighbours.

Everything here is in pixels (x right, y down, pixel corners on whole numbers).
"""
import math

import numpy as np
import rasterio.features
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge, polygonize, unary_union


class Line:
    """A fitted straight stretch: centre c, unit direction u, length n. `support` is set by snapping."""

    __slots__ = ("c", "u", "n", "support", "shift", "base")

    def __init__(self, c, u, n, support=None, shift=0.0):
        self.c, self.u, self.n = np.asarray(c, float), np.asarray(u, float), float(n)
        self.support, self.shift, self.base = support, shift, None  # base: the stretch before snapping

    @property
    def normal(self):
        return np.array([-self.u[1], self.u[0]])

    def copy(self):
        return Line(self.c.copy(), self.u.copy(), self.n, self.support, self.shift)


def _unit_steps(coords):
    """Middles of the unit steps of a staircase line."""
    c = np.asarray(coords, float)
    d = np.diff(c, axis=0)
    n = np.maximum(1, np.rint(np.abs(d).max(1)).astype(int))
    first = np.concatenate([[0], np.cumsum(n)[:-1]])
    frac = (np.arange(n.sum()) - np.repeat(first, n) + 0.5) / np.repeat(n, n)
    return np.repeat(c[:-1], n, 0) + np.repeat(d, n, 0) * frac[:, None]


def _fit(points, a, b):
    """Total least squares line through points, oriented from a to b."""
    c = points.mean(0)
    if len(points) < 2:
        u = b - a
    else:
        _, vec = np.linalg.eigh(np.cov((points - c).T))
        u = vec[:, 1]
    if u @ (b - a) < 0:
        u = -u
    return c, u / math.hypot(*u)


def _split(p, tol):
    """Douglas-Peucker on an open point row; returns the kept indices."""
    keep, stack = {0, len(p) - 1}, [(0, len(p) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d = p[b] - p[a]
        n = math.hypot(*d)
        q = p[a + 1:b] - p[a]
        off = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / n if n > 1e-9 else np.hypot(*q.T)
        k = int(np.argmax(off))
        if off[k] > tol:
            k += a + 1
            keep.add(k)
            stack += [(a, k), (k, b)]
    return sorted(keep)


def fit_arc(coords, tol, smooth=0.0):
    """Cut a staircase arc into straight stretches and fit a Line to each.

    The work is done on the middles of the pixel steps. They lie within half a pixel of the true line on
    both sides, while the staircase corners themselves would bias a slanted wall outwards.

    smooth: for kerbs, whose drawn line is soft. A short step of at most this size is taken as drawing
    noise, not as a real corner.
    """
    coords = np.asarray(coords, float)
    ring = bool((coords[0] == coords[-1]).all())
    pts = _unit_steps(coords)
    if ring:
        # Begin at a real corner: the point farthest from the middle.
        pts = np.roll(pts, -int(np.argmax(((pts - pts.mean(0)) ** 2).sum(1))), 0)
        pts = np.vstack([pts, pts[:1]])
    else:
        pts = np.vstack([coords[:1], pts, coords[-1:]])
    out, spans, at = [], [], _split(pts, tol)
    for a, b in zip(at, at[1:]):
        trim = 2 if b - a > 12 else 0  # corner pixels are rounded by the renderer
        c, u = _fit(pts[a + trim:b + 1 - trim], pts[a], pts[b])
        out.append(Line(c, u, math.dist(pts[a], pts[b])))
        spans.append(pts[a:b + 1])
    out = _absorb(out, spans, ring, tol)
    if smooth > tol:
        out = _absorb(out, spans, ring, smooth, longest=14.0, beside_longer=False)
    out = _merge(out, max(tol, smooth))
    if ring and len(out) > 4:
        # The start may still lie in the middle of a wall.
        joined = _merge([out[-1], out[0]], tol)
        if len(joined) == 1:
            out = [joined[0], *out[1:-1]]
    return out, ring


def _off(line, points):
    return np.abs((points - line.c) @ line.normal)


def _absorb(lines, spans, ring, tol, longest=9.0, beside_longer=True):
    """Remove short stretches whose points already lie on the two neighbours, extended to their corner.

    Cutting at the farthest point is greedy and can leave such a stub next to a corner.
    """
    if not beside_longer:
        return _absorb_steps(lines, spans, ring, tol, longest)
    i = 0
    while i < len(lines) and len(lines) > (3 if ring else 2):
        if lines[i].n <= longest and (ring or 0 < i < len(lines) - 1):
            a, b = lines[i - 1], lines[(i + 1) % len(lines)]
            if min(a.n, b.n) > lines[i].n and np.minimum(_off(a, spans[i]), _off(b, spans[i])).max() <= tol and \
                    meet([a, b], lines[i].c, lines[i].n / 2 + 3) is not None:
                del lines[i], spans[i]
                i = max(0, i - 1)
                continue
        i += 1
    return lines


def _absorb_steps(lines, spans, ring, tol, longest):
    """Replace runs of short steps by one line where all their points stay within tol of it."""
    out, kept, i = [], [], 0
    while i < len(lines):
        j, best = i, None
        pts = spans[i]
        while j + 1 < len(lines) and (lines[j].n <= longest or lines[j + 1].n <= longest):
            j += 1
            pts = np.vstack([pts, spans[j]])
            if math.dist(pts[0], pts[-1]) < 1e-9:
                break
            c, u = _fit(pts, pts[0], pts[-1])
            ln = Line(c, u, math.dist(pts[0], pts[-1]))
            if _off(ln, pts).max() > tol:
                break
            best = (j, ln, pts)
        if best:
            i = best[0] + 1
            out.append(best[1])
            kept.append(best[2])
        else:
            out.append(lines[i])
            kept.append(spans[i])
            i += 1
    if ring and len(out) < 3:
        return lines
    spans[:] = kept
    return out


def _merge(lines, tol):
    """Join neighbouring stretches that are one straight wall."""
    out = lines[:1]
    for ln in lines[1:]:
        a = out[-1]
        if a.u @ ln.u > math.cos(math.radians(4)) and abs(a.normal @ (ln.c - a.c)) < tol and \
                abs(ln.normal @ (a.c - ln.c)) < tol:
            n = a.n + ln.n
            u = a.u * a.n + ln.u * ln.n
            out[-1] = Line((a.c * a.n + ln.c * ln.n) / n, u / math.hypot(*u), n)
        else:
            out.append(ln)
    return out


def meet(lines, near, reach):
    """Best common point of two or more lines, or None if they are too parallel or meet too far from `near`."""
    m = np.zeros((2, 2))
    v = np.zeros(2)
    for ln in lines:
        k = np.outer(ln.normal, ln.normal)
        m += k
        v += k @ ln.c
    if np.linalg.eigvalsh(m)[0] < 0.01:
        return None
    p = np.linalg.solve(m, v)
    return p if math.dist(p, near) <= reach else None


def corner(a, b, reach):
    """Where stretch a ends and stretch b starts."""
    pa, pb = a.c + a.u * a.n / 2, b.c - b.u * b.n / 2
    mid = (pa + pb) / 2
    p = meet([a, b], mid, reach)
    if p is not None:
        return [p]
    pa, pb = (ln.c + ln.u * (ln.u @ (mid - ln.c)) for ln in (a, b))
    return [(pa + pb) / 2] if math.dist(pa, pb) < 1 else [pa, pb]


def align(lines, axis, max_deg, max_off):
    """Turn a stretch onto the main axis (or square to it), only if no point of it moves more than max_off."""
    for ln in lines:
        ang = math.atan2(ln.u[1], ln.u[0])
        off = (ang - axis + math.pi / 4) % (math.pi / 2) - math.pi / 4
        if abs(math.degrees(off)) <= max_deg and abs(math.sin(off)) * ln.n / 2 <= max_off:
            ln.u = np.array([math.cos(ang - off), math.sin(ang - off)])


def main_axis(lines):
    """Length-weighted direction, modulo 90 degrees (radians)."""
    z = sum(ln.n * np.exp(4j * math.atan2(ln.u[1], ln.u[0])) for ln in lines)
    return float(np.angle(z)) / 4 if abs(z) > 0 else 0.0


class Coverage:
    """Arcs, nodes and faces of a label image."""

    def __init__(self, labels, tol=1.2, inner_tol=None, outer=(), kerb_smooth=0.0):
        """inner_tol: tolerance for arcs between two labels that are both not in `outer` (split lines).
        kerb_smooth: see fit_arc; for arcs between an `outer` label and nothing."""
        self.tol, self.outer = tol, set(outer)
        shapes = [(shapely.geometry.shape(g), int(v)) for g, v in
                  rasterio.features.shapes(labels.astype(np.int32), mask=labels > 0, connectivity=4)]
        self.labels = labels
        net = unary_union([p.boundary for p, _ in shapes])
        merged = linemerge(net) if net.geom_type != "LineString" else net
        arcs = [np.asarray(a.coords) for a in getattr(merged, "geoms", [merged])]
        self.arcs = sorted(arcs, key=lambda c: tuple(c.min(0)) + tuple(c[0]) + (len(c),))
        self.sides = [self._sides(c) for c in self.arcs]
        self.fitted, self.ring, self.offset = [], [], np.zeros(2)
        arcs, all_sides, self.arcs, self.sides = self.arcs, self.sides, [], []
        for c, sides in zip(arcs, all_sides):
            inner = inner_tol is not None and not set(sides) & {0, *outer}
            how = inner_tol if inner else tol, 0.0 if set(sides) - {0, *outer} else kerb_smooth
            lines, _ = fit_arc(c, *how)
            for piece in _cut_long(c, lines):
                lines, ring = fit_arc(piece, *how)
                self.arcs.append(piece)
                self.sides.append(sides)
                self.fitted.append(lines)
                self.ring.append(ring)

    def translate(self, shift):
        """Move everything by a common offset, for example between two maps."""
        self.offset = self.offset + shift
        self.arcs = [c + shift for c in self.arcs]
        for lines in self.fitted:
            for ln in lines:
                ln.c = ln.c + shift

    def shift_arc(self, i, d):
        """Move the fitted lines of one arc; corners with arcs that did not move are solved again later."""
        for ln in self.fitted[i]:
            ln.c = ln.c + d

    def _sides(self, c):
        """The two labels next to an arc, read half a pixel to each side of its first step."""
        d = c[1] - c[0]
        d = d / np.abs(d).max()
        m, n = c[0] + d / 2, np.array([-d[1], d[0]]) / 2
        return tuple(sorted(self._label(m + s * n) for s in (1, -1)))

    def _label(self, p):
        x, y = int(math.floor(p[0])), int(math.floor(p[1]))
        h, w = self.labels.shape
        return int(self.labels[y, x]) if 0 <= x < w and 0 <= y < h else 0

    def lines_of(self):
        """{label: every Line on its outline}"""
        out = {}
        for lines, sides in zip(self.fitted, self.sides):
            for s in set(sides) - {0}:
                out.setdefault(s, []).extend(lines)
        return out

    def _node_points(self, fitted, level, reach):
        ends, plain = {}, set()
        for i, (c, ring) in enumerate(zip(self.arcs, self.ring)):
            if not ring:
                ends.setdefault(tuple(c[0]), []).append(fitted[i][0])
                ends.setdefault(tuple(c[-1]), []).append(fitted[i][-1])
                if level[i] <= 0:
                    plain |= {tuple(c[0]), tuple(c[-1])}
        out = {}
        for p, lines in ends.items():
            q = meet(lines, p, reach) if len(lines) > 1 else None
            if q is None:
                on = [ln.c + ln.u * (ln.u @ (np.array(p) - ln.c)) for ln in lines]
                q = np.mean(on, 0)
                if math.dist(q, p) > reach:
                    q = np.array(p)
            out[p] = np.array(p) if p in plain else q
        return out

    def _coords(self, i, fitted, nodes, reach):
        lines = fitted[i]
        inner = [p for a, b in zip(lines, lines[1:]) for p in corner(a, b, reach)]
        if self.ring[i]:
            pts = corner(lines[-1], lines[0], reach) + inner if len(lines) > 2 else list(self._plain(i))
            pts = np.array(pts)
            return np.vstack([pts, pts[:1]])
        return np.array([nodes[tuple(self.arcs[i][0])], *inner, nodes[tuple(self.arcs[i][-1])]])

    def _plain(self, i, level=0):
        c = self.arcs[i]
        if level == 0:
            c = np.asarray(LineString(c).simplify(self.tol).coords)
        return c[:-1] if self.ring[i] else c

    def polygons(self, fitted=None, reach=10.0, min_edge=0.0, rounds=80):
        """{label: polygon}. No two outlines cross or overlap.

        Moving edges one by one can fold an outline or push it over its neighbour. Every arc that crosses
        itself or another arc loses its snapping, first only next to the crossing, then as a whole, and at
        last its fitting. Arcs elsewhere are not touched.
        self.level tells what is left per arc: 2 snapped, 1 fitted, 0 plain simplified outline, -1 the pixel outline (never crosses).
        """
        snapped = fitted is not None
        fitted = list(fitted) if snapped else list(self.fitted)
        level = [2 if snapped else 1] * len(self.arcs)
        size = np.bincount(self.labels.ravel())
        for _ in range(rounds):
            nodes = self._node_points(fitted, level, reach)
            lines = []
            for i in range(len(self.arcs)):
                if level[i] > 0:
                    c = _tidy(self._coords(i, fitted, nodes, reach), self.ring[i], min_edge)
                else:
                    c = self._plain(i, level[i])
                    c = np.vstack([c, c[:1]]) if self.ring[i] else np.vstack(
                        [nodes[tuple(self.arcs[i][0])], c[1:-1], nodes[tuple(self.arcs[i][-1])]])
                lines.append(c)
            where = _crossing_arcs(lines)
            bad = set(where)
            faces, wrong = self._faces(lines, size)
            if not any(level[i] > -1 for i in bad):
                bad |= {i for i, s in enumerate(self.sides) if set(s) & wrong}
            worse = [i for i in sorted(bad) if level[i] > -1]
            if not worse:
                break
            for i in worse:
                if level[i] == 2 and where.get(i):
                    changed = _unsnap(fitted[i], where[i])
                    if changed:
                        fitted[i] = changed
                        continue
                level[i] -= 1
                if level[i] == 1:
                    fitted[i] = self.fitted[i]
        self.final = lines
        self.level, self.lines_out, self.failed, self.crossing = level, fitted, sorted(wrong), sorted(bad)
        return faces

    def _faces(self, lines, size):
        mine = {}
        for c, sides in zip(lines, self.sides):
            if sides[0] != sides[1] and len(c) > 1:
                for s in set(sides) - {0}:
                    mine.setdefault(s, []).append(c)
        faces, wrong = {}, set()
        for lab, arcs in mine.items():
            net = unary_union([LineString(c) for c in arcs])
            polys = list(polygonize(getattr(net, "geoms", [net])))
            shape = max(polys, key=lambda p: Polygon(p.exterior).area, default=None)
            if shape is None or not shape.is_valid or lab not in self.outer and abs(shape.area - size[lab]) > max(0.3 * size[lab], 15):
                wrong.add(lab)
            else:
                faces[lab] = shape
        return faces, wrong


def _unsnap(lines, points, near=4.0):
    """Undo the snapping of the stretches close to the given points. None if there is nothing to undo."""
    out, changed = [], False
    for ln in lines:
        close = False
        if ln.base is not None and ln.shift is not None:
            seg = LineString([ln.c - ln.u * ln.n / 2, ln.c + ln.u * ln.n / 2])
            close = any(seg.distance(Point(p)) <= near for p in points)
        if close:
            back = ln.base.copy()
            back.support, back.shift = ln.support, None
            out.append(back)
            changed = True
        else:
            out.append(ln)
    return out if changed else None


def _crossing_arcs(lines):
    """{arc: crossing points} for arcs that cross themselves, or touch another arc anywhere but at a common end."""
    net = [LineString(c) if len(c) > 1 else Point(c[0]) for c in lines]
    bad = {}
    for i, g in enumerate(net):
        if g.geom_type == "LineString" and not g.is_simple:
            count = {}
            for part in getattr(unary_union(g), "geoms", []):
                for p in (part.coords[0], part.coords[-1]):
                    count[p] = count.get(p, 0) + 1
            bad[i] = [p for p, n in count.items() if n > 2]
    tree = shapely.STRtree(net)
    for i, j in tree.query(net, predicate="intersects").T.tolist():
        if i < j:
            ends = {tuple(net[i].coords[k]) for k in (0, -1)} & {tuple(net[j].coords[k]) for k in (0, -1)}
            x = net[i].intersection(net[j])
            hit = [g.coords[0] for g in getattr(x, "geoms", [x])
                   if g.length > 1e-6 or not any(math.dist(g.coords[0], e) < 1e-6 for e in ends)]
            if hit:
                bad.setdefault(i, []).extend(hit)
                bad.setdefault(j, []).extend(hit)
    return bad


def _tidy(c, ring, min_edge):
    """Drop repeated points and points that make an edge shorter than min_edge; ends of open arcs stay."""
    out = [c[0]]
    for p in c[1:-1]:
        if math.dist(p, out[-1]) > max(min_edge, 1e-6):
            out.append(p)
    while len(out) > (3 if ring else 1) and math.dist(out[-1], c[-1]) <= max(min_edge, 1e-6):
        out.pop()
    out = np.array([*out, c[-1]])
    return out if not ring or len(out) > 3 else c


def _cut_long(coords, lines, most=16, each=8):
    """Cut a very long arc at real corners, so that a fault in one place does not spoil all of it."""
    if len(lines) <= most:
        return [coords]
    at = {0, len(coords) - 1}
    for k in range(each, len(lines) - each // 2, each):
        a = max(range(k - 2, k + 2), key=lambda i: abs(lines[i].normal @ lines[i + 1].u))  # the sharpest one near
        p = corner(lines[a], lines[a + 1], 8)[0]
        at.add(int(np.argmin(((coords - p) ** 2).sum(1))))
    at = sorted(at)
    return [coords[a:b + 1] for a, b in zip(at, at[1:])]


def snap(line, mask, reach, min_support, turn_deg=1.5, prefer_near=0.02):
    """Move a stretch sideways (and turn it slightly) onto a drawn line of the better map.

    `mask` is 1 (or True) on line pixels, less beside them. Support is its mean along the stretch.
    Returns a new Line, or the old one with its support if nothing nearby fits well enough.
    """
    n = max(3, int(line.n))
    t = np.linspace(-line.n / 2 * 0.92, line.n / 2 * 0.92, n)
    turns = np.radians(np.arange(-turn_deg, turn_deg + 0.01, 0.25)) if line.n > 20 else np.zeros(1)
    shifts = np.arange(-reach, reach + 0.25, 0.5)
    h, w = mask.shape
    best = None
    for a in turns:
        u = np.array([line.u[0] * math.cos(a) - line.u[1] * math.sin(a), line.u[0] * math.sin(a) + line.u[1] * math.cos(a)])
        nrm = np.array([-u[1], u[0]])
        p = line.c + t[:, None] * u
        x = np.floor(p[:, 0, None] + shifts * nrm[0]).astype(int)
        y = np.floor(p[:, 1, None] + shifts * nrm[1]).astype(int)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        s = (mask[y.clip(0, h - 1), x.clip(0, w - 1)] * inside).mean(0)
        k = int(np.argmax(s - prefer_near * np.abs(shifts) - 0.01 * abs(math.degrees(a))))
        value = s[k] - prefer_near * abs(shifts[k]) - 0.01 * abs(math.degrees(a))
        if best is None or value > best[0]:
            # Take the middle of the equally good shifts.
            lo = hi = k
            while lo > 0 and s[lo - 1] >= s[k] - 0.1:
                lo -= 1
            while hi < len(s) - 1 and s[hi + 1] >= s[k] - 0.1:
                hi += 1
            d = (shifts[lo] + shifts[hi]) / 2 if hi - lo <= 8 else shifts[k]
            best = (value, s[k], d, u, nrm)
    out = line.copy()
    out.base = line
    _, out.support, d, u, nrm = best
    if out.support >= min_support:
        out.c, out.u, out.shift = line.c + d * nrm, u, float(d)
    else:
        out.shift = None
    return out
