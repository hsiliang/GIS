"""Tasks T13 and T14, geometry part: building outlines and road surface as one shared-edge coverage.

Topology (which building, which road) comes from the current electronic map and its split lines.
Position comes from the 1/1000 map wherever one of its lines runs along an edge; other edges keep the
electronic-map position and are marked so.
"""
import math
from collections import Counter

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon

from . import classes, coverage

ROAD_GAP = 1  # label offset: the road is label (number of buildings + ROAD_GAP)


def build(plain, filled, split_alpha, topo, cfg):
    """All arrays share origin and zoom. Returns outlines in pixels with per-edge evidence."""
    cls, mixed = classes.classify(plain, filled)
    labels = classes.split_buildings(cls == classes.BUILDING, split_alpha)
    n = int(labels.max())
    road_label = n + ROAD_GAP
    labels[cls == classes.ROAD] = road_label
    masks = classes.topo_masks(topo)
    cov = coverage.Coverage(labels, cfg["fit_tol_px"], cfg["split_tol_px"], (road_label,), cfg["kerb_smooth_px"])

    # Straighten: each building's edges onto its own block's main axis, within the tolerance only.
    own = cov.lines_of()
    axis = {lab: coverage.main_axis(lines) for lab, lines in own.items() if lab != road_label}
    for lines, sides in zip(cov.fitted, cov.sides):
        b = [s for s in sides if s not in (0, road_label)]
        if b:
            big = max(b, key=lambda s: sum(ln.n for ln in own[s]))
            coverage.align(lines, axis[big], cfg["axis_deg"], cfg["axis_off_px"])

    walls, kerbs = classes.closeness(masks["black"]), classes.closeness(masks["black"] | masks["red"])

    def snap_all(reach):
        out = []
        for lines, sides in zip(cov.fitted, cov.sides):
            kerb = set(sides) <= {0, road_label}
            mask, least = (kerbs, cfg["kerb_support"]) if kerb else (walls, cfg["wall_support"])
            out.append([x for ln in lines for x in (
                snap_or_split(ln, mask, reach, least, cfg["snap_split_px"]) if ln.n >= cfg["snap_min_px"] else [ln])])
        return out

    # The two maps differ by a common offset. Take it out first; then a short reach is enough and safer.
    first = common_shift(snap_all(cfg["shift_search_px"]))
    if first:
        cov.translate(np.array(first["common_shift_px"]))
    moves = register_blocks(cov, masks["black"], (0, road_label), cfg["block_shift_px"], cfg["block_score"])
    fitted = snap_all(cfg["snap_px"])
    faces = cov.polygons(fitted, min_edge=cfg["min_edge_px"])
    return {"coverage": cov, "faces": faces, "labels": labels, "classes": cls, "road_label": road_label, "masks": masks,
            "evidence": _evidence(cov), "mixed_areas": mixed, "map_shift": first, "block_moves": moves, "after_shift": common_shift(
                [ls for ls, lv in zip(cov.lines_out, cov.level) if lv == 2])}


def _evidence(cov):
    """{label: share of the outer wall (by length) that lies on a line of the 1/1000 map}

    Walls between two units of one row are left out: the split follows the land register and the survey
    map does not draw it. A unit without any outer wall gets the share of its whole outline.
    """
    on, total = {True: Counter(), False: Counter()}, {True: Counter(), False: Counter()}
    for lines, sides, level in zip(cov.lines_out, cov.sides, cov.level):
        outer = bool(set(sides) & {0, *cov.outer})
        for s in set(sides) - {0}:
            for ln in lines:
                total[outer][s] += ln.n
                on[outer][s] += ln.n * (level == 2 and ln.support is not None and ln.shift is not None)
    out = {}
    for s in set(total[True]) | set(total[False]):
        kind = total[True][s] > 0
        out[s] = on[kind][s] / total[kind][s]
    return out


def snap_or_split(line, mask, reach, least, shortest):
    """Snap a stretch; if it does not fit as a whole, try its halves. A gentle curve needs that."""
    whole = coverage.snap(line, mask, reach, least)
    if whole.shift is not None or line.n < 2 * shortest:
        return [whole]
    halves = []
    for sign in (-1, 1):
        half = line.copy()
        half.c, half.n = line.c + sign * line.u * line.n / 4, line.n / 2
        halves += snap_or_split(half, mask, reach, least, shortest)
    good = sum(h.n for h in halves if h.shift is not None)
    return halves if good >= 0.6 * line.n else [whole]


def register_blocks(cov, mask, outer, reach, least_score):
    """Move each block of joined buildings, as one rigid piece, to where its outline fits the drawn walls best.

    The electronic map was traced from photos, so its error is nearly constant within a block but differs
    from block to block. Returns one record per block; a block without a clear fit does not move.
    """
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    use = [[s for s in sides if s not in outer] for sides in cov.sides]
    for labs in use:
        for s in labs:
            parent[find(s)] = find(labs[0])
    groups = {}
    for i, labs in enumerate(use):
        if labs:
            groups.setdefault(find(labs[0]), []).append(i)
    near = np.clip(1 - cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) / 2, 0, 1)
    h, w = mask.shape
    span = np.arange(-reach, reach + 1)
    dx, dy = (a.ravel() for a in np.meshgrid(span, span))
    out = []
    for arcs in (groups[k] for k in sorted(groups)):
        pts = [ln.c + np.arange(-ln.n / 2, ln.n / 2)[:, None] * ln.u for i in arcs for ln in cov.fitted[i] if ln.n > 3]
        rec = {"arcs": len(arcs), "shift_px": [0.0, 0.0], "score": None}
        out.append(rec)
        if not pts:
            continue
        p = np.vstack(pts)
        x = np.floor(p[:, 0, None] + dx).astype(int).clip(0, w - 1)
        y = np.floor(p[:, 1, None] + dy).astype(int).clip(0, h - 1)
        score = near[y, x].mean(0) - 0.008 * np.hypot(dx, dy)
        k, zero = int(np.argmax(score)), int(np.flatnonzero((dx == 0) & (dy == 0))[0])
        rec["score"] = float(score[k])
        if score[k] >= least_score and score[k] >= score[zero] + 0.05:
            d = np.array([dx[k], dy[k]], float)
            rec["shift_px"] = d.tolist()
            for i in arcs:
                cov.shift_arc(i, d)
    return out


def common_shift(arcs, least_px=20):
    """Least-squares common offset (x, y) behind the sideways movement of the snapped edges, or None."""
    rows = [(ln.normal, ln.shift, ln.n) for lines in arcs for ln in lines
            if ln.support is not None and ln.shift is not None and ln.n > least_px]
    if len(rows) < 10:
        return None
    a, b, w = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.sqrt([r[2] for r in rows])
    for _ in range(10):  # reweighted, so that edges caught by a wrong line do not pull
        s, *_ = np.linalg.lstsq(a * w[:, None], b * w, rcond=None)
        w = np.sqrt([r[2] for r in rows]) / np.sqrt(np.maximum(1.0, np.abs(b - a @ s)))
    rest = np.abs(b - a @ s)
    return {"edges": len(rows), "common_shift_px": s.tolist(), "median_abs_px": float(np.median(np.abs(b))),
            "rest_median_px": float(np.median(rest)), "rest_p95_px": float(np.percentile(rest, 95))}


def floor_regions(black_native, codes, least_px=20, most_px=60000):
    """Closed areas of the 1/1000 map that carry a floor code. Zoom-19 pixels.

    Returns (label image, {label: code}). Codes whose area is open (dashed roofs, damaged lines) are left out;
    an area with two different codes takes neither.
    """
    free = (~black_native).astype(np.uint8)
    n, lab, stat, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    size = stat[:, cv2.CC_STAT_AREA]
    found = {}
    for c in codes:
        y, x = int(c["y"]), int(c["x"])
        cut = lab[max(0, y - 6):y + 7, max(0, x - 11):x + 12]
        near = Counter(cut[cut > 0].tolist())
        near = [(k, v) for k, v in near.most_common(3) if size[k] >= least_px]
        if near and near[0][1] >= 40 and size[near[0][0]] <= most_px:
            found.setdefault(near[0][0], []).append(c)
    good = {k: v[0] for k, v in found.items() if len({c["floors"] for c in v}) == 1}
    keep = np.zeros(n, np.int32)
    ids = {k: i for i, k in enumerate(sorted(good), 1)}
    for k, i in ids.items():
        keep[k] = i
    out = keep[lab]
    # Take in the lettering and the drawn walls: grow by the wall thickness, and fill holes.
    for _ in range(2):
        grown = cv2.dilate(out.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)
        out = np.where((out == 0) & black_native, grown, out)
    out = _fill_holes(out)
    return out, {i: good[k] for k, i in ids.items()}


def _fill_holes(lab):
    """Zero areas that touch only one label are lettering inside it."""
    n, comp, stat, _ = cv2.connectedComponentsWithStats((lab == 0).astype(np.uint8), connectivity=4)
    small = np.flatnonzero(stat[:, cv2.CC_STAT_AREA] < 200)
    out = lab.copy()
    for k in small:
        if k == 0:
            continue
        x, y, w, h = stat[k, :4]
        cut = slice(max(0, y - 1), y + h + 1), slice(max(0, x - 1), x + w + 1)
        me = comp[cut] == k
        ring = cv2.dilate(me.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~me
        around = set(lab[cut][ring].tolist()) - {0}
        if len(around) == 1:
            out[cut][me] = around.pop()
    return out


def floors_per_building(labels, count, regions, codes, cfg):
    """{building label: {"floors", "structure", "cover", "parts"}} from the coded areas under each outline.

    The floors of a building are the highest code that still covers a real part of it, so a stair head
    on the roof does not count as a storey but a tower on a podium does.
    """
    on = (labels > 0) & (labels <= count)
    area = np.bincount(labels[on], minlength=count + 1)
    pair, px = np.unique(np.stack([labels[on], regions[on]]), axis=1, return_counts=True)
    inside = {}
    for (b, r), k in zip(pair.T.tolist(), px.tolist()):
        if r:
            inside.setdefault(b, []).append((codes[r]["floors"], k, codes[r]["structure"]))
    out = {}
    for b, rows in inside.items():
        covered = sum(k for _, k, _ in rows)
        by = Counter()
        for f, k, _ in rows:
            by[f] += k
        floors = None
        for f in sorted(by, reverse=True):
            above = sum(k for g, k in by.items() if g >= f)
            if above >= cfg["main_part_share"] * covered or above * cfg["px_m2"] >= cfg["main_part_m2"]:
                floors = f
                break
        kinds = Counter()
        for f, k, s in rows:
            kinds[s] += k
        out[b] = {"floors": floors, "structure": kinds.most_common(1)[0][0], "cover": covered / area[b],
                  "parts": {str(f): round(k / area[b], 3) for f, k in sorted(by.items())}}
    return out


def to_metres(polygon, raster, ndigits=3):
    """Pixel polygon to metres, exterior counter-clockwise. Equal points stay equal, so shared edges do too."""
    def ring(r):
        x, y = raster.to_metres(*np.asarray(r.coords).T)
        return np.round(np.column_stack([x, y]), ndigits)
    return shapely.geometry.polygon.orient(Polygon(ring(polygon.exterior), [ring(r) for r in polygon.interiors]))


def angle_of(line):
    return math.degrees(math.atan2(line.u[1], line.u[0]))
