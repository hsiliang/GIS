#!/usr/bin/env python3
"""Heights of street fronts from a video made while walking.

  street.py WORK ANCHORS.json [--out FILE]     WORK/model.npz comes from sfm.py

ANCHORS: [{"picture": "00212.jpg", "x": .., "y": ..}], at least two places read from street signs, good to about
15 m, in map metres relative to the frame offset. They only start the search. Position, direction and SCALE then come
from laying the reconstructed fronts on the building outlines, one window of the walk at a time, because a long
reconstruction bends slowly. Both sides of the street are seen, so its width fixes the scale.

A front is taken only if points reach its top on several pictures; the result is a height of the front (eaves or
parapet), not of anything set back on the roof. Compare with known heights before use: main() prints that.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pilot.common.atomic import read_json, write_json  # noqa: E402


CAMERA = 1.35  # metres above the pavement: found on the surest windows of the first walk; each window may differ by 12 %


def up_direction(right, ahead):
    """Up, from the sideways axes of the pictures (held level on average) and the walking direction."""
    m = right.T @ right + 2.0 * len(right) * np.outer(ahead, ahead)
    return np.linalg.eigh(m)[1][:, 0]


def level(centres, rotation, points):
    """Turn the model so that z is up (unit scale kept)."""
    ahead = centres[-1] - centres[0]
    up = up_direction(rotation[:, 0], ahead / np.linalg.norm(ahead))
    if np.mean(rotation[:, 1] @ up) > 0:  # the picture's y axis points down
        up = -up
    x = np.cross([0.0, 1.0, 0.0], up)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0])
    r = np.array([x, np.cross(up, x), up])
    return centres @ r.T, points @ r.T, r


def similarity(a, b, w=None):
    """(complex factor, complex shift) with b ~ f a + t for points of the plane."""
    a, b = a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]
    w = np.ones(len(a)) if w is None else w
    ma, mb = (w * a).sum() / w.sum(), (w * b).sum() / w.sum()
    f = (w * np.conj(a - ma) * (b - mb)).sum() / (w * np.abs(a - ma) ** 2).sum()
    return f, mb - f * ma


def put(f, t, xy):
    z = f * (xy[:, 0] + 1j * xy[:, 1]) + t
    return np.column_stack([z.real, z.imag])


def upright(xy, z, cell=0.3, tall=2.0):
    """Places where points stand above each other over at least `tall` metres: walls, not wires or plants."""
    key = np.floor(xy / cell).astype(np.int64)
    _, back = np.unique(key, axis=0, return_inverse=True)
    back = back.ravel()
    lo, hi, n = np.full(back.max() + 1, np.inf), np.full(back.max() + 1, -np.inf), np.bincount(back)
    np.minimum.at(lo, back, z)
    np.maximum.at(hi, back, z)
    keep = (hi - lo > tall) & (n >= 4)
    mean = np.column_stack([np.bincount(back, xy[:, i]) / n for i in (0, 1)])
    return mean[keep]


class Fronts:
    """Nearness to the outer walls as a picture, for quick searching."""

    def __init__(self, lines, bounds, houses=(), cell=0.25, soft=0.6):
        import cv2
        self.x, self.y, self.cell = bounds[0], bounds[1], cell
        shape = [math.ceil((bounds[i + 2] - bounds[i]) / cell) + 1 for i in (1, 0)]
        im = np.ones(shape, np.uint8)
        for g in lines:
            a = ((np.array(g.coords) - [self.x, self.y]) / cell).round().astype(np.int32)
            cv2.line(im, tuple(map(int, a[0])), tuple(map(int, a[1])), 0, 1)
        self.free = np.ones(shape, np.float32)  # where a person can walk: not inside a house, 1 m of doubt at its edge
        for g in houses:
            for p in shapely.get_parts(shapely.buffer(g, -1.0)):
                if not p.is_empty:
                    cv2.fillPoly(self.free, [((np.array(p.exterior.coords) - [self.x, self.y]) / cell).round().astype(np.int32)], 0.0)
        d = cv2.distanceTransform(im, cv2.DIST_L2, 5) * cell
        self.near = np.exp(-0.5 * (d / soft) ** 2).astype(np.float32)

    def score(self, xy, dx, dy, picture=None):
        """Mean nearness for every pair of shifts: array (len(dx),)."""
        near = self.near if picture is None else picture
        c = ((xy[None, :, 0] + dx[:, None] - self.x) / self.cell + 0.5).astype(np.int32)
        r = ((xy[None, :, 1] + dy[:, None] - self.y) / self.cell + 0.5).astype(np.int32)
        ok = (c >= 0) & (r >= 0) & (c < near.shape[1]) & (r < near.shape[0])
        return np.where(ok, near[np.clip(r, 0, near.shape[0] - 1), np.clip(c, 0, near.shape[1] - 1)], 0).mean(1)


def search(xy, walk, fronts, ahead, reach=45.0, side=20.0, bend=9.0):
    """Best (turn and scale about the middle, shift), its score, and the best score more than 5 m away along the
    street: if that is nearly as good, the place is not certain."""
    mid = xy.mean(0)
    u, way = xy - mid, walk[::6] - mid
    if len(u) > 900:
        u = u[np.random.default_rng(0).permutation(len(u))[:900]]
    across = np.array([-ahead[1], ahead[0]])

    def trial(grow, turn, along, over):
        a, o = (v.ravel() for v in np.meshgrid(along, over, indexing="ij"))
        c, n = math.cos(turn) * grow, math.sin(turn) * grow
        m, dx, dy = np.array([[c, n], [-n, c]]), a * ahead[0] + o * across[0], a * ahead[1] + o * across[1]
        v = fronts.score(u @ m + mid, dx, dy)
        v = np.where(fronts.score(way @ m + mid, dx, dy, fronts.free) >= 0.85, v, 0.0)  # nobody walks through houses
        return v, a, o
    top, all_best = (-1.0,), {}
    for grow in np.arange(0.88, 1.13, 0.04):
        for turn in np.radians(np.arange(-bend, bend + 0.1, 1.5)):
            v, a, o = trial(grow, turn, np.arange(-reach, reach + 0.1, 1.0), np.arange(-side, side + 0.1, 0.75))
            k = int(np.argmax(v))
            if v[k] > top[0]:
                top = (float(v[k]), grow, turn, a[k], o[k])
            for m, w in zip(a, v):
                all_best[m] = max(all_best.get(m, 0), float(w))
    rival = max((w for m, w in all_best.items() if abs(m - top[3]) > 5), default=0.0)
    first = top[0]
    for dg, dt, da in ((0.02, 0.75, 0.5), (0.01, 0.3, 0.25), (0.004, 0.1, 0.12)):
        _, g0, t0, a0, o0 = top
        for grow in g0 + dg * np.arange(-2, 3):
            for turn in t0 + math.radians(dt) * np.arange(-2, 3):
                v, a, o = trial(grow, turn, a0 + da * np.arange(-3, 4), o0 + da * np.arange(-3, 4))
                k = int(np.argmax(v))
                if v[k] > top[0]:
                    top = (float(v[k]), grow, turn, a[k], o[k])
    _, grow, turn, along, over = top
    f = grow * np.exp(1j * turn)
    shift = along * ahead + over * across
    m = mid[0] + 1j * mid[1]
    return f, m + shift[0] + 1j * shift[1] - f * m, top[0], rival / max(first, 1e-9), along, over


def even_pace(centres, pace=1.2, half=20):
    """The walk with every step scaled to a usual walking pace. A reconstruction can change its scale where the
    view was blocked for a moment, and cuts in the video make jumps; the pace of the person changes much less."""
    d = np.diff(centres, axis=0)
    size = np.linalg.norm(d, axis=1)
    usual = np.array([np.median(size[max(0, i - half):i + half + 1]) for i in range(len(size))])
    d = d * (pace / usual * np.minimum(1, 2 * usual / np.maximum(size, 1e-12)))[:, None]
    return np.vstack([np.zeros(centres.shape[1]), np.cumsum(d, axis=0)])


def outer_lines(outlines):
    """Outer walls of whole rows, cut into straight pieces: party walls are never seen from the street."""
    row = shapely.union_all([g.buffer(0.25, join_style="mitre") for g in outlines]).buffer(-0.25, join_style="mitre")
    out = []
    for p in shapely.get_parts(row):
        c = shapely.get_coordinates(p.exterior.simplify(0.15))
        out += [shapely.LineString(s) for s in zip(c, c[1:]) if np.hypot(*(s[1] - s[0])) > 1.0]
    return np.array(out)


def front_height(piece, xy, z, seen, ground, least=12):
    """Top of the points on one front wall, or None. Needs points all the way up, not only one sign."""
    d = shapely.distance(shapely.points(xy), piece)
    along = shapely.line_locate_point(piece, shapely.points(xy))
    ok = (d < 0.9) & (along > 0.7) & (along < piece.length - 0.7) & (seen >= 4)  # away from the neighbours
    h = np.sort(z[ok] - ground)
    h = h[h > 2.5]
    if len(h) < least:
        return None
    steps = np.diff(h)
    gap = np.flatnonzero(steps > 3.5)  # a wire, a lamp or a far tower above an empty stretch
    if len(gap):
        h = h[:gap[0] + 1]
    if len(h) < least:
        return None
    return {"height": round(float(np.mean(h[-3:])), 2), "points": int(len(h)), "filled": round(float(len(np.unique((h // 1.5)))) / max(1, h[-1] // 1.5), 2)}


def windows(centres, size=130, step=45, jump=1.35):
    """Parts of the walk inside which the scale of the model does not change."""
    d = np.linalg.norm(np.diff(centres, axis=0), axis=1)
    usual = np.array([np.median(d[max(0, i - 12):i + 13]) for i in range(len(d))])
    early, late = usual[np.maximum(0, np.arange(len(d)) - 15)], usual[np.minimum(len(d) - 1, np.arange(len(d)) + 15)]
    cut = (np.maximum(early / late, late / early) > jump) | (d > 12 * usual)
    out, i, n = [], 0, len(centres)
    while i < n - 1:
        while i < n - 1 and cut[i]:
            i += 1
        j = i
        while j < n - 1 and not cut[j]:
            j += 1
        if j - i >= 35:
            at = i
            while True:
                out.append((at, min(at + size, j)))
                if at + size >= j:
                    break
                at += step
        i = j + 1
    return out


def run(model, anchors, outlines):
    """{building id: [measurements]}, list of windows."""
    names = [str(n) for n in model["names"]]
    rot, pts, seen = model["rotation"], model["points"], model["seen"]
    good = (model["error"] < 1.6) & (seen >= 3)
    pts, seen = pts[good], seen[good]
    cen = -np.einsum("nji,nj->ni", rot, model["translation"])
    at = {n: i for i, n in enumerate(names)}
    known = [(at[a["picture"]], a["x"], a["y"]) for a in anchors if a["picture"] in at]
    if len(known) < 2:
        raise SystemExit("fewer than two anchors are in the model")
    k = np.array([i for i, _, _ in known])
    ids = list(outlines)
    shapes = np.array([outlines[i] for i in ids])
    paced = even_pace(level(cen, rot, pts[:1])[0][:, :2])
    guess = put(*similarity(paced[k], np.array([q[1:] for q in known])), paced)
    everything, near_wall = shapely.STRtree(shapes), {}
    parts = []
    for a, b in windows(cen):
        c = cen[a:b]
        unit = np.median(np.linalg.norm(np.diff(c, axis=0), axis=1))  # about 1.2 m, a walking step per second
        near = np.min([np.linalg.norm(pts - q, axis=1) for q in c[::6]], axis=0)
        keep = near < 35 * unit
        lc, lp, turn = level(c, rot[a:b], pts[keep])
        foot = np.median(lc[:, 2])
        beside = np.min([np.hypot(*(lp[:, :2] - q[:2]).T) for q in lc[::4]], axis=0) < 5 * unit
        under = lp[beside & (lp[:, 2] < foot - 0.5 * unit) & (lp[:, 2] > foot - 2.5 * unit), 2]
        if len(under) < 50:
            continue
        ground = float(np.median(under))
        parts.append({"a": a, "b": b, "lc": lc, "lp": lp, "seen": seen[keep], "ground": ground, "turn": turn, "scale": CAMERA / (foot - ground)})

    def fit(w, start, reach, side, bend, scale=None):
        """Lay one window on the map, beginning at the places `start` of its pictures."""
        f, t = similarity(w["lc"], start)
        mid, want = start.mean(0) @ [1, 1j], scale or w["scale"]
        f, t = f * want / abs(f), mid + (t - mid) * want / abs(f)
        t = mid - f * (w["lc"][:, :2].mean(0) @ [1, 1j])
        h = (w["lp"][:, 2] - w["ground"]) * want
        stand = upright(put(f, t, w["lp"][h > 3.0][:, :2]), h[h > 3.0])
        if len(stand) < 60:
            return None
        box = shapely.MultiPoint(start).buffer(75 + reach)
        some = everything.query(box)
        key = tuple(np.round(box.bounds, -1))
        if key not in near_wall:
            x0, y0, x1, y1 = box.bounds
            near_wall[key] = Fronts(outer_lines(shapes[some]), (x0 - 20, y0 - 20, x1 + 20, y1 + 20), shapes[some])
        ahead = start[-1] - start[0]
        g, move, share, rival, along, over = search(stand, start, near_wall[key], ahead / (np.hypot(*ahead) + 1e-9), reach, side, bend)
        return {"f": g * f, "t": g * t + move, "share": share, "rival": rival, "along": along, "over": over, "some": some}
    for w in parts:
        w["fit"] = fit(w, guess[w["a"]:w["b"]], 45.0, 20.0, 9.0)
    done = set()
    parts = [w for w in parts if w["fit"]]
    while len(done) < len(parts):  # from the surest window outwards: its neighbours share pictures with it
        k = max((i for i in range(len(parts)) if i not in done), key=lambda i: parts[i]["fit"]["share"])
        done.add(k)
        for way in (1, -1):
            i = k + way
            while 0 <= i < len(parts) and i not in done:
                w, v = parts[i], parts[i - way]
                both = range(max(w["a"], v["a"]), min(w["b"], v["b"]))
                if len(both) < 25:
                    break
                # carry the placement of the neighbour over: through the pictures both contain
                there = put(v["fit"]["f"], v["fit"]["t"], v["lc"][[j - v["a"] for j in both]])
                f, t = similarity(w["lc"][[j - w["a"] for j in both]], there)
                new = fit(w, put(f, t, w["lc"]), 6.0, 3.0, 3.0, abs(f))
                if new is None:
                    break
                w["fit"] = {**new, "carried": True}
                done.add(i)
                i += way
    found, record = {}, []
    for w in parts:
        q, a, b = w["fit"], w["a"], w["b"]
        scale, some = abs(q["f"]), q["some"]
        xy, z = put(q["f"], q["t"], w["lp"][:, :2]), w["lp"][:, 2] * scale
        walk = put(q["f"], q["t"], w["lc"][:, :2])
        path, ground = shapely.LineString(walk), w["ground"] * scale
        record.append({"from": names[a], "to": names[b - 1], "share_on_walls": round(q["share"], 3), "rival": round(q["rival"], 3), "carried": q.get("carried", False),
                       "along": round(float(q["along"]), 1), "over": round(float(q["over"]), 1), "metres_per_unit": round(float(scale), 2),
                       "camera_above_ground": round(float(np.median(w["lc"][:, 2]) * scale - ground), 2), "walk_m": round(path.length, 1),
                       "place": {"f": [q["f"].real, q["f"].imag], "t": [q["t"].real, q["t"].imag], "turn": w["turn"].tolist(), "ground": w["ground"]},
                       "start": walk[0].round(1).tolist(), "end": walk[-1].round(1).tolist()})
        for i in some:
            if shapely.distance(shapes[i], path) > 32:
                continue
            c2 = shapely.get_coordinates(shapes[i].exterior)
            for p, r in zip(c2, c2[1:]):
                edge = shapely.LineString([p, r])
                if edge.length < 2.5:
                    continue
                look = shapely.shortest_line(path, shapely.Point((p + r) / 2))
                if shapely.intersects(look, shapes[some]).sum() > 1 or shapely.intersection(look, shapes[i]).length > 0.3:
                    continue  # not seen from the walk
                e = front_height(edge, xy, z, w["seen"], ground)
                if e:
                    found.setdefault(ids[i], []).append({**e, "window": len(record) - 1, "length": round(edge.length, 1), "across": round(path.distance(edge), 1), "share": round(q["share"], 3), "rival": round(q["rival"], 3)})
    return found, record


def usable(measured, least_across=10.0, rival=0.85):
    """One height for a building from its measurements, or None. Only fronts across the street: on the walker's own
    side, arcades and awnings hide the upper floors. Two windows must agree, and their place must be certain."""
    m = [e for e in measured if e["across"] >= least_across and e["rival"] <= rival and e["points"] >= 25 and e["filled"] >= 0.8]
    h = [e["height"] for e in m]
    if len({e["window"] for e in m}) < 2 or max(h) - min(h) > 1.5:
        return None
    return round(float(np.median(h)), 2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("anchors", type=Path)
    ap.add_argument("--buildings", type=Path, default=Path("data/local/p1/layers/refined/buildings.geojson"))
    a = ap.parse_args(argv)
    feats = read_json(a.buildings)["features"]
    outlines = {f["properties"]["building_id"]: shapely.geometry.shape(f["geometry"]) for f in feats}
    props = {f["properties"]["building_id"]: f["properties"] for f in feats}
    found, record = run(np.load(a.work / "model.npz"), read_json(a.anchors), outlines)
    write_json(a.work / "fronts.json", {"windows": record, "fronts": found, "heights": {b: v for b, m in found.items() if (v := usable(m)) is not None}})
    for r in record:
        print({k: v for k, v in r.items() if k != "place"})
    rows = []
    for b, m in found.items():
        value = usable(m)
        if value is None:
            continue
        word = next((e["confidence"] for e in reversed(props[b].get("provenance", [])) if e["attribute"] == "height"), "")
        rows.append((value - props[b]["height"], word, b))
    for word in sorted({str(r[1]) for r in rows}):
        d = np.array([r[0] for r in rows if str(r[1]) == word])
        print(word, len(d), "median difference", round(float(np.median(d)), 2), "median size", round(float(np.median(np.abs(d))), 2))


if __name__ == "__main__":
    import shapely.geometry  # noqa: F401
    main()
