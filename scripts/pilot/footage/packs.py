#!/usr/bin/env python3
"""Evidence packs: for each building beside a placed walk, several captures and a ruled view of its street wall.

  packs.py WORK VIDEO OUT [--only ID ...]

WORK as for street.py, after fronts.json. For every wall that the walk sees: up to seven views from different places
(left, middle, right), each taken from the sharpest video frame near that second, and two straightened views with a
metre grid (x from the left end of the wall as seen from the street, z above the ground), so that sizes can be read.
The captures are private and only for study: nothing of them is used as texture.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import shapely
import shapely.geometry
from shapely.geometry.polygon import orient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pilot.common.atomic import read_json, write_json  # noqa: E402
from pilot.footage.fronts import Window  # noqa: E402

SIZE = (1920, 1080)


def walls(shapes, walk, reach=32.0, least=2.0):
    """{building: [(left, right, distance)]}: walls that look at the walk with nothing in between."""
    ids, all_ = list(shapes), list(shapes.values())
    tree, out = shapely.STRtree(all_), {}
    for k in tree.query(walk.buffer(reach)):
        rows = []
        g = all_[k] if all_[k].geom_type == "Polygon" else max(all_[k].geoms, key=lambda p: p.area)
        c = shapely.get_coordinates(orient(g.simplify(0.15)).exterior)
        for p, q in zip(c, c[1:]):
            length = np.hypot(*(q - p))
            sight = shapely.shortest_line(walk, shapely.Point((p + q) / 2))
            if length < least or not 0.5 < sight.length < reach:
                continue
            v = np.subtract(*shapely.get_coordinates(sight))
            if v @ np.array([q[1] - p[1], p[0] - q[0]]) / length / np.hypot(*v) < 0.3:
                continue
            if all(shapely.intersection(sight, all_[j]).length < 0.3 for j in tree.query(sight)):
                rows.append((p, q, float(sight.length)))  # outline runs anticlockwise: p is on the left as seen from outside
        if rows:
            out[ids[k]] = rows
    return out


def views(windows, a, b, height, most=7, step=6.0):
    """[(score, window, picture index, pixels of the four corners, side)], from different directions."""
    mid, u = (a + b) / 2, (b - a) / np.hypot(*(b - a))
    n, rows, used = np.array([u[1], -u[0]]), [], set()
    top = min(height, 9.0)
    corners = np.array([[*a, top], [*b, top], [*b, 0], [*a, 0]])
    for w in windows:
        for i, c in zip(w.index, w.walk):
            d = c[:2] - mid
            far = np.hypot(*d)
            if far > 40 or d @ n < 0.5 or (w.names[i]) in used:
                continue
            px, depth = w.pixels(i, corners)
            if (depth < 0.7).any():
                continue
            seen = shapely.Polygon(px).buffer(0)
            part = seen.intersection(shapely.box(0, 0, *SIZE)).area
            if part < 9000:
                continue
            used.add(w.names[i])
            rows.append((part / max(seen.area, 1) * min(part, 4e5) ** 0.5 * (0.3 + d @ n / far), w, i, px, float(np.degrees(np.arctan2(d @ u, d @ n)))))
    out = []
    for r in sorted(rows, key=lambda r: -r[0]):
        if all(abs(r[4] - s[4]) > step for s in out):
            out.append(r)
        if len(out) == most:
            break
    return sorted(out, key=lambda r: r[4])


def sharpest(video, second, span=0.2):
    """The sharpest frame within +-span seconds."""
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, second - span) * 1000)
    best = None
    for k in range(int(2 * span * cap.get(cv2.CAP_PROP_FPS))):
        ok, im = cap.read()
        if not ok:
            break
        if k % 2 == 0:
            s = cv2.Laplacian(cv2.cvtColor(im[300:800, 400:1500], cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
            if best is None or s > best[0]:
                best = (s, im)
    return None if best is None else best[1]


def capture(im, px, name):
    """The part of the frame round the wall, enlarged; red ticks mark the wall's corners."""
    x0, y0 = np.maximum(px.min(0) - 90, 0)
    x1, y1 = np.minimum(px.max(0) + 90, SIZE)
    y0 = max(0.0, y0 - 200)
    cut = im[int(y0):int(y1), int(x0):int(x1)].copy()
    k = min(1600 / cut.shape[1], 1400 / cut.shape[0], 3.0)
    cut = cv2.resize(cut, None, fx=k, fy=k, interpolation=cv2.INTER_LANCZOS4)
    for p in (px - [int(x0), int(y0)]) * k:
        cv2.drawMarker(cut, tuple(int(v) for v in np.clip(p, -1e4, 1e4)), (0, 0, 255), cv2.MARKER_CROSS, 26, 2)
    cv2.putText(cut, name, (8, 26), 0, 0.8, (0, 0, 255), 2)
    return cut


def ruled(im, window, i, a, b, height, name):
    """Straightened wall with a metre grid. The ground is 0.5 m below the picture's zero line to show steps."""
    length, low = float(np.hypot(*(b - a))), -0.5
    cell = max(length / 1700, height / 1300, 0.006)
    w, h = int(length / cell), int((height - low) / cell)
    px, depth = window.pixels(i, np.array([[*a, height], [*b, height], [*b, low], [*a, low]]))
    if (depth < 0.3).any():
        return None
    flat = cv2.warpPerspective(im, cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(px)), (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    for x in range(int(length) + 1):
        cv2.line(flat, (int(x / cell), 0), (int(x / cell), h), (255, 255, 0), 1)
        cv2.putText(flat, str(x), (int(x / cell) + 2, h - 4), 0, 0.6, (0, 0, 255), 2)
    for z in range(int(height) + 1):
        y = int((height - z) / cell)
        cv2.line(flat, (0, y), (w, y), (255, 255, 0), 1)
        cv2.putText(flat, str(z), (2, y - 3), 0, 0.6, (0, 0, 255), 2)
    cv2.putText(flat, name, (40, 24), 0, 0.7, (0, 0, 255), 2)
    return flat


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--buildings", type=Path, default=Path("data/local/p1/layers/refined/buildings.geojson"))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    data, model = read_json(a.work / "fronts.json"), dict(np.load(a.work / "model.npz"))
    windows = [Window(r, model) for r in data["windows"] if r["rival"] <= 0.85]
    walk = shapely.union_all([shapely.LineString(w.walk[:, :2]) for w in windows])
    feats = {f["properties"]["building_id"]: f for f in read_json(a.buildings)["features"]}
    found = walls({b: shapely.geometry.shape(f["geometry"]) for b, f in feats.items()}, walk)

    def one(b):
        h = float(feats[b]["properties"]["height"])
        folder, rows = a.out / b, []
        for k, (p, q, far) in enumerate(sorted(found[b], key=lambda r: -np.hypot(*(r[1] - r[0])))[:3]):
            vs = views(windows, p, q, h)
            if not vs:
                continue
            folder.mkdir(parents=True, exist_ok=True)
            row = {"wall": k, "a": p.round(2).tolist(), "b": q.round(2).tolist(), "length": round(float(np.hypot(*(q - p))), 2), "far": round(far, 1), "captures": [], "ruled": []}
            front = sorted(vs, key=lambda v: -v[0])[:3]
            for _, w, i, px, side in vs:
                second = w.names[i][:5]
                im = sharpest(a.video, int(second))
                if im is None:
                    continue
                im[1005:1060, 35:355] = 0  # the mark of the channel
                name = f"w{k}_{second}.jpg"
                cv2.imwrite(str(folder / name), capture(im, px, f"{b} wall {k} t={second}"), [1, 88])
                row["captures"].append(name)
                if any(i == v[2] for v in front):
                    flat = ruled(im, w, i, p, q, h + 1.5, f"{b} wall {k} t={second}")
                    if flat is not None:
                        cv2.imwrite(str(folder / f"w{k}_{second}_ruled.jpg"), flat, [1, 88])
                        row["ruled"].append(f"w{k}_{second}_ruled.jpg")
            rows.append(row)
        if rows:
            p = feats[b]["properties"]
            write_json(folder / "pack.json", {"building": b, "height": h, "floors": p.get("floors"), "along": round(float(walk.project(shapely.geometry.shape(feats[b]["geometry"]).centroid)), 1), "walls": rows})
        return b, [len(r["captures"]) for r in rows]

    with ThreadPoolExecutor(4) as pool:
        done = dict(pool.map(one, [b for b in found if not a.only or b in a.only]))
    print(len(done), "buildings;", sum(any(n >= 3 for n in v) for v in done.values()), "with three captures or more of a wall;", sum(not v for v in done.values()), "without")


if __name__ == "__main__":
    main()
