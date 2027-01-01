#!/usr/bin/env python3
"""Straightened pictures of the fronts across the street, and what they say about colours.

  fronts.py WORK          WORK as for street.py, after it has written fronts.json

Each outline wall that faces the walk is cut out of the pictures in which it is seen best and laid flat (5 cm a pixel).
The median over several viewpoints removes what stands in front (poles, people, vehicles), because it moves against
the wall. Results stay in WORK/flat (private); only colours and counts are meant to go further.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import shapely
import shapely.geometry

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pilot.common.atomic import read_json, write_json  # noqa: E402

CELL = 0.05


class Window:
    """Map metres (x, y, height above the street) -> pixels of the pictures of one placed part of the walk."""

    def __init__(self, record, model):
        p = record["place"]
        self.f, self.t = complex(*p["f"]), complex(*p["t"])
        self.turn, self.ground, self.scale = np.array(p["turn"]), p["ground"], abs(complex(*p["f"]))
        names = [str(n) for n in model["names"]]
        self.index = range(names.index(record["from"]), names.index(record["to"]) + 1)
        self.names, self.rot, self.tr, self.cam = names, model["rotation"], model["translation"], model["camera"]
        centre = -np.einsum("nji,nj->ni", self.rot[self.index], self.tr[self.index]) @ self.turn.T
        z = self.f * (centre[:, 0] + 1j * centre[:, 1]) + self.t
        self.walk = np.column_stack([z.real, z.imag, (centre[:, 2] - self.ground) * self.scale])

    def pixels(self, i, xyz):
        """(pixels, depth) in picture i."""
        xyz = np.asarray(xyz, float)
        z = ((xyz[:, 0] + 1j * xyz[:, 1]) - self.t) / self.f
        m = np.column_stack([z.real, z.imag, xyz[:, 2] / self.scale + self.ground]) @ self.turn
        c = m @ self.rot[i].T + self.tr[i]
        f, cx, cy, k = self.cam[i]
        u = c[:, :2] / c[:, 2:3]
        u = u * (1 + k * (u ** 2).sum(1))[:, None]
        return u * f + [cx, cy], c[:, 2] * self.scale


def flat(window, a, b, height, folder, count=9, size=(1920, 1080)):
    """Median of the straightened views of the wall a-b (left to right as seen), or None."""
    a, b = np.array(a), np.array(b)
    length = np.hypot(*(b - a))
    mid, n = (a + b) / 2, np.array([b[1] - a[1], a[0] - b[0]]) / length
    corners = np.array([[*a, height], [*b, height], [*b, 0], [*a, 0]])
    w, h = round(length / CELL), round(height / CELL)
    sights = []
    for i, c in zip(window.index, window.walk):
        d = c[:2] - mid
        face = abs(d @ n) / np.hypot(*d)
        px, depth = window.pixels(i, corners)
        if (depth < 1).any() or face < 0.35:
            continue
        seen = shapely.Polygon(px).buffer(0)
        part = seen.intersection(shapely.box(0, 0, *size)).area / max(seen.area, 1)
        if part > 0.35:
            sights.append((part * face * min(1.0, 25 / np.hypot(*d)), i, px))
    sights = sorted(sights, key=lambda s: -s[0])[:count]
    if len(sights) < 4:
        return None
    layers = []
    for _, i, px in sights:
        im = cv2.imread(str(folder / window.names[i]))
        im[1005:1060, 35:355] = 0  # the mark of the channel
        m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(px))
        layer = cv2.warpPerspective(im, m, (w, h), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP).astype(np.float32)
        layer[(layer.sum(2) == 0)] = np.nan
        layers.append(layer)
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        stack = np.array(layers)
        middle = np.nanmedian(stack, 0)
        # When the wall is not where the map has it, the views do not lie on each other.
        blur = float(np.nanmedian(np.nanmedian(np.abs(stack - middle).mean(3), 0)) / (np.nanmean(middle) + 1))
        return middle, len(layers), round(blur, 3)


def wall_colour(image, above=4.5, below=1.5):
    """Most common light colour above the signs: the wall, not glass, shade or boards. BGR 0..255, share."""
    part = image[round(below / CELL):max(1, image.shape[0] - round(above / CELL))].reshape(-1, 3)
    part = part[~np.isnan(part).any(1)]
    part = part[~((part[:, 0] > part[:, 2] + 22) & (part[:, 0] > 170))]  # sky
    if len(part) < 800:
        return None
    lab = cv2.cvtColor(np.uint8(part)[None], cv2.COLOR_BGR2LAB)[0].astype(np.float32)
    lit = lab[lab[:, 0] >= np.percentile(lab[:, 0], 45)]
    _, tag, mid = cv2.kmeans(lit, 4, None, (3, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    n = np.bincount(tag.ravel(), minlength=4)
    k = int(np.argmax(n))
    return cv2.cvtColor(np.uint8([[mid[k]]]), cv2.COLOR_LAB2BGR)[0, 0].tolist(), round(float(n[k] / n.sum()), 2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("--buildings", type=Path, default=Path("data/local/p1/layers/refined/buildings.geojson"))
    a = ap.parse_args(argv)
    data, model = read_json(a.work / "fronts.json"), dict(np.load(a.work / "model.npz"))
    windows = [Window(r, model) for r in data["windows"]]
    sure = [i for i, r in enumerate(data["windows"]) if r["rival"] <= 0.85]
    feats = {f["properties"]["building_id"]: f for f in read_json(a.buildings)["features"]}
    shapes = {b: shapely.geometry.shape(f["geometry"]) for b, f in feats.items()}
    (a.work / "flat").mkdir(exist_ok=True)
    out = {}
    walks = {i: shapely.LineString(windows[i].walk[:, :2]) for i in sure}
    everything = list(shapes.values())
    tree = shapely.STRtree(everything)
    for b, g in shapes.items():
        near = [(abs(walks[i].project(g.centroid, normalized=True) - 0.5), i) for i in sure if 9 <= walks[i].distance(g) <= 30]
        if not near:
            continue
        win = windows[min(near)[1]]  # the part of the walk that has it in its middle
        path = shapely.LineString(win.walk[:, :2])
        c = shapely.get_coordinates(shapes[b].exterior)
        edges = [(p, q) for p, q in zip(c, c[1:]) if np.hypot(*(q - p)) > 2.5]
        # the longest wall among those that look at the walk
        towards = []
        for p, q in edges:
            m = (p + q) / 2
            look = shapely.shortest_line(path, shapely.Point(m))
            if all(shapely.intersection(look, everything[j]).length < 0.3 for j in tree.query(look)):
                d = np.array(look.coords[0]) - m
                n = np.array([q[1] - p[1], p[0] - q[0]]) / np.hypot(*(q - p))
                towards.append((np.hypot(*(q - p)) * abs(d @ n) / (np.hypot(*d) + 1e-9), p, q, d))
        if not towards:
            continue
        _, p, q, d = max(towards, key=lambda t: t[0])
        if (q - p)[0] * d[1] - (q - p)[1] * d[0] > 0:  # from the street the left end comes first
            p, q = q, p
        got = flat(win, p, q, float(feats[b]["properties"]["height"]) + 1.0, a.work / "images")
        if got is None:
            continue
        colour = wall_colour(got[0])
        cv2.imwrite(str(a.work / "flat" / f"{b}.jpg"), np.uint8(np.nan_to_num(got[0])))
        out[b] = {"a": p.round(2).tolist(), "b": q.round(2).tolist(), "height": feats[b]["properties"]["height"], "storeys": feats[b]["properties"]["floors"], "views": got[1], "blur": got[2],
                  "wall_bgr": colour and colour[0], "share": colour and colour[1]}
    write_json(a.work / "flat.json", out)
    print(len(out), "fronts laid flat")


if __name__ == "__main__":
    main()
