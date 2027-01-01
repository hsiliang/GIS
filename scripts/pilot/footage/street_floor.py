#!/usr/bin/env python3
"""The road surface seen from above, put together from the pictures of a placed walk.

  street_floor.py WORK [--cell 0.05]      -> WORK/floor.png and floor.json (private)

Every picture is laid on the street plane. Pixels seen from near count most, and the median over the viewpoints
removes walkers and vehicles that move on. Things that stand on the road are smeared away from the camera.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pilot.common.atomic import read_json, write_json  # noqa: E402
from pilot.footage.fronts import Window  # noqa: E402


def floor(windows, folder, cell, near=3.0, far=24.0, tile=6.0, views=24, step=1):
    """(image BGR float with nan, west, north)"""
    walk = np.concatenate([w.walk[:, :2] for w in windows])
    west, south = np.floor(walk.min(0) - far)
    east, north = np.ceil(walk.max(0) + far)
    out = np.full((round((north - south) / cell), round((east - west) / cell), 3), np.nan, np.float32)
    cams = [(w, i, c) for w in windows for i, c in zip(w.index, w.walk)][::step]
    spots, cache, n = np.array([c[:2] for _, _, c in cams]), {}, round(tile / cell)
    for r in range(0, out.shape[0], n):
        for c in range(0, out.shape[1], n):
            h, w = min(n, out.shape[0] - r), min(n, out.shape[1] - c)
            mid = np.array([west + (c + w / 2) * cell, north - (r + h / 2) * cell])
            d = np.hypot(*(spots - mid).T)
            stack = []
            for k in np.argsort(d):
                if d[k] > far + tile or len(stack) >= views:
                    break
                win, i, _ = cams[k]
                corners = np.array([[west + (c + x) * cell, north - (r + y) * cell, 0.0] for y, x in ((0, 0), (0, w), (h, w), (h, 0))])
                gx, gy = np.meshgrid(west + (c + np.arange(w) + 0.5) * cell, north - (r + np.arange(h) + 0.5) * cell)
                xyz = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
                if (win.pixels(i, corners)[1] < 0.5).all():
                    continue
                px, depth = win.pixels(i, xyz)
                away = np.hypot(gx - spots[k][0], gy - spots[k][1]).ravel()
                ok = (depth > 1) & (px[:, 0] > 2) & (px[:, 0] < 1917) & (px[:, 1] > 2) & (px[:, 1] < 1077) & (away > near) & (away < far)
                ok &= ~((px[:, 0] > 30) & (px[:, 0] < 360) & (px[:, 1] > 1000) & (px[:, 1] < 1062))
                if ok.mean() < 0.15:
                    continue
                name = win.names[i]
                if name not in cache:
                    if len(cache) > 80:
                        cache.pop(next(iter(cache)))
                    cache[name] = cv2.imread(str(folder / name))
                m = px.astype(np.float32).reshape(h, w, 2)
                layer = cv2.remap(cache[name], m[..., 0], m[..., 1], cv2.INTER_LINEAR).astype(np.float32)
                layer[~ok.reshape(h, w)] = np.nan
                stack.append(layer)
            if stack:
                with np.errstate(all="ignore"):
                    import warnings
                    warnings.simplefilter("ignore")
                    out[r:r + h, c:c + w] = np.nanmedian(np.array(stack), 0)
    return out, float(west), float(north)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("--cell", type=float, default=0.06)
    a = ap.parse_args(argv)
    data, model = read_json(a.work / "fronts.json"), dict(np.load(a.work / "model.npz"))
    windows = [Window(r, model) for r in data["windows"] if r["rival"] <= 0.85]
    image, west, north = floor(windows, a.work / "images", a.cell)
    cv2.imwrite(str(a.work / "floor.png"), np.uint8(np.nan_to_num(image)))
    write_json(a.work / "floor.json", {"cell_m": a.cell, "west": west, "north": north, "walk": [w.walk.round(2).tolist() for w in windows]})
    print(image.shape, round(float((~np.isnan(image[..., 0])).sum() * a.cell ** 2)), "m2 seen")


if __name__ == "__main__":
    main()
