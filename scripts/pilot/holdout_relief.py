#!/usr/bin/env python3
"""Take the lean of roofs out of the frozen check corners, without looking at any building layer.

  holdout_relief.py                      -> data/local/p1/holdout/holdout_relief.json and holdout_relief_photo.json
  holdout_relief.py compare DATASET ...  corners against chance: how good would the score be with no skill at all?

The frozen corners were read on one orthophoto, where a roof of 20 m can lie several metres off. Here each corner
is found again in the other flights: only one height puts the same picture detail on the right place in all of
them. With that height the corner is moved back to where it stands. The frozen file itself is not changed.

Two versions are written, because the photos and the 1/1000 map differ by a small common shift:
  holdout_relief.json        in the datum of the 1/1000 map (shift per photo piece taken out)
  holdout_relief_photo.json  in the datum of the photo (only the lean taken out)
Corners without a clear height are left out of both files and counted, for every data set alike.
"""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from pilot import ortho_check
from pilot.common import config as cfgmod
from pilot.common import tiles
from pilot.common.atomic import read_json, write_json
from pilot.common.dataset import require_private
from pilot.common.schema import validate
from pilot.vector import relief

HALF = 9  # map pixels: a patch of about 5 m


def edge_strength(rgb):
    gx, gy = relief.edge_field(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    return np.minimum(np.hypot(gx, gy), 3.0).astype(np.float32)


def patch(img, x, y):
    return cv2.getRectSubPix(img, (2 * HALF + 1,) * 2, (float(x) - 0.5, float(y) - 0.5))


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    n = float(np.sqrt((a ** 2).sum() * (b ** 2).sum()))
    return float((a * b).sum() / n) if n > 1e-6 else 0.0


def corner_height(point, first, others, heights=np.arange(0, 70.1, 0.5)):
    """(height, clearness, best mean likeness). first, others: (edge image, raster, ground shift, lean per metre)."""
    img, raster, g0, k0 = first
    own = patch(img, *raster.to_pixels(*point))
    rows = []
    for h in heights:
        true = np.asarray(point) - g0 - h * k0
        s = [ncc(own, patch(im, *r.to_pixels(*(true + g + h * k)))) for im, r, g, k in others]
        rows.append(np.mean(sorted(s)[-2:]))  # paint and light change; two good flights are enough
    rows = np.array(rows)
    i = int(np.argmax(rows))
    far = np.abs(heights - heights[i]) > 4
    return float(heights[i]), float((rows[i] - rows[far].max()) / (rows.std() + 1e-6)), float(rows[i])


def nearest(points, corners):
    d = np.hypot(*(np.asarray(corners)[None] - np.asarray(points)[:, None]).transpose(2, 0, 1))
    return d.min(1)


def against_chance(points, corners, seed=0, rounds=40):
    """Distances of check points to the nearest corner, and the same after moving the points 8 to 15 m away in a
    random direction. In a dense town any point has a corner near it, so an error is only good or bad in
    comparison with that."""
    rng, p = np.random.default_rng(seed), np.asarray(points, float)
    real, moved = nearest(p, corners), []
    for _ in range(rounds):
        a, r = rng.uniform(0, 2 * np.pi, len(p)), rng.uniform(8, 15, len(p))
        moved.append(nearest(p + np.column_stack([np.cos(a), np.sin(a)]) * r[:, None], corners))
    moved = np.concatenate(moved)
    row = lambda d: {"median_m": round(float(np.median(d)), 2), "within_1m": round(float((d <= 1).mean()), 3), "within_2m": round(float((d <= 2).mean()), 3)}
    return {"corners": len(corners), "checks": len(p), "real": row(real), "chance": row(moved)}


def compare(ws, folder, datasets):
    from shapely.geometry import shape
    from pilot.common.dataset import Dataset
    from pilot.metrics import corners
    out = {}
    for name in ("holdout", "holdout_relief", "holdout_relief_photo"):
        hold = read_json(folder / f"{name}.json")
        checks = np.array([c["points"][0] for c in hold["checks"] if c["kind"] == "building_corner"])
        for path in datasets:
            ds = Dataset.load(path)
            d = np.array(hold["frame"]["offset"]) - np.array(ds.offset)
            own = np.array([(q.x, q.y) for _, g in ds.shapes("buildings") for q in corners(g)])
            sets = {ds.id: own}
            if ds.id.startswith("p1-layers-refined"):
                parts = read_json(ws.work / "layers/current/extra/building_parts.geojson")["features"]
                more = [(q.x, q.y) for f in parts for q in corners(shape(f["geometry"]))]
                sets[ds.id + "+roof areas"] = np.vstack([own, more])
            for k, c in sets.items():
                out[f"{name} | {k}"] = r = against_chance(checks + d, c)
                print(f"{name:22} {k:34} median {r['real']['median_m']:.2f} (chance {r['chance']['median_m']:.2f})  within 1 m "
                      f"{r['real']['within_1m']:.0%} (chance {r['chance']['within_1m']:.0%})")
    write_json(ws.work / "qa/corners_against_chance.json", out)


def main(argv=None, root=cfgmod.ROOT):
    argv = sys.argv[1:] if argv is None else argv
    ws = cfgmod.Workspace(cfgmod.load(), root)
    folder = require_private(ws.work / "holdout", root)
    if argv:
        if argv[0] != "compare" or len(argv) < 2:
            raise SystemExit(__doc__)
        compare(ws, folder, [Path(p) for p in argv[1:]])
        return 0
    hold, rel = read_json(folder / "holdout.json"), read_json(ws.work / "layers/relief.json")
    off = tuple(hold["frame"]["offset"])
    photos = {}
    for name, rec in rel["flights"].items():
        r = tiles.load_layer(ws.raw / "nlsc" / name, off, "RGB")
        photos[name] = (edge_strength(r.array), r, ortho_check.flight_of(rec))
    if "ortho" not in photos or len(photos) < 3:
        raise SystemExit("the photo of the readings and at least two other flights are needed")
    map_datum, photo_datum, left_out = [], [], 0
    true_scale = rel["height_factor"]["value"]
    found = []
    for c in hold["checks"]:
        if c["kind"] != "building_corner":
            map_datum.append(c)
            photo_datum.append(c)
            continue
        p = np.array(c["points"][0])
        view = {n: (im, r, *f.at(*p)[:2]) for n, (im, r, f) in photos.items()}
        h, clear, like = corner_height(p, view["ortho"], [v for n, v in view.items() if n != "ortho"])
        if clear < 0.3 or like < 0.3:
            left_out += 1
            continue
        g, k = view["ortho"][2:]
        found.append({"check_id": c["check_id"], "height": round(h / true_scale, 1), "clear": round(clear, 2),
                      "lean_m": round(float(np.hypot(*(h * k))), 2)})
        for out, q in ((photo_datum, p - h * k), (map_datum, p - h * k - g)):
            out.append({**c, "points": [[round(float(v), 3) for v in q]], "uncertainty_m": 0.7, "source": "nlsc/ortho+relief"})
    for name, checks in (("holdout_relief", map_datum), ("holdout_relief_photo", photo_datum)):
        write_json(folder / f"{name}.json", validate({**hold, "checks": checks}, "holdout"))
    write_json(folder / "holdout_relief_report.json", {"corners": len(found), "left_out": left_out, "found": found})
    lean = [f["lean_m"] for f in found]
    print(f"{len(found)} corners with a height, {left_out} left out; lean median {np.median(lean):.2f} m, largest {max(lean):.2f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
