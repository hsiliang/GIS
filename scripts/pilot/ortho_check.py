#!/usr/bin/env python3
"""Position and height of buildings from several orthophoto flights: no field work, no single photo trusted.

  ortho_check.py measure     -> data/local/p1/layers/relief.json   (needs the ortho tile layers)
  ortho_check.py report

For each flight the cameras are found from many roofs at once (vector/relief.py). Then every roof is looked for
in all flights together: its height and the small shift of its outline must explain all photos at the same time.

What is independent of what: the outlines come from the 1/1000 map (2020) and the electronic map; the photos are
other flights, so the shift is an outside check of the outlines. The photos alone cannot give the height SCALE:
lean is proportional to height. One factor for the whole area therefore comes from roofs that the drone video
measured (footage/drone.py roofs; its scale is the drone's own track), else from the storey heights of the city's
permits. Which one was used, and the spread, is in the result.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import shapely

from pilot.common import config as cfgmod
from pilot.common import tiles
from pilot.common.atomic import read_json, write_json
from pilot.common.crs import load_center
from pilot.common.dataset import Dataset, require_private
from pilot.common.runner import Runner, Step
from pilot.common.state import JobStore
from pilot.vector import heights, relief

REACH = 45          # map pixels searched in every direction, about 12 m
LEAST_AREA = 40.0   # square metres; smaller roofs have too little outline
CLEAR = 0.5         # least clearness of a single-flight match used to find the cameras
USABLE = 0.25       # least clearness of a joint answer. Checked against 14 roofs of the drone video and against the
                    # storeys (docs/05): below it about a third of the heights fit the storeys, above it a half to a
                    # stable level that does not rise further, so a stricter limit only loses roofs.


def photo_layers(config):
    return [n for n in config["tiles"]["layers"] if n.startswith("ortho")]


def roofs(ds, parts, fh):
    """What is looked for: areas of one floor code on the 1/1000 map, and whole buildings where there is none."""
    out = []
    for i, f in enumerate(parts):
        g, p = shapely.geometry.shape(f["geometry"]), f["properties"]
        if g.area >= LEAST_AREA and p["buildings"]:
            out.append({"kind": "part", "key": i, "shape": g, "floors": p["floors"], "buildings": p["buildings"],
                        "guess": fh.estimate(p["floors"], p["structure"])[0] if p["floors"] > 1 else None})
    for p, g in ds.shapes("buildings"):
        if g.area >= LEAST_AREA:
            out.append({"kind": "building", "key": p["building_id"], "shape": g, "floors": p["floors"],
                        "buildings": [p["building_id"]], "guess": None})
    return out


def score_maps(raster, field, items):
    out = []
    for it in items:
        ring = np.column_stack(raster.to_pixels(*np.asarray(it["shape"].exterior.coords).T[:2]))
        pts, nrm = relief.outline_points(ring)
        out.append(relief.score_map(field, pts, nrm, REACH) if len(pts) >= 40 else None)
    return out


def find_cameras(items, maps, px, guess, flight=None):
    """Fit one flight from single matches. With `flight`, matches are taken near where it expects them."""
    xy, h, off = [], [], []
    for it, s, g in zip(items, maps, guess):
        if s is None or g is None or it["kind"] != "part":
            continue
        dx, dy, clear = relief.peak(s, REACH)
        if clear < CLEAR:
            continue
        c = it["shape"].centroid
        xy.append((c.x, c.y))
        h.append(g)
        off.append((dx * px, -dy * px))
    return relief.fit_flight(np.array(xy), np.array(h), np.array(off)) if len(xy) >= 60 else None


def scale_factor(items, result, control, guess, least=6):
    """(factor, where it is from, robust spread, number of roofs): measured lean height / true height."""
    by_part = {r["part"]: r["height"] for r in control if r["good"] and r["height"] > 8}
    good = [(it, r) for it, r in zip(items, result) if r and r["clear"] >= USABLE and not r["at_limit"]]
    pairs = [r["height"] / by_part[it["key"]] for it, r in good if it["kind"] == "part" and it["key"] in by_part]
    name = "drone_video"
    if len(pairs) < least:
        pairs, name = [r["height"] / g for (it, r, g) in ((it, r, g) for it, r, g in zip(items, result, guess) if r)
                       if g and r["clear"] >= USABLE and not r["at_limit"]], "permit_storey_heights"
    if len(pairs) < least:
        return 1.0, "none", None, len(pairs)
    m = float(np.median(pairs))
    return m, name, round(float(1.4826 * np.median(np.abs(np.array(pairs) - m))), 3), len(pairs)


def measure(ws, center, log=print):
    ds = Dataset.load(ws.work / "layers/current")
    parts = read_json(ws.work / "layers/current/extra/building_parts.geojson")["features"]
    with open(ws.raw / "building_permits/permits.csv", encoding="utf-8", newline="") as f:
        fh = heights.FloorHeights(list(csv.DictReader(f)))
    items = roofs(ds, parts, fh)
    maps, names, px = {}, [], None
    for name in photo_layers(ws.config):
        if not list((ws.raw / "nlsc" / name).glob("block_*.json")):
            continue
        r = tiles.load_layer(ws.raw / "nlsc" / name, ds.offset, "RGB")
        px = r.metres_per_pixel
        maps[name] = score_maps(r, relief.edge_field(cv2.cvtColor(r.array, cv2.COLOR_RGB2GRAY)), items)
        names.append(name)
        log(f"  {name}: {sum(s is not None for s in maps[name])} roofs")
    if len(names) < 2:
        raise SystemExit("at least two orthophoto layers are needed; run `run.py tiles` first")
    guess = first = [it["guess"] for it in items]
    flights = {}
    result = [None] * len(items)
    for turn in range(3):
        flights = {n: f for n in names if (f := find_cameras(items, maps[n], px, guess))}
        if len(flights) < 2:
            raise SystemExit("fewer than two flights could be solved")
        for i, it in enumerate(items):
            c = it["shape"].centroid
            use = [(maps[n][i], *flights[n].at(c.x, c.y)) for n in flights if maps[n][i] is not None]
            use = [u for u in use if u[3] >= 0.55]  # near a seam of the mosaic the piece is not certain
            result[i] = relief.sweep([u[0] for u in use], [u[1] for u in use], [u[2] for u in use], REACH, px) \
                if len(use) >= 2 else None
        # Next turn: heights that were measured replace the usual storey heights.
        good = [(i, r) for i, r in enumerate(result) if r and r["clear"] > 0.5 and not r["at_limit"]]
        ratio = [r["height"] / items[i]["guess"] for i, r in good if items[i]["guess"]]
        scale = float(np.median(ratio)) if len(ratio) > 30 else 1.0
        log(f"  turn {turn + 1}: {len(flights)} flights, {len(good)} clear roofs, height factor {scale:.3f}")
        guess = list(first)
        for i, r in good:
            if items[i]["guess"] and abs(r["height"] / scale - items[i]["guess"]) < 6:
                guess[i] = r["height"] / scale
    # The cameras were fitted to the usual storey heights; every height is in that scale. Now the true scale.
    control = ws.work / "video/m1/roof_control.json"
    factor, origin, spread, count = scale_factor(items, result, read_json(control)["roofs"] if control.exists() else [], first)
    log(f"  heights are divided by {factor:.3f} ({origin}, {count} roofs, spread {spread})")
    rows = []
    for it, r in zip(items, result):
        if r:
            c = it["shape"].centroid
            rows.append({"kind": it["kind"], "key": it["key"], "buildings": it["buildings"], "floors": it["floors"],
                         "x": round(c.x, 2), "y": round(c.y, 2), "area": round(it["shape"].area, 1),
                         "height": round(r["height"] / factor, 2), "dx": round(r["dx"], 3), "dy": round(r["dy"], 3),
                         "clear": round(r["clear"], 2), "score": round(r["score"], 2), "flights": r["flights"], "at_limit": r["at_limit"]})
    cams = {n: {"pieces": [{"ground": np.round(g, 3).tolist(), "height_of_flight_m": round(1 / s), "lean_offset": np.round(m, 5).tolist(),
                            "roofs": int((f.labels == k).sum())} for k, (g, s, m) in enumerate(f.pieces)],
                "seeds": np.column_stack([f.seeds, f.labels]).round(1).tolist()} for n, f in flights.items()}
    return {"schema_version": 1, "metres_per_pixel": px, "height_factor": {"value": round(factor, 4), "from": origin, "spread": spread, "roofs": count}, "flights": cams, "roofs": rows}


def flight_of(record):
    """The Flight object of a stored record."""
    pieces = [(np.array(p["ground"]), 1 / p["height_of_flight_m"], np.array(p["lean_offset"])) for p in record["pieces"]]
    s = np.array(record["seeds"])
    return relief.Flight(pieces, s[:, :2], s[:, 2].astype(int))


def report(data, least=0.5):
    ok = [r for r in data["roofs"] if r["clear"] >= least and not r["at_limit"]]
    d = np.array([[r["dx"], r["dy"]] for r in ok])
    n = np.hypot(*d.T)
    out = {"roofs": len(data["roofs"]), "clear": len(ok), "mean_dx": round(float(d[:, 0].mean()), 3), "mean_dy": round(float(d[:, 1].mean()), 3),
           "median_m": round(float(np.median(n)), 3), "rmse_m": round(float(np.sqrt((n ** 2).mean())), 3), "p95_m": round(float(np.percentile(n, 95)), 3)}
    return out


def main(argv=None, root=cfgmod.ROOT):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["measure", "report"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    ws = cfgmod.Workspace(cfgmod.load(), root)
    target = require_private(ws.work / "layers/relief.json", root)
    if args.cmd == "report":
        print(json.dumps(report(read_json(target)), indent=1))
        return 0
    center = load_center(ws.center)
    files = [p for n in photo_layers(ws.config) for p in sorted((ws.raw / "nlsc" / n).glob("block_*.json"))]
    files += [ws.work / "layers/current" / f for f in ("buildings.geojson", "extra/building_parts.geojson")]
    files += [p for p in [ws.work / "video/m1/roof_control.json"] if p.exists()]
    step = Step("layers/relief", lambda ctx: write_json(target, measure(ws, center), indent=None), [target], files, code=(relief, tiles))
    with JobStore(ws.work / ws.config["state"]["db"], ws.config["state"]["lease_s"]) as store:
        return 0 if Runner(store, ws.root).run(step, args.force) in ("done", "skipped") else 1


if __name__ == "__main__":
    sys.exit(main())
