#!/usr/bin/env python3
"""Independent check values (plan T12), as far as the data alone allows.

  holdout.py crops                 cut plain orthophoto windows for a reader who has not seen any layer
  holdout.py collect READINGS.json [--second FILE]   turn the readings into the frozen holdout set

Windows are placed with a fixed seed along the reference roads, spread over sectors and rings. No
building or road layer is read here, so the sample cannot favour a dataset. A reading is a pixel
position on the printed scale of a window. The position is then centred on the nearest image edge or
corner, within a small radius, by image content only.

What an orthophoto cannot give is not in the set: poles, heights, bridge levels.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from shapely.geometry import Point

from pilot.common import config as cfgmod
from pilot.common import osm, tiles
from pilot.common.atomic import read_json, sha256_file, write_json
from pilot.common.crs import CRS, frame_origin, load_center
from pilot.common.dataset import require_private
from pilot.common.schema import validate

SEED, COUNT, WIDE, SCALE, BORDER = 20261227, 72, 150, 6, 44  # windows of 150 map pixels (about 40 m), 6x enlarged


def sample(ways, center_xy, radius, count, seed):
    """Points along reference roads: equal numbers per sector and ring, random within."""
    rng = random.Random(seed)
    cells = {(s, r): [] for s in range(6) for r in range(2)}
    for w in ways:
        line = w.line
        d = rng.uniform(0, 12)
        while d < line.length:
            p = line.interpolate(d)
            dx, dy = p.x - center_xy[0], p.y - center_xy[1]
            far = math.hypot(dx, dy)
            if far < radius - 25:
                cells[int((math.atan2(dy, dx) % (2 * math.pi)) // (math.pi / 3)) % 6, int(far > radius * 0.65)].append((p.x, p.y))
            d += 12
    out, order = [], sorted(cells)
    for c in order:
        cells[c].sort()
        rng.shuffle(cells[c])
    while len(out) < count and any(cells.values()):
        for c in order:
            while cells[c] and len(out) < count:
                p = cells[c].pop()
                if all(math.dist(p, q) > 25 for q in out):
                    out.append(p)
                    break
    return out


def crop(ortho, x, y):
    """Enlarged window with a printed scale. Returns the picture and the global map pixel of its top-left corner."""
    px, py = ortho.to_pixels(x, y)
    x0, y0 = int(px) - WIDE // 2, int(py) - WIDE // 2
    cut = ortho.array[y0:y0 + WIDE, x0:x0 + WIDE, ::-1]
    if cut.shape[:2] != (WIDE, WIDE):
        return None, None
    big = cv2.resize(cut, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(big, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(2.0, (6, 6)).apply(lab[:, :, 0])
    big = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    n = WIDE * SCALE
    for i in range(100, n, 100):
        for j in range(100, n, 100):
            cv2.line(big, (i - 4, j), (i + 4, j), (0, 255, 255), 1)
            cv2.line(big, (i, j - 4), (i, j + 4), (0, 255, 255), 1)
    page = np.full((n + BORDER, n + BORDER, 3), 255, np.uint8)
    page[BORDER:, BORDER:] = big
    for i in range(0, n, 50):
        long = 10 if i % 100 == 0 else 5
        cv2.line(page, (BORDER + i, BORDER - long), (BORDER + i, BORDER), (0, 0, 0), 1)
        cv2.line(page, (BORDER - long, BORDER + i), (BORDER, BORDER + i), (0, 0, 0), 1)
        if i % 100 == 0:
            cv2.putText(page, str(i), (BORDER + i - 12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(page, str(i), (2, BORDER + i + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return page, (x0 + ortho.x0, y0 + ortho.y0)


def refine_edge(gray, p, normal, reach=1.5):
    """Move a kerb reading along `normal` to the strongest brightness step within `reach` map pixels."""
    t = np.arange(-reach - 1, reach + 1.01, 0.25)
    along = np.array([-normal[1], normal[0]])
    profile = np.mean([cv2.remap(gray, np.float32([p[0] + t * normal[0] + s * along[0] - 0.5]),
                                 np.float32([p[1] + t * normal[1] + s * along[1] - 0.5]), cv2.INTER_LINEAR)[0]
                       for s in np.linspace(-2, 2, 9)], axis=0)
    step = np.abs(profile[4:] - profile[:-4])
    k = int(np.argmax(step))
    if step[k] < 6:
        return p, False
    d = float((t[4:] + t[:-4])[k] / 2)
    return (p[0] + d * normal[0], p[1] + d * normal[1]), True


def refine_corner(gray, p, reach=2):
    """Sub-pixel corner; given up if it runs away from the reading."""
    q = np.float32([[p[0] - 0.5, p[1] - 0.5]])
    out = cv2.cornerSubPix(gray, q.copy(), (reach, reach), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
    moved = float(np.hypot(*(out[0] - q[0])))
    return ((float(out[0][0]) + 0.5, float(out[0][1]) + 0.5), True) if moved <= reach else (p, False)


def to_checks(readings, index, ortho, observer, observed_on, uncertainty):
    gray = cv2.cvtColor(ortho.array[:, :, ::-1], cv2.COLOR_BGR2GRAY)

    def place(window, p):
        if not all(-1 <= v <= WIDE * SCALE + 1 for v in p):
            raise ValueError("a reading lies outside its window")
        x0, y0 = index[window]
        return x0 - ortho.x0 + p[0] / SCALE, y0 - ortho.y0 + p[1] / SCALE

    def metres(p):
        x, y = ortho.to_metres(*p)
        return [round(float(x), 3), round(float(y), 3)]

    out = []
    for r in readings:
        for i, p in enumerate(r.get("building_corners", [])):
            q, _ = refine_corner(gray, place(r["window"], p))
            out.append(("building_corner", f"{r['window']}-b{i}", [metres(q)], None))
        for i, (a, b) in enumerate(r.get("road_sections", [])):
            a, b = place(r["window"], a), place(r["window"], b)
            d = math.dist(a, b)
            n = ((b[0] - a[0]) / d, (b[1] - a[1]) / d)
            (a, _), (b, _) = refine_edge(gray, a, n), refine_edge(gray, b, n)
            ends = [metres(a), metres(b)]
            out.append(("road_width", f"{r['window']}-w{i}", ends, round(math.dist(*ends), 3)))
            out.append(("curb", f"{r['window']}-k{i}", [ends[0]], None))
            out.append(("curb", f"{r['window']}-l{i}", [ends[1]], None))
    checks = []
    for kind, cid, pts, value in out:
        c = {"check_id": cid, "kind": kind, "points": pts, "uncertainty_m": uncertainty[kind], "source": "nlsc/ortho",
             "observed_on": observed_on, "observer": observer}
        checks.append(c if value is None else {**c, "value": value})
    return checks


def reading_error(first, second, reach=1.6):
    """Distances between two people's readings of the same windows, for matching points only (metres)."""
    out = {}
    for kind in ("building_corner", "curb"):
        a, b = ([Point(c["points"][0]) for c in s if c["kind"] == kind] for s in (first, second))
        d = [m for p in b if a and (m := min(p.distance(q) for q in a)) <= reach]
        if d:
            out[kind] = {"second_readings": len(b), "matched": len(d), "rms_m": round(float(np.sqrt(np.mean(np.square(d)))), 3)}
    return out


def main(argv=None, root=cfgmod.ROOT):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=cfgmod.DEFAULT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("crops")
    p = sub.add_parser("collect")
    p.add_argument("readings", type=Path)
    p.add_argument("--second", type=Path)
    p.add_argument("--not-ground", nargs="*", default=[], metavar="WINDOW",
                   help="windows whose road section the reader called a bridge deck; recorded in the report")
    p.add_argument("--border-included", action="store_true",
                   help="the first reader gave positions on the whole picture, with the printed border")
    p.add_argument("--drop", nargs="*", default=[], metavar="ID", help="readings (w12-b0) or windows (w61) that are not used")
    p.add_argument("--observed-on", default="2024")
    args = ap.parse_args(argv)
    ws = cfgmod.Workspace(cfgmod.load(args.config), root)
    center = load_center(ws.center)
    offset = frame_origin(center)
    out = require_private(ws.work / "holdout", root)
    ortho = tiles.load_layer(ws.raw / "nlsc/ortho", offset, "RGB")
    if args.cmd == "crops":
        ways = osm.roads(osm.load(ws.raw / "osm/osm.json", offset))
        index = {}
        (out / "windows").mkdir(parents=True, exist_ok=True)
        for i, (x, y) in enumerate(sample(ways, (center.x - offset[0], center.y - offset[1]), center.radius, COUNT, SEED), 1):
            page, corner = crop(ortho, x, y)
            if page is not None:
                index[f"w{i:02d}"] = corner
                cv2.imwrite(str(out / f"windows/w{i:02d}.png"), page)
        write_json(out / "windows_index.json", index)
        print(f"{len(index)} windows")
        return 0
    index = read_json(out / "windows_index.json")
    # Stated reading uncertainty: about two map pixels for a roof corner, one and a half for a kerb.
    unc = {"building_corner": 0.5, "curb": 0.4, "road_width": 0.5}
    readings = read_json(args.readings)
    for r in readings:
        if args.border_included:
            r["building_corners"] = [[v - BORDER for v in p] for p in r["building_corners"]]
            r["road_sections"] = [[[v - BORDER for v in p] for p in sec] for sec in r["road_sections"]]
        if r["window"] in args.not_ground:
            r["road_sections"] = []
    used = [r for r in readings if r["window"] not in args.drop]
    first = to_checks(used, index, ortho, "reader-1", args.observed_on, unc)
    first = [c for c in first if c["check_id"] not in args.drop]
    report = {"counts": {k: sum(c["kind"] == k for c in first) for k in unc}, "readings_sha256": sha256_file(args.readings)}
    report["dropped_before_scoring"], report["border_removed"] = sorted(args.drop), args.border_included
    report["left_out_as_bridge"] = sorted(args.not_ground)
    if args.second:
        report["repeat_error"] = reading_error(first, to_checks(read_json(args.second), index, ortho, "reader-2", args.observed_on, unc))
    write_json(out / "holdout.json", validate({"schema_version": 1, "frame": {"crs": CRS, "offset": list(offset)}, "checks": first}, "holdout"))
    report["holdout_sha256"] = sha256_file(out / "holdout.json")
    write_json(out / "holdout_report.json", report)
    print(json.dumps(report["counts"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
