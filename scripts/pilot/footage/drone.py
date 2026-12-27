#!/usr/bin/env python3
"""From the user's drone video to heights and street-level positions that no map was used for.

  drone.py frames M1      pictures (1 per second, 1920 px wide) and the drone's track -> data/local/p1/video/m1/
  <sfm-venv python> scripts/pilot/footage/sfm.py data/local/p1/video/m1 --focal PX --track data/local/p1/video/m1/track.json
  drone.py place M1       scale and position from the track alone -> world.npz
  drone.py roofs M1       heights of the roofs in view, error of the satellite position -> roof_control.json
  drone.py ground M1      street-level picture and a check of the road edges -> ground.png, kerb_check.json

M1 is a code in local/media_inventory.json. Pictures and results are private and stay in data/local/.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import shapely
from shapely.ops import unary_union

from pilot.common import config as cfgmod
from pilot.common.atomic import read_json, write_json
from pilot.common.crs import frame_origin, load_center, to_tm2
from pilot.common.dataset import Dataset, require_private
from pilot.vector import relief
from pilot.footage import georef, mosaic, roof_check, telemetry

WIDE = 1920


def media(ws, code):
    """The one video of a media code that may be used."""
    files = [f for f in read_json(ws.root / "local/media_inventory.json")["files"] if f["code"] == code and f["use"] == "allowed"]
    if len(files) != 1:
        raise SystemExit(f"{code}: {len(files)} usable files; one is needed")
    return Path(files[0]["path"]).expanduser()


def frames(ws, center, code, out, every_s=1.0):
    path = media(ws, code)
    (out / "images").mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-map", "0:v:0", "-vf", f"fps={1 / every_s},scale={WIDE}:-1",
                    "-q:v", "2", str(out / "images/%05d.jpg")], check=True)
    track = [{"t": t, **p} for t, p in telemetry.read_video(path, to_tm2, frame_origin(center), every_s)]
    write_json(out / "track.json", track, indent=None)
    n = len(list((out / "images").glob("*.jpg")))
    focal = next((p["focal_px"] for p in track if p["focal_px"]), None)
    print(f"{n} pictures, {len(track)} track points" + (f"; use --focal {focal * WIDE / 3840:.1f}" if focal else "; no telemetry"))


def place(out):
    """World coordinates from the track. The time offset between picture and track is searched, as the picture
    numbering starts half an interval off."""
    m, track = np.load(out / "model.npz"), read_json(out / "track.json")
    track = [p for p in track if p["x"] is not None]
    t = np.array([p["t"] for p in track])
    xyz = np.array([[p["x"], p["y"], p["above_start"]] for p in track])
    number = np.array([int(str(n)[:5]) - 1 for n in m["names"]])
    c, best = georef.centres(m["rotation"], m["translation"]), None
    for dt in np.arange(-1.5, 1.51, 0.25):
        goal = np.column_stack([np.interp(number + dt, t, xyz[:, k]) for k in range(3)])
        r = georef.robust_similarity(c, goal, tries=200)
        if r:
            e = np.linalg.norm(r[0] * c @ r[1].T + r[2] - goal, axis=1)
            if best is None or np.median(e) < best[0]:
                best = (float(np.median(e)), float(dt), r, goal)
    if best is None:
        raise SystemExit("the reconstruction does not fit the track")
    _, dt, (s, r, shift, ok), goal = best
    d = (s * c @ r.T + shift - goal)[ok]
    half = np.arange(len(c)) < len(c) / 2
    scales = [georef.similarity(c[ok & h], goal[ok & h])[0] / s for h in (half, ~half)]
    world = georef.apply(m, s, r, shift)
    np.savez_compressed(out / "world.npz", **world)
    rec = {"pictures": len(c), "fit": int(ok.sum()), "rms_xyz_m": np.sqrt((d ** 2).mean(0)).round(3).tolist(), "time_offset_s": dt,
           "scale_of_halves": [round(v, 4) for v in scales], "focal_px": float(m["camera"][0][0]), "points": len(m["points"])}
    write_json(out / "placement.json", rec)
    print(json.dumps(rec))


def _load(out):
    w = {k: v for k, v in np.load(out / "world.npz").items()}
    good = (w["error"] < 1) & (w["seen"] >= 4)
    return w, w["points"][good]


def ground_level(points, x, y, reach=70):
    """The fullest low height band: the street."""
    z = points[np.hypot(points[:, 0] - x, points[:, 1] - y) < reach, 2]
    lo = np.percentile(z, 2)
    count, edge = np.histogram(z, np.arange(lo - 1, lo + 5, 0.25))
    return float(edge[int(np.argmax(count))] + 0.125)


def spread(centre, keep, gap):
    out = []
    for i in keep:
        if all(np.linalg.norm(centre[i] - centre[j]) > gap for j in out):
            out.append(int(i))
    return out


def _pictures(out, w, tilt, above, gap, flags=0):
    keep = spread(w["centre"], np.flatnonzero(georef.looking_down(w["rotation"], tilt) & (w["centre"][:, 2] > above)), gap)
    return [(w["rotation"][i], w["centre"][i], w["camera"][i], cv2.imread(str(out / "images" / str(w["names"][i])), flags)) for i in keep]


def ground(ws, out, half=80.0, cell=0.08):
    w, pts = _load(out)
    keep = spread(w["centre"], np.flatnonzero(georef.looking_down(w["rotation"], 20) & (w["centre"][:, 2] > 30)), 4)
    c = np.median(w["centre"][keep], 0)
    z = ground_level(pts, c[0], c[1])
    pics = [(w["rotation"][i], w["centre"][i], w["camera"][i], cv2.imread(str(out / "images" / str(w["names"][i])))) for i in keep]
    size = pics[0][3].shape[1::-1]
    patch = roof_check.Patch((c[0] - half, c[1] - half, c[0] + half, c[1] + half), 0, cell)
    img, count = mosaic.ground_mosaic(pics, patch, z, size)
    cv2.imwrite(str(out / "ground.png"), img)
    write_json(out / "ground.json", {"west": patch.x0, "north": patch.y1, "cell_m": cell, "ground_z": z, "pictures": len(keep)})
    control = read_json(out / "roof_control.json").get("shift_of_track") if (out / "roof_control.json").exists() else None
    if not control:
        raise SystemExit("run `drone.py roofs` first: the error of the satellite position comes from there")
    found = {}
    for name, folder in (("current", "layers/current"), ("refined", "layers/refined"), ("old", "qa/old_dataset")):
        if (ws.work / folder / "dataset.json").exists():
            found[name] = kerb_check(Dataset.load(ws.work / folder), Dataset.load(ws.work / "layers/current").offset, patch, img, (control["dx"], control["dy"]))
    write_json(out / "kerb_check.json", found)
    print(json.dumps(found, indent=1))


def kerb_check(ds, offset, patch, img, shift, reach=2.5, least=2.0):
    """Free road edges against the street-level picture, after the error of the satellite position (`shift`, from
    roofs) is taken out. It is the same for every data set. A shift fitted to the kerbs themselves was tried first
    and given up: with about ten edges it jumps from one solution to another."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok = cv2.erode((gray > 0).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    gx, gy = relief.edge_field(gray, 2.0)
    d = np.array(ds.offset) - np.array(offset)
    walls = unary_union([g.buffer(0) for _, g in ds.shapes("buildings")])
    steps, rows = np.arange(-reach, reach + patch.cell / 2, patch.cell), []
    for _, g in ds.shapes("road_surface"):
        for ring in (g.exterior, *g.interiors):
            c = np.asarray(ring.coords)[:, :2]
            for a, b in zip(c, c[1:]):
                n = math.dist(a, b)
                if n < least or walls.distance(shapely.Point((a + b) / 2)) < 1.0:
                    continue  # the front of a house is no kerb, and leans in this picture
                u = (b - a) / n
                nrm = np.array([-u[1], u[0]])
                t = np.arange(0.5, n - 0.5, patch.cell)
                q = np.floor(patch.to_pixels((a + d + t[:, None, None] * u + steps[None, :, None] * nrm).reshape(-1, 2))).astype(int)
                if q.min() < 0 or q[:, 0].max() >= patch.w or q[:, 1].max() >= patch.h or ok[q[:, 1], q[:, 0]].mean() < 0.95:
                    continue
                v = np.minimum(np.abs(gx[q[:, 1], q[:, 0]] * nrm[0] - gy[q[:, 1], q[:, 0]] * nrm[1]), 3).reshape(len(t), -1).mean(0)
                rows.append((nrm, n, v))
    if len(rows) < 5:
        return {"edges": len(rows)}
    total, (dx, dy) = sum(n for _, n, _ in rows), shift
    left, weight = [], []
    for m, n, v in rows:
        at = dx * m[0] + dy * m[1]
        near = np.abs(steps - at) <= 1.2
        j = int(np.argmax(np.where(near, v, -1)))
        far = near & (np.abs(steps - steps[j]) > 0.35)
        if (v[j] - v[far].max()) / (v.std() + 1e-6) > 0.3:
            left.append(abs(steps[j] - at))
            weight.append(max(1, int(n)))
    e = np.repeat(left, weight)
    return {"edges": len(rows), "metres": round(total), "clear_edges": len(left), "shift_m": [round(float(dx), 2), round(float(dy), 2)],
            "median_m": round(float(np.median(e)), 2), "rmse_m": round(float(np.sqrt((e ** 2).mean())), 2), "p95_m": round(float(np.percentile(e, 95)), 2)}


def roofs(ws, out, reach=230):
    """Main roof levels of the floor-code areas in view, from the points alone."""
    w, pts = _load(out)
    c = np.median(w["centre"], 0)
    z = ground_level(pts, c[0], c[1])
    pics = _pictures(out, w, 25, 25, 5)
    size = pics[0][3].shape[1::-1]
    rows = []
    for i, f in enumerate(read_json(ws.work / "layers/current/extra/building_parts.geojson")["features"]):
        g = shapely.geometry.shape(f["geometry"])
        if g.area < 40 or math.dist(g.centroid.coords[0], c[:2]) > reach:
            continue
        h = roof_check.cloud_height(g, pts, z, inset=1.5)  # the inset is wider than the error of the satellite position
        if h:
            good = h["share"] >= 0.5 and h["points"] >= 50
            at = roof_check.locate(g.exterior.coords, z, pics, size, about=h["height"], reach_m=2.5) if good else None
            rows.append({"part": i, "floors": f["properties"]["floors"], "structure": f["properties"]["structure"], **h, "good": good,
                         "outline": at and {k: at[k] for k in ("height", "dx", "dy", "clear", "at_limit")}})
    seen = [r["outline"] for r in rows if r["outline"] and not r["outline"]["at_limit"]]
    shift = {"dx": round(float(np.median([a["dx"] for a in seen])), 2), "dy": round(float(np.median([a["dy"] for a in seen])), 2), "roofs": len(seen),
             "spread": [round(float(1.4826 * np.median(np.abs(np.array([a[k] for a in seen]) - np.median([a[k] for a in seen])))), 2) for k in ("dx", "dy")]} \
        if len(seen) >= 5 else None
    write_json(out / "roof_control.json", {"ground_z": z, "shift_of_track": shift, "roofs": rows})
    print("error of the satellite position, from roofs:", json.dumps(shift))
    good = [r["height"] / r["floors"] for r in rows if r["good"] and r["floors"] > 1]
    print(f"{len(rows)} roofs, {sum(r['good'] for r in rows)} good; height per storey: median {np.median(good):.2f} m")


def main(argv=None, root=cfgmod.ROOT):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["frames", "place", "roofs", "ground"])
    ap.add_argument("code")
    a = ap.parse_args(argv)
    ws = cfgmod.Workspace(cfgmod.load(), root)
    out = require_private(ws.work / "video" / a.code.lower(), root)
    if a.cmd == "frames":
        frames(ws, load_center(ws.center), a.code, out)
    elif a.cmd == "place":
        place(out)
    elif a.cmd == "roofs":
        roofs(ws, out)
    else:
        ground(ws, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
