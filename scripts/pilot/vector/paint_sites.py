"""Where to paint: centre lines and crosswalks that a photo shows, stop lines that follow from them."""
import math

import numpy as np
from shapely.geometry import LineString, Point

from . import markings, roads

# Limits set by a test on places where no such paint is expected (docs/06): a yellow line of this strength was
# found on 2 of 224 one-way and service roads, bars of this strength on about 1 in 10 plain road sections (some of
# those are crosswalks that OpenStreetMap lacks), against 4 in 5 mapped crossings.
SEEN_LINE, SEEN_BARS = 1.35, 8.0


def centre_lines(ways, photos, road, least_m=40, half=4.0):
    """[{"way", "line", "dashed", "photos", "ratio"}] for roads whose yellow line shows in at least one photo.

    photos: {name: (yellow index, raster)}. Kerb lines are yellow or red as well, so a trace that keeps to the
    side of the road is not a centre line."""
    out = []
    for w in ways:
        if w.line.length < least_m or w.tags.get("oneway") == "yes" or w.highway == "service":
            continue
        found = []
        for name, (index, raster) in photos.items():
            img, d, off, (x, y) = markings.straightened(index, raster, w.line, half)
            t = markings.trace_paint(img, 0.15)
            ratio = t["value"] / max(t["chance"], 0.05)
            if ratio < SEEN_LINE:
                continue
            pts = np.column_stack([x[np.arange(len(d)), t["path"]], y[np.arange(len(d)), t["path"]]])
            line = LineString(pts).simplify(0.12)
            sides = [roads.section(w.line, float(s), road, 25, 5) for s in d[::5]]
            sides = [(s, o) for s, o in zip(sides, off[t["path"]][::5]) if s and s[1] - s[0] < 30]
            if len(sides) < 4:
                continue
            place = float(np.median([(o - s[0]) / (s[1] - s[0]) for s, o in sides]))
            if 0.3 <= place <= 0.7:
                found.append({"photo": name, "ratio": round(ratio, 2), "line": line, "dashed": markings.is_dashed(t["along"]),
                              "place": round(place, 2)})
        if found:
            best = max(found, key=lambda f: f["ratio"])
            near = [f for f in found if f["line"].hausdorff_distance(best["line"]) < 1.5]
            out.append({"way": w.id, "line": best["line"], "dashed": best["dashed"], "ratio": best["ratio"], "place": best["place"],
                        "photos": sorted(f["photo"] for f in near)})
    return out


def crosswalks(nodes, ways, photos, road, reach=5.0):
    """Judge every mapped crossing. nodes: [(node id, Point, tags)]; photos: newest first. One record each, with
    "seen": photo, map or none. An older photo is asked only if the newer ones show nothing (shade, trees)."""
    by_node = {}
    for w in ways:
        for i, n in enumerate(w.nodes):
            by_node.setdefault(n, []).append((w, i))
    out = []
    for nid, p, tags in nodes:
        hit = [(w, i) for w, i in by_node.get(nid, []) if w.line.length > 8]
        if not hit:
            continue
        w, _ = max(hit, key=lambda h: h[0].line.length)
        at = w.line.project(p)
        sec = roads.section(w.line, at, road, 25, 5)
        if sec is None or not 4 <= sec[1] - sec[0] <= 40:
            continue
        half = min(max(-sec[0], sec[1]), 20)
        best = None
        for name, (index, raster) in photos.items():  # newest first: crosswalks have been moved in recent years
            if best and best[0] >= SEEN_BARS:
                break
            img, d, off, _ = markings.straightened(index, raster, w.line, half, step=0.25, across=0.1)
            inside = (off > sec[0] + 0.5) & (off < sec[1] - 0.5)
            if inside.sum() < 30:
                continue
            for mid in np.arange(at - reach, at + reach + 0.1, 0.5):
                rows = np.abs(d - mid) <= 1.2
                if rows.sum() >= 8:
                    r, period = markings.bar_period(img[rows][:, inside], 0.1)
                    if best is None or r > best[0]:
                        best = (r, period, float(mid), name)
        mapped = tags.get("crossing:markings", tags.get("crossing", "")) not in ("", "no", "unmarked")
        seen = "photo" if best and best[0] >= SEEN_BARS else "map" if mapped else "none"
        mid = best[2] if seen == "photo" else at
        q, (ux, uy) = w.line.interpolate(mid), roads._direction(w.line, mid)
        c = (sec[0] + sec[1]) / 2
        fit = None
        if seen == "photo":
            index, raster = photos[best[3]]
            img, d, off, _ = markings.straightened(index, raster, w.line, half, step=0.25, across=0.1)
            rows = np.abs(d - mid) <= 7
            fit = markings.bar_layout(img[rows], d[rows], off, best[1], (off > sec[0] + 0.2) & (off < sec[1] - 0.2)) if rows.sum() > 20 else None
            if fit:
                mid = min(max(fit["middle"], 0.0), w.line.length)
                q, (ux, uy) = w.line.interpolate(mid), roads._direction(w.line, mid)
        out.append({"node": nid, "way": w.id, "seen": seen, "skew": round(fit["skew"], 3) if fit else 0.0,
                    "phase": round(fit["phase"] - (sec[0] + sec[1]) / 2, 3) if fit else None,
                    "length": round(min(8.0, max(2.0, fit["length"])), 1) if fit else None, "strength": None if best is None else round(best[0], 2),
                    "period": round(best[1], 2) if seen == "photo" else None, "photo": best[3] if seen == "photo" else None,
                    "middle": (q.x - uy * c + ux * c * (fit["skew"] if fit else 0), q.y + ux * c + uy * c * (fit["skew"] if fit else 0)), "direction": (ux, uy), "width": sec[1] - sec[0], "along": mid,
                    "signals": tags.get("crossing") == "traffic_signals" or tags.get("crossing:signals") == "yes"})
    return out


def same_place(sites, polygons, share=0.3):
    """Indexes to keep: of crosswalks that cover each other, the one that shows best. The reference network has
    one crossing node per carriageway, so one painted crosswalk can be found twice."""
    order = sorted(range(len(sites)), key=lambda i: (sites[i]["seen"] != "photo", -(sites[i]["strength"] or 0)))
    keep = []
    for i in order:
        if all(polygons[i].intersection(polygons[j]).area < share * min(polygons[i].area, polygons[j].area) for j in keep):
            keep.append(i)
    return sorted(keep)


def stop_line(site, ways, junctions, clear=2.0, walk=0.4):
    """Stop line for a crosswalk: before it, seen from the traffic that comes towards the junction, on the
    right-hand side (or over the whole width of a one-way road). None if the junction is not near."""
    w = next(x for x in ways if x.id == site["way"])
    here = site["along"]
    near = [w.line.project(Point(w.coords[i])) for i, n in enumerate(w.nodes) if n in junctions]
    near = [a for a in near if 3 < abs(a - here) < 30]
    if not near:
        return None
    towards = 1 if min(near, key=lambda a: abs(a - here)) > here else -1
    one_way = w.tags.get("oneway") == "yes"
    if one_way and towards < 0:
        return None
    ux, uy = site["direction"][0] * towards, site["direction"][1] * towards
    back = (site.get("length") or 4.0) / 2 + clear + walk / 2 + abs(site.get("skew", 0.0)) * site["width"] / 4
    mx, my = site["middle"][0] - ux * back, site["middle"][1] - uy * back
    half = site["width"] / 2 - 0.5
    return markings.draw_stop_line((mx, my), (ux, uy), half if one_way else -0.25, -half)
