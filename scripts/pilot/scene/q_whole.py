"""Which buildings of the area the browser may draw whole from the owner's earlier stylised model, and which stay ours.

The old model is of low precision, so it only stands in where nothing better than a guess exists for the looks of a
building. A building whose street front was rebuilt from the video stays ours. Position comes from the old model,
ground level and (within reason) height from our own data. Nothing of this is written back into the layers.
"""
import json
from pathlib import Path

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import Point, Polygon

COVERED = 0.4          # a building of ours gives way when this much of it lies under houses of the old model
CLASH = 0.15           # an old house is left out when this much of it lies on a building that stays
ON_ROAD = 0.25         # ... or on the road
SCALE = (0.8, 1.25)    # heights are corrected within these limits; beyond them the two are not the same thing
BIG, SHARE = 800.0, 0.2  # a large block of which the record covers only a small piece of wall is taken whole
SLENDER = (25.0, 5.0)  # m, height over width: a tower like this that touches an old house is a leftover piece of a map, not a building
SAME = 0.55            # overlap of outlines (shared over joint area) from which a house may lend its roof to a building that stays
CANOPY = (36.0, 11.5)  # m, size of the roof that the old model draws over a forecourt
GUESSED = {"default_value", "storeys_times_usual_height", "q_model"}


def units(folder, shift):
    """[{i, polygon, height, mark}] of the old model in scene coordinates; marks are its hand-made landmarks."""
    out = []
    for f in sorted(Path(folder).glob("ring*.json")):
        d = json.loads(f.read_text())
        roofs_ = [shapely.affinity.translate(shapely.affinity.rotate(shapely.box(-CANOPY[0] / 2, -CANOPY[1] / 2, CANOPY[0] / 2, CANOPY[1] / 2), p[3], origin=(0, 0), use_radians=True), p[1] + shift[0], p[2] + shift[1])
                  for p in d.get("pl") or [] if p[0] == "gas"]
        for u in d["units"]:
            g = Polygon([(x + shift[0], y + shift[1]) for x, y in u["p"]]).buffer(0)
            if g.area > 1:
                out.append({"i": u["i"], "polygon": g, "height": float(u["H"]), "mark": u.get("lm") or ("canopy" if u.get("zh") or (u["H"] < 7 and any(g.intersection(r).area > 0.6 * g.area for r in roofs_)) else None)})  # canopies of filling stations are drawn with the avenue
        if d.get("ase"):
            out.append({"i": "community", "polygon": Polygon([(x + shift[0], y + shift[1]) for x, y in d["ase"]["pod"]]).buffer(0), "height": 0.0, "mark": "community"})
    return out


def on_road(folder, shift, road, inside=0.4):
    """{kind: [[ring number, index]]}: yard walls, party walls and boxes of the old model that would stand on our road."""
    zone, out = road.buffer(-inside), {}
    shapely.prepare(zone)
    for n, f in enumerate(sorted(Path(folder).glob("ring*.json"))):
        d = json.loads(f.read_text())
        for kind, rows in (("yd", d.get("yd")), ("pw", d.get("pw")), ("yb2", d.get("yb2")), ("bs", d.get("bs")), ("cab", (d.get("cy") or {}).get("cab"))):
            for i, r in enumerate(rows or []):
                ends = [r[:2], r[2:4]] if kind in ("yd", "pw") else [r[:2], r[:2]]
                if shapely.LineString([(x + shift[0], y + shift[1]) for x, y in ends]).intersects(zone):
                    out.setdefault(kind, []).append([n, i])
    return out


def plan(builds, polys, read, old, road, level):
    """(ids of ours that give way, [{i, base, scale, ours}] to draw). `read`: recorded fronts; `level(x, y)`: ground."""
    polys = list(polys)
    keep = [b["id"] in read and not (g.area > BIG and np.hypot(*np.subtract(read[b["id"]]["b"], read[b["id"]]["a"])) < SHARE * g.exterior.length)
            for b, g in zip(builds, polys)]
    kept = shapely.union_all([g for g, k in zip(polys, keep) if k]) if any(keep) else Point()
    shapely.prepare(kept)
    shapely.prepare(road)
    good = [u for u in old if u["polygon"].intersection(kept).area < CLASH * u["polygon"].area
            and (u["mark"] or u["polygon"].intersection(road).area < ON_ROAD * u["polygon"].area)]
    if not good:
        return set(), []
    tree, shapes = shapely.STRtree([u["polygon"] for u in good]), [u["polygon"] for u in good]
    away, share = set(), {}
    for k, (b, g) in enumerate(zip(builds, polys)):
        near = tree.query(g, predicate="intersects")
        if not len(near):
            continue
        parts = [g.intersection(shapes[j]) for j in near]
        for j, p in zip(near, parts):
            share.setdefault(int(j), []).append((p.area, k))
        if not keep[k] and shapely.union_all(parts).area >= COVERED * g.area:
            away.add(b["id"])
    out = []
    for j, u in enumerate(good):
        if u["mark"] == "canopy":
            continue  # an open roof on posts, not a house
        area, k = max(share.get(j, [(0, None)]))
        rest = sum(a for a, n in share.get(j, []) if builds[n]["id"] not in away)
        if rest > 0.5 * shapes[j].area and not u["mark"]:
            continue  # most of it stands where a building of ours stays
        b = builds[k] if k is not None else None
        c, scale = u["polygon"].representative_point(), 1.0
        if b and not u["mark"] and b["height_from"] not in GUESSED and area > 0.6 * shapes[j].area and area > 0.6 * polys[k].area:
            ratio = (b["top"] - b["base"]) / u["height"]
            scale = ratio if SCALE[0] <= ratio <= SCALE[1] else 1.0
        out.append({"i": u["i"], "base": round(b["base"] if b else float(level(c.x, c.y)), 2), "scale": round(scale, 3), "ours": area > 0.3 * shapes[j].area,
                    "ring": [[round(x, 2), round(y, 2)] for x, y in u["polygon"].geoms[0].exterior.coords] if u["polygon"].geom_type == "MultiPolygon" else [[round(x, 2), round(y, 2)] for x, y in u["polygon"].exterior.coords]})
    boxes = shapely.STRtree([Polygon(u["ring"]) for u in out])
    for b, g, k in zip(builds, polys, keep):
        h = b["top"] - b["base"]
        if not k and b["id"] not in away and h > SLENDER[0] and h > SLENDER[1] * g.area ** 0.5 and len(boxes.query(g, predicate="dwithin", distance=1.0)):
            away.add(b["id"])
    return away, out


def canopies(builds, polys, old):
    """Ids of buildings on our map that are open roofs on posts: one can walk below them."""
    open_ = shapely.union_all([u["polygon"] for u in old if u["mark"] == "canopy"])
    return {b["id"] for b, g in zip(builds, polys) if b.get("away") and g.intersection(open_).area > 0.6 * g.area}


def roofs(builds, polys, read, old):
    """[{i, base, above, id}]: roofs of old houses, set on the buildings whose front was rebuilt from the video."""
    out = []
    for b, g in zip(builds, polys):
        if b["id"] not in read or b.get("away"):
            continue
        fit = [(u["polygon"].intersection(g).area / u["polygon"].union(g).area, n) for n, u in enumerate(old) if not u["mark"] and u["polygon"].intersects(g)]
        if fit and max(fit)[0] >= SAME:
            u = old[max(fit)[1]]
            out.append({"i": u["i"], "base": round(b["top"] - u["height"] + 0.03, 2), "scale": 1.0, "above": round(u["height"] - 0.3, 2), "id": b["id"]})
    return out


def bare(building):
    """Takes the assumed things off a roof that gets another one."""
    building["volumes"] = [v for v in building["volumes"] if v["z0"] < building["top"] - 0.1 or v["why"] == "map"]
    building["tanks"] = []


def cuts(builds, read):
    """[{a, b, top}]: pieces of wall rebuilt from the video on buildings that are otherwise drawn whole."""
    return [{"a": read[b["id"]]["a"], "b": read[b["id"]]["b"], "length": max([p.get("u1", 0) for p in read[b["id"]]["parts"]] + [read[b["id"]]["length"]]),
             "top": round(b["base"] + max([p.get("z1", 0) for p in read[b["id"]]["parts"]] + [0]), 2)} for b in builds if b.get("away") and b["id"] in read]
