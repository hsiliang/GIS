"""Layers -> one scene file that Blender can read without any GIS library.

    .venv/bin/python scripts/pilot/scene/export.py [--out data/local/p1/scenes/mvp]

Reads layers/refined (everything) and layers/refined_area (the approved area); buildings outside the area are
only backdrop. Writes scene.npz (ground, road, kerb, paint) and scene.json (buildings, poles, shots, checks).
Private: coordinates and NLSC outlines, so the output must stay in a git-ignored folder.

Known simplifications: arcades only on streets where the videos show them; deck heights between printed spot
heights, pier places, wires, tree shapes and the height of rooftop additions are estimates; no signs, signals or
lane lines; poles and kerbs have one assumed height each.
"""
import argparse
import math
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pilot.common import config as cfgmod, osm, tiles  # noqa: E402
from pilot.common.atomic import read_json, write_json  # noqa: E402
from pilot.common.dataset import Dataset, require_private  # noqa: E402
from pilot.ortho_check import flight_of  # noqa: E402
from pilot.scene import decks, drape, facade, front_mesh, front_record, furniture, green, massing, plates, q_fronts, q_model, q_whole, roofs, signs, wires  # noqa: E402
from pilot.vector import heights  # noqa: E402
from pilot.common.crs import to_tm2  # noqa: E402
from pilot.vector import signals as lights, street_things as things  # noqa: E402

STEP, MARGIN = 10.0, 60.0
SMOOTH = 15.0                   # metres; the 20 m terrain and single spot heights leave waves that no street has
BED = 0.35                      # assumed height of planted strips in the road
WORN = 0.6                      # wear read from the photo's contrast, 0 to 1; from here on paint is drawn faded
KERB, PAINT = 0.12, 0.02        # assumed kerb height; paint above the road so that the two never flicker
SKIRT = 0.5                     # walls go this far into the ground, so that no gap shows on a slope
POLE_H, POLE_R = 10.0, 0.15     # assumed; no source gives pole heights


def terrain(ws, offset, bounds):
    ground = heights.Ground(ws.raw / "dem20/dem20.zip", bounds, offset, margin=MARGIN + 60)
    ground.spots = np.array(read_json(ws.work / "layers/current/extra/spot_heights.json")["ground"]).reshape(-1, 3)
    x0, y0 = (math.floor((v - MARGIN) / STEP) * STEP for v in bounds[:2])
    cols, rows = (math.ceil((v + MARGIN - o) / STEP) + 1 for v, o in zip(bounds[2:], (x0, y0)))
    z = [[ground.at(x0 + c * STEP, y0 + r * STEP)[0] for c in range(cols)] for r in range(rows)]
    z = cv2.GaussianBlur(np.array(z, np.float64), (0, 0), SMOOTH / STEP, borderType=cv2.BORDER_REPLICATE)
    return drape.Terrain(x0, y0, STEP, z)


def rounded(vols):
    """The volumes on a millimetre grid. One that only hung together at a point becomes several."""
    return [{**v, "polygon": g} for v in vols for g in massing.parts_of(shapely.set_precision(v["polygon"], 0.001), 0.01)]


def solid(v):
    """A volume ready for Blender: rings counter-clockwise outside, top triangles."""
    g = orient(v["polygon"])
    xy = shapely.get_coordinates(shapely.get_parts(shapely.constrained_delaunay_triangles(g))).reshape(-1, 4, 2)[:, :3]
    a, b = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    turn = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0
    xy[turn] = xy[turn][:, ::-1]
    return {"rings": [np.round(shapely.get_coordinates(r)[:-1], 3).tolist() for r in (g.exterior, *g.interiors)],
            "cap": np.round(xy, 3).tolist(), "z0": round(v["z0"], 3), "z1": round(v["z1"], 3), "under": v["under"],
            "wall": v["wall"], "roof": v["roof"], "why": v["why"], "colour": v["colour"]}


def arcade_lines(ws, offset):
    """Lines of the streets where arcades were seen (local/arcade_streets.json; no file, no arcades)."""
    f = ws.root / "local/arcade_streets.json"
    names = {s["name"] for s in read_json(f)["streets"]} if f.exists() else set()
    return [w.line for w in osm.load(ws.raw / "osm/osm.json", offset) if w.highway and w.tags.get("name") in names
            and w.tags.get("bridge", "no") == "no" and not w.highway.endswith("_link")]


def buildings(ws, ds, ter, mine, road, read, old, lender):
    """[{"id", "area", "base", "storey_m", "volumes", "tanks"}], counts, the photo, outlines as the photo shows them"""
    shapes = ds.shapes("buildings")
    changes = read_json(ws.work / "layers/refined/extra/changes.json")["buildings"]
    lean = read_json(ws.work / "layers/relief.json")
    photo = roofs.Photo(tiles.load_layer(ws.raw / "nlsc/ortho", ds.offset, "RGB"), flight_of(lean["flights"]["ortho"]), lean["height_factor"]["value"])
    areas = {}
    for f in read_json(ws.work / "layers/current/extra/building_parts.geojson")["features"]:
        g = shapely.geometry.shape(f["geometry"])
        for b in f["properties"]["buildings"]:
            areas.setdefault(b, []).append((g, f["properties"]["floors"]))
    streets, out, count, seen = arcade_lines(ws, ds.offset), [], Counter(), []
    polys = [g for _, g in shapes]
    near = shapely.STRtree(polys)
    shapely.prepare(road)
    for p, g in shapes:
        ident, height, floors, structure = p["building_id"], float(p["height"]), p["floors"], p["structure"]
        shape = read.get(ident, {}).get("massing", {})
        if "top" in shape:  # the video shows another height than the map's storeys give
            height, floors = shape["top"], shape.get("floors")
            structure = structure if floors else None
        source = next((e for e in p["provenance"] if e["attribute"] == "height"), {})
        if "top" not in shape and source.get("method") == "default_value" and old.get(ident, {}).get("height"):
            height, floors, source = float(old[ident]["height"]), old[ident]["floors"], {"method": "q_model", "confidence": "inferred"}
        xy = shapely.get_coordinates(g)
        base = float(p["base_z"])
        bottom = min(float(ter.at(xy).min()), base) - SKIRT
        edges = []
        if any(s.distance(g) < 30 for s in streets):
            around = unary_union([polys[i] for i in near.query(g.buffer(32)) if polys[i] is not g])
            edges = massing.front_edges(g, streets, road, around)
        front = read.get(ident)
        if lender and height >= 5.5:
            more = [q for q in lender.arcades(g) if not any(math.dist(q[0], e[0]) + math.dist(q[1], e[1]) < 0.1 or math.dist(q[0], e[1]) + math.dist(q[1], e[0]) < 0.1 for e in edges)]
            count["arcade from the old model"] += bool(more) and not front
            edges = edges + more
        if front:  # what a video shows counts more than the rule for the street
            edges = []
        here = [(a.intersection(g), f) for a, f in areas.get(ident, []) if a.intersects(g)]
        roof = roofs.read(photo, g, height)
        leaned = affinity.translate(g, *photo.shift(g.centroid.x, g.centroid.y, height))
        seen += [g, unary_union([g, leaned]).convex_hull if g.area < 400 else leaned]
        vols, tanks = massing.raise_building(ident, g, base, bottom, height, floors, structure, here if "top" not in shape else [], roof,
                                             changes[ident]["rooftop_storey"], edges)
        if shape.get("set_back"):
            vols, tanks = massing.stepped(vols, tanks, front["a"], front["b"], front_mesh.outward(front), shape["set_back"], base + shape["street_top"])
        recess = front and front_record.recess(front, shape.get("street_top", height))
        if recess:
            vols = massing.hollowed(vols, front["a"], front["b"], front_mesh.outward(front), recess[0], base, base + recess[1], columns=False)  # the record holds the columns that were seen
        if ident in old and (floors or 0) >= 3:
            extra = q_model.stair_houses(vols, old[ident])
            vols += extra
            count["stair house from the old model"] += bool(extra)
            tanks = [] if extra else tanks  # the tank was put there by chance and could stand inside
        count["height from the old model"] += source.get("method") == "q_model"
        n = floors or max(1, round(height / 3.2))
        out.append({"id": ident, "area": ident in mine, "base": base, "top": base + height, "bottom": bottom,
                    "open_sides": edges, "storey_m": height / n if 2.4 <= height / n <= 6 else height / max(1, round(height / 3.2)),
                    "height_from": "front_record" if "top" in shape else source.get("method"), "height_confidence": shape["seen"] if "top" in shape else source.get("confidence"), "tanks": tanks, "volumes": rounded(vols)})
        count["sheet seen" if roof and roof["sheet"] else "no sheet seen" if roof else "roof not visible"] += 1
        count["arcade"] += any(v["under"] for v in vols)
        count["roof count only"] += any(v["why"] == "count" for v in vols)
        count["roof addition"] += any(v["wall"] == "sheet" and v["z0"] >= base + height - 0.01 for v in vols)
    return out, dict(count), photo, seen


def shrubs(hedges, spacing=0.55):
    """Small plants in rows along the planted strips: [(x, y, radius)]"""
    out = []
    for h in hedges:
        box = shapely.get_coordinates(h.minimum_rotated_rectangle)[:4]
        sides = sorted([(box[0], box[1], box[3]), (box[1], box[2], box[0])], key=lambda q: -math.dist(q[0], q[1]))[0]
        a, b, c = sides
        n = max(1, round(math.dist(a, b) / spacing))
        for k in range(n):
            for r in (0.3, 0.7):
                p = a + (b - a) * (k + 0.5) / n + (c - a) * r
                if h.contains(Point(p)):
                    out.append((float(p[0]), float(p[1]), 0.42))
    return out


def seen_walls(ws):
    """{building id: sRGB colour} of walls that the walk video shows well (footage/fronts.py)."""
    f = ws.work / "video/m3/a/flat.json"
    out = {}
    for b, r in (read_json(f) if f.exists() else {}).items():
        if r["blur"] <= 0.13 and r["wall_bgr"]:
            c = r["wall_bgr"][::-1]
            if max(c) - min(c) < 0.24 * max(c) and max(c) > 75:  # a stronger colour is a sign, darker is shade
                out[b] = c
    return out


def fronts(ws, ds, shapes, builds, mine, road, ways, read, old, lender):
    """Box table of everything on the outer walls of the area's buildings; sets b["wall_rgb"]."""
    main = {g.wkb for g in arcade_lines(ws, ds.offset)}
    kind = {w: "street" for w in ("primary", "secondary", "tertiary")}
    streets = [(w.line, "main" if w.line.wkb in main else kind.get(w.highway, "lane")) for w in osm.roads(ways) if w.line.length > 5]
    around = facade.Around([g for _, g in shapes], [b["top"] for b in builds], road, streets)
    colours, rows, count = seen_walls(ws), [], Counter()
    for i, ((p, g), b) in enumerate(zip(shapes, builds)):
        dice = random.Random("wall" + b["id"])
        chance, lent = dice.choice(facade.WALLS), old.get(b["id"])
        b["wall_rgb"] = facade.linear(colours.get(b["id"]) or lent or chance).round(4).tolist()
        b["wall_from"] = "video" if b["id"] in colours else "q_model" if lent else "chance"
        if b["id"] not in mine or b.get("away"):
            continue
        count["wall colour seen in the video"] += b["id"] in colours
        count["wall colour from the old model"] += b["wall_from"] == "q_model"
        bodies = [v for v in b["volumes"] if v["wall"] in ("wall", "sheet") and v["why"] in ("map", "street") and v["z1"] > b["base"] + 2.3]
        open_sides = [(q[0], q[1], massing.ARCADE_DEPTH) for q in b.pop("open_sides")] if any(v["under"] for v in bodies) else []
        walls = around.walls(i, g, open_sides)
        if b["id"] in read:  # this wall is built from its record
            count["wall read from the video"] += 1
            walls = [e for e in walls if not front_mesh.same_wall(read[b["id"]], e["a"], e["b"])]
        for e in walls:
            u = np.subtract(e["b"], e["a"]) / math.dist(e["a"], e["b"])
            inside = Point((e["a"][0] + e["b"][0]) / 2 - u[1] * 0.3, (e["a"][1] + e["b"][1]) / 2 + u[0] * 0.3)
            e["top"] = max((v["z1"] for v in bodies if v["polygon"].contains(inside) and v["z1"] <= b["top"] + 0.01), default=b["top"]) - b["base"]
            e["above"] = e.pop("above_z") - b["base"]
            if e["arcade"] and not any(v["under"] and v["polygon"].contains(inside) for v in bodies):
                e["arcade"] = 0.0  # the rule asked for one, but this house is too tall or too small for it
            count[e["kind"]] += 1
        storeys = (None if b["height_from"] == "front_record" else p["floors"]) or max(1, round((b["top"] - b["base"]) / 3.2))
        if lender:
            rest = []
            for e in walls:
                up_to = lender.dress(rows, e, b["base"], b["id"])
                if up_to is None:
                    rest.append(e)
                else:
                    facade.bare_storeys(rows, b["id"], e, colours.get(b["id"]) or lent or chance, b["base"], storeys, b["storey_m"], up_to)
            b["walls_from_q_model"], walls = len(walls) - len(rest), rest
            count["wall from the old model"] += b["walls_from_q_model"]
            count["building with walls from the old model"] += b["walls_from_q_model"] > 0
        facade.dress(rows, b["id"], walls, colours.get(b["id"]) or lent or chance, b["base"], storeys, b["storey_m"], b["top"] - b["base"])
    return rows, count


def signal_masts(ws, road, solid, ter):
    """Signal poles at junctions that OpenStreetMap lists as signalled; where the poles stand is a rule (vector/signals.py)."""
    extra = ws.work / "layers/refined/extra"
    nodes = np.array(read_json(extra / "signal_nodes.json")).reshape(-1, 2)
    middles = things.middles(nodes)
    found = []
    for a in read_json(extra / "approaches.json"):
        j = min(middles, key=lambda q: math.dist(q, a["middle"]), default=None)
        if j and 3 < math.dist(j, a["middle"]) < 32 and np.dot(np.subtract(j, a["middle"]), a["direction"]) > 2:
            found.append({**a, "junction": j})
    shapely.prepare(road)
    shapely.prepare(solid)
    f = ws.root / "local/street_things.json"
    seen = [things.mast(s["at"], s["towards"], s["arm"], s["side"]) for s in things.settled(read_json(f)["signals"] if f.exists() else [], road, solid)]
    out = seen + [p for p in lights.place(found, road, solid) if all(math.dist(p["at"], q["at"]) > 3 for q in seen)]
    for p in out:
        p["z"] = float(ter.at([p["at"]])[0]) + KERB
    return out


def street_furniture(ws, ds, ways, road, solid, poles, masts, ter, file):
    """Lamps, signs, pedestrian signals and bus stops (vector/street_things.py) as parts for Blender, and their counts."""
    f = ws.root / "local/street_things.json"
    eye = read_json(f) if f.exists() else {"lamps": [], "signs": [], "zone": [], "zone_m": 0}
    zone = shapely.LineString(eye["zone"]).buffer(eye["zone_m"]) if len(eye["zone"]) > 1 else Point()
    for g in (road, solid, zone):
        shapely.prepare(g)
    inside = shapely.box(*road.bounds).buffer(-20).intersection(ter.box)
    streets = [w for w in osm.roads(ways) if w.line.within(inside)]
    made, parts = Counter(), furniture.Parts()
    height = lambda at: float(ter.at([at])[0]) + KERB  # noqa: E731
    posts = [tuple(m["at"]) for m in masts] + [(p[1], p[2]) for p in poles]
    main = things.apart(things.lamps(streets, road, solid, things.settled(eye["lamps"], road, solid), zone), posts)
    for p in main:
        parts.street_lamp(p["at"], height(p["at"]), p["over"])
        made[f"lamp {p['seen']}"] += 1
    lane = things.lamps_on_poles([(p[1], p[2]) for p in poles if inside.contains(Point(p[1:3]))], main, road)
    for p in lane:
        parts.lane_lamp(p["at"], height(p["at"]), p["over"])
        made["lamp on a power pole, rule"] += 1
    stops = [e for e in read_json(ws.raw / "osm/osm.json")["elements"] if e["type"] == "node" and e.get("tags", {}).get("highway") == "bus_stop"]
    called = {tuple(map(float, np.subtract(to_tm2(e["lon"], e["lat"]), ds.offset))): "|".join(e["tags"].get(k, "") for k in ("name", "name:en")) for e in stops}
    stops = [p for p in called if inside.contains(Point(p))]
    english = {w.tags["name"]: w.tags.get("name:en", "") for w in streets if w.tags.get("name")}
    signs_ = [{**s, "seen": "photo"} for s in [*things.settled([s for s in eye["signs"] if not s.get("exact")], road, solid), *(s for s in eye["signs"] if s.get("exact"))]]  # exact: stands against a wall where the road layer leaves no verge
    on_post = [s for s in signs_ if not s.get("on")]
    rule = [*things.bus_stops(stops, road, solid, streets), *things.one_way_signs(streets, road, solid), *things.speed_signs(streets, road, solid),
            *things.name_plates(streets, road, solid)]
    seen_stops = [s["at"] for s in signs_ if s["plates"] == ["bus"]]
    rule = [r for r in rule if (things.far_from(r["at"], seen_stops, 15) if r["seen"] == "map" else not zone.contains(Point(r["at"])))]
    taken = posts + [p["at"] for p in main] + [s["at"] for s in on_post]
    for s in signs_ + things.apart(rule, taken):
        if s["plates"] == ["bus"]:
            s["plates"] = ["bus:" + called[min(called, key=lambda p: math.dist(p, s["at"]))]]
        s["plates"] = [plates.name_face(p[5:], english.get(p[5:], "")) if s["seen"] == "rule" and p.startswith("name:") else p for p in s["plates"]]
        parts.sign(s, height(s["at"]) - (KERB if s.get("exact") else 0))
        for p in s["plates"]:
            made[f"sign {p.split(':')[0]} {s['seen']}"] += 1
    groups = {}
    for p, g in ds.shapes("markings"):
        if p["code"] == "crosswalk_ladder":
            groups.setdefault(p["group"], []).append(g)
    nodes = things.middles(np.array(read_json(ws.work / "layers/refined/extra/signal_nodes.json")).reshape(-1, 2))
    for bars in groups.values():
        if len(bars) < 4 or min((shapely.union_all(bars).distance(Point(n)) for n in nodes), default=99) > 22:
            continue
        for at, towards in things.crosswalk_ends(bars, road, solid):
            near = min((m for m in masts), key=lambda m: math.dist(m["at"], at), default=None)
            on = near is not None and math.dist(near["at"], at) < 3.5
            axis = int(round(math.degrees(math.atan2(towards[1], towards[0])) / 90)) % 2
            at = near["at"] if on else at
            parts.walker_light(at, height(at), towards, go=axis != 0, post=not on)
            made["pedestrian signal, rule"] += 1
    for m in masts:
        parts.signal(m)
    feet = [Point(t[:2]) for t in parts.tubes if t[7] in ("mast", "steel", "stainless") and t[2] < t[5] - 1.5 and t[0] == t[3] and t[1] == t[4]]
    made["posts"], made["posts_on_road"] = len(feet), sum(road.contains(p) for p in feet)
    made["posts_in_buildings"] = sum(solid.contains(p) for p in feet)
    return parts.done(file), dict(made)


def checks(polys, road, ter, builds):
    """Gates G1, G2 and G4 of docs/04 for this scene."""
    tree, both = shapely.STRtree(polys), 0.0
    i, j = tree.query(polys, predicate="intersects")
    k = i < j
    if k.any():
        arr = np.array(polys, dtype=object)
        both = float(shapely.area(shapely.intersection(arr[i[k]], arr[j[k]])).sum())
    # The volumes standing on the ground must cover the outline again: nothing outside, nothing lost.
    off = []
    for b, p in zip(builds, polys):
        ground = unary_union([v["polygon"] for v in b["volumes"] if v["z0"] <= b["bottom"] + 0.01])
        off.append((max(ground.difference(p).area, p.difference(ground).area), b["id"]))
    gap = [b["bottom"] - float(ter.at(shapely.get_coordinates(p)).min()) for b, p in zip(builds, polys)]
    return {"G1_building_on_road_m2": round(float(sum(shapely.area(shapely.intersection(np.array(polys, dtype=object), road)))), 3),
            "G2_building_on_building_m2": round(both, 3), "G4_floating_buildings": sum(v > 0 for v in gap),
            "volumes_outside_or_missing_m2": round(float(max(off)[0]), 3), "worst_outline": max(off)[1], "volumes_upside_down": sum(v["z1"] <= v["z0"] for b in builds for v in b["volumes"]),
            "top_not_above_ground": sum(b["top"] <= b["base"] for b in builds)}


def deck_clashes(deck, builds, polys):
    """Gate for viaducts: buildings that reach into a deck above them."""
    q = deck["verts"][deck["faces"][deck["top"]]]
    tiles_ = shapely.polygons(q[:, :, :2])
    tree, out = shapely.STRtree(tiles_), {}
    for b, p in zip(builds, polys):
        for i in tree.query(p, predicate="intersects"):
            if b["top"] > q[i, :, 2].min() - decks.THICK - 0.5 and tiles_[i].intersection(p).area > 0.5:
                out[b["id"]] = round(out.get(b["id"], 0) + float(tiles_[i].intersection(p).area), 1)
    return out


def shots(ws, area, links, polys, ter, fps, read):
    """Camera paths as data (docs/04, part 5), so that the same move can be rendered again in another style."""
    x0, y0, x1, y1 = area.bounds
    cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 0.72
    z = float(ter.at([(cx, cy)])[0])
    out, n = [], 10 * fps
    out.append({"name": "orbit", "lens_mm": 35, "keys": [
        {"at": [cx + r * math.cos(a), cy + r * math.sin(a), z + 430], "look": [cx, cy, z]}
        for a in (math.radians(-120 + 70 * i / (n - 1)) for i in range(n))]})
    solid = unary_union(polys)
    shapely.prepare(solid)

    def drive(name, line, up, ahead, drop, seconds, clear):
        k = seconds * fps
        pts = [line.interpolate(i / (k + 1), normalized=True) for i in range(k)]
        if min(solid.distance(p) for p in pts) < clear:
            return None
        keys = []
        for i, p in enumerate(pts):
            d = i / (k + 1) * line.length + ahead
            q = line.interpolate(d)
            if d > line.length:  # keep the last direction beyond the end
                e, f = line.interpolate(line.length - 1), line.interpolate(line.length)
                q = Point(f.x + (f.x - e.x) * (d - line.length), f.y + (f.y - e.y) * (d - line.length))
            g, h = (float(v) for v in ter.at([(p.x, p.y), (q.x, q.y)]))
            keys.append({"at": [p.x, p.y, g + up], "look": [q.x, q.y, h + up - drop]})
        return {"name": name, "lens_mm": 24, "keys": keys}

    def smooth(line):
        pts = [line.interpolate(d) for d in np.arange(0, line.length, 5)]
        c = np.array([(p.x, p.y) for p in pts])
        w = np.ones(9) / 9
        pad = np.vstack([np.repeat(c[:1], 4, 0), c, np.repeat(c[-1:], 4, 0)])
        return LineString(np.column_stack([np.convolve(pad[:, i], w, "valid") for i in (0, 1)]))

    def stretch(classes, longest, clear):
        """The part of a wide road inside the area with most building front beside it."""
        best = None
        for p, g in links:
            if p["road_class"] != "road" or p["highway"] not in classes:
                continue
            for part in shapely.get_parts(g.intersection(area)):
                if part.geom_type != "LineString":
                    continue
                for s in np.arange(0, max(1, part.length - longest), 25):
                    piece = shapely.ops.substring(part, s, s + longest)
                    if piece.length < longest * 0.8:
                        continue
                    line = smooth(piece)
                    if solid.distance(line) < clear:
                        continue
                    score = solid.intersection(line.buffer(30)).area
                    if best is None or score > best[0]:
                        best = (score, line)
        return best and best[1]
    for name, classes, longest, up, ahead, drop, clear in (
            ("avenue", ("primary", "secondary", "tertiary"), 170, 18, 70, 9, 3), ("street", ("residential", "tertiary", "unclassified"), 90, 1.7, 30, 0, 1.5)):
        line = stretch(classes, longest, clear)
        shot = line and drive(name, line, up, ahead, drop, 10, clear)
        if shot:
            out.append(shot)
    path = front_mesh.walk(read)
    shot = path and drive("shops", LineString(path), 3.0, 20, -1.6, 20, 3)
    if shot:  # the view swings slowly from one row of fronts to the other
        for i, k in enumerate(shot["keys"]):
            dx, dy = k["look"][0] - k["at"][0], k["look"][1] - k["at"][1]
            s = 0.55 * math.sin(2 * math.pi * i / len(shot["keys"]))
            k["look"][0], k["look"][1] = k["look"][0] - dy * s, k["look"][1] + dx * s
        out.append(shot)
    return out


def main(argv=None, root=cfgmod.ROOT):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/local/p1/scenes/mvp")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--whole", action="store_true", help="for the viewer: leave out the buildings that it draws whole from the earlier model")
    args = ap.parse_args(argv)
    ws = cfgmod.Workspace(cfgmod.load(), root)
    out = require_private(Path(root) / args.out / "scene.json", root).parent
    out.mkdir(parents=True, exist_ok=True)
    ds, cut = Dataset.load(ws.work / "layers/refined"), Dataset.load(ws.work / "layers/refined_area")
    area = shapely.geometry.shape(next(f["geometry"] for f in read_json(ws.work / "area/area.geojson")["features"]
                                       if f["properties"]["role"] == "area"))
    mine = {p["building_id"] for p, _ in cut.features("buildings")}
    shapes = ds.shapes("buildings")
    polys = [g for _, g in shapes]
    road = unary_union([g for _, g in ds.shapes("road_surface")])
    ter = terrain(ws, ds.offset, unary_union([*polys, road]).bounds)
    read, unsound = front_mesh.load(ws.root / "local/fronts", ws.work / "packs")
    for k, v in unsound.items():
        print("front record left out:", k, v)
    lent = q_model.load(ws.root, ws.root / "local/old_q_map.json", [(p["building_id"], g) for p, g in shapes])
    link = ws.root / "local/old_q_map.json"
    sides = q_fronts.read(ws.work / "q_model", read_json(link)["shift_to_scene_m"]) if link.exists() else []
    lender, skins = q_fronts.Lender(sides) if sides else None, q_fronts.skins([(p["building_id"], g) for p, g in shapes], sides) if sides else {}
    tones = {k: q_fronts.rgb(v) for k, v in q_fronts.skins([(p["building_id"], g) for p, g in shapes], sides, "colour").items()} if sides else {}
    builds, made, photo, seen = buildings(ws, ds, ter, mine, road, read, lent, lender)
    whole, lids, cut_out = [], [], []
    if args.whole and link.exists():
        old_units = q_whole.units(ws.root / read_json(link)["folder"], read_json(link)["shift_to_scene_m"])
        away, whole = q_whole.plan(builds, polys, read, old_units, road, lambda x, y: float(ter.at([(x, y)])[0]) + KERB)
        for b in builds:
            b["away"] = b["id"] in away
        posts = q_whole.canopies(builds, polys, old_units)
        for b in builds:
            b["canopy"] = b["id"] in posts
        lids, cut_out = q_whole.roofs(builds, polys, read, old_units), q_whole.cuts(builds, read)
        for b in builds:
            if any(r["id"] == b["id"] for r in lids):
                q_whole.bare(b)
    arrays = {}
    arrays["road_v"], arrays["road_f"] = drape.surface(road, ter)
    ways = osm.load(ws.raw / "osm/osm.json", ds.offset)
    plants = green.read(photo.raster, road, seen, 3)
    water = unary_union([Polygon(w.coords).buffer(0) for w in ways if w.tags.get("natural") == "water" and len(w.coords) > 3 and w.coords[0] == w.coords[-1]])
    water = water.intersection(ter.box).difference(road).difference(unary_union(polys))
    lawn = unary_union(plants["green"]).intersection(ter.box).difference(unary_union([road, water]))
    f = ws.work / "layers/refined/extra/pavement.geojson"
    beside = {"strip": [], "walkway": [], "hedge": []}
    for d in read_json(f)["features"] if f.exists() else []:
        beside[d["properties"]["kind"]].append(shapely.geometry.shape(d["geometry"]))
    hedge = unary_union(beside["hedge"]).difference(unary_union([road, *polys]))
    strip, walkway = (unary_union(beside[k]).intersection(ter.box).difference(unary_union([road, hedge, *polys])) for k in ("strip", "walkway"))
    lawn, water = (g.difference(unary_union([strip, walkway, hedge])) for g in (lawn, water))
    arrays["strip_v"], arrays["strip_f"] = drape.surface(strip, ter, KERB)
    arrays["walkway_v"], arrays["walkway_f"] = drape.surface(walkway, ter, KERB)
    arrays["green_v"], arrays["green_f"] = drape.surface(lawn, ter, KERB)
    arrays["water_v"], arrays["water_f"] = drape.surface(water, ter, KERB - 0.1)
    arrays["ground_v"], arrays["ground_f"] = drape.surface(ter.box.difference(unary_union([road, water, lawn, strip, walkway])), ter, KERB)
    beds = unary_union([unary_union(plants["planters"]).intersection(road), hedge])
    arrays["bed_v"], arrays["bed_f"] = drape.surface(beds, ter, BED)
    arrays["bedside_v"], arrays["bedside_f"] = drape.kerb(beds.boundary, ter, BED)
    spots = [(s[0], s[1], s[3]) for s in read_json(ws.work / "layers/current/extra/spot_heights.json")["other"] if s[2] > 2.5]
    deck, bridge = decks.build(ways, ter.box, spots, lambda x, y: float(ter.at([(x, y)])[0]), unary_union([road, *polys]))
    if deck:
        arrays["deck_v"], arrays["deck_f"], arrays["deck_top"] = deck["verts"], deck["faces"], deck["top"]
    bed_zone, xy = beds.buffer(0.3), np.array([*plants["trees"], *shrubs(beside["hedge"])]).reshape(-1, 3)
    shapely.prepare(bed_zone)
    in_bed = shapely.contains_xy(bed_zone, xy[:, 0], xy[:, 1])
    wet = shapely.contains_xy(water, xy[:, 0], xy[:, 1]) | ~shapely.contains_xy(ter.box, xy[:, 0], xy[:, 1])
    trees = [[round(float(v), 2) for v in (x, y, z + (BED if b else KERB), r)] + [int(b)] for (x, y, r), z, b, w in zip(xy, ter.at(xy[:, :2]), in_bed, wet) if not w]
    arrays["kerb_v"], arrays["kerb_f"] = drape.kerb(road.boundary, ter, KERB)
    for color, old in (("white", False), ("yellow", False), ("red", False), ("white", True), ("yellow", True)):
        paint = unary_union([g for p, g in ds.shapes("markings") if p["color"] == color and (color != "red" and (p.get("wear") or 0) >= WORN) == old])
        color += "_old" if old else ""
        for part, lift in ((paint.intersection(road.difference(beds)), PAINT), (paint.difference(road), KERB + PAINT)):  # bays may lie on yards
            v, f = drape.surface(part, ter, lift)
            k = f"paint_{color}" + ("" if lift == PAINT else "_yard")
            arrays[k + "_v"], arrays[k + "_f"] = v, f
    np.savez_compressed(out / "scene.npz", **arrays)
    rows, made["walls"] = fronts(ws, ds, shapes, builds, mine, road, ways, read, tones, lender)
    levels = {b["id"]: {"top": b["top"], "ground": float(ter.at([tuple((p + q) / 2 for p, q in zip(read[b["id"]]["a"], read[b["id"]]["b"]))])[0]) + KERB} for b in builds if b["id"] in read}
    table, sheets, made["read_fronts"] = front_mesh.arrays(read, levels)
    for b in builds:
        b["skin"] = skins.get(b["id"])
    for k, file in q_fronts.add_signs(table, sheets, lender.signs, ws.work / "q_model") if lender else []:
        shutil.copy(file, out / f"signs_{k}.png")
    np.savez_compressed(out / "fronts.npz", **table)
    for k, im in enumerate(sheets):
        im.save(out / f"signs_{k}.png")
    dressed = facade.meshes(rows)
    np.savez_compressed(out / "facade.npz", **{f"{m}_{k}": v for m, d in dressed.items() for k, v in d.items()})
    signs.sheets(out)
    made["on_walls"] = {m: len(d["v"]) // 4 for m, d in dressed.items()}
    made.update({"trees": len(trees), "planters": len(plants["planters"]), "green_m2": round(lawn.area), "water_m2": round(water.area), "bridges": bridge})
    found = checks(polys, road, ter, builds)
    found["buildings_in_viaduct"] = deck_clashes(deck, builds, polys) if deck else {}
    for b in builds:
        b.pop("open_sides", None)
        b["volumes"] = [solid(v) for v in b["volumes"]]
    poles = [[p["pole_id"], g.x, g.y, float(ter.at([(g.x, g.y)])[0])] for p, g in ds.shapes("poles")]
    streets = [g for p, g in ds.shapes("road_links") if g.length > 20]
    pairs = wires.join([p[1:3] for p in poles], streets, unary_union(polys))
    hanging = wires.strands([p[1:] for p in poles], pairs)
    masts = signal_masts(ws, road, unary_union(polys), ter)
    parts, made["furniture"] = street_furniture(ws, ds, ways, road, unary_union(polys), poles, masts, ter, out / "plates.png")
    write_json(out / "scene.json", {
        "furniture": parts,
        "signals": masts,
        "wires": hanging,        "fps": args.fps, "pole": {"height": POLE_H, "radius": POLE_R, "assumed": True}, "poles": poles, "trees": trees, "piers": deck["piers"] if deck else [], "buildings": builds,
        "whole": {"shift": read_json(link)["shift_to_scene_m"], "units": whole, "roofs": lids, "cuts": cut_out, "on_road": q_whole.on_road(ws.root / read_json(link)["folder"], read_json(link)["shift_to_scene_m"], road)} if whole else None,
        "shots": shots(ws, area, cut.shapes("road_links"), polys, ter, args.fps, read), "checks": found, "made": made}, indent=None)
    print({"roofs lent": len(lids), "ours that give way": sum(b.get("away", False) for b in builds), "drawn from the old model": len(whole), "of them unknown to our maps": sum(not u["ours"] for u in whole), **found, **made, "wire_spans": len(pairs), "signal_poles": len(masts), "buildings": len(builds), "in_area": len(mine), **{k: len(v) for k, v in arrays.items() if k.endswith("_f")}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
