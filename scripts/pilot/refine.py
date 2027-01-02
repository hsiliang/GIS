#!/usr/bin/env python3
"""Second pass over the layers: squarer outlines, measured heights, poles, road strips and paint.

  refine.py build      layers/current -> layers/refined   (current is never changed, so every step can be undone)
  refine.py clip       layers/refined -> layers/refined_area   (the approved area)
  refine.py answers    how well the automatic road classes match the user's answers (local/road_answers.json)
  refine.py status

Every change is written to refined/extra/changes.json with the value before and after. The frozen check values
are not read here (a test checks that).
"""
import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from pilot import layers as first
from pilot import source_stats
from pilot.common import config as cfgmod
from pilot.common import official_heights, osm, standards, tiles
from pilot.common.atomic import read_json, write_json
from pilot.common.crs import load_center, to_tm2
from pilot.common.dataset import Dataset, feature, require_private
from pilot.common.runner import Runner, Step
from pilot.common.state import JobStore
from pilot.vector import (height_model, heights, markings, paint_check, paint_lanes, paint_plan, paint_shapes, paint_sites, paint_streets, passage, pavement, poles, regularize,
                          road_class, roads)
from pilot.vector.classes import topo_masks

ev = first.evidence
MAIN_SHARE = 0.25  # as in layers.py: the storeys of a building are the highest code over a real part of it


# --- heights -------------------------------------------------------------------------------------

def main_floors(parts):
    """Storeys from the shares of the floor codes ({"5": 0.6, "1": 0.2}) or None."""
    by = {int(k): v for k, v in parts.items()}
    total = sum(by.values())
    for f in sorted(by, reverse=True):
        if total and sum(v for g, v in by.items() if g >= f) >= MAIN_SHARE * total:
            return f
    return None


def relief_heights(relief, parts, shapes, least_part=0.25, least_building=0.5):
    """{building id: roof record}: the measured roof area that covers most of the building, else its own outline."""
    by_part = {r["key"]: r for r in relief["roofs"] if r["kind"] == "part" and r["clear"] >= least_part and not r["at_limit"]}
    own = {r["key"]: r for r in relief["roofs"] if r["kind"] == "building" and r["clear"] >= least_building and not r["at_limit"]}
    cover = {}
    for i, f in enumerate(parts):
        g = shapely.geometry.shape(f["geometry"])
        for b in f["properties"]["buildings"]:
            if b in shapes:
                cover.setdefault(b, []).append((g.intersection(shapes[b]).area / shapes[b].area, i))
    out = {}
    for b in shapes:
        share, i = max(cover.get(b, [(0, None)]), key=lambda c: c[0])
        if share >= 0.4 and i in by_part:
            out[b] = {**by_part[i], "share": round(share, 2)}
        elif b in own:
            out[b] = {**own[b], "share": 1.0}
    return out


REGISTER = "local/official_heights_i3s.csv"  # written by scripts/i3s_heights.py
FRONTS = "video/m3/a/fronts.json"  # heights of street fronts from the walk, footage/street.py


def height_order(cands, relief, sure=1.5, share=0.25):
    """The usual order of the sources, except that a roof measurement that is not very clear and far from the
    storeys on the map does not win against them: it may have caught another edge. Both stay in the record, and
    the building goes on the review list.
    The same holds when two separate storey counts (1/1000 map and NLSC register) agree and the lean is far from both."""
    by = {c["source"]: c["value"] for c in cands}
    order = list(height_model.ORDER)
    if relief and "relief" in by and "floors" in by and relief["clear"] < sure and \
            abs(by["relief"] - by["floors"]) > max(height_model.REVIEW_M, share * by["floors"]):
        order.remove("relief")
        order.insert(order.index("floors") + 1, "relief")
    elif {"relief", "floors", "register"} <= set(by) and not height_model.apart(by["floors"], by["register"]) and \
            all(height_model.apart(by["relief"], by[k]) for k in ("floors", "register")):
        order.remove("relief")
        order.insert(order.index("floors") + 1, "relief")
    if any(c.get("more_storeys", 0) >= 3 for c in cands):
        # The map then read a podium or a house since replaced: measured roofs side with the register (2024).
        order.remove("register")
        order.insert(order.index("floors"), "register")
    return tuple(order)


def video_heights(roofs, parts, shapes, least_share=0.5):
    """{building id: height} for buildings whose main roof the video measured."""
    out = {}
    for r in roofs:
        if r["good"]:
            g = shapely.geometry.shape(parts[r["part"]]["geometry"])
            for b in parts[r["part"]]["properties"]["buildings"]:
                if b in shapes and g.intersection(shapes[b]).area >= least_share * shapes[b].area:
                    out[b] = r["height"]
    return out


def storey_table(relief, video, parts, least=8):
    """{floors: usual height here} from measured roofs of this very area. The permits only know buildings since
    2002, whose storeys are higher than those of the older houses that make up most of the area."""
    by = {}
    for r in relief.get("roofs", []):
        if r["kind"] == "part" and r["clear"] >= 0.5 and not r["at_limit"] and r["area"] >= 60:
            by.setdefault(r["floors"], []).append(r["height"])
    out = {f: round(float(np.median(v)), 2) for f, v in by.items() if len(v) >= least}
    each = [r["height"] / r["floors"] for r in video if r["good"] and r["floors"] > 1]
    return out, (round(float(np.median(each)), 3) if len(each) >= 6 else None)


def storey_height(floors, structure, table, each, fh):
    """(height, where from) for a number of storeys."""
    if structure != "metal" and floors in table:
        return table[floors], "roofs_measured_here"
    if structure != "metal" and each and floors > 1:
        return round(floors * each, 2), "storey_height_from_video"
    return round(fh.estimate(floors, structure)[0], 2), "permits_of_the_city"


def height_candidates(props, row, relief, official, storeys, sigma, video=None, register=None):
    out, how = [], row["height_from"]
    if official:
        out.append(height_model.candidate("official", official["height_m"]))
    if video:
        out.append(height_model.candidate("video", video))
    if relief and relief["height"] > 2.2:
        out.append(height_model.candidate("relief", relief["height"], sigma))
    if how in ("permit", "osm"):
        out.append(height_model.candidate(how, props["height"]))
    floors = main_floors(row["parts"]) or (props["floors"] if how == "from_floors" else None)
    if floors:
        out.append(height_model.candidate("floors", storeys(floors, props["structure"])[0]))
    if register:
        # Where the register has one storey more than the map, measured roofs are only about 1.3 m higher, not a
        # storey: probably a house built on part of the roof. The main roof then is that of the map's storeys.
        n = register.get("floors")
        extra = bool(n and floors and n - floors == 1)
        out.append(height_model.candidate("register", storeys(floors if extra else n, props["structure"])[0] if n else register["height_m"],
                                          rooftop=extra, more_storeys=n - floors if n and floors else 0))
    if how in ("neighbours", "default"):
        out.append(height_model.candidate(how, props["height"]))
    return out


# --- roads ---------------------------------------------------------------------------------------

def moved_corners(old, new):
    """{old corner: new corner} of outlines whose corners were moved but neither added nor removed."""
    out = {}
    for k, p in old.items():
        q = new[k]
        for r, t in zip((p.exterior, *p.interiors), (q.exterior, *q.interiors)):
            if len(r.coords) == len(t.coords):
                out.update({a: b for a, b in zip(r.coords, t.coords) if a != b})
    return out


def follow_buildings(road, old, new, near=0.45):
    """The road keeps touching the houses after their corners moved by a few centimetres.

    Road corners that are house corners move with them. Other road corners on a wall slide onto the new wall.
    Cutting and filling along the walls would do the same, but leaves a trail of tiny edges."""
    moved = moved_corners(old, new)
    solid = unary_union(list(new.values()))
    was = unary_union(list(old.values()))
    places = shapely.STRtree(shapely.points(np.array(list(moved), float).reshape(-1, 2)))
    touched = lambda c: len(places.query(Point(c), predicate="dwithin", distance=60)) > 0  # noqa: E731
    edge, before = solid.boundary, was.boundary
    for g in (edge, before, solid):
        shapely.prepare(g)

    def ring(r):
        out = []
        for c in r.coords[:-1]:
            c = tuple(c[:2])
            if c in moved:
                c = moved[c]
            elif before.dwithin(Point(c), 0.02) and touched(c) and not edge.dwithin(Point(c), 1e-6):
                q = shapely.ops.nearest_points(edge, Point(c))[0]
                if math.dist((q.x, q.y), c) <= near:
                    c = (q.x, q.y)
            if not out or math.dist(out[-1], c) > 1e-3:
                out.append(c)
        return out if len(out) > 2 else None
    out = []
    for p in roads._parts(road):
        if p.geom_type != "Polygon" or not (shell := ring(p.exterior)):
            continue
        q = Polygon(shell, [h for r in p.interiors if (h := ring(r))])
        for x in roads._parts(q if q.is_valid else q.buffer(0)):
            if x.geom_type != "Polygon" or x.area <= 1:
                continue
            x = roads.drop_short_edges(x, 0.5, 0.15)
            if x.intersection(solid).area > 1e-3:
                x = x.difference(solid)
            for y in roads._parts(x):
                if y.geom_type == "Polygon" and y.area > 1:
                    z = roads.drop_short_edges(y, 0.5, 0.05)
                    out.append(z if z.intersection(solid).area <= 0.05 else y)
    return out


def outer_strips(road, at, reach=12.0, room=0.35):
    """The strip along the edge of the paved area that drawn poles show to be no driving lane."""
    edge, out = road.boundary, []
    for p, depth in at:
        near = [g for g in roads._lines(shapely.ops.linemerge(edge.intersection(p.buffer(reach)))
                                        if edge.intersection(p.buffer(reach)).geom_type == "MultiLineString"
                                        else edge.intersection(p.buffer(reach)))]
        if near:
            side = min(near, key=p.distance)
            out.append(side.buffer(depth + room, cap_style="flat").intersection(road))
    return unary_union(out) if out else Polygon()


def failed_links(ways, road, cfg, frame):
    """Reference links whose ends the surface does not join: [(LineString, way)] (same test as the scorer)."""
    from pilot import metrics
    links = {}
    use = Counter(n for w in ways for n in set(w.nodes))
    for w in ways:
        if w.highway == "service" and w.tags.get("service") in ("parking_aisle", "driveway"):
            continue
        start = 0
        for i in range(1, len(w.coords)):
            if use[w.nodes[i]] > 1 or i == len(w.coords) - 1:
                line = LineString(w.coords[start:i + 1])
                if frame.contains(line) and line.length > cfg["min_edge_m"]:
                    links[frozenset((w.nodes[start], w.nodes[i]))] = (line, w)
                start = i

    def joined(line, half):
        comps = [g for g in metrics._parts(road.buffer(-half)) if g.area > cfg["min_component_m2"]]
        return comps, shapely.STRtree(comps)
    wide, narrow, bad = joined(None, cfg["clear_halfwidth_m"]), joined(None, 0.5), []

    def ok(line, comps, tree):
        a, b = line.interpolate(cfg["end_offset_m"]), line.interpolate(line.length - cfg["end_offset_m"])
        i, j = tree.nearest(a), tree.nearest(b)
        return i == j and comps[i].distance(a) <= cfg["end_search_m"] and comps[j].distance(b) <= cfg["end_search_m"]
    for line, w in links.values():
        if not ok(line, *wide):
            bad.append((line, w, ok(line, *narrow)))
    return bad, len(links)


def explain_link(line, way, narrow_ok, road, solid, ink, mask, raster):
    """Why a reference link is not drivable in the drawn surface; the survey map has the last word."""
    r = passage.way_through(line.interpolate(3), line.interpolate(line.length - 3), ink, mask, raster)
    built = line.intersection(solid).length / line.length
    off = line.difference(road.buffer(0.5)).length / line.length
    if narrow_ok:
        why = "joined_but_narrower_than_2.5_m"
    elif built > 0.5:
        why = "reference_drawn_over_houses"
    elif way.tags.get("access") in ("private", "no"):
        why = "private"
    elif passage.judge(r) == "closed":
        why = "closed_on_survey_map"
    elif passage.judge(r) == "line_across":
        why = "gate_kerb_or_wall_drawn"
    else:
        why = "open_ground_not_drawn_as_road"
    return {"way": way.id, "highway": way.highway, "service": way.tags.get("service"), "length_m": round(line.length, 1),
            "why": why, "survey_map": passage.judge(r), "built_share": round(built, 2), "off_surface_share": round(off, 2)}


def classify_links(ws, offset, ground, ways, gaps, ink, topo, solid):
    """(features of layer road_links, summary, lines that are no road). Nothing without the complete land-use layer:
    a missing map tile looks exactly like land that is no road."""
    folder = ws.raw / "nlsc/landuse_traffic"
    here, want = len(list(folder.glob("block_*.json"))), len(list((ws.raw / "nlsc/topo1k").glob("block_*.json")))
    if here < want:
        return [], {"skipped": f"land-use layer has {here} of {want} blocks"}, []
    r = tiles.load_layer(folder, offset)
    decks = unary_union([w.line.buffer(7) for w in ways if w.highway and w.tags.get("bridge", "no") != "no"
                         and w.highway.removesuffix("_link") in ("motorway", "trunk", "primary", "secondary")])
    rows = road_class.link_table(ground, gaps, r.array[:, :, 3] > 127, r, ink, solid, decks, road_class.facility_mask(r.array))
    automatic = Counter(x["road_class"] for x in rows)
    metres = Counter()
    file = ws.root / "local/road_answers.json"
    answered = road_class.apply_answers(rows, read_json(file)["answers"]) if file.exists() else 0
    out = []
    for n, x in enumerate(rows, 1):
        e, a = x["evidence"], x.get("answer", {})
        cars, foot = road_class.CLASSES[x["road_class"]]
        metres[x["road_class"]] += e["length_m"]
        width = a.get("width_m") or (e["lane_width_m"] if e["transport_share"] < 0.5 and e["lane_share"] >= 0.5 else e["transport_width_m"])
        prov = [ev("road_class", "user" if a else "nlsc/landuse_traffic", "answer_to_a_question" if a else "transport_land_along_the_line", x["confidence"]),
                ev("place", "osm", "reference_line", "inferred")]
        out.append(feature(x["line"], link_id=f"{ws.config['pilot_id']}-L{n:05d}", static_class="fixed", road_class=x["road_class"],
                           confidence=x["confidence"], cars=a.get("cars", cars), on_foot=a.get("on_foot", foot),
                           covered=bool(a.get("covered", e["built_share"] >= 0.5)), dead_end=bool(a.get("dead_end", e["open_ends"] < 2)),
                           width_m=width, why=x["why"], way=x["way"], highway=x["highway"], from_m=x["from_m"], to_m=x["to_m"], provenance=prov))
    table = [{"question": x["answer"]["question"], "automatic": x["automatic"], "answer": x["road_class"], "evidence": x["evidence"],
              "from_m": x["from_m"], "to_m": x["to_m"]} for x in rows if "answer" in x]
    write_json(ws.work / "qa/road_answers_check.json", sorted(table, key=lambda t: (t["question"], t["from_m"])))
    lines = [x["line"] for x in rows if x["road_class"] in ("non_road", "building")]
    # The reference network without what the land-use survey (or the user) calls no road, for a second score.
    off = Counter()
    for x in rows:
        off[x["way"]] += (x["to_m"] - x["from_m"]) * (x["road_class"] in ("non_road", "building"))
    length = {w.id: w.line.length for w in ground}
    drop = {w for w, n in off.items() if n > 0.5 * length[w]}
    data = read_json(ws.raw / "osm/osm.json")
    write_json(ws.work / "qa/reference_roads_landuse.json", {**data, "elements": [e for e in data["elements"] if e["id"] not in drop or e["type"] != "way"]}, indent=None)
    return out, {"links": automatic, "metres": {k: round(v) for k, v in metres.items()}, "answers_used": answered}, lines


def answer_agreement(table):
    """Rows and counts: same class, and same verdict on "is it a road for the public at all"."""
    road = lambda c: c not in ("non_road", "building")
    rows = [{**t, "same_class": t["automatic"] == t["answer"], "same_verdict": road(t["automatic"]) == road(t["answer"])} for t in table]
    return rows, {"questions": len(rows), "same_class": sum(r["same_class"] for r in rows), "same_verdict": sum(r["same_verdict"] for r in rows)}


def lines_beside(way_line, ink, raster, road, reach=16.0):
    """Lines of the survey map that run along the road: (offset of the first on the right, on the left) or None.

    A line counts if it has ink on 70 % of an 8 m stretch, so lettering and lines across do not. The inner pair
    is the kerb or the front of the houses, whichever comes first."""
    soft = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    img, d, off, _ = markings.straightened(soft, raster, way_line, reach, step=0.5)
    if len(d) < 16:
        return []
    k = np.ones((16, 1), np.float32) / 16
    along = cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE)
    out = []
    for i in range(8, len(d) - 7, 8):
        on = along[i] >= 0.7
        right, left = off[on & (off < -0.8)], off[on & (off > 0.8)]
        sec = roads.section(way_line, float(d[i]), road, 25, 4)
        out.append({"at_m": round(float(d[i]), 1), "inner": round(float(left.min() - right.max()), 2) if len(left) and len(right) else None,
                    "outer": round(sec[1] - sec[0], 2) if sec else None})
    return out


# --- the build -----------------------------------------------------------------------------------

def build(ws, center, out, log=print):
    source = ws.work / "layers/current"
    ds = Dataset.load(source)
    table = {r["building_id"]: r for r in read_json(source / "extra/building_table.json")}
    parts = read_json(source / "extra/building_parts.geojson")["features"]
    old = {p["building_id"]: g for p, g in ds.shapes("buildings")}
    props = {p["building_id"]: p for p, _ in ds.features("buildings")}
    topo = tiles.load_layer(ws.raw / "nlsc/topo1k", ds.offset)
    masks = topo_masks(topo.array)
    changes = {"buildings": {}, "poles": [], "notes": ["`current` holds the values before every change."]}

    log("outlines ...")
    new, squared = regularize.square_all(old)

    log("heights ...")
    with open(ws.raw / "building_permits/permits.csv", encoding="utf-8", newline="") as f:
        fh = heights.FloorHeights(list(csv.DictReader(f)))
    relief_file, relief, sigma = ws.work / "layers/relief.json", {}, height_model.SIGMA["relief"]
    raw_relief = read_json(relief_file) if relief_file.exists() else {}
    if raw_relief:
        relief = relief_heights(raw_relief, parts, old)
    control = ws.work / "video/m1/roof_control.json"
    seen_roofs = read_json(control)["roofs"] if control.exists() else []
    table_here, each = storey_table(raw_relief, seen_roofs, parts)
    video = video_heights(seen_roofs, parts, old)

    def storeys(floors, structure):
        return storey_height(floors, structure, table_here, each, fh)
    csv_file = ws.root / "local/official_heights.csv"
    official, remarks = official_heights.read(csv_file, set(old)) if csv_file.exists() else ({}, [])
    register_file = ws.root / REGISTER
    register, register_remarks = official_heights.read(register_file, set(old)) if register_file.exists() else ({}, [])
    cands = {b: height_candidates(props[b], table[b], relief.get(b), official.get(b), storeys, sigma, video.get(b), register.get(b)) for b in old}
    merged = {b: height_model.merge(c, height_order(c, relief.get(b))) for b, c in cands.items()}
    fronts = ws.work / FRONTS
    seen_fronts = read_json(fronts)["heights"] if fronts.exists() else {}
    merged = {b: height_model.settle(cands[b], m, seen_fronts.get(b)) for b, m in merged.items()}

    source_of = {"official": ("official_3d_viewer", "read_by_a_person"), "video": ("own_drone_video", "roof_points_of_the_reconstruction"), "relief": ("nlsc/ortho", "lean_in_several_flights"),
                 "permit": ("building_permits", "address_match"), "osm": ("osm", "height_tag"),
                 "floors": ("nlsc/topo1k", "storeys_times_usual_height"), "register": ("nlsc/i3s", "lod1_from_storeys"), "neighbours": ("none", "median_of_joined_buildings"),
                 "default": ("none", "default_value")}
    beside = first.edge_neighbours(new, {b: b for b in new})
    feats = []
    for b in sorted(new):
        m, p = merged[b], props[b]
        word = "low" if m["confidence"] in ("low", "conflict") else "measured" if m["source"] in ("video", "relief") else "inferred"
        prov = [e for e in p["provenance"] if e["attribute"] != "height"]
        prov.append(ev("height", *source_of[m["source"]], word, official[b]["read_on"] if m["source"] == "official" else None))
        if squared[b]["result"] == "squared":
            prov.append(ev("footprint_corners", "none", "squared_within_one_pixel", "inferred"))
        floors = p["floors"]
        if table[b]["height_from"] == "permit" and any(d["source"] == "permit" for d in m["differ"]):
            # The permit of another or an older building: its storeys go as well.
            floors = main_floors(table[b]["parts"])
            prov = [e for e in prov if not (e["attribute"] == "floors" and e["source"] == "building_permits")]
        feats.append(feature(new[b], **{**p, "floors": floors, "height": m["height"], "provenance": prov, "edge_neighbours": beside[b]}))
        changes["buildings"][b] = {
            "outline": squared[b], "height_before": p["height"], "height_after": m["height"], "height": m,
            "rooftop_storey": any(c.get("rooftop") for c in cands[b]),
            "candidates": {c["source"]: c["value"] for c in cands[b]}, "relief": relief.get(b)}

    log("road surface ...")
    solids = list(new.values())
    solid = unary_union(solids)
    road_parts = follow_buildings(unary_union([g for _, g in ds.shapes("road_surface")]), old, new)
    road = unary_union(road_parts)
    fills = [shapely.geometry.shape(f["geometry"]) for f in read_json(source / "extra/road_fills.geojson")["features"]]
    fill_u = unary_union(fills) if fills else Polygon()
    ways = osm.load(ws.raw / "osm/osm.json", ds.offset)
    x0, y0 = topo.to_metres(0, topo.array.shape[0])
    x1, y1 = topo.to_metres(topo.array.shape[1], 0)
    frame = shapely.box(x0, y0, x1, y1).buffer(-30)
    ground = [w for w in osm.roads(ways) if w.line.intersects(frame)]
    mask = np.zeros(masks["black"].shape, np.uint8)
    cv2.fillPoly(mask, [np.column_stack(topo.to_pixels(*np.asarray(g.exterior.coords).T[:2])).round().astype(np.int32) for g in solids], 1)
    mask = mask > 0
    bad, links = failed_links(ground, road, ws.config["score"]["network"], frame)
    explained = [explain_link(line, w, narrow, road, solid, masks["black"], mask, topo) for line, w, narrow in bad]
    gaps = []
    lines = {w.id: w.line for w in ways}
    for g in read_json(source / "extra/road_gaps.json"):
        if g.get("way") and g["decision"].startswith(("bridged", "extended")):
            line = lines[g["way"]]
            a, b = line.interpolate(max(0, g["from_m"] - 1)), line.interpolate(min(line.length, g["to_m"] + 1))
            g = {**g, "survey_map": passage.judge(passage.way_through(a, b, masks["black"], mask, topo))}
        gaps.append(g)

    log("road classes ...")
    links_out, class_summary, non_road = classify_links(ws, ds.offset, ground, ways, gaps, masks["black"] | masks["red"], topo, solid)
    if non_road:
        # Surface that was only filled in along a line which is no road is taken out again; drawn surface stays.
        drawn_only = unary_union([g for _, g in Dataset.load(ws.work / "layers/drawn_roads_only").shapes("road_surface")])
        cut = unary_union([n.buffer(6, cap_style="flat") for n in non_road]).intersection(fill_u).difference(drawn_only.buffer(0.05))
        kept = [p for p in roads._parts(road.difference(cut)) if p.geom_type == "Polygon" and p.area > 4]
        road_parts = [q for p in kept for q in first._no_overlap([roads.drop_short_edges(p, 0.5, 0.15)], solids)]
        class_summary["filled_surface_removed_m2"] = round(road.area - sum(p.area for p in road_parts), 1)
        road = unary_union(road_parts)

    f = ws.root / "local/kerb_seen.json"
    kerbs = read_json(f) if f.exists() else {"items": [], "hedges": []}
    drawn_road = road
    beside = {"strip": [], "walkway": []}
    if kerbs["items"]:
        road, beside = pavement.apply(road, kerbs["items"], solid)
        road_parts = pavement.polygons(road, 4)
    hedges = [LineString(h["line"]).buffer(h["width_m"] / 2, cap_style="flat") for h in kerbs["hedges"]]
    strip_zone = unary_union(beside["strip"]) if beside["strip"] else Polygon()

    log("poles ...")
    district = [p for p in source_stats.read_poles(ws.raw / "taipower_poles/poles.csv")[0]]
    raw = [(x - ds.offset[0], y - ds.offset[1]) for x, y in district]
    raw = [p for p in raw if frame.contains(Point(p))]
    found = poles.find_symbols(masks["black"])
    sx, sy = topo.to_metres([s["x"] for s in found], [s["y"] for s in found])
    symbols = [(float(x), float(y), s["clean"]) for x, y, s in zip(sx, sy, found) if frame.contains(Point(x, y))]
    for g in (road, solid):
        shapely.prepare(g)
    shift = poles.common_shift(raw, [s[:2] for s in symbols])
    placed, unused = poles.resolve(raw, symbols, road, solid, shift=shift[:2])
    pole_feats, drawn = [], []
    for n, (p, r) in enumerate(zip(raw, placed), 1):
        pid = f"{ws.config['pilot_id']}-P{n:05d}"
        changes["poles"].append({"pole_id": pid, "from": [round(v, 2) for v in p], "to": r["at"] and [round(r["at"].x, 2), round(r["at"].y, 2)],
                                 **{k: r[k] for k in ("was", "decision", "confidence", "moved_m", "depth_m")}})
        if r["at"] is None:
            continue
        mapped = r["decision"].startswith("map_symbol")
        prov = [ev("existence", "taipower_poles", "open_data", "measured"),
                ev("position", "nlsc/topo1k" if mapped else "taipower_poles", "pole_symbol" if mapped else "free_place_in_error_box",
                   r["confidence"], ws.config["layers"]["survey_year"] if mapped else None)]
        # Drawn in the outer strip in front of the houses, where poles really stand: evidence, not a clash.
        extra = {"registered_exception": True} if mapped and road.contains(r["at"]) else {}
        pole_feats.append(feature(r["at"], pole_id=pid, static_class="fixed", provenance=prov, **extra))
        if r["decision"] == "map_symbol_verge":
            drawn.append((r["at"], r["depth_m"]))
    strips = outer_strips(road, drawn)

    log("paint ...")
    rules, photos_y, photos_w = standards.load("road_markings"), {}, {}
    for name in ws.config["tiles"]["layers"]:
        if name.startswith("ortho") and list((ws.raw / "nlsc" / name).glob("block_*.json")):
            if name in ("ortho", "ortho_2024", "ortho_2022"):  # older paint may have been moved since
                r = tiles.load_layer(ws.raw / "nlsc" / name, ds.offset, "RGB")
                photos_y[name], photos_w[name] = (markings.paint_index(r.array, "yellow"), r), (markings.paint_index(r.array, "white"), r)
    wide_ways = [w for w in ground if w.line.within(frame)]
    centre = paint_sites.centre_lines(wide_ways, photos_y, road)
    nodes = [(e["id"], Point(to_tm2(e["lon"], e["lat"])[0] - ds.offset[0], to_tm2(e["lon"], e["lat"])[1] - ds.offset[1]), e.get("tags", {}))
             for e in read_json(ws.raw / "osm/osm.json")["elements"] if e["type"] == "node" and e.get("tags", {}).get("highway") == "crossing"]
    nodes = [n for n in nodes if frame.contains(n[1])]
    use = Counter(n for w in ground for n in set(w.nodes))
    junctions = {n for n, k in use.items() if k > 1} - {n[0] for n in nodes}
    probes = paint_sites.unmapped(wide_ways, junctions, [n[1] for n in nodes], road=road)
    crossings = paint_sites.crosswalks(nodes + probes, wide_ways, photos_w, road)
    blocked = [Point(f["geometry"]["coordinates"]).buffer(0.3) for f in pole_feats]
    tree = shapely.STRtree(blocked) if blocked else None
    paint = []

    def add(code, polygons, seen, group, prov, color=None, where=None):
        where = road if where is None else where
        color = color or next((m["color"] for m in rules["markings"] if m["code"] == code), "white")
        for p in polygons:
            hit = [blocked[i] for i in tree.query(p, predicate="intersects")] if tree is not None and not p.is_empty else []
            for q in markings.allowed([p], where, hit):
                for x in roads._parts(q):
                    if x.geom_type == "Polygon" and x.area > 1e-3:
                        paint.append(feature(x, marking_id=f"{ws.config['pilot_id']}-K{len(paint) + 1:05d}", static_class="fixed",
                                             code=code, color=color, seen=seen, group=group, provenance=prov))
    # The centre line stops where another street (not a yard entrance) joins.
    streets = Counter(n for w in ground if w.highway != "service" for n in set(w.nodes))
    place = {n: Point(p) for w in ground for n, p in zip(w.nodes, w.coords)}
    crossings_of_roads = [place[n].buffer(6.0) for n, k in streets.items() if k > 1 and sum(
        1 for w in ground if w.highway != "service" and n in w.nodes[1:-1]) + sum(
        n in (w.nodes[0], w.nodes[-1]) for w in ground if w.highway != "service") / 2 > 1]
    f = ws.root / "local/paint_seen.json"
    taken, seen_file = [], read_json(f) if f.exists() else {}
    # Streets read as a whole come first and are complete: inside them no detector adds anything along the street.
    streets_read = paint_streets.load(seen_file.get("streets", []))
    corridor = unary_union([st.corridor() for st in streets_read]) if streets_read else Point()
    walked = []
    for n, st in enumerate(streets_read):
        white, gold = photos_w.get("ortho_2024"), photos_y.get("ortho_2024")
        for m, (code, polys, seen, color, method) in enumerate(paint_streets.draw(st, white, gold, rules)):
            if code == "crosswalk_ladder":  # two carriageways may share one crosswalk
                polys = [p for p in polys if not any(p.intersects(w) for w in walked)]
                walked.append(paint_plan.hull(polys, 0.3))
            add(code, polys, seen, f"street:{n}:{m}", [ev("place", "nlsc/ortho_2024", method, "inferred" if seen == "photo" else "low"),
                                                       ev("size", "K0040014", "standard_size", "inferred")], color)
            if code not in ("junction_guide", "lane_dashed", "centre_double_solid", "centre_dashed", "no_lane_change", "fast_slow_divider"):
                taken.append(paint_plan.hull(polys))
    for n, (code, polys, color, (source, method)) in enumerate(paint_plan.by_eye(seen_file.get("items", []), rules)):
        if code == "crosswalk_ladder":
            polys = [p for p in polys if not any(p.intersects(w) for w in walked)]
            if len(polys) < 3:
                continue
            walked.append(paint_plan.hull(polys, 0.3))
        add(code, polys, "photo", f"eye:{n}", [ev("place", source, method, "inferred"), ev("size", "K0040014", "standard_size", "inferred")], color,
            unary_union([road, strip_zone]) if code == "parking_scooter" else None)
        if code not in ("junction_guide", "lane_dashed"):
            taken.append(paint_plan.hull(polys))
    by_hand = unary_union(taken) if taken else Point()
    sites = paint_plan.confirmed(crossings)
    bars = [paint_plan.bars_of(c, rules) for c in sites]
    bars, unseen = [[b for b, _ in q] for q in bars], [[b for b, ok in q if not ok] for q in bars]
    full = [i for i, b in enumerate(bars) if len(b) >= 4 and not (sites[i]["seen"] != "photo" and any(q.intersects(corridor) for q in b)) and not paint_streets.read(streets_read, b, sites[i]["direction"]) and paint_plan.hull(b, 0).intersection(by_hand).area < 0.15 * paint_plan.hull(b, 0).area]
    sites, bars, unseen = [sites[i] for i in full], [bars[i] for i in full], [unseen[i] for i in full]
    yellow = [(c, markings.smoothed(c["line"]).difference(corridor)) for c in centre]
    drawn_yellow = [shapely.geometry.shape(q["geometry"]) for q in paint if q["properties"]["code"].startswith("centre_")]
    middle = paint_check.Middle([*drawn_yellow, *(g.buffer(0.1) for _, y in yellow for g in roads._lines(y))])
    keep = paint_sites.same_place(sites, [unary_union(b).convex_hull for b in bars])
    approaches = []
    for i in keep:
        c, photo = sites[i], sites[i]["seen"] == "photo"
        prov = [ev("place", "nlsc/ortho" if photo else "osm", "bar_pattern" if photo else "crossing_node", "inferred" if photo else "low"),
                ev("size", "K0040014", "article_185", "inferred")]
        bars[i] = [b for b in bars[i] if not any(b.intersects(w) for w in walked)]  # corners of two crosswalks
        if len(bars[i]) < 3:
            continue
        walked.append(paint_plan.hull(bars[i], 0.3))
        unseen[i] = [u for u in unseen[i] if any(u is b for b in bars[i])]
        add("crosswalk_ladder", [b for b in bars[i] if not any(b is u for u in unseen[i])], c["seen"], f"node:{c['node']}", prov)
        add("crosswalk_ladder", unseen[i], "rule", f"node:{c['node']}", [ev("place", "K0040014", "crosswalk_continued_to_the_kerb", "low"), prov[1]])
        taken.append(paint_plan.hull(bars[i], 1.0))
        seen = paint_sites.approach(c, wide_ways, junctions, photos_w) if photo else None
        front = [(code, g) for code, g in paint_plan.in_front(c, seen, rules, middle) if g.intersection(by_hand).area < 0.2 * g.area and not any(g.intersects(w) for w in walked)]
        for code, g in front:
            add(code, [g], "photo", f"node:{c['node']}", [ev("place", "nlsc/ortho", "bar_across_lanes", "inferred"), ev("size", "K0040014", "standard_size", "inferred")])
            taken.append(paint_plan.hull([g]))
        if seen:
            approaches.append((c, seen["towards"]))
        if not front and c["signals"] and photo and abs(c["skew"]) < 0.25 and (line := paint_sites.stop_line(c, wide_ways, junctions)) and not line.intersects(corridor):
            add("stop_line", [line], "rule", f"node:{c['node']}", [ev("place", "K0040014", "article_170_from_seen_crosswalk", "low")])
    for c, line in yellow:
        code = "centre_dashed" if c["dashed"] else "centre_double_solid"
        prov = [ev("place", "nlsc/ortho", "yellow_line_traced", "inferred" if len(c["photos"]) > 1 else "low"),
                ev("size", "K0040014", "article_181" if c["dashed"] else "article_165", "inferred")]
        for piece in roads._lines(line.difference(unary_union([*taken, *crossings_of_roads]))):
            if piece.length >= 10:  # shorter scraps left between two crossings look like errors
                add(code, markings.draw_line(code, piece, rules), "photo", f"way:{c['way']}", prov)
    newest = {n: photos_w[n][1] for n in ("ortho_2024", "ortho") if n in photos_w}
    for r in newest.values():
        r.array = photos_w[next(k for k, v in photos_w.items() if v[1] is r)][0]
    found = paint_plan.lanes(wide_ways, newest, road, [*taken, *crossings_of_roads, corridor], middle)
    for k, c in enumerate(found):
        for seen, method, trust in ((True, "dash_with_10_m_beat", "inferred"), (False, "filled_between_seen_dashes", "low")):
            add("lane_dashed", [p for p, q in c["polygons"] if q == seen], "photo" if seen else "rule", f"lane:{k}",
                [ev("place", f"nlsc/{c['flight']}", method, trust), ev("size", "K0040014", "article_182", "inferred")])
    drone = ws.work / "video/m1"
    solid = unary_union([shapely.geometry.shape(b["geometry"]) for b in feats])
    if (drone / "ground.png").exists() and (drone / "kerb_check.json").exists():
        g, move = read_json(drone / "ground.json"), read_json(drone / "kerb_check.json")["refined"]["shift_m"]
        image, west, north = cv2.imread(str(drone / "ground.png")), g["west"] - move[0], g["north"] - move[1]
        yards = road.buffer(7).difference(solid.buffer(0.3))
        for code, color, zone in (("parking_car", "yellow", yards.difference(by_hand.buffer(0.3))), ("no_stopping", "red", road.boundary.buffer(1.2).difference(solid))):
            lines = paint_shapes.strokes(image, g["cell_m"], west, north, zone, color)
            add(code, [x.buffer(0.05, cap_style="square") for x in lines], "photo", "drone", [ev("place", "video/m1", "straight_strokes_in_ground_mosaic", "inferred")], color, zone)
            if color == "red":
                taken += [x.buffer(2.0) for x in lines]
    named = {n for w in ground if w.highway not in ("service", "footway", "path", "steps") for n in w.nodes}
    corners = []
    for n, k in streets.items():
        if k > 1 and n in named and frame.contains(place[n]):
            sec = [roads.section(w.line, w.line.project(place[n]), road, 25, 5) for w in ground if n in w.nodes]
            wide = [q[1] - q[0] for q in sec if q and q[1] - q[0] < 30]
            corners.append((place[n].x, place[n].y, (min(wide) if wide else 6.0) / 2))
    add("no_stopping", paint_plan.kerb_lines(corners, road, taken, paint_plan.NEAR_JUNCTION, rules), "rule", "near_junctions",
        [ev("place", "K0040012/55", "no_stopping_within_10_m_of_junctions", "low")])
    lights = [Point(to_tm2(e["lon"], e["lat"])[0] - ds.offset[0], to_tm2(e["lon"], e["lat"])[1] - ds.offset[1]) for e in read_json(ws.raw / "osm/osm.json")["elements"]
              if e["type"] == "node" and "traffic_signals" in (e.get("tags", {}).get("highway"), e.get("tags", {}).get("crossing"))]
    write_json(out / "extra/approaches.json", [{"middle": c["middle"], "direction": [v * t for v in c["direction"]], "node": c["node"]} for c, t in approaches]
               + paint_plan.approaches_of_lines([*seen_file.get("items", []), *(d for st in streets_read for d in paint_streets.stop_items(st))], lights))
    write_json(out / "extra/signal_nodes.json", [[round(p.x, 2), round(p.y, 2)] for p in lights if frame.contains(p)])

    paint_streets.add_wear(paint, photos_w.get("ortho_2024"), photos_y.get("ortho_2024"))
    faults = paint_check.check([(q["properties"], shapely.geometry.shape(q["geometry"])) for q in paint], ground, road, solid)
    write_json(out / "extra/paint_check.json", faults)

    log("writing ...")
    road_feats = []
    for n, p in enumerate(sorted(road_parts, key=lambda p: (-round(p.area, 1), p.bounds)), 1):
        guess = p.intersection(fill_u).area / p.area
        prov = [ev("outline", "nlsc/emap", "edges_fitted_and_moved_to_survey_lines", "inferred" if guess < 0.5 else "low", ws.config["layers"]["emap_date"])]
        if kerbs["items"] and p.symmetric_difference(drawn_road.intersection(p.envelope)).area > 1 and any(LineString(k["edge"]).distance(p) < 0.1 for k in kerbs["items"]):
            prov.append(ev("kerb", "own_street_video", "read_by_eye", "inferred"))
        if guess > 0:
            prov.append(ev("connection", "osm", "gap_bridged_between_road_ends", "low"))
        road_feats.append(feature(p, road_id=f"{ws.config['pilot_id']}-R{n:05d}", static_class="fixed", provenance=prov))
    Dataset("p1-layers-refined", ds.offset, {"buildings": feats, "road_surface": road_feats, "poles": pole_feats, "markings": paint, "road_links": links_out},
            [*ds.notes, "Refined from p1-layers; every change is in extra/changes.json."]).save(out)
    bare = follow_buildings(unary_union([g for _, g in Dataset.load(ws.work / "layers/drawn_roads_only").shapes("road_surface")]), old, new)
    Dataset("p1-layers-refined-drawn-roads-only", ds.offset, {"buildings": feats, "road_surface": [
        feature(p, road_id=f"D{n}", static_class="fixed", provenance=[ev("outline", "nlsc/emap", "edges_fitted", "inferred")]) for n, p in enumerate(bare)]},
        ["Without any OSM bridging: for an independent connectivity check."]).save(out.with_name("refined_drawn_roads_only"))
    widths = []
    for w in wide_ways:
        rows = lines_beside(w.line, masks["black"] | masks["red"], topo, road)
        inner, outer = ([r[k] for r in rows if r[k]] for k in ("inner", "outer"))
        if outer:
            widths.append({"way": w.id, "highway": w.highway, "sections": len(rows), "inner_median_m": round(float(np.median(inner)), 2) if inner else None,
                           "inner_sections": len(inner), "outer_median_m": round(float(np.median(outer)), 2),
                           "lane_class": standards.load("road_design")["osm_class"].get(w.highway.removesuffix("_link"), "service")})
    write_json(out / "extra/pavement.geojson", {"type": "FeatureCollection", "features": [
        feature(p, kind=k) for k, ps in (*beside.items(), ("hedge", hedges)) for p in ps]}, indent=None)
    write_json(out / "extra/changes.json", changes)
    write_json(out / "extra/height_settled.json", {b: {**m["settled_by"], "height": m["height"], "taken": m["source"], "differ": m["differ"]}
                                                   for b, m in sorted(merged.items()) if "settled_by" in m})
    write_json(out / "extra/height_review.json", sorted(
        ({"building_id": b, "height": m["height"], "source": m["source"], "differ": m["differ"]} for b, m in merged.items() if m["review"]),
        key=lambda r: -max(abs(d["difference"]) for d in r["differ"])))
    write_json(out / "extra/links_not_joined.json", explained)
    write_json(out / "extra/road_gaps.json", gaps)
    write_json(out / "extra/road_widths.json", widths)
    write_json(out / "extra/crossings.json", crossings)
    write_json(out / "extra/unused_pole_symbols.json", [[round(v, 2) for v in symbols[i][:2]] for i in unused])
    strip_parts = [p for p in roads._parts(strips) if p.geom_type == "Polygon"]
    write_json(out / "extra/road_outer_strips.geojson", {"type": "FeatureCollection", "features": [feature(p) for p in strip_parts]}, indent=None)
    apart = height_model.disagreements(cands)
    summary = {
        "buildings": len(new), "outline_results": Counter(r["result"] for r in squared.values()),
        "height_source": Counter(m["source"] for m in merged.values()), "height_confidence": Counter(m["confidence"] for m in merged.values()),
        "height_pairs": {f"{a}->{b}": {"n": len(v), "median": round(float(np.median(v)), 2), "median_abs": round(float(np.median(np.abs(v))), 2),
                                       "p90_abs": round(float(np.percentile(np.abs(v), 90)), 2)} for (a, b), v in sorted(apart.items())},
        "storey_table": table_here, "storey_height_video": each, "official_readings": len(official), "official_remarks": remarks,
        "register_readings": len(register), "rooftop_storeys": sum(c["rooftop_storey"] for c in changes["buildings"].values()), "register_remarks": register_remarks,
        "links": links, "links_not_joined": Counter(e["why"] for e in explained),
        "gaps_on_survey_map": Counter(f"{g['decision']}:{g['survey_map']}" for g in gaps if "survey_map" in g),
        "road_classes": class_summary, "pole_shift": [round(v, 2) for v in shift], "poles": Counter(r["decision"] for r in placed),
        "kerb_read_m": round(sum(LineString(k["edge"]).length for k in kerbs["items"])), "road_area_change_m2": round(road.area - drawn_road.area, 1),
        "pavement_m2": {k: round(sum(p.area for p in v)) for k, v in beside.items()}, "poles_before": Counter(str(r["was"]) for r in placed), "pole_symbols": len(symbols), "pole_symbols_unused": len(unused),
        "crossings": Counter(c["seen"] for c in crossings), "crosswalks_drawn": len(keep), "centre_lines": len(centre), "paint": Counter(f["properties"]["code"] for f in paint),
        "paint_seen": Counter(f["properties"]["seen"] for f in paint), "paint_check": paint_check.count(faults)}
    write_json(out / "extra/summary.json", summary)
    return summary


def clip(ws, source, out):
    """As layers.clip, plus the point and paint layers inside the approved area."""
    first.clip(ws, source, out)
    ds, area = Dataset.load(source), read_json(ws.work / "area/area.geojson")
    zone = shapely.geometry.shape(next(f["geometry"] for f in area["features"] if f["properties"]["role"] == "area"))
    cut = Dataset.load(out)
    for name, inside in (("poles", zone.contains), ("markings", zone.contains), ("road_links", zone.intersects)):
        if name in ds.layers:
            cut.layers[name] = [f for f in ds.layers[name] if inside(shapely.geometry.shape(f["geometry"]))]
    cut.save(out)


def steps(ws, center, log=print):
    base, out = ws.work / "layers", ws.work / "layers/refined"
    inputs = [base / "current" / f for f in ("dataset.json", "buildings.geojson", "road_surface.geojson", "extra/building_table.json",
                                             "extra/building_parts.geojson", "extra/road_gaps.json", "extra/road_fills.geojson")]
    inputs += [ws.raw / f for f in ("osm/osm.json", "building_permits/permits.csv", "taipower_poles/poles.csv")]
    inputs += [p for p in (base / "relief.json", ws.work / "video/m1/roof_control.json", ws.work / FRONTS, ws.root / "local/official_heights.csv", ws.root / REGISTER, ws.root / "local/paint_seen.json", ws.root / "local/kerb_seen.json", ws.work / "video/m1/ground.png", ws.work / "video/m1/kerb_check.json", ws.root / "local/road_answers.json") if p.exists()]
    inputs += sorted((ws.raw / "nlsc/landuse_traffic").glob("block_*.json"))
    code = (height_model, heights, markings, paint_check, paint_sites, paint_lanes, paint_plan, paint_shapes, paint_streets, passage, pavement, poles, regularize, road_class, roads, official_heights, standards, first)
    made = Step("layers/refine", lambda ctx: build(ws, center, out, log), [out / "dataset.json", out / "extra/summary.json", out / "extra/changes.json"],
                inputs, params={"score_network": ws.config["score"]["network"]}, code=code)
    cuts = []
    for name in ("refined", "refined_drawn_roads_only"):
        a, b = base / name, base / (name.replace("refined", "refined_area", 1))
        files = [a / "dataset.json", a / "buildings.geojson", a / "road_surface.geojson", *([a / "poles.geojson", a / "markings.geojson", a / "road_links.geojson"] if name == "refined" else [])]
        cuts.append((f"layers/clip_{name}", a, b, files))
    return made, cuts


def main(argv=None, root=cfgmod.ROOT):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "clip", "answers", "status"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    ws = cfgmod.Workspace(cfgmod.load(), root)
    require_private(ws.work / "layers/x", root)
    if args.cmd == "status":
        print(json.dumps(read_json(ws.work / "layers/refined/extra/summary.json"), indent=1, ensure_ascii=False))
        return 0
    if args.cmd == "answers":
        rows, count = answer_agreement(read_json(ws.work / "qa/road_answers_check.json"))
        for r in rows:
            e = r["evidence"]
            print(f"#{r['question']:<3} {r['automatic']:20} answer {r['answer']:20} class {'same' if r['same_class'] else 'OTHER':5} "
                  f"verdict {'same' if r['same_verdict'] else 'OTHER':5} land {e['transport_share']:.2f} built {e['built_share']:.2f}")
        print(json.dumps(count))
        return 0
    with JobStore(ws.work / ws.config["state"]["db"], ws.config["state"]["lease_s"]) as store:
        runner = Runner(store, ws.root)
        made, cuts = steps(ws, load_center(ws.center))
        if args.cmd == "build":
            return 0 if runner.run(made, args.force) in ("done", "skipped") else 1
        good = True
        for job, a, b, files in cuts:
            step = Step(job, lambda ctx, a=a, b=b: clip(ws, a, b), [b / "dataset.json", b / "buildings.geojson"],
                        [*files, ws.work / "area/area.geojson", ws.work / "area/area_report.json"], code=(first,))
            good &= runner.run(step, args.force) in ("done", "skipped")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
