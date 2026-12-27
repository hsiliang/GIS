#!/usr/bin/env python3
"""Build the data layers of the pilot: buildings, road surface, terrain points (plan T13, T14, T17).

  layers.py labels    read the house numbers off the map (slow; the result is kept)
  layers.py build     make the dataset data/local/p1/layers/current
  layers.py clip      cut the layers to the approved area (after area.py) -> data/local/p1/layers/area
  layers.py status

Reads only raw sources, never the frozen check values (a test checks that).
Everything written is private and stays under data/local/.
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from pilot.common import config as cfgmod
from pilot.common import dataset as dsmod
from pilot.common import ids as idmod
from pilot.common import osm, tiles
from pilot.common.atomic import read_json, write_json
from pilot.common.crs import frame_origin, load_center
from pilot.common.dataset import Dataset, feature, require_private
from pilot.common.retry import NeedsHuman
from pilot.common.runner import Runner, Step
from pilot.common.state import JobStore
from pilot.vector import classes, coverage, heights, labels, outlines, roads, topo_text

SURVEY, EMAP, SPLIT = "nlsc/topo1k", "nlsc/emap", "nlsc/building_split"


def evidence(attribute, source, method, confidence, observed=None):
    return {"attribute": attribute, "source": source, "observed_on": observed, "method": method, "confidence": confidence}


# --- buildings -----------------------------------------------------------------------------------

def building_heights(shapes, floors, support, codes_in, osm_b, permits, table, cfg):
    """{label: {"floors", "height", "structure", "how", "range", "evidence"}}; every value says where it is from."""
    out = {}
    osm_shapes = [g for g, _ in osm_b]
    tree = shapely.STRtree(osm_shapes)
    for b, shape in shapes.items():
        ev, n, structure, how, rng = [], None, None, None, None
        f = floors.get(b)
        same_outline = support.get(b, 0) >= cfg["same_building_support"]
        if f and f["floors"] and f["cover"] >= cfg["floor_cover"]:
            n, structure = f["floors"], f["structure"]
            word = "measured" if same_outline and f["cover"] >= 0.6 else "inferred" if same_outline else "low"
            ev.append(evidence("floors", SURVEY, "floor_code_area", word, cfg["survey_year"]))
            ev.append(evidence("structure", SURVEY, "floor_code_area", word, cfg["survey_year"]))
        elif codes_in.get(b):
            c = max(codes_in[b], key=lambda c: c["floors"])
            n, structure = c["floors"], c["structure"]
            ev.append(evidence("floors", SURVEY, "floor_code_point", "low", cfg["survey_year"]))
        tag_height = None
        hits = [(shape.intersection(osm_shapes[i]).area / unary_union([shape, osm_shapes[i]]).area, i)
                for i in tree.query(shape, predicate="intersects")]
        if hits and max(hits)[0] >= 0.5:
            tags = osm_b[max(hits)[1]][1]
            tag_height = heights.number(str(tags.get("height", "")).removesuffix("m").strip())
            lv = heights.number(tags.get("building:levels"))
            if n is None and lv and lv == int(lv):
                n = int(lv)
                ev.append(evidence("floors", "osm", "building:levels", "low"))
        p = permits.get(b)
        height = None
        if p:
            agree = n is None or abs(n - p["floors"]) <= 1
            newer = (p["date"] or "") >= f"{cfg['survey_year']}-01-01"
            if agree or newer or not same_outline:
                height, how, n = p["height"], "permit", p["floors"]
                ev = [e for e in ev if e["attribute"] != "floors"]
                ev.append(evidence("floors", "building_permits", "address_match", "inferred", p["date"]))
                ev.append(evidence("height", "building_permits", "address_match", "inferred", p["date"]))
        if height is None and tag_height and (n is None or 2.4 <= tag_height / n <= 8):
            height, how = tag_height, "osm"
            ev.append(evidence("height", "osm", "height_tag", "inferred"))
        if height is None and n is not None:
            height, *rng = (round(v, 2) for v in table.estimate(n, structure))
            how = "from_floors"
            word = "low" if any(e["attribute"] == "floors" and e["confidence"] == "low" for e in ev) else "inferred"
            ev.append(evidence("height", "building_permits", "usual_height_for_floors", word))
        out[b] = {"floors": n, "height": height, "structure": structure, "how": how, "range": rng, "evidence": ev}
    return out


def fill_heights(info, shapes, cfg):
    """Buildings without any floor source take the median of the joined buildings, else a stated default."""
    keys = sorted(shapes)
    tree = shapely.STRtree([shapes[k] for k in keys])
    known = {k for k in keys if info[k]["height"] is not None}
    for k in keys:
        if k in known:
            continue
        near = [info[keys[i]]["height"] for i in tree.query(shapes[k], predicate="dwithin", distance=0.5) if keys[i] in known]
        info[k]["how"] = "neighbours" if near else "default"
        info[k]["height"] = round(float(np.median(near)) if near else cfg["default_height_m"], 2)
        info[k]["evidence"].append(evidence("height", "none", "median_of_joined_buildings" if near else "default_value", "low"))


def edge_neighbours(shapes, ids):
    """For each outline edge, the building on its other side (or None)."""
    owner = {}
    for k, p in shapes.items():
        for r in (p.exterior, *p.interiors):
            c = [tuple(x) for x in r.coords]
            for a, b in zip(c, c[1:]):
                owner[a, b] = k
    return {k: [ids[owner[b, a]] if (b, a) in owner else None for a, b in
                zip(map(tuple, p.exterior.coords[:-1]), map(tuple, p.exterior.coords[1:]))] for k, p in shapes.items()}


# --- the whole build -----------------------------------------------------------------------------

def load_maps(ws, offset):
    names = ("topo1k", "emap_plain", "emap_filled", "building_split")
    return dict(zip(names, tiles.align([tiles.load_layer(ws.raw / "nlsc" / n, offset) for n in names])))


def build(ws, center, out, log=print):
    cfg, offset = ws.config["layers"], frame_origin(center)
    maps = load_maps(ws, offset)
    ref = maps["topo1k"]
    px = ref.metres_per_pixel
    pc = {**cfg["pixels"], "px_m2": px * px, "main_part_share": cfg["main_part_share"], "main_part_m2": cfg["main_part_m2"]}
    log("outlines ...")
    r = outlines.build(maps["emap_plain"].array, maps["emap_filled"].array, maps["building_split"].array[:, :, 3], ref.array, pc)
    road_label, faces, support = r["road_label"], r["faces"], r["evidence"]
    x0, y0 = ref.to_metres(0, ref.array.shape[0])
    x1, y1 = ref.to_metres(ref.array.shape[1], 0)
    frame = shapely.box(x0, y0, x1, y1)

    shapes = {k: outlines.to_metres(p, ref) for k, p in faces.items() if k != road_label}
    shapes = {k: p for k, p in shapes.items() if p.is_valid and p.area >= cfg["least_building_m2"]}
    log("floor codes ...")
    ink = r["masks"]["black"]
    codes = topo_text.floor_codes(ink)
    regions, region_codes = outlines.floor_regions(ink, codes)
    floors = outlines.floors_per_building(r["labels"], road_label - 1, regions, region_codes, pc)
    codes_in = {}
    for c in codes:
        b = int(r["labels"][int(c["y"]), int(c["x"])])
        if 0 < b < road_label:
            codes_in.setdefault(b, []).append(c)

    ways = osm.load(ws.raw / "osm/osm.json", offset)
    osm_b = [(g, w.tags) for w in ways if w.tags.get("building", "no") != "no" and len(w.coords) > 3
             and w.coords[0] == w.coords[-1] and (g := Polygon(w.coords).buffer(0)).area > 0]
    with open(ws.raw / "building_permits/permits.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    district = read_json(ws.local_settings).get("district", "")
    mine = [x for x in rows if district in x["house_address"]]
    number_labels = []
    for t in read_json(ws.work / "layers/house_labels.json")["labels"]:
        for num, sub, where in labels.house_numbers(t["text"]):
            sc = 2 ** (ref.z - t["zoom"])
            x, y = ref.to_metres((t["gx"] + (where - 0.5) * t["w"]) * sc - ref.x0, t["gy"] * sc - ref.y0)
            number_labels.append((num, sub, Point(float(x), float(y))))
    streets = {}
    for w in ways:
        if w.highway and "name" in w.tags:
            streets.setdefault(w.tags["name"], []).append(w.line)
    keys = sorted(shapes)
    tree = shapely.STRtree([shapes[k] for k in keys])

    def find_building(p):
        i = tree.nearest(p)
        return keys[i] if shapes[keys[i]].distance(p) <= cfg["label_reach_m"] else None

    permits, why = heights.match_permits(mine, number_labels, streets, find_building)
    info = building_heights(shapes, floors, support, codes_in, osm_b, permits, heights.FloorHeights(rows), cfg)
    fill_heights(info, shapes, cfg)

    log("terrain ...")
    ground = heights.Ground(ws.raw / "dem20/dem20.zip", frame.bounds, offset)
    spots = []
    for s in topo_text.spot_heights(ink):
        x, y = ref.to_metres(s["x"], s["y"])
        spots.append({"x": float(x), "y": float(y), "z": s["z"]})
    other = ground.use_spots(spots)

    log("road surface ...")
    drivable = [w for w in osm.roads(ways) if w.line.intersects(frame)]
    drawn = [p for p in _all_road_parts(r, ref) if p.area >= cfg["roads"]["speck_m2"]]
    surface = unary_union(drawn)
    solids = [shapes[k] for k in keys]
    inner = frame.buffer(-1)
    clipped = [w for w in drivable if w.line.within(inner)] + [
        c for w in drivable if not w.line.within(inner) for c in _clip(w, inner)]
    fills, gap_records = roads.fill_gaps(clipped, surface, solids, ws.config["area"]["fallback_road_width_m"], cfg["roads"])
    more, more_records = roads.facing_ends(unary_union([surface, *fills]), solids, cfg["roads"])
    fills, gap_records = fills + more, gap_records + more_records
    joined = roads.merge(surface, fills, solids, cfg["roads"])
    joined = [roads.drop_short_edges(p, 0.5, 0.15) for p in joined]
    joined = _no_overlap(joined, solids)

    log("writing ...")
    centroid_key = {k: "nlsc:{:.1f}_{:.1f}".format(*shapes[k].representative_point().coords[0]) for k in keys}
    registry = idmod.IdRegistry(ws.work / ws.config["state"]["ids"], ws.config["pilot_id"])
    old = {}
    if (out / "dataset.json").exists():
        old = {p["building_id"]: g for p, g in Dataset.load(out).shapes("buildings")}
    live = set(registry._live("building").values())
    old = {i: g for i, g in old.items() if i in live}
    by_key = {centroid_key[k]: shapes[k] for k in keys}
    got = registry.update_footprints(old, by_key) if old else registry.assign("building", by_key)
    ids = {k: got[centroid_key[k]] for k in keys}
    beside = edge_neighbours(shapes, ids)
    feats, table = [], []
    for k in keys:
        g, i = shapes[k], info[k]
        c = g.representative_point()
        z, spot = ground.at(c.x, c.y)
        sup = support.get(k, 0.0)
        ev = [evidence("footprint", SURVEY if sup >= 0.5 else EMAP, "edges_fitted_and_moved_to_survey_lines" if sup >= 0.5
                       else "edges_fitted", "measured" if sup >= cfg["measured_support"] else "inferred" if sup >= 0.25 else "low",
                       cfg["survey_year"] if sup >= 0.5 else cfg["emap_date"]),
              evidence("identity", SPLIT, "split_lines", "inferred"),
              evidence("base_z", "dem20+" + SURVEY if spot else "dem20", "interpolated", "inferred" if spot else "low"),
              *i["evidence"]]
        feats.append(feature(g, building_id=ids[k], static_class="fixed", provenance=ev, footprint_kind="roof",
                             base_z=round(z, 2), height=round(i["height"], 2), floors=i["floors"], structure=i["structure"],
                             group_id=None, tier=None, edge_neighbours=beside[k]))
        table.append({"building_id": ids[k], "height_from": i["how"], "height_range": i["range"], "outline_on_survey": round(sup, 3),
                      "floor_code_cover": round(floors[k]["cover"], 3) if k in floors else 0.0,
                      "parts": floors[k]["parts"] if k in floors else {}})
    kerb = _kerb_support(r, ref)
    share = support.get(road_label, 0.0)
    road_feats = []
    fill_u = unary_union(fills) if fills else Polygon()
    for n, p in enumerate(sorted(joined, key=lambda p: (-round(p.area, 1), p.bounds)), 1):
        guess = p.intersection(fill_u).area / p.area
        ev = [evidence("outline", EMAP, "edges_fitted_and_moved_to_survey_lines", "inferred" if guess < 0.5 else "low", cfg["emap_date"])]
        if guess > 0:
            ev.append(evidence("connection", "osm", "gap_bridged_between_road_ends", "low"))
        road_feats.append(feature(p, road_id=f"{ws.config['pilot_id']}-R{n:05d}", static_class="fixed", provenance=ev))
    ds = Dataset("p1-layers", offset, {"buildings": feats, "road_surface": road_feats}, [
        "Buildings and roads from NLSC map tiles: local use only, not for redistribution.",
        "Road stretches bridged with OSM are listed in road_gaps.json."])
    # Written after the dataset: an interrupted run must not leave IDs that no dataset uses.
    ds.save(out)
    registry.save()
    bare = [roads.drop_short_edges(p, 0.5, 0.15) for p in _no_overlap(drawn, solids)]
    Dataset("p1-layers-drawn-roads-only", offset, {"buildings": feats, "road_surface": [
        feature(p, road_id=f"D{n}", static_class="fixed", provenance=[evidence("outline", EMAP, "edges_fitted", "inferred")])
        for n, p in enumerate(bare)]}, ["Without any OSM bridging: for an independent connectivity check."]).save(
            out.with_name("drawn_roads_only"))
    parts = part_layer(regions, region_codes, ref, shapes, ids, pc)
    write_json(out / "extra/building_table.json", table)
    write_json(out / "extra/building_parts.geojson", {"type": "FeatureCollection", "features": parts}, indent=None)
    write_json(out / "extra/road_segments.json", roads.segment_table(clipped, surface, fills, kerb, cfg["roads"]))
    write_json(out / "extra/road_gaps.json", gap_records)
    write_json(out / "extra/road_fills.geojson", {"type": "FeatureCollection", "features": [feature(f) for f in fills]}, indent=None)
    write_json(out / "extra/spot_heights.json", {"ground": [[round(v, 3) for v in s] for s in ground.spots.tolist()],
                                                 "other": [[round(v, 3) for v in s] for s in other]})
    summary = {
        "buildings": len(keys), "height_from": Counter(i["how"] for i in info.values()),
        "floors_confidence": Counter(next((e["confidence"] for e in i["evidence"] if e["attribute"] == "floors"), "none")
                                     for i in info.values()),
        "outline_confidence": Counter(f["properties"]["provenance"][0]["confidence"] for f in feats),
        "permits": Counter(why.values()), "number_labels": len(number_labels), "floor_codes": len(codes),
        "closed_code_areas": len(region_codes), "map_shift_m": _shift_m(r["map_shift"], px), "after_shift_m": _shift_m(r["after_shift"], px),
        "blocks": len(r["block_moves"]), "blocks_moved": sum(any(m["shift_px"]) for m in r["block_moves"]),
        "arc_levels": Counter(map(str, r["coverage"].level)), "kerb_on_survey_line": round(share, 3),
        "road_gaps": Counter(g["decision"] for g in gap_records), "road_parts": len(joined),
        "spots_ground": len(ground.spots), "spots_other": len(other), "missing_tiles": sum(m.missing for m in maps.values()),
        "metres_per_pixel": px, "failed_faces": len(r["coverage"].failed), "crossing_arcs": len(r["coverage"].crossing)}
    write_json(out / "extra/summary.json", summary)
    return summary


def _all_road_parts(r, ref):
    """The road label can have several separate pieces; a face keeps only the largest, so polygonize them all."""
    net = [LineString(c) for c, s in zip(r["coverage"].final, r["coverage"].sides) if r["road_label"] in s and s[0] != s[1]]
    mask = r["labels"] == r["road_label"]
    out = []
    for p in shapely.ops.polygonize(unary_union(net)):
        q = p.representative_point()
        dx, dy = r["coverage"].offset
        x, y = int(q.x - dx), int(q.y - dy)
        if 0 <= x < mask.shape[1] and 0 <= y < mask.shape[0]:
            # The middle can sit on a moved edge: ask a small neighbourhood.
            cut = mask[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
            if cut.mean() > 0.5:
                out.append(outlines.to_metres(p, ref))
    return out


def _clip(way, frame):
    out = []
    for part in roads._lines(way.line.intersection(frame)):
        c = object.__new__(osm.Way)
        c.id, c.nodes, c.tags, c.highway, c.coords = way.id, [], way.tags, way.highway, list(part.coords)
        out.append(c)
    return out


def _no_overlap(polygons, solids):
    tree, out = shapely.STRtree(solids), []
    for p in polygons:
        hit = [solids[i] for i in tree.query(p, predicate="intersects")]
        q = p.difference(unary_union(hit)) if hit else p
        out += [x for x in roads._parts(q) if x.geom_type == "Polygon" and x.area > 1]
    return out


def _shift_m(s, px):
    return s and {"edges": s["edges"], "x": round(s["common_shift_px"][0] * px, 3), "y": round(-s["common_shift_px"][1] * px, 3),
                  "rest_median": round(s["rest_median_px"] * px, 3), "rest_p95": round(s["rest_p95_px"] * px, 3)}


def _kerb_support(r, ref):
    """Function: share of the kerb beside a road line that lies on a line of the survey map."""
    c, lines, weight = r["coverage"], [], []
    for ls, sides, lv in zip(c.lines_out, c.sides, c.level):
        if r["road_label"] in sides:
            for ln in ls:
                ends = np.array([ln.c - ln.u * ln.n / 2, ln.c + ln.u * ln.n / 2])
                lines.append(LineString(np.column_stack(ref.to_metres(*ends.T))))
                weight.append(lv == 2 and ln.support is not None and ln.shift is not None)
    tree = shapely.STRtree(lines)

    def share(line):
        near = tree.query(line, predicate="dwithin", distance=12)
        zone = line.buffer(12, cap_style="flat")
        lens = [(lines[i].intersection(zone).length, weight[i]) for i in near]
        total = sum(n for n, _ in lens)
        return sum(n for n, w in lens if w) / total if total else 0.0
    return share


def part_layer(regions, codes, ref, shapes, ids, pc):
    """Areas of one floor code as polygons: podium, tower, stair head. Input for the massing step, not for scoring."""
    cov = coverage.Coverage(regions, pc["fit_tol_px"])
    keys = sorted(shapes)
    tree = shapely.STRtree([shapes[k] for k in keys])
    out = []
    for lab, p in sorted(cov.polygons(min_edge=pc["min_edge_px"]).items()):
        g = outlines.to_metres(p, ref)
        if not g.is_valid or g.area < 2:
            continue
        over = [(g.intersection(shapes[keys[i]]).area, keys[i]) for i in tree.query(g, predicate="intersects")]
        inside = [ids[k] for a, k in sorted(over, reverse=True) if a > 0.1 * g.area]
        out.append(feature(g, floors=codes[lab]["floors"], structure=codes[lab]["structure"], buildings=inside,
                           read_clean=codes[lab]["clean"], source=SURVEY))
    return out


def clip(ws, source, out):
    """The scored dataset: whole buildings of the chosen groups, road surface cut at the area's edge."""
    area_file, report = ws.work / "area/area.geojson", read_json(ws.work / "area/area_report.json")
    if report["status"] != "ok" or report["trial"] or not area_file.exists():
        raise NeedsHuman("there is no approved area yet; run area.py first")
    geo = read_json(area_file)
    area = shapely.geometry.shape(next(f["geometry"] for f in geo["features"] if f["properties"]["role"] == "area"))
    # The area's edge is made of 1 m rays. Cutting the road along a smoother line keeps those steps out of it.
    edge = area.simplify(0.5)
    ds = Dataset.load(source)
    if list(ds.offset) != list(geo["frame"]["offset"]):
        raise ValueError("the area and the layers use different frames")
    group = {b: i for i, members in enumerate(report["groups_members"], 1) for b in members}
    known = {p["building_id"] for p, _ in ds.features("buildings")}
    if set(group) - known:
        raise ValueError("the area was made from other layers; run area.py again")
    feats = []
    for f in ds.layers["buildings"]:
        b = f["properties"]["building_id"]
        if b in group:
            beside = [n if n in group else None for n in f["properties"]["edge_neighbours"]]
            feats.append({**f, "properties": {**f["properties"], "group_id": f"{ws.config['pilot_id']}-G{group[b]:05d}",
                                              "edge_neighbours": beside}})
    result, solids = [], [g for _, g in ds.shapes("buildings")]
    for f in ds.layers["road_surface"]:
        cut = [roads.drop_short_edges(p, 0.5, 0.15) for p in roads._parts(shapely.geometry.shape(f["geometry"]).intersection(edge))
               if p.geom_type == "Polygon"]
        for n, part in enumerate(_no_overlap(cut, solids)):
            if part.area >= 1:
                result.append(feature(part, **{**f["properties"], "road_id": f["properties"]["road_id"] + (f"-{n}" if n else "")}))
    Dataset(ds.id + "-area", ds.offset, {"buildings": feats, "road_surface": result}, ds.notes).save(out)


# --- command line --------------------------------------------------------------------------------

def _tile_files(ws, *names):
    return [p for n in names for p in sorted((ws.raw / "nlsc" / n).glob("block_*.*")) if p.suffix in (".png", ".json")]


def steps(ws, center, log=print):
    raw, target = ws.raw, ws.work / "layers"
    label_file, out = target / "house_labels.json", target / "current"

    def read(ctx):
        r = tiles.load_layer(raw / "nlsc/emap_numbers", (0, 0), "RGB")
        got = labels.read_labels(r.array)
        write_json(label_file, {"labels": [{"text": t["text"], "confidence": t["confidence"], "zoom": r.z, "w": t["w"],
                                            "gx": t["x"] + r.x0, "gy": t["y"] + r.y0} for t in got]}, indent=None)

    def make(ctx):
        build(ws, center, out, log)

    needed = ("topo1k", "emap_plain", "emap_filled", "building_split")
    want = len(tiles.blocks(center, center.radius + ws.config["tiles"]["margin_m"], ws.config["tiles"]["block_zoom"]))
    for n in (*needed, "emap_numbers"):
        have = len(list((raw / "nlsc" / n).glob("block_*.json")))
        if have != want:
            raise SystemExit(f"{n}: {have} of {want} blocks are here; run `run.py tiles` first")
    return {
        "labels": Step("layers/labels", read, [label_file], _tile_files(ws, "emap_numbers"), code=(labels, tiles)),
        "build": Step("layers/build", make, [out / "dataset.json", out / "buildings.geojson", out / "road_surface.geojson",
                                             out / "extra/summary.json"],
                      [*_tile_files(ws, *needed), label_file, raw / "osm/osm.json", raw / "building_permits/permits.csv",
                       raw / "dem20/dem20.zip"],
                      params={"layers": ws.config["layers"], "widths": ws.config["area"]["fallback_road_width_m"]},
                      code=(classes, coverage, heights, labels, outlines, roads, topo_text, tiles, osm, idmod, dsmod)),
    }


def main(argv=None, root=cfgmod.ROOT):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=cfgmod.DEFAULT)
    ap.add_argument("cmd", choices=["labels", "build", "clip", "status"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    config = cfgmod.load(args.config)
    ws = cfgmod.Workspace(config, root)
    require_private(ws.work / "layers/x", root)
    with JobStore(ws.work / config["state"]["db"], config["state"]["lease_s"]) as store:
        if args.cmd == "status":
            for j in store.all():
                if j["job_id"].startswith("layers/"):
                    print(f"{j['status']:12} {j['job_id']}  {j['message'] or ''}")
            return 0
        if args.cmd == "clip":
            result = "done"
            for name in ("current", "drawn_roads_only"):
                source, area = ws.work / "layers" / name, ws.work / "area"
                target = ws.work / "layers" / ("area" if name == "current" else "area_drawn_roads_only")
                files = [source / f for f in ("dataset.json", "buildings.geojson", "road_surface.geojson")]
                step = Step(f"layers/clip_{name}", lambda ctx, a=source, b=target: clip(ws, a, b),
                            [target / f.name for f in files],
                            [*files, *(p for p in (area / "area.geojson", area / "area_report.json") if p.exists())], code=(roads,))
                if Runner(store, ws.root).run(step, args.force) not in ("done", "skipped"):
                    result = "failed"
        else:
            result = Runner(store, ws.root).run(steps(ws, load_center(ws.center))[args.cmd], args.force)
    return 0 if result in ("done", "skipped") else 1


if __name__ == "__main__":
    sys.exit(main())
