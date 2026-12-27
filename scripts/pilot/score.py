#!/usr/bin/env python3
"""Score a pilot dataset (plan A.2, A.3, B). Old and new scenes go through this same program.

  score.py convert-old                      old project -> common dataset (JSON is read, nothing is run)
  score.py score DATASET [--holdout FILE]   write a report
  score.py verify-baseline                  recompute the recorded baseline and compare
  score.py compare OLD_REPORT NEW_REPORT    error against truth, side by side (S2)

Consistency (does the scene agree with itself) and truth (does it agree with the
frozen holdout set) are separate sections and are never merged into one number.
Reports hold exact in-area counts, so they are only written to git-ignored folders
and the terminal shows a status table without them.
"""
import argparse
import math
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shapely.geometry import Point
from shapely.ops import unary_union

from pilot import metrics, source_stats
from pilot.common import config as cfgmod
from pilot.common import osm
from pilot.common.atomic import read_json, sha256_file, write_json
from pilot.common.crs import load_center
from pilot.common.dataset import Dataset, require_private
from pilot.common.schema import validate

OPS = {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, "==": lambda a, b: a == b}


def consistency(ds, cfg, center_xy, radius, ways=None):
    """All internal metrics. A missing layer gives no metrics at all, so its checks stay unmeasured."""
    out = {}
    buildings, road_f = ds.shapes("buildings"), ds.shapes("road_surface")
    poles, wires = ds.shapes("poles"), ds.shapes("wires")
    road = unary_union([g.buffer(0) for _, g in road_f]) if road_f else None
    solids = [(p, g.buffer(0)) for p, g in buildings] if buildings else None
    if buildings:
        out["buildings"] = metrics.building_metrics(ds.features("buildings"), road, cfg)
        out["walls"] = metrics.wall_metrics(ds.features("buildings"))
        out["signs"] = {"count": len(ds.features("signs") or [])}
    if road is not None:
        polys = metrics._parts(road)
        out["road"] = {**metrics.outline_quality(metrics._rings(polys), cfg), "components": len(polys)}
        if ways is not None:
            out["network"] = metrics.network_metrics(osm.roads(ways), road, center_xy, radius, cfg["network"])
    if poles is not None and solids:
        out["poles"] = metrics.pole_metrics(poles, [g for _, g in solids], road, wires, cfg)
    if wires is not None and solids:
        out["wires"] = metrics.wire_metrics(wires, solids, poles, cfg)
    if ds.features("decks") is not None:
        out["decks"] = metrics.deck_metrics(ds.features("decks"), road, osm.roads(ways, ground=False) if ways else None,
                                            center_xy, radius, cfg["deck"])
    every = [p for name in ds.layers for p, _ in ds.features(name)]
    out["static"] = {"objects": len(every), "not_fixed": sum(p["static_class"] != "fixed" for p in every)}
    return out


def truth(ds, holdout, cfg):
    """Error against the holdout set, after moving it into the dataset's frame."""
    dx, dy = (h - d for h, d in zip(holdout["frame"]["offset"], ds.offset))
    checks = [{**c, "points": [[x + dx, y + dy] for x, y in c["points"]]} for c in holdout["checks"]]
    road_f = ds.shapes("road_surface")
    layers = {"buildings": ds.shapes("buildings"), "poles": ds.shapes("poles"), "decks": ds.features("decks"),
              "road": unary_union([g.buffer(0) for _, g in road_f]) if road_f else None}
    return metrics.truth_metrics(checks, layers, cfg["holdout"])


def lookup(tree, dotted):
    for key in dotted.split("."):
        if not isinstance(tree, dict) or key not in tree:
            return None
        tree = tree[key]
    return tree


def judge(result, requirements):
    """pass / fail / incomplete for each row of plan section B. Unmeasured never counts as passed."""
    rows = []
    for req in requirements:
        checks = []
        for c in req["checks"]:
            value = lookup(result, c["metric"])
            status = "not_measured" if value is None else "pass" if OPS[c["op"]](value, c["value"]) else "fail"
            checks.append({**c, "measured": value, "status": status})
        states = {c["status"] for c in checks}
        status = "fail" if "fail" in states else "pass" if states == {"pass"} and not req["elsewhere"] else "incomplete"
        rows.append({"id": req["id"], "title": req["title"], "status": status, "checks": checks,
                     "elsewhere": req["elsewhere"]})
    return rows


def score(ds, config, center, ways=None, holdout=None):
    xy = (center.x - ds.offset[0], center.y - ds.offset[1])
    result = consistency(ds, config["score"], xy, center.radius, ways)
    counts = {}
    if holdout is not None:
        validate(holdout, "holdout")
        result["truth"] = truth(ds, holdout, config["score"])
        for c in holdout["checks"]:
            counts[c["kind"]] = counts.get(c["kind"], 0) + 1
    short = {k: n for k, n in config["holdout_counts"].items() if counts.get(k, 0) < n}
    return {"dataset_id": ds.id, "consistency": {k: v for k, v in result.items() if k != "truth"},
            "truth": result.get("truth"), "holdout_counts": counts, "holdout_short_of_plan": sorted(short),
            "requirements": judge(result, config["requirements"])}


def compare(old, new):
    """S2: the new scene must beat the old one on every truth metric that both have."""
    rows = []
    for kind in sorted(set(old["truth"] or {}) | set(new["truth"] or {})):
        a, b = (lookup(r, f"truth.{kind}") or {} for r in (old, new))
        comparable = "rmse_m" in a and "rmse_m" in b and a["n"] == b["n"]
        better = comparable and b["rmse_m"] < a["rmse_m"] and b["p95_m"] < a["p95_m"] and b["unmatched"] <= a["unmatched"]
        rows.append({"kind": kind, "old": a, "new": b, "status": ("better" if better else "not_better") if comparable
                     else "not_comparable"})
    return rows


# --- recorded baseline ---------------------------------------------------------------------------

BASELINE = {  # key in exact_metrics.json: metric computed here
    "units": "buildings.count",
    "bld.snap2": "buildings.on_axis_share", "bld.snap5": "buildings.within_5deg_share",
    "bld.short05": "buildings.short_edge_share", "bld.zigzag01": "buildings.zigzag_per_100m",
    "bld.verts100": "buildings.vertices_per_100m",
    "road.short05": "road.short_edge_share", "road.zigzag01": "road.zigzag_per_100m",
    "road.verts100": "road.vertices_per_100m", "road.components": "road.components",
    "road.osm_inside": "network.inside_share",
    "graph.edges": "network.links", "graph.split": "network.split",
    "graph.endpoint_missing": "network.endpoint_missing", "graph.off3m": "network.off_surface_links",
    "poles.old": "poles.count", "poles.on_road": "poles.on_road", "poles.near_bld03": "poles.near_building",
    "poles.no_wire": "poles.without_wire", "wires.n": "wires.count", "wires.cross_bld": "wires.cross_building",
    "wall_m2": "walls.exposed_m2", "wall_faces": "walls.exposed_faces",
    "party_lower_neighbour": "walls.above_lower_neighbour",
}
# Properties of the outside sources, not of the old scene. The pole and permit files are live: a newer
# download can differ from the record without anything being wrong here.
BASELINE_SOURCES = {
    "osm.buildings_r480": "osm.buildings_inside", "osm.bld_cover": "osm.building_cover",
    "osm.highways": "osm.highways", "osm.lanes": "osm.with_lanes", "osm.width": "osm.with_width",
    "blocks.with_service": "blocks.with_service_ratio", "blocks.no_service": "blocks.no_service_ratio",
    "blocks.max_reach": "blocks.max_reach_m",
    "poles.taipower": "pole_source.count", "poles.taipower_on_road": "pole_source.on_road",
    "poles.taipower_in_bld": "pole_source.in_building", "poles.shift_test_r480": "pole_source.shift_test_r480",
    "permits.all": "permits.rows", "permits.district": "permits.selected", "permits.height": "permits.with_height",
    "permits.floors": "permits.with_floors",
}
BASELINE_OTHER = ("osm_base", "graph.halfwidth", "date", "note")


def flatten(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flatten(v, f"{prefix}{k}.")
        else:
            yield prefix + k, v


def agrees(recorded, value):
    """Equal at the precision that was recorded."""
    if value is None or isinstance(recorded, list):
        return value == recorded
    if isinstance(recorded, int):
        return round(value) == recorded
    decimals = len(repr(recorded).partition(".")[2])
    return math.isclose(round(value, decimals), recorded, abs_tol=10 ** -(decimals + 3))


def verify_baseline(recorded, result):
    rows = []
    for key, value in flatten(recorded):
        if key in BASELINE:
            now = lookup(result, BASELINE[key])
            status = "match" if agrees(value, now) else "MISMATCH"
            rows.append({"key": key, "recorded": value, "computed": now, "status": status})
        elif key in BASELINE_SOURCES:
            now = lookup(result, BASELINE_SOURCES[key])
            status = "no_source" if now is None else "match" if agrees(value, now) else "source_differs"
            rows.append({"key": key, "recorded": value, "computed": now, "status": status})
        else:
            other = key.startswith(BASELINE_OTHER)
            rows.append({"key": key, "recorded": value, "status": "out_of_scope" if other else "NOT_COVERED"})
    return rows


# --- command line --------------------------------------------------------------------------------

def _settings(ws):
    return validate(read_json(ws.local_settings), "local_settings")


def _network(ws, path, offset):
    return osm.load(path, offset) if path else None


def main(argv=None, root=cfgmod.ROOT):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=cfgmod.DEFAULT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("convert-old")
    p.add_argument("--out", type=Path)
    p = sub.add_parser("score")
    p.add_argument("dataset", type=Path)
    p.add_argument("--network", type=Path, help="Overpass JSON used as the reference road network")
    p.add_argument("--holdout", type=Path)
    p.add_argument("--out", type=Path)
    sub.add_parser("verify-baseline")
    p = sub.add_parser("compare")
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    args = ap.parse_args(argv)

    config = cfgmod.load(args.config)
    ws = cfgmod.Workspace(config, root)
    if args.cmd == "compare":
        rows = compare(read_json(args.old), read_json(args.new))
        for r in rows:
            print(f"{r['kind']:16} {r['status']}")
        if not rows:
            print("no truth metrics in either report: the holdout set (T12) does not exist yet")
        return 0 if rows and all(r["status"] == "better" for r in rows) else 1

    center = load_center(ws.center)
    if args.cmd in ("convert-old", "verify-baseline"):
        from pilot.adapters import old_qmap
        settings = _settings(ws)
        ds = old_qmap.convert(ws.root / settings["old_project_data"], center)
        if args.cmd == "convert-old":
            ds.save(require_private(args.out or ws.work / "qa/old_dataset", root))
            print("old project converted")
            return 0
        ways = _network(ws, ws.root / settings["baseline_osm"], ds.offset)
        result = score(ds, config, center, ways)["consistency"] | source_stats.collect(ws, settings, ds, ways, center)
        rows = verify_baseline(read_json(ws.root / settings["baseline_metrics"]), result)
        write_json(require_private(ws.work / "qa/baseline_check.json", root), rows)
        for r in rows:
            print(f"{r['status']:14} {r['key']}")
        bad = [r for r in rows if r["status"] in ("MISMATCH", "NOT_COVERED")]
        print(", ".join(f"{n} {k}" for k, n in sorted(Counter(r["status"] for r in rows).items())))
        return 1 if bad else 0

    ds = Dataset.load(args.dataset)
    holdout = read_json(args.holdout) if args.holdout else None
    report = score(ds, config, center, _network(ws, args.network, ds.offset), holdout)
    report["inputs"] = {p.name: sha256_file(p) for p in
                        [*sorted(args.dataset.glob("*.*json")), *filter(None, (args.network, args.holdout, args.config))]}
    out = require_private(args.out or ws.work / f"qa/score_{ds.id}.json", root)
    write_json(out, report)
    for r in report["requirements"]:
        done = sum(c["status"] != "not_measured" for c in r["checks"])
        print(f"{r['id']:2} {r['title']:32} {r['status']:10} {done}/{len(r['checks'])} checks measured")
    print(f"truth: {'measured' if report['truth'] else 'no holdout set given'}; report: {out.relative_to(root)}")
    return 1 if any(r["status"] == "fail" for r in report["requirements"]) else 0


if __name__ == "__main__":
    sys.exit(main())
