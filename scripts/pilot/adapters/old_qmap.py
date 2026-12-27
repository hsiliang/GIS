"""Convert the earlier project's data files to the common dataset format.

The old project is untrusted input: this module only parses its three JSON
files. It never imports, runs or opens any other file of that project.
"""
from pathlib import Path

from shapely.geometry import Polygon

from ..common.atomic import read_json
from ..common.dataset import Dataset, feature

FILES = ("ring1.json", "ring2.json", "ring3.json")


def _evidence(attribute):
    return [{"attribute": attribute, "source": "old-project", "observed_on": None,
             "method": "final snapshot of the earlier project", "confidence": "low"}]


def _closed(points):
    pts = [[float(x), float(y)] for x, y in points]
    return pts if pts[0] == pts[-1] else [*pts, pts[0]]


def _xyz(points):
    return [[float(v) for v in p[:3]] for p in points]


def convert(folder, center):
    """The old files use metres east and north of the centre, so the offset is the centre."""
    rings = [read_json(Path(folder) / f) for f in FILES]
    units = {}
    for ring in rings:
        for u in ring["units"]:
            if u["i"] in units:
                raise ValueError("the old data has a duplicate unit number")
            units[u["i"]] = u
    oid = "OLD-B{:05d}".format
    fixed = {"static_class": "fixed"}
    buildings, signs = [], []
    for i, u in units.items():
        shop = u.get("sf") or {}
        buildings.append(feature(
            {"type": "Polygon", "coordinates": [_closed(u["p"])]},
            building_id=oid(i), footprint_kind="unknown", base_z=0.0, height=float(u["H"]), floors=int(u["f"]),
            structure=None, group_id=None, tier=None, storefront="sf" in u, provenance=_evidence("footprint"),
            edge_neighbours=[oid(e[0]) if e[0] >= 0 else None for e in u["e"]], **fixed))
        for k, _ in enumerate(shop.get("g") or []):
            x, y = u["p"][0]
            signs.append(feature({"type": "Point", "coordinates": [float(x), float(y)]},
                                 sign_id=f"{oid(i)}-S{k + 1}", building_id=oid(i), provenance=_evidence("existence"),
                                 **fixed))
    roads = []
    for poly in (p for ring in rings for p in ring["ground"]["road"]):
        clean = Polygon(poly[0], poly[1:]).buffer(0)
        for g in getattr(clean, "geoms", [clean]):
            if not g.is_empty:
                roads.append(feature(g, road_id=f"OLD-R{len(roads) + 1:05d}", provenance=_evidence("surface"), **fixed))
    poles = [feature({"type": "Point", "coordinates": [float(p[1]), float(p[2])]}, pole_id=f"OLD-P{n:05d}",
                     provenance=_evidence("position"), **fixed)
             for n, p in enumerate((p for ring in rings for p in ring["poles"]), 1)]
    wires = [feature({"type": "LineString", "coordinates": [[float(v) for v in w[:2]], [float(v) for v in w[2:4]]]},
                     wire_id=f"OLD-W{n:05d}", provenance=_evidence("route"), **fixed)
             for n, w in enumerate((w for ring in rings for w in ring["wires"]), 1)]
    decks = [feature({"type": "LineString", "coordinates": _xyz(b["c"])}, deck_id=f"OLD-D{n:05d}",
                     left=_xyz([[*l[:2], c[2]] for l, c in zip(b["l"], b["c"], strict=True)]),
                     right=_xyz([[*r[:2], c[2]] for r, c in zip(b["r"], b["c"], strict=True)]),
                     provenance=_evidence("shape"), **fixed)
             for n, b in enumerate((b for ring in rings for b in ring.get("br", {}).get("rb", [])), 1)]
    return Dataset("old-project", center.xy,
                   {"buildings": buildings, "road_surface": roads, "poles": poles, "wires": wires,
                    "decks": decks, "signs": signs},
                   ["Sign points are placeholders at the building's first corner; only their number is known.",
                    "Deck heights were typed in by hand in the old project."])
