"""score.py: hand-computed values, and damaged data that must be caught."""
import copy
import json
import math
import unittest
from unittest import mock

from .helpers import ROOT, TempCase, square

from pilot import metrics, score
from pilot.adapters import old_qmap
from pilot.common import config, osm
from pilot.common.crs import Center, load_center
from pilot.common.dataset import Dataset, feature, require_private
from pilot.common.schema import SchemaError
from shapely.geometry import LineString, Point, Polygon, box

CFG = config.load()
S = CFG["score"]
OFFSET = (200_000.0, 2_500_000.0)
CENTER = Center(OFFSET[0], OFFSET[1], 500)
EV = {"provenance": [], "static_class": "fixed"}


def building(i, ring, height=12.8, **kw):
    p = {"building_id": f"B{i}", "footprint_kind": "wall", "base_z": 0.0, "height": height, "floors": 4,
         "structure": None, "group_id": None, "tier": None, "edge_neighbours": [None] * (len(ring) - 1), **EV, **kw}
    return feature({"type": "Polygon", "coordinates": [ring]}, **p)


def way(i, coords, nodes, **tags):
    w = object.__new__(osm.Way)
    w.id, w.coords, w.nodes, w.tags, w.highway = i, coords, nodes, {"highway": "residential", **tags}, "residential"
    return w


def scene():
    """A straight 10 m road with a cross street, two attached houses, two poles, one 3D wire, two joined decks."""
    road = box(-100, -5, 100, 5).union(box(-4, 5, 4, 60))
    deck = lambda i, x0, x1, z0, z1: feature(
        {"type": "LineString", "coordinates": [[x0, -50, z0], [x1, -50, z1]]}, deck_id=f"D{i}",
        left=[[x0, -46, z0], [x1, -46, z1]], right=[[x0, -54, z0], [x1, -54, z1]], **EV)
    wire = [[-20, 6, 9.0], [20, 6, 9.0]]
    return Dataset("test", OFFSET, {
        "buildings": [building(1, square(10, 10, 10), edge_neighbours=[None, "B2", None, None]),
                      building(2, square(20, 10, 10), height=9.6, edge_neighbours=[None, None, None, "B1"])],
        "road_surface": [feature(road, road_id="R1", **EV)],
        "poles": [feature(Point(x, 6), pole_id=f"P{x}", **EV) for x in (-20, 20)],
        "wires": [feature({"type": "LineString", "coordinates": wire}, wire_id="W1", attach=wire, **EV)],
        "decks": [deck(1, -490, 0, 0.0, 6.0), deck(2, 0, 490, 6.0, 0.0)]})


def ways():
    return [way(1, [(-100, 0), (0, 0), (100, 0)], [1, 2, 3]), way(2, [(0, 0), (0, 60)], [2, 4])]


def holdout():
    def c(i, kind, *pts, **kw):
        return {"check_id": f"C{i}", "kind": kind, "points": [list(p) for p in pts], "uncertainty_m": 0.05,
                "source": "synthetic", "observed_on": "2026-01-01", "observer": "test", **kw}
    return {"schema_version": 1, "frame": {"crs": "EPSG:3826", "offset": list(OFFSET)}, "checks": [
        c(1, "building_corner", (10.1, 10)), c(2, "building_corner", (30, 20.2)), c(3, "curb", (-50, 5.2)),
        c(4, "road_width", (-50, -5), (-50, 4.8)), c(5, "pole", (20.18, 6.24)), c(6, "height", (15, 15), value=13.0),
        c(7, "deck_z", (-245, -50), value=3.2)]}


class Definitions(unittest.TestCase):
    def test_zigzag_counts_a_small_step_but_not_a_plain_corner(self):
        step = Polygon([(0, 0), (20, 0), (20, 10), (10, 10), (10, 11), (0, 11)])
        z = lambda p: metrics.zigzags(p.exterior, **S["zigzag"])[0]
        self.assertEqual(z(box(0, 0, 20, 10)), 0)
        # One 1 m jog: its two turns are opposite, once.
        self.assertEqual(z(step), 1)

    def test_zigzag_rate_of_a_sawtooth(self):
        teeth = [(x, 0.5 * (x % 2)) for x in range(0, 101)]
        ring = Polygon([*teeth, (100, 50), (0, 50)]).exterior
        n, length, _ = metrics.zigzags(ring, **S["zigzag"])
        # 98 pairs between the 99 inner tips, plus one at each end where the row meets the side walls.
        self.assertEqual(n, 100)
        self.assertAlmostEqual(length, 200 + 100 * math.hypot(1, 0.5), places=6)

    def test_axis_share_uses_the_buildings_own_direction(self):
        a = math.radians(30)
        turn = lambda p: (p[0] * math.cos(a) - p[1] * math.sin(a), p[0] * math.sin(a) + p[1] * math.cos(a))
        self.assertAlmostEqual(metrics.axis_shares([Polygon(map(turn, square(0, 0, 10, 4))).exterior], [2.0])[0], 1)

    def test_a_ragged_outline_does_not_offer_extra_corners(self):
        ragged = Polygon([*[(x / 2, 0.04 * (x % 2)) for x in range(41)], (20, 10), (0, 10)])
        self.assertEqual(len(metrics.corners(ragged)), 4)

    def test_road_width_ignores_other_roads_on_the_line(self):
        road = box(-100, -5, 100, 5).union(box(-100, 8, 100, 12))
        self.assertAlmostEqual(metrics.road_width_at(road, (0, -5), (0, 5), 10), 10)
        self.assertIsNone(metrics.road_width_at(road, (0, 6), (0, 7), 0))


class Scoring(TempCase):
    def run_score(self, ds, hold=True):
        return score.score(ds, CFG, CENTER, ways(), holdout() if hold else None)

    def row(self, report, i):
        return next(r for r in report["requirements"] if r["id"] == i)

    def test_good_scene_has_the_expected_numbers(self):
        r = self.run_score(scene())
        c, t = r["consistency"], r["truth"]
        self.assertEqual([k for x in r["requirements"] for k in x["checks"] if k["status"] == "fail"], [])
        self.assertEqual((c["network"]["links"], c["network"]["split"], c["network"]["endpoint_missing"]), (3, 0, 0))
        self.assertEqual((c["buildings"]["on_road_m2"], c["poles"]["on_road"], c["wires"]["cross_building"]), (0, 0, 0))
        self.assertEqual((c["wires"]["attach_gap_max_m"], c["decks"]["joint_gap_max_m"], c["decks"]["loose_ends"]), (0, 0, 0))
        # Walls: B1 3 sides x 12.8 + shared side 3.2 higher; B2 3 sides x 9.6, its shared side is hidden.
        self.assertAlmostEqual(c["walls"]["exposed_m2"], 3 * 128 + 32 + 3 * 96, places=6)
        self.assertEqual((c["walls"]["above_lower_neighbour"], c["walls"]["uncovered_party_edges"]), (1, 0))
        self.assertAlmostEqual(t["building_corner"]["rmse_m"], math.sqrt((0.1 ** 2 + 0.2 ** 2) / 2), places=6)
        self.assertAlmostEqual(t["curb"]["max_m"], 0.2, places=6)
        self.assertAlmostEqual(t["road_width"]["max_m"], 0.2, places=6)
        self.assertAlmostEqual(t["pole"]["max_m"], 0.3, places=6)
        self.assertAlmostEqual(t["height"]["max_m"], 0.2, places=6)
        self.assertAlmostEqual(t["deck_z"]["max_m"], 0.2, places=6)

    def test_nothing_unmeasured_is_reported_as_passed(self):
        r = self.run_score(scene(), hold=False)
        self.assertIsNone(r["truth"])
        self.assertNotIn("pass", {x["status"] for x in r["requirements"]})
        self.assertEqual(len(r["holdout_short_of_plan"]), 6)
        empty = score.score(Dataset("empty", OFFSET, {}), CFG, CENTER, ways(), holdout())
        self.assertEqual({x["status"] for x in empty["requirements"]}, {"incomplete"})
        self.assertEqual(empty["truth"], {})

    def test_each_kind_of_damage_fails_its_own_row(self):
        def saw(ds):
            edge = [[x / 5, 5 + 0.3 * (x % 2)] for x in range(500, -501, -1)]
            ds.layers["road_surface"] = [feature(Polygon([(-100, -5), (100, -5), *edge]).union(box(-4, 5, 4, 60)),
                                                 road_id="R1", **EV)]

        def cut(ds):
            ds.layers["road_surface"] = [feature(p, road_id=f"R{i}", **EV) for i, p in enumerate(
                [box(-100, -5, -52, 5), box(-48, -5, 100, 5).union(box(-4, 5, 4, 60))])]

        def set_xy(layer, k, value):
            return lambda ds: ds.layers[layer][0]["geometry"]["coordinates"].__setitem__(k, value)
        cases = {
            "sawtooth road edge": (1, saw), "road cut in two": (3, cut),
            "pole on the road": (4, lambda ds: ds.layers["poles"][0]["geometry"].update(coordinates=[-20, 2])),
            "pole inside a house": (4, lambda ds: ds.layers["poles"][0]["geometry"].update(coordinates=[15, 15])),
            "deck joint 0.1 m too high": (5, set_xy("decks", 1, [0, -50, 6.1])),
            "deck joint 0.5 m short": (5, lambda ds: [ds.layers["decks"][0]["geometry"]["coordinates"].__setitem__(1, [-.5, -50, 6]),
                                                      ds.layers["decks"][0]["properties"].update(
                                                          left=[[-490, -46, 0], [-.5, -46, 6]], right=[[-490, -54, 0], [-.5, -54, 6]])]),
            "deck ends in the air": (5, lambda ds: ds.layers["decks"].pop()),
            "wire off its insulator": (6, set_xy("wires", 0, [-20, 6, 8.9])),
            "wire through a house": (6, lambda ds: ds.layers["wires"][0].update(
                geometry={"type": "LineString", "coordinates": [[0, 15, 9], [40, 15, 9]]})),
            "vehicle left in the scene": (11, lambda ds: ds.layers["poles"][0]["properties"].update(static_class="transient")),
        }
        before = self.run_score(scene())
        for name, (row, damage) in cases.items():
            self.assertNotEqual(self.row(before, row)["status"], "fail")
            with self.subTest(name):
                ds = copy.deepcopy(scene())
                damage(ds)
                self.assertEqual(self.row(self.run_score(ds), row)["status"], "fail")

    def test_wire_above_the_roof_is_not_a_crossing(self):
        ds = scene()
        ds.layers["wires"][0]["geometry"]["coordinates"] = [[0, 15, 14], [40, 15, 14]]
        self.assertEqual(self.run_score(ds)["consistency"]["wires"]["cross_building"], 0)

    def test_registered_exception_is_the_only_excuse_for_a_pole_on_the_road(self):
        ds = scene()
        ds.layers["poles"][0]["geometry"]["coordinates"] = [-20, 2]
        ds.layers["poles"][0]["properties"]["registered_exception"] = True
        c = self.run_score(ds)["consistency"]["poles"]
        self.assertEqual((c["on_road"], c["on_road_unregistered"]), (1, 0))

    def test_frames_may_differ_between_scene_and_holdout(self):
        a = self.run_score(scene())["truth"]
        h = holdout()
        h["frame"]["offset"] = [OFFSET[0] + 100, OFFSET[1] - 30]
        for c in h["checks"]:
            c["points"] = [[x - 100, y + 30] for x, y in c["points"]]
        b = score.score(scene(), CFG, CENTER, ways(), h)["truth"]
        self.assertAlmostEqual(a["pole"]["rmse_m"], b["pole"]["rmse_m"], places=6)

    def test_far_or_missing_objects_count_as_unmatched(self):
        ds = scene()
        ds.layers["poles"] = [feature(Point(-90, 40), pole_id="P", **EV)]
        self.assertEqual(self.run_score(ds)["truth"]["pole"], {"n": 1, "unmatched": 1})

    def test_compare_needs_every_kind_to_be_better(self):
        old, new = self.run_score(scene()), self.run_score(scene())
        self.assertEqual({r["status"] for r in score.compare(old, new)}, {"not_better"})
        for k in new["truth"].values():
            k.update(rmse_m=0.01, p95_m=0.02)
        self.assertEqual({r["status"] for r in score.compare(old, new)}, {"better"})

    def test_dataset_round_trip_gives_the_same_report(self):
        scene().save(self.tmp / "ds")
        self.assertEqual(self.run_score(Dataset.load(self.tmp / "ds")), self.run_score(scene()))

    def test_bad_datasets_are_refused(self):
        ds = scene()
        del ds.layers["buildings"][0]["properties"]["height"]
        with self.assertRaises(SchemaError):
            ds.save(self.tmp / "bad")
        ds = scene()
        ds.layers["poles"][1]["properties"]["pole_id"] = "P-20"
        ds.save(self.tmp / "dup")
        with self.assertRaises(SchemaError):
            Dataset.load(self.tmp / "dup")

    def test_reports_cannot_be_written_to_a_tracked_folder(self):
        root = self.repo()
        require_private(root / "local/r.json", root)
        for bad in (root / "r.json", root.parent / "r.json"):
            with self.assertRaises(ValueError):
                require_private(bad, root)


class OldProject(TempCase):
    def test_adapter_reads_the_old_layout(self):
        unit = {"i": 7, "p": square(10, 10, 10)[:-1], "e": [[-1, 0, 0]] * 4, "f": 3, "H": 9.6, "sf": {"g": ["a", "b"]}}
        ring = {"units": [unit], "ground": {"road": [[square(-5, -5, 10)]]}, "poles": [[0, 1.5, 2.5, 0, 0]],
                "wires": [[0, 0, 5, 5]]}
        deck = {"n": "x", "k": "c", "c": [[0, 0, 5], [9, 0, 5]], "l": [[0, 2], [9, 2]], "r": [[0, -2], [9, -2]]}
        blank = {"units": [], "ground": {"road": []}, "poles": [], "wires": []}
        for i, r in enumerate((ring, blank, {**blank, "br": {"rb": [deck]}}), 1):
            (self.tmp / f"ring{i}.json").write_text(json.dumps(r))
        ds = old_qmap.convert(self.tmp, CENTER)
        ds.save(self.tmp / "ds")
        self.assertEqual({k: len(v) for k, v in ds.layers.items()},
                         {"buildings": 1, "road_surface": 1, "poles": 1, "wires": 1, "decks": 1, "signs": 2})
        self.assertEqual(ds.shapes("poles")[0][1].coords[0], (1.5, 2.5))
        self.assertEqual(ds.features("decks")[0][0]["left"], [[0, 2, 5], [9, 2, 5]])

    def test_recorded_precision_decides_a_match(self):
        self.assertTrue(score.agrees(0.123, 0.12265))
        self.assertFalse(score.agrees(0.123, 0.1224))
        self.assertTrue(score.agrees(5000, 5000.03))
        self.assertFalse(score.agrees(13, None))

    @unittest.skipUnless((ROOT / "local/pilot_local.json").exists() and (ROOT / "local/pilot_center.json").exists(),
                         "private baseline is not on this machine")
    def test_recorded_baseline_is_reproduced(self):
        with mock.patch("builtins.print"):
            self.assertEqual(score.main(["verify-baseline"]), 0)
        load_center(ROOT / "local/pilot_center.json")


if __name__ == "__main__":
    unittest.main()
