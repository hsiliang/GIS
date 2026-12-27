"""area.py on synthetic streets, with the centre at (0, 0) and a 500 m circle."""
import json
import math
import random
import unittest
from unittest import mock

from .helpers import TempCase

from pilot import area
from pilot.common import config, osm
from pilot.common.atomic import canonical_json, read_json
from pilot.common.crs import frame_origin, load_center, to_wgs84
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

CFG = config.load()["area"]
NO_ROAD = Polygon()


def way(i, coords, nodes=None, **tags):
    w = object.__new__(osm.Way)
    w.id, w.coords, w.nodes = i, coords, nodes or [100 * i + k for k in range(len(coords))]
    w.tags = {"highway": "residential", **tags}
    w.highway = w.tags["highway"]
    return w


def run(buildings, road=NO_ROAD, ways=(), **kw):
    return area.compute((0, 0), 500, buildings, road, list(ways), {**CFG, **kw})


class Groups(unittest.TestCase):
    def groups(self, buildings, road=NO_ROAD, lines=()):
        return area.building_groups(buildings, road, list(lines), CFG["touch_tol_m"], CFG["group_gap_m"])

    def test_shared_wall_small_gap_and_large_gap(self):
        b = {"a": box(0, 0, 10, 10), "b": box(10, 0, 20, 10), "c": box(20.4, 0, 30, 10), "d": box(30.6, 0, 40, 10)}
        self.assertEqual(self.groups(b), [["a", "b", "c"], ["d"]])

    def test_a_lane_in_the_gap_separates(self):
        b = {"a": box(0, 0, 10, 10), "b": box(10.4, 0, 20, 10)}
        self.assertEqual(len(self.groups(b, lines=[LineString([(10.2, -20), (10.2, 30)])])), 2)
        self.assertEqual(len(self.groups(b, road=box(10, -20, 10.4, 30))), 2)
        # The street in front of both houses is not between them.
        self.assertEqual(len(self.groups(b, road=box(-50, -8, 50, 0), lines=[LineString([(-50, -4), (50, -4)])])), 1)


class Area(unittest.TestCase):
    def test_whole_group_is_taken_and_its_neighbour_is_not(self):
        b = {"in": box(480, 0, 499, 10), "out": box(499, 0, 540, 10), "next": box(545, 0, 560, 10)}
        r = run(b)
        self.assertEqual((r["status"], r["groups"]), ("ok", [["in", "out"]]))
        self.assertTrue(r["area"].buffer(0.01).covers(b["out"]))
        self.assertFalse(r["area"].intersects(b["next"]))

    def test_selection_is_one_pass(self):
        """A group outside the circle stays out even if the grown area reaches it."""
        b = {"a": box(490, 0, 530, 10), "b": box(531, 0, 600, 10)}
        self.assertEqual(run(b)["groups"], [["a"]])

    def test_ground_reaches_the_far_kerb_but_not_further(self):
        house, road = box(480, -20, 510, 20), box(514, -200, 522, 200)
        r = run({"a": house}, road)
        self.assertTrue(r["area"].covers(box(511, -15, 521.9, 15)))
        self.assertAlmostEqual(r["area"].bounds[2], 522, places=2)

    def test_road_beyond_the_limit_and_road_behind_a_house_are_not_reached(self):
        far = run({"a": box(480, -20, 510, 20)}, box(536, -200, 544, 200))
        self.assertAlmostEqual(far["area"].bounds[2], 510, places=2)
        behind = run({"a": box(480, -20, 510, 20), "b": box(511, -40, 515, 40)}, box(518, -200, 524, 200))
        self.assertLess(behind["area"].bounds[2], 512)

    def test_wide_road_is_capped(self):
        r = run({"a": box(480, -20, 510, 20)}, box(512, -200, 560, 200))
        self.assertAlmostEqual(r["area"].bounds[2], 535, places=2)
        self.assertGreater(r["report"]["ground_rays_capped"], 0)

    def test_stops_when_a_group_reaches_too_far(self):
        r = run({"long": box(480, 0, 655, 10), "ok": box(0, 0, 10, 10)})
        self.assertEqual((r["status"], r["report"]["reasons"]), ("needs_user_decision", ["group_reaches_too_far"]))
        self.assertEqual([g["members"] for g in r["report"]["over_limit_groups"]], [["long"]])
        self.assertEqual(run({"long": box(480, -5, 649.9, 5)})["status"], "ok")

    def test_stops_when_the_area_grows_too_much(self):
        r = run({"huge": box(-640, -640, 640, 640).intersection(Point(0, 0).buffer(640))})
        self.assertEqual(r["report"]["reasons"], ["area_ratio_too_large"])

    def test_no_holes_and_the_circle_is_covered(self):
        ring = box(480, -40, 560, 40).difference(box(500, -30, 550, 30))
        r = run({"courtyard": ring})
        self.assertEqual(len(r["area"].interiors), 0)
        self.assertLess(r["circle"].difference(r["area"]).area, 0.5)
        self.assertEqual(r["area"].intersection(r["context"]).area, 0)

    def test_same_result_for_any_input_order(self):
        rnd = random.Random(1)
        items = []
        for k in range(60):
            t = rnd.uniform(0, 2 * math.pi)
            x, y = 495 * math.cos(t), 495 * math.sin(t)
            items.append((f"b{k}", box(x, y, x + rnd.uniform(5, 25), y + rnd.uniform(5, 25))))
        road = unary_union([box(-700, 300, 700, 308), box(300, -700, 309, 700)])
        ways = [way(1, [(-700, 304), (700, 304)]), way(2, [(304, -700), (304, 700)])]
        texts = set()
        for _ in range(3):
            rnd.shuffle(items)
            texts.add(canonical_json(area.to_geojson(run(dict(items), road, ways), False)))
        self.assertEqual(len(texts), 1)


class Ends(unittest.TestCase):
    circle = Point(0, 0).buffer(500, quad_segs=64)

    def ends(self, *ways, piers=None):
        return [(e["kind"], round(e["beyond_edge_m"]), e["reason"])
                for e in area.linear_ends(list(ways), self.circle, piers, CFG)]

    def test_road_stops_at_the_limit_or_at_the_next_junction(self):
        self.assertEqual(self.ends(way(1, [(0, 0), (900, 0)])), [("ground", 30, "distance")])
        crossing = way(2, [(512, -50), (512, 0), (512, 50)], [7, 8, 9])
        self.assertIn(("ground", 12, "junction"), self.ends(way(1, [(0, 0), (512, 0), (900, 0)], [1, 8, 2]), crossing))
        self.assertEqual(self.ends(way(1, [(0, 0), (510, 0)])), [("ground", 10, "end_of_line")])

    def test_road_through_the_area_has_two_ends(self):
        self.assertEqual(len(self.ends(way(1, [(-900, 0), (900, 0)]))), 2)

    def test_deck_goes_to_the_next_pier_and_says_so_without_pier_data(self):
        deck = way(1, [(0, 0), (900, 0)], bridge="yes")
        self.assertEqual(self.ends(deck), [("elevated", 60, "needs_pier_data")])
        self.assertEqual(self.ends(deck, piers=[Point(540, 1), Point(580, 1)]), [("elevated", 40, "pier")])
        self.assertEqual(self.ends(deck, piers=[Point(700, 1)]), [("elevated", 60, "no_pier_within_limit")])


class CommandLine(TempCase):
    def files(self, far=0):
        root = self.repo()
        c = load_center(root / "local/pilot_center.json")

        def element(i, pts, **tags):
            geo = [dict(zip(("lon", "lat"), to_wgs84(c.x + x, c.y + y))) for x, y in pts]
            return {"type": "way", "id": i, "nodes": [i * 10 + k % (len(pts) - 1) for k in range(len(pts))],
                    "geometry": geo, "tags": tags}
        house = [(480, 0), (520 + far, 0), (520 + far, 20), (480, 20), (480, 0)]
        osm_file = root / "local/osm.json"
        osm_file.write_text(json.dumps({"elements": [
            element(1, house, building="yes"), element(2, [(-900, -30), (900, -30)], highway="residential")]}))
        return root, ["--buildings", str(osm_file), "--network", str(osm_file)]

    def call(self, root, args):
        lines = []
        with mock.patch("builtins.print", lambda *a, **k: lines.append(" ".join(map(str, a)))), \
                mock.patch("sys.stderr"):
            try:
                return area.main(args, root), " ".join(lines)
            except SystemExit as e:
                return f"exit {e.code}", ""

    def test_real_run_needs_a_road_surface(self):
        root, args = self.files()
        self.assertEqual(self.call(root, args)[0], "exit 2")

    def test_repeat_gives_the_same_hash_and_prints_no_coordinates(self):
        root, args = self.files()
        (root / ".gitignore").write_text("local/\n")
        out = root / "data/local/p1/area/trial/area_report.json"
        code, shown = self.call(root, [*args, "--trial"])
        first = read_json(out)
        self.assertEqual((code, self.call(root, [*args, "--trial"])[0]), (0, 0))
        self.assertEqual(first, read_json(out))
        c = load_center(root / "local/pilot_center.json")
        geo = read_json(out.with_name("area.geojson"))
        self.assertEqual(tuple(geo["frame"]["offset"]), frame_origin(c))
        for v in (c.x, c.y):
            self.assertNotIn(str(int(v)), shown)

    def test_stopped_run_leaves_no_approved_area(self):
        root, args = self.files()
        folder = root / "data/local/p1/area/trial"
        self.call(root, [*args, "--trial"])
        self.assertTrue((folder / "area.geojson").exists())
        root, args = self.files(far=200)
        self.assertEqual(self.call(root, [*args, "--trial"])[0], 3)
        self.assertEqual((folder / "area.geojson").exists(), False)
        self.assertEqual(read_json(folder / "area_report.json")["status"], "needs_user_decision")


if __name__ == "__main__":
    unittest.main()
