"""Lamps, signs and pedestrian signals: beside the road, never in houses, faces towards those who read them."""
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import shapely
from shapely.geometry import LineString, Point

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from pilot.scene import furniture, plates  # noqa: E402
from pilot.vector import street_things as things  # noqa: E402

ROAD = shapely.union_all([shapely.box(0, -6, 200, 6), shapely.box(97, 6, 103, 80)])
HOUSES = shapely.box(20, 7.0, 60, 20)


def way(points, highway, nodes, **tags):
    return SimpleNamespace(line=LineString(points), highway=highway, nodes=nodes, tags=tags, coords=points, id=nodes[0])


MAIN = way([(0, 0), (100, 0), (200, 0)], "secondary", [1, 2, 3], name="甲路", maxspeed="50")
LANE = way([(100, 0), (100, 80)], "service", [2, 4], name="甲路1巷", oneway="yes")


class Places(unittest.TestCase):
    def free(self, rows):
        self.assertTrue(rows)
        for r in rows:
            p = Point(r["at"])
            self.assertFalse(ROAD.contains(p))
            self.assertFalse(HOUSES.contains(p))
            self.assertLess(p.distance(ROAD), 3)

    def test_lamps(self):
        rows = things.lamps([MAIN, LANE], ROAD, HOUSES, [], Point())
        self.free(rows)
        self.assertTrue(any(r["at"][1] > 0 for r in rows) and any(r["at"][1] < 0 for r in rows))
        for r in rows:  # the arm reaches over the road
            self.assertLess(r["at"][1] * r["over"][1], 0)

    def test_lamps_that_were_seen_replace_the_rule_in_their_zone(self):
        zone = shapely.box(0, -10, 200, 10)
        rows = things.lamps([MAIN], ROAD, HOUSES, [{"at": (50, -7), "over": (0, 1)}], zone)
        self.assertEqual([r["seen"] for r in rows], ["photo"])

    def test_lane_lamp_points_into_the_lane(self):
        rows = things.lamps_on_poles([(103.3, 40), (103.3, 45)], [], ROAD)
        self.assertEqual(len(rows), 1)
        self.assertLess(rows[0]["over"][0], -0.9)

    def test_one_way_street(self):
        rows = things.one_way_signs([MAIN, LANE], ROAD, HOUSES)
        self.free(rows)
        enter, leave = rows
        self.assertEqual((enter["plates"], leave["plates"]), (["one_way"], ["no_entry"]))
        self.assertLess(enter["towards"][1], -0.9)    # read by those who come from the main street
        self.assertGreater(leave["towards"][1], 0.9)  # read by those who would drive in at the end
        self.assertGreater(enter["at"][0], 100)       # on the right-hand side

    def test_speed_and_name(self):
        self.free(things.speed_signs([MAIN], ROAD, HOUSES))
        rows = things.name_plates([MAIN, LANE], ROAD, HOUSES)
        self.assertEqual([r["plates"] for r in rows], [["name:甲路1巷"]])
        self.free(rows)

    def test_foot_read_inside_a_house_or_on_the_road(self):
        rows = things.settled([{"at": (40, 7.5)}, {"at": (40, 5.8)}, {"at": (40, 0)}, {"at": (80, 8)}], ROAD, HOUSES)
        self.assertEqual(len(rows), 3)  # the one in the middle of the road has no place near it
        self.free(rows)
        self.assertEqual(rows[-1]["at"], (80, 8))

    def test_bus_stop_is_moved_off_the_road(self):
        self.free(things.bus_stops([(150, -5.5)], ROAD, HOUSES, [MAIN]))

    def test_crosswalk_ends_face_each_other(self):
        bars = [shapely.box(150, y, 154, y + 0.4) for y in (-5, -4, -3, -2, -1, 0, 1, 2, 3, 4)]
        ends = things.crosswalk_ends(bars, ROAD, HOUSES)
        self.assertEqual(len(ends), 2)
        for at, towards in ends:
            self.assertFalse(ROAD.contains(Point(at)))
            self.assertLess(at[1] * towards[1], 0)

    def test_mast_arm_reaches_to_the_left_of_the_driver(self):
        m = things.mast((50, -7), (-1, 0), 4.0, 1)  # the driver goes east, his left is north
        self.assertAlmostEqual(m["arm"][1], -3.0)
        self.assertEqual(m["group"], 0)


class PartsAndFaces(unittest.TestCase):
    def test_heights_follow_the_rules(self):
        p = furniture.Parts()
        p.sign({"at": (0, 0), "towards": (1, 0), "plates": ["limit:50", "no_truck"]}, 10.0)
        low = min(q[2] - q[6] / 2 for q in p.plates) - 10
        self.assertTrue(1.2 <= low <= 2.1)  # article 18
        p = furniture.Parts()
        p.sign({"at": (0, 0), "towards": (1, 0), "arm": 4.0, "side": 1, "plates": ["limit:50", "pedestrians"]}, 0.0)
        self.assertGreaterEqual(min(q[2] - q[6] / 2 for q in p.plates), 4.6)
        p = furniture.Parts()
        p.walker_light((0, 0), 0.0, (1, 0), True)
        self.assertTrue(2.1 <= p.boxes[0][2] - p.boxes[0][6] / 2 <= 3.0)  # article 220

    def test_sheet(self):
        with tempfile.TemporaryDirectory() as t:
            try:
                cells, cols, rows = plates.sheet([*(k for k in plates.SIZE if k not in ("limit", "height", "name", "names")), "limit:50", "height:3.6", "name:甲路", "names:甲|乙"], Path(t) / "a.png")
            except SystemExit:
                self.skipTest("no Chinese font here")
            self.assertEqual(len(set(cells.values())), len(plates.SIZE))
            self.assertLessEqual(len(cells), cols * rows)
        f = plates.face("no_entry")
        self.assertEqual(f.getpixel((2, 2))[3], 0)             # round: the corners are open
        self.assertGreater(f.getpixel((128, 128))[1], 200)     # white bar
        self.assertTrue(math.isclose(plates.size("limit:50")[0], 0.65))


if __name__ == "__main__":
    unittest.main()
