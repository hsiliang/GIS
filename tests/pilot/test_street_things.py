"""Lamps, signs and pedestrian signals: beside the road, never in houses, faces towards those who read them."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import shapely
from PIL import Image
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
    def lows(self, t):
        p = furniture.Parts()
        p.sign({"at": (0, 0), "towards": (1, 0), **t}, 10.0)
        return [q[2] - plates.size(q[5])[1] / 2 - 10 for q in p.plates]

    def test_heights_follow_the_rules(self):
        for faces in (["limit:50", "no_truck"], ["name:甲路"], ["one_way"]):
            self.assertTrue(1.2 <= min(self.lows({"plates": faces})) <= 2.1)  # article 18
        self.assertGreaterEqual(min(self.lows({"arm": 4.0, "side": 1, "plates": ["limit:50", "pedestrians"]})), 4.6)
        self.assertGreaterEqual(min(self.lows({"on": "arm", "side": 1, "plates": ["guide:甲路/Jia Rd."]})), 4.6)
        p = furniture.Parts()
        p.walker_light((0, 0), 0.0, (1, 0), True)
        boxes = [q for q in p.slabs if q[7] == "green_box"]
        low = min(q[2] + min(y for _, y in p.outlines[q[5]]) for q in boxes)
        self.assertEqual(len(boxes), 2)
        self.assertTrue(2.1 <= low <= 3.0)  # article 220

    def test_standing_figure_is_above_the_walking_one(self):
        for go, want in ((True, ["ped:walk", "ped:off"]), (False, ["ped:off", "ped:stand"])):
            p = furniture.Parts()
            p.walker_light((0, 0), 0.0, (1, 0), go)
            self.assertEqual([q[5] for q in sorted(p.plates, key=lambda q: q[2])], want)

    def test_signal_over_the_road(self):
        m = {**things.mast((50, -7), (-1, 0), 4.0, 1), "z": 3.0}  # the driver goes east, red is at his left: north
        p = furniture.Parts()
        p.signal(m)
        lens = [q for q in p.plates if q[5].startswith("lens")]
        self.assertEqual([q[5].split("-")[0] for q in sorted(lens, key=lambda q: -q[1])], ["lens:red", "lens:count", "lens:off"])  # article 203
        self.assertEqual(len(p.visors), 3)
        low = min(q[2] + min(y for _, y in p.outlines[q[5]]) for q in p.slabs) - 3.0
        self.assertTrue(4.6 <= low <= 5.6)  # article 220

    def test_faces_look_at_the_reader_and_backs_lie_behind(self):
        p = furniture.Parts()
        p.sign({"at": (0, 0), "towards": (1, 0), "plates": ["no_entry"]}, 0.0)
        self.assertGreater(p.plates[0][0], furniture.POST_R)
        self.assertEqual(p.slabs[0][6], furniture.THICK)
        self.assertEqual(p.slabs[0][:5], p.plates[0][:5])

    def test_brackets_do_not_stick_out_behind_the_plate(self):
        for face in ("children", "give_way", "stop", "no_entry", "one_way"):
            p = furniture.Parts()
            p.sign({"at": (0, 0), "towards": (0, -1), "plates": [face], "z": 2.0}, 0.0)
            g = shapely.Polygon(plates.outline(face))
            bars = [b for b in p.boxes if b[8] == "steel" and b[2] > 1]
            self.assertTrue(bars)
            for b in bars:
                self.assertTrue(g.buffer(0.01).contains(shapely.box(b[0] - b[5] / 2, b[2] - 2.0 - 0.001, b[0] + b[5] / 2, b[2] - 2.0 + 0.001)), face)

    def test_sheet(self):
        names = [*plates.official()["figures"], *(k for k in plates.SIZE if k in ("fee", "direction", "bus", "board", *plates.VARIANTS)), "limit:50", "height:3.6", "weight:15", "name:甲路", "name:甲路|Jia Rd.",
                 "lane:甲路|1巷", "lane_en:甲路|Lane 1 巷|Jia Rd.", "lane_arrow:甲路|1巷|Ln. 1, Jia Rd.", "guide:<甲街/Jia St.//<<乙路/Yi Rd.", "pair:<甲街/Jia St.|乙街>/Yi St.",
                 "tall:^甲路|Jia/Rd.", "numbers:2-4|1-3", "note:禁止15噸以上|大貨車輛進入", "emblem:甲乙", "stop_name:甲里|Jia Li", "routes:Jia Li", "blank:40x80", "lens:red", "lens:count-34", "ped:stand", "ped:walk", "ped:count-12"]
        with tempfile.TemporaryDirectory() as t:
            try:
                at = plates.sheet(names, Path(t) / "a.png")
            except SystemExit:
                self.skipTest("no Chinese font here")
            with Image.open(Path(t) / "a.png") as im:
                wide, high = im.size
        self.assertEqual(set(at), set(names))
        spots = [shapely.box(*v) for v in at.values()]
        for i, (n, (x0, y0, x1, y1)) in enumerate(at.items()):
            self.assertTrue(0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1)
            w, h = plates.size(n)
            self.assertAlmostEqual((x1 - x0) * wide / ((y1 - y0) * high), w / h, delta=0.03 * w / h)  # not stretched
            self.assertFalse(any(spots[i].intersection(b).area > 0 for b in spots[i + 1:]))

    def test_every_outline_is_the_size_of_its_plate(self):
        for n in (*plates.official()["figures"], *plates.SIZE):
            g = shapely.Polygon(plates.outline(n))
            self.assertTrue(g.is_valid and g.exterior.is_ccw, n)
            x0, y0, x1, y1 = g.bounds
            self.assertTrue(math.isclose(x1 - x0, plates.size(n)[0], rel_tol=0.02) and math.isclose(y1 - y0, plates.size(n)[1], rel_tol=0.02), n)


class Standard(unittest.TestCase):
    """Measures in the drawn faces against the numbers in the rules, in cm."""

    def ink(self, name, colour, at):
        f = plates.face(name, 10.0)
        r, g, b = f.getpixel((round(f.width / 2 + at[0] * 10), round(f.height / 2 + at[1] * 10)))[:3]
        return max(abs(r - colour[0]), abs(g - colour[1]), abs(b - colour[2])) < 25

    def test_disc(self):        # article 57: 65 cm, red edge 10 cm, bar 6 cm from the upper left to the lower right
        self.assertEqual(plates.size("no_truck"), (0.65, 0.65))
        for kind in ("no_car", "no_truck", "no_left", "no_right", "no_u_turn", "no_parking", "limit:50", "height:3.6", "no_truck_right", "no_car_old"):
            self.assertTrue(self.ink(kind, plates.RED, (0, -23.5)), kind)
            self.assertTrue(self.ink(kind, plates.WHITE, (19, 8) if kind == "no_parking" else (0, -20.5)) or kind == "height:3.6", kind)
        for d in (-2.5, 2.5):
            self.assertTrue(self.ink("no_truck", plates.RED, (-13 + d * .7, -13 - d * .7)))
        for d in (-4.0, 4.0):
            self.assertTrue(self.ink("no_truck", plates.WHITE, (-13 + d * .7, -13 - d * .7)))

    def test_no_entry_bar(self):    # figure: 43 x 10 cm
        for at, want in (((21, 0), plates.WHITE), ((22, 0), plates.RED), ((0, 4.5), plates.WHITE), ((0, 5.6), plates.RED)):
            self.assertTrue(self.ink("no_entry", want, at))

    def test_triangle(self):        # article 23: side 90 cm, red edge 7 cm
        self.assertAlmostEqual(plates.size("pedestrians")[0], 0.9)
        h = plates.size("crossroads")[1] * 50
        self.assertTrue(self.ink("crossroads", plates.RED, (0, h - 6.5)))
        self.assertTrue(self.ink("crossroads", plates.WHITE, (0, h - 7.6)))

    def test_octagon(self):         # article 57: 70 cm from corner to corner
        p = plates.outline("stop")
        self.assertEqual(len(p), 8)
        self.assertAlmostEqual(math.dist(p[0], p[4]), 0.70)

    def test_rectangles(self):      # dimension lines of the figures
        for name, size in {"one_way": (.7, .35), "one_way_ahead": (.5, .5), "parking": (.4, .6), "parking_disabled": (.4, .6), "lanes": (2.8, 1.0)}.items():
            for a, b in zip(plates.size(name), size):
                self.assertAlmostEqual(a, b, delta=0.006)

    def test_sizes_agree_with_the_table(self):
        table = json.loads((Path(plates.FIGURES).parent / "tw_traffic_signs.json").read_text(encoding="utf-8"))["shapes"]
        self.assertEqual(table["circle"]["size"]["standard"]["value"], plates.size("no_car")[0])
        self.assertEqual(table["triangle"]["size"]["standard"]["value"], plates.size("children")[0])
        self.assertEqual(table["octagon"]["size"]["standard"]["value"], 0.70)

    def test_lens_is_30_cm(self):   # article 200
        self.assertEqual(plates.size("lens:red"), (0.3, 0.3))

    def test_alphabet_is_complete(self):
        self.assertEqual(len(plates.official()["letters"]), 62)


if __name__ == "__main__":
    unittest.main()
