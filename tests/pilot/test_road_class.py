"""Classes of road links, ways through the survey map, and the check of the frozen corners. Made-up data only."""
import unittest

import numpy as np
from shapely.geometry import LineString, Point, box

from tests.pilot import helpers  # noqa: F401
from pilot import holdout_relief
from pilot.vector import passage, road_class


class Flat:
    """A map of 0.25 m pixels; x = column / 4, y = -row / 4."""
    metres_per_pixel = 0.25

    def to_pixels(self, x, y):
        return np.asarray(x, float) * 4, -np.asarray(y, float) * 4


class Way:
    def __init__(self, wid, coords, highway="service", **tags):
        self.id, self.coords, self.highway, self.tags, self.nodes = wid, coords, highway, tags, []
        self.line = LineString(coords)


def transport():
    """A street 6 m wide from x = 0 to 60 around y = -20, and a path 1.5 m wide from it downwards at x = 30."""
    m = np.zeros((200, 260), bool)
    m[68:92, 0:240] = True
    m[92:160, 117:123] = True
    return m


class Classes(unittest.TestCase):
    def one(self, coords, solid=None, decks=None, ink=None, **tags):
        ink = np.zeros((200, 260), bool) if ink is None else ink
        got = road_class.link_table([Way(1, coords, **tags), Way(2, [(1, -20), (59, -20)], "residential")], [], transport(), Flat(), ink,
                                    solid or box(500, 500, 501, 501), decks)
        return next(r for r in got if r["way"] == 1)

    def test_the_land_use_survey_decides(self):
        self.assertEqual(self.one([(2, -20), (58, -20)])["road_class"], "road")
        r = self.one([(45, -30), (45, -45)])
        self.assertEqual((r["road_class"], r["confidence"]), ("non_road", "inferred"))

    def test_kinds_of_transport_land(self):
        line = [(10, -20), (50, -20)]
        self.assertEqual(self.one(line, decks=box(0, -30, 60, -10))["road_class"], "road_under_viaduct")
        self.assertEqual(self.one(line, solid=box(5, -30, 55, -10))["road_class"], "covered_lane")
        self.assertEqual(self.one(line, motor_vehicle="no")["road_class"], "pedestrian_passage")
        path = self.one([(30, -24), (30, -39)])
        self.assertEqual(path["road_class"], "pedestrian_passage")
        self.assertAlmostEqual(path["evidence"]["transport_width_m"], 1.5, delta=0.4)
        self.assertEqual(self.one([(30, -24), (30, -39)], solid=box(25, -40, 35, -23.4))["road_class"], "dead_end")

    def test_a_lane_that_only_the_survey_map_draws(self):
        ink = np.zeros((200, 260), bool)
        ink[110:180, 178], ink[110:180, 183] = True, True  # walls 1.25 m apart around x = 45.1
        r = self.one([(45.1, -28), (45.1, -44)], ink=ink)
        self.assertEqual((r["road_class"], r["confidence"]), ("pedestrian_passage", "low"))

    def test_a_way_is_cut_where_the_land_use_changes(self):
        got = road_class.link_table([Way(1, [(45, -20), (45, -45)])], [], transport(), Flat(), np.zeros((200, 260), bool), box(500, 500, 501, 501), None)
        self.assertEqual([r["road_class"] for r in got][-1], "non_road")
        self.assertGreater(len(got), 1)

    def test_answers_win_and_the_automatic_class_is_kept(self):
        rows = [{"way": 1, "from_m": 0.0, "to_m": 9.0, "road_class": "road", "confidence": "low", "why": "x"}]
        n = road_class.apply_answers(rows, [{"way": 1, "at_m": 4, "road_class": "building"}, {"way": 7, "at_m": 1, "road_class": "road"}])
        self.assertEqual((n, rows[0]["road_class"], rows[0]["automatic"], rows[0]["confidence"]), (1, "building", "road", "measured"))

    def test_every_class_has_a_meaning(self):
        for cars, foot in road_class.CLASSES.values():
            self.assertFalse(cars and foot is not True)


class Passage(unittest.TestCase):
    def test_open_line_across_and_built_over(self):
        ink, solid = np.zeros((200, 200), bool), np.zeros((200, 200), bool)
        a, b = Point(10, -25), Point(40, -25)
        self.assertEqual(passage.judge(passage.way_through(a, b, ink, solid, Flat())), "open")
        ink[:, 100] = True
        r = passage.way_through(a, b, ink, solid, Flat())
        self.assertEqual((passage.judge(r), r["lines_crossed"]), ("line_across", 1))
        solid[:, 90:110] = True
        self.assertEqual(passage.judge(passage.way_through(a, b, ink, solid, Flat())), "closed")
        solid[96:104, :] = False
        ink[96:104, :] = False
        self.assertEqual(passage.judge(passage.way_through(a, b, ink, solid, Flat())), "open")


class CornerHeight(unittest.TestCase):
    def test_chance_is_told_apart_from_skill(self):
        rng = np.random.default_rng(0)
        corners = rng.uniform(0, 300, (900, 2))
        good = holdout_relief.against_chance(corners[:60] + rng.normal(0, 0.3, (60, 2)), corners)
        blind = holdout_relief.against_chance(rng.uniform(20, 280, (60, 2)), corners)
        self.assertLess(good["real"]["median_m"], 0.2 * good["chance"]["median_m"])
        self.assertGreater(blind["real"]["median_m"], 0.7 * blind["chance"]["median_m"])

    def test_the_height_that_explains_all_flights(self):
        """A bright corner is drawn where a roof of 20 m would appear in three flights."""
        true, h = np.array([25.0, -25.0]), 20.0
        leans = [np.array(k) for k in ((0.10, 0.02), (-0.08, 0.05), (0.02, -0.12))]
        rng, views = np.random.default_rng(0), []
        for k in leans:
            img = rng.random((200, 200)).astype(np.float32) * 0.2
            c, r = (int(round(float(v))) for v in Flat().to_pixels(*(true + h * k)))
            img[r - 1:r + 2, c:c + 12] = 3
            img[r:r + 12, c - 1:c + 2] = 3
            views.append((img, Flat(), np.zeros(2), k))
        got, clear, like = holdout_relief.corner_height(true + h * leans[0], views[0], views[1:])
        self.assertAlmostEqual(got, h, delta=2.5)
        self.assertGreater(like, 0.6)


if __name__ == "__main__":
    unittest.main()
