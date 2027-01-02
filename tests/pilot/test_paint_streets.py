"""Streets read as a whole, and the consistency check that every build must pass."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from pilot.vector import paint_check, paint_plan, paint_shapes, paint_streets  # noqa: E402

ROAD = box(0, -7, 200, 7)
WAY = SimpleNamespace(id=1, highway="tertiary", tags={}, nodes=[1, 2], coords=[(0, 0), (200, 0)], line=LineString([(0, 0), (200, 0)]))


def street(*marks, oneway=False):
    return paint_streets.Street({"line": [[0, 0], [200, 0]], "oneway": oneway, "marks": list(marks)})


def features(*marks, oneway=False):
    st = street(*marks, oneway=oneway)
    return [({"code": c, "group": f"g{n}", "seen": seen, "color": colour or "white"}, p) for n, (c, polys, seen, colour, _) in enumerate(paint_streets.draw(st)) for p in polys]


def faults(marks, oneway=False, solid=Point(900, 900).buffer(1)):
    way = SimpleNamespace(**{**WAY.__dict__, "tags": {"oneway": "yes"} if oneway else {}})
    return {k for k, v in paint_check.count(paint_check.check(marks, [way], ROAD, solid)).items() if v}


GOOD = ("C 20 0 170 0", "L 20 3.4 170 3.4", "L 20 -3.4 170 -3.4", "X 180 6.8 -6.8 3", "S 175 0 -6.8", "B 174.5 170 -.2 -6.6", "A straight 165 -1.7", "A straight_right 165 -5.1", "A left 60 1.7")


class Streets(unittest.TestCase):
    def test_a_sound_street_has_no_findings(self):
        self.assertEqual(faults(features(*GOOD)), set())

    def test_arrows_follow_the_side_of_the_centre_line(self):
        st = street(*GOOD)
        self.assertEqual(st.heading(100, -2), 1)
        self.assertEqual(st.heading(100, 2), -1)
        self.assertEqual(street("L 20 0 90 0", oneway=True).heading(50, 3), 1)
        arrows = [g for p, g in features(*GOOD) if p["code"] == "arrow"]
        self.assertEqual([round(paint_check.arrow_direction(g)[0]) for g in arrows], [1, 1, -1])

    def test_dashes_keep_the_beat_and_stay_clear_of_crosswalk_and_box(self):
        got = features(*GOOD)
        dashes = [g for p, g in got if p["code"] == "lane_dashed"]
        other = unary_union([g for p, g in got if p["code"] in ("crosswalk_ladder", "scooter_stop_box", "stop_line")])
        self.assertTrue(all(abs(g.bounds[2] - g.bounds[0] - 4) < 0.1 and not g.intersects(other) for g in dashes))
        upper = sorted(g.centroid.x for g in dashes if g.centroid.y > 0)
        self.assertTrue(np.allclose(np.diff(upper), 10, atol=0.1))

    def test_dash_places_follow_the_photo(self):
        along = np.zeros(800)
        for k in range(18):
            along[int((3.5 + 10.2 * k) / 0.25):int((7.5 + 10.2 * k) / 0.25)] = 1
        along[200:260] = 0                       # a vehicle hides one dash
        got = paint_streets.dash_places(along + np.random.default_rng(0).normal(0, 0.2, 800))
        self.assertAlmostEqual(got[1][0], 13.7, delta=0.5)
        self.assertEqual(len(got), 19)   # the next one would end beyond the 200 m
        self.assertLess(np.abs(np.diff([q for q, _ in got]) - 10.2).max(), 0.8)

    def test_bad_readings_are_refused(self):
        for text in ("L 20 1", "L 30 1 20 1", "S 5 1", "Q 1 2 3"):
            with self.assertRaises((ValueError, KeyError)):
                paint_streets.parse(text)

    def test_stop_line_ends_at_the_centre_line(self):
        line = next(g for p, g in features("C 20 0 170 0", "S 175 1.5 -6.5") if p["code"] == "stop_line")
        self.assertLess(line.bounds[3], 0.05)


class Check(unittest.TestCase):
    def rule(self, name, marks, **more):
        self.assertIn(name, faults(marks, **more))

    def drop(self, code):
        return [m for m in features(*GOOD) if m[0]["code"] != code]

    def test_lane_line_that_runs_over_the_centre_line(self):
        skew = [({"code": "lane_dashed", "group": "bad", "seen": "photo"}, LineString([(x, 3 - x / 25), (x + 4, 3 - (x + 4) / 25)]).buffer(0.05, cap_style="flat")) for x in range(22, 150, 10)]
        got = faults(self.drop("lane_dashed") + skew)
        self.assertTrue({"lane_touches_centre", "lane_on_both_sides"} <= got)

    def test_centre_line_counts_in_its_gaps(self):
        marks = [m for m in features("C 20 0 80 0", "C 100 0 170 0")] + [({"code": "lane_dashed", "group": "bad", "seen": "photo"}, box(88, -0.2, 92, -0.1))]
        self.rule("lane_touches_centre", marks)

    def test_wrong_side_and_against_traffic(self):
        bad = ({"code": "arrow", "group": "bad", "seen": "photo"}, paint_shapes.arrow("straight", (100, 1.7), (1, 0)))
        self.rule("wrong_side", features(*GOOD) + [bad])
        back = ({"code": "arrow", "group": "bad", "seen": "photo"}, paint_shapes.arrow("left", (100, 1.7), (-1, 0)))
        self.rule("against_traffic", [back], oneway=True)
        line = ({"code": "stop_line", "group": "bad", "seen": "photo"}, box(174.8, -6.5, 175.2, 4))
        self.rule("wrong_side", self.drop("stop_line") + [line])

    def test_widths_overlaps_and_places(self):
        lane = lambda o: ("C 20 0 170 0", f"L 20 {o} 170 {o}")  # noqa: E731
        self.rule("lane_narrow", features(*lane(1.9)))
        self.rule("lane_wide", features(*lane(5.2)))
        self.rule("arrow_off_centre", features("C 20 0 170 0", "L 20 -3.4 170 -3.4", "A straight 100 -2.6"))
        self.rule("overlap", features(*GOOD) + [({"code": "yellow_box", "group": "y", "seen": "photo"}, box(178, -5, 185, 5))])
        self.rule("duplicate", features(*GOOD) + [({**p, "group": "again"}, g) for p, g in features("X 180.5 6.8 -6.8 3")])
        self.rule("crosswalk_partial", features("X 180 0 -6.8 3"))
        self.rule("off_the_road", [({"code": "arrow", "group": "a", "seen": "photo"}, paint_shapes.arrow("straight", (100, 7.2), (1, 0)))])
        self.rule("under_building", features("A straight 100 -2"), solid=box(90, -7, 110, 7))
        self.rule("lane_in_crosswalk", features(*GOOD) + [({"code": "lane_dashed", "group": "b", "seen": "photo"}, box(178.5, 3.35, 181.5, 3.45))])


class Detector(unittest.TestCase):
    def test_chain_that_wanders_over_the_centre_line_is_cut(self):
        centre = paint_check.Middle([box(0, -0.1, 200, 0.1)])
        x = np.arange(10, 180, 10.0)
        o = np.where(x < 120, 3.3, 3.3 - (x - 110) / 10)
        keep = paint_plan.one_side({"middles": np.column_stack([x, o]), "directions": [(1.0, 0.0)] * len(x)}, centre)
        self.assertEqual(keep, [bool(v >= 2.4) for v in o])


if __name__ == "__main__":
    unittest.main()
