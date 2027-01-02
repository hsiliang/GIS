"""Lane dashes by their beat, boxes and arrows at standard size, strokes from a mosaic, where signals stand."""
import math
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from pilot.common import standards  # noqa: E402
from pilot.vector import markings, paint_lanes, paint_plan, paint_shapes, signals  # noqa: E402


class Sheet:
    """Photo of a plain road, 0.25 m a pixel, origin at the upper left (0, 60)."""
    def __init__(self, array):
        self.array = array

    def to_pixels(self, x, y):
        return np.asarray(x) / 0.25, (60 - np.asarray(y)) / 0.25


def photo(dashes, seed=1):
    fine = np.full((1200, 4000), 100, np.float32)  # 5 cm
    for x in dashes:
        cv2.rectangle(fine, (int(x / 0.05), int((60 - 33) / 0.05)), (int((x + 4) / 0.05), int((60 - 33) / 0.05) + 2), 230, -1)
    small = cv2.resize(fine, (800, 240), interpolation=cv2.INTER_AREA) + np.random.default_rng(seed).normal(0, 2.5, (240, 800))
    return Sheet(markings.paint_index(np.repeat(small[..., None], 3, 2).clip(0, 255).astype(np.uint8), "white"))


class Lanes(unittest.TestCase):
    way = LineString([(5, 30), (195, 30)])

    def test_line_with_the_legal_beat_is_found_and_gaps_are_marked(self):
        at = [x for x in range(20, 180, 10) if x != 90]
        got = paint_lanes.dashes(self.way, {"a": photo(at)}, 8)
        self.assertEqual(len(got), 1)
        self.assertAlmostEqual(float(np.median(got[0]["offsets"])), 3.0, delta=0.15)
        hidden = [m[0] for m, s in zip(got[0]["middles"], got[0]["seen"]) if not s]
        self.assertEqual(len(hidden), 1)
        self.assertAlmostEqual(hidden[0], 92, delta=0.6)

    def test_other_spacing_and_bare_road_give_nothing(self):
        self.assertEqual(paint_lanes.dashes(self.way, {"a": photo([])}, 8), [])
        self.assertEqual(paint_lanes.dashes(self.way, {"a": photo([20, 34, 57, 71, 98, 125, 139])}, 8), [])


class Shapes(unittest.TestCase):
    def test_arrows_reach_their_tip_and_bend_to_the_right_side(self):
        for kind, side in (("straight", 0), ("left", 1), ("right", -1), ("straight_left", 1), ("straight_right", -1)):
            x0, y0, x1, y1 = paint_shapes.arrow(kind, (0, 0), (1, 0)).bounds
            self.assertLessEqual(x1, 0.3)
            self.assertAlmostEqual(x0, -5.0, delta=0.01)
            self.assertAlmostEqual(y0 + y1, 0, delta=0.01)
            g = paint_shapes.arrow(kind, (0, 0), (1, 0))
            self.assertEqual(round(float(np.sign(round(g.intersection(box(-4.9, -2, -4.5, 2)).centroid.y, 2)))), -side, kind)  # shaft on the far side

    def test_arrows_have_the_sizes_of_the_figures(self):
        for kind, width, area in (("straight", 0.90, 1.62), ("left", 1.20, None), ("left_right", 2.20, None), ("straight_left", 1.65, None), ("all", 2.30, None)):
            x0, y0, x1, y1 = paint_shapes.arrow_figure(kind).bounds
            self.assertAlmostEqual(x1 - x0, width, delta=0.005, msg=kind)
            self.assertAlmostEqual(y1 - y0, 5.0, delta=0.005, msg=kind)
            self.assertEqual(paint_shapes.arrow_figure(kind).geom_type, "Polygon")
            if area:
                self.assertAlmostEqual(paint_shapes.arrow_figure(kind).area, area, delta=0.06, msg=kind)

    def test_symbols_and_figures_have_their_legal_size(self):
        for name, d in standards.load("road_markings")["shapes"].items():
            x0, y0, x1, y1 = paint_shapes.glyph(name).bounds
            self.assertAlmostEqual(x1 - x0, d["size_m"][0], delta=0.03, msg=name)
            self.assertAlmostEqual(y1 - y0, d["size_m"][1], delta=0.07, msg=name)

    def test_words_along_the_road_start_at_the_far_end(self):
        got = paint_shapes.lettering("禁行機車", (0, 0), (0, 1), along=True, gap=1.0)
        y = [g.centroid.y for g in got]
        self.assertEqual(y, sorted(y, reverse=True))   # article 150: from far to near
        self.assertAlmostEqual(max(g.bounds[3] for g in got) - min(g.bounds[1] for g in got), 13.0, delta=0.05)

    def test_stop_box_has_broad_ends_and_thin_sides(self):
        g = paint_shapes.stop_box([(0, 0), (0, 3), (-5, 3), (-5, 0)])
        cut = lambda a, b: g.intersection(LineString([a, b])).length  # noqa: E731
        self.assertAlmostEqual(cut((1, 1.5), (-2, 1.5)), 0.20, delta=0.01)
        self.assertLessEqual(cut((-2.5, -1), (-2.5, 1)), 0.16)

    def test_yellow_box_stays_inside_and_stalls_have_the_legal_pitch(self):
        corners = [(0, 0), (10, 0), (10, 6), (0, 6)]
        g = paint_shapes.yellow_box(corners)
        self.assertLess(g.difference(Polygon(corners)).area, 1e-6)
        self.assertTrue(0.15 < g.area / 60 < 0.35)
        s = paint_shapes.stalls((0, 0), (10, 0), 2.0, 1.0, 0.1)
        self.assertEqual(len(s.interiors) if s.geom_type == "Polygon" else 0, 10)
        self.assertLess(s.bounds[1], -1.9)

    def test_lettering_reads_towards_the_traffic(self):
        got = paint_shapes.lettering("公停", (0, 0), (0, 1))
        if not got:
            self.skipTest("no Chinese font here")
        self.assertLess(got[0].centroid.x, got[1].centroid.x)  # reader looks north: first letter on the left

    def test_strokes_found_but_not_a_yellow_car(self):
        im = np.full((500, 500, 3), (95, 95, 95), np.uint8)
        cv2.line(im, (100, 100), (300, 100), (60, 170, 210), 2)
        cv2.rectangle(im, (100, 250), (160, 290), (30, 170, 220), -1)
        got = paint_shapes.strokes(im, 0.08, 0.0, 40.0, box(0, 0, 40, 40), "yellow")
        self.assertEqual(len(got), 1)
        self.assertAlmostEqual(got[0].length, 16, delta=0.6)
        self.assertAlmostEqual(got[0].centroid.y, 32, delta=0.1)


class Kerbs(unittest.TestCase):
    def test_red_lines_only_near_the_junction(self):
        road = shapely.union(box(-50, -4, 50, 4), box(-3, -50, 3, 50))
        got = paint_plan.kerb_lines([(0, 0, 3)], road, [], 10.0, None)
        self.assertTrue(got)
        far = max(math.hypot(*c) for p in got for c in shapely.get_coordinates(p))
        self.assertLess(far, 13.3)
        self.assertTrue(all(road.contains(p) for p in got))


class Signals(unittest.TestCase):
    road = shapely.union(box(-60, -6, 60, 6), box(-6, -60, 6, 60))

    def place(self, solid=Point(500, 500).buffer(1)):
        return signals.place([{"middle": (-10, -3), "direction": (1, 0), "junction": (0, 0)}], self.road, solid)

    def test_poles_stand_across_the_junction_off_the_road(self):
        got = self.place()
        self.assertEqual({p["face"] for p in got}, {"right", "left"})
        for p in got:
            self.assertGreater(p["at"][0], 0)
            self.assertFalse(self.road.contains(Point(p["at"])))
        arm = next(p for p in got if p["arm"])
        self.assertTrue(self.road.contains(Point(arm["arm"])))
        self.assertEqual(arm["heads"][0]["towards"], (-1, 0))
        self.assertGreaterEqual(arm["heads"][0]["bottom"], 4.6)

    def test_never_inside_a_building(self):
        house = box(6, -30, 30, -6)
        for p in self.place(house):
            self.assertFalse(house.intersects(Point(p["at"])))

    def test_streams_from_stop_lines_point_to_the_signals(self):
        items = [{"code": "stop_line", "points": [[-10, -6], [-10, 0]]}, {"code": "stop_line", "points": [[1, 0], [1, 3]]}]
        got = paint_plan.approaches_of_lines(items, [Point(0, 0)])
        self.assertEqual([g["direction"] for g in got], [[1.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
