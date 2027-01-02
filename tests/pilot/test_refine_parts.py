"""Relief of roofs, poles, squaring of outlines, road markings. Made-up data only."""
import math
import unittest

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from tests.pilot import helpers  # noqa: F401
from pilot.vector import markings, paint_shapes, paint_sites, poles, regularize, relief


def turned(polygon, degrees, about=(0, 0)):
    return shapely.affinity.rotate(polygon, degrees, origin=about)


class Relief(unittest.TestCase):
    def photo(self, ring, shift, size=160):
        import cv2
        img = np.full((size, size), 60, np.uint8)
        cv2.fillPoly(img, [np.round((np.asarray(ring) + shift) * 16).astype(np.int32)], 200, shift=4)
        return relief.edge_field(img)

    def test_the_shift_of_an_outline_is_found(self):
        ring = [(60, 60), (100, 66), (94, 106), (54, 100), (60, 60)]
        pts, nrm = relief.outline_points(ring)
        s = relief.score_map(self.photo(ring, (5, -3)), pts, nrm, 12)
        dx, dy, clear = relief.peak(s, 12)
        self.assertLess(math.hypot(dx - 5, dy + 3), 1.0)
        self.assertGreater(clear, 0.5)

    def test_an_outline_at_the_edge_of_the_photo_gives_nothing(self):
        ring = [(2, 2), (30, 2), (30, 30), (2, 30), (2, 2)]
        pts, nrm = relief.outline_points(ring)
        self.assertIsNone(relief.score_map(self.photo(ring, (0, 0)), pts, nrm, 12))

    def flight(self, seed=0, wrong=0.3, n=400):
        """Roofs seen from 3500 m above (200, -300), ground shift (0.4, -0.2), some matches wrong."""
        rng = np.random.default_rng(seed)
        xy, h = rng.uniform(-800, 800, (n, 2)), rng.uniform(3, 45, n)
        off = np.array([0.4, -0.2]) + h[:, None] * (xy - (200, -300)) / 3500 + rng.normal(0, 0.15, (n, 2))
        bad = rng.random(n) < wrong
        off[bad] = rng.uniform(-8, 8, (bad.sum(), 2))
        return xy, h, off

    def test_camera_and_ground_shift_are_recovered_in_spite_of_wrong_matches(self):
        f = relief.fit_flight(*self.flight(), tries=800)
        g, k, _ = f.at(500.0, 400.0)
        self.assertLess(np.hypot(*(g - (0.4, -0.2))), 0.15)
        self.assertLess(np.hypot(*(k - (300 / 3500, 700 / 3500))), 0.01)

    def test_noise_gives_no_flight(self):
        rng = np.random.default_rng(1)
        self.assertIsNone(relief.fit_flight(rng.uniform(-800, 800, (200, 2)), rng.uniform(3, 45, 200),
                                            rng.uniform(-8, 8, (200, 2)), tries=300))

    def test_height_from_several_flights(self):
        ring, px, reach, h = [(60, 60), (100, 60), (100, 100), (60, 100), (60, 60)], 0.27, 30, 18.0
        pts, nrm = relief.outline_points(ring)
        leans = [np.array(k) for k in ((0.15, 0.05), (-0.2, 0.1), (0.05, -0.2))]
        maps = [relief.score_map(self.photo(ring, (h * k[0] / px, -h * k[1] / px)), pts, nrm, reach) for k in leans]
        r = relief.sweep(maps, [np.zeros(2)] * 3, leans, reach, px)
        self.assertLess(abs(r["height"] - h), 1.5)
        self.assertLess(math.hypot(r["dx"], r["dy"]), 0.35)


class Poles(unittest.TestCase):
    def symbol(self, ink, y, x, strokes=((-1, 1), (5, 3))):
        ink[y:y + 5, x:x + 5] |= poles.RING
        for r, c in strokes:
            ink[y + r, x + c] = True

    def test_only_a_ring_with_two_opposite_strokes_is_a_pole(self):
        ink = np.zeros((60, 60), bool)
        self.symbol(ink, 10, 10)
        self.symbol(ink, 10, 30, ())
        self.symbol(ink, 30, 10, ((-1, 1), (2, 5)))
        self.symbol(ink, 30, 30, ((2, -1), (2, 5), (-1, 0)))
        got = poles.find_symbols(ink)
        self.assertEqual([(s["x"], s["y"], s["clean"]) for s in got], [(12.5, 12.5, True), (32.5, 32.5, False)])

    def test_the_middle_of_the_error_box_is_found(self):
        rng = np.random.default_rng(0)
        true = rng.uniform(0, 3000, (300, 2))
        raw = true + rng.uniform(-6, 6, true.shape) - (0, 2)
        dx, dy, hits, chance = poles.common_shift(raw, true)
        self.assertLess(math.hypot(dx, dy - 2), 0.8)
        self.assertGreater(hits, 5 * chance)

    def test_pairs_are_one_to_one(self):
        got = poles.pair([(0, 0), (1, 0)], [(0.9, 0), (50, 50)], 6)
        self.assertEqual([(i, j) for i, j, _ in got], [(1, 0)])

    def test_decisions(self):
        road, solids = box(0, 0, 100, 10), box(0, 10, 100, 30)
        raw = [(20, 12), (40, 10.5), (60, 5), (80, 20), (95, -4)]
        symbols = [(20, 9.2, True), (40, 5, True), (95, -0.5, False)]
        got, unused = poles.resolve(raw, symbols, road, solids, shift=(0, 0))
        self.assertEqual([r["decision"] for r in got],
                         ["map_symbol_verge", "map_symbol_deep", "beside_kerb", "left_out", "map_symbol"])
        self.assertEqual([r["was"] for r in got], ["building", "building", "road", "building", None])
        self.assertEqual(unused, [])
        for r in got:
            if r["at"] is not None:
                self.assertFalse(solids.contains(r["at"]))
        self.assertFalse(road.contains(got[2]["at"]))  # a guessed pole never stands on the road
        self.assertIsNone(got[1]["at"])


class Squaring(unittest.TestCase):
    def row(self):
        """Two houses with a common wall; one front wall is a little off, one side is really oblique."""
        a = Polygon([(0, 0), (10, 0.53), (10, 12), (0, 12)])
        b = Polygon([(10, 0.53), (20, 0), (24, 12), (10, 12)])
        return {"a": a, "b": b}

    def test_small_errors_go_and_real_slants_stay(self):
        new, rec = regularize.square_all(self.row())
        self.assertGreater(rec["a"]["share_after"], rec["a"]["share_before"])
        slant = new["b"].exterior.coords
        self.assertTrue(any(abs(math.degrees(math.atan2(q[0] - p[0], q[1] - p[1])) % 180 - 18.4) < 2
                            for p, q in zip(slant, slant[1:])), "the oblique wall must stay oblique")
        self.assertLessEqual(max(r["largest_move_m"] for r in rec.values()), 0.30)

    def test_the_common_wall_stays_common(self):
        new, _ = regularize.square_all(self.row())
        self.assertLess(new["a"].intersection(new["b"]).area, 1e-6)
        self.assertGreater(new["a"].intersection(new["b"]).length, 11)
        self.assertEqual(shapely.union_all(list(new.values())).geom_type, "Polygon")

    def test_input_is_not_changed_and_irregular_shapes_are_left(self):
        shapes = {"c": Point(0, 0).buffer(8, quad_segs=4)}
        new, rec = regularize.square_all(shapes)
        self.assertEqual(rec["c"]["result"], "unchanged_irregular")
        self.assertTrue(new["c"].equals(shapes["c"]))


class Markings(unittest.TestCase):
    def test_dashes_follow_the_rule(self):
        got = markings.draw_line("lane_dashed", LineString([(0, 0), (40, 0)]))
        self.assertEqual(len(got), 4)
        self.assertAlmostEqual(got[0].area, 4.0 * 0.10, 6)
        self.assertAlmostEqual(got[1].bounds[0], 10.0, 6)

    def test_double_line_has_its_gap(self):
        a, b = markings.draw_line("centre_double_solid", LineString([(0, 0), (30, 0)]))
        self.assertAlmostEqual(a.distance(b), 0.10, 6)
        self.assertAlmostEqual(shapely.union_all([a, b]).bounds[3], 0.15, 6)

    def test_crosswalk_keeps_the_limits(self):
        bars = markings.draw_crosswalk((0, 0), (1, 0), 8.0)
        self.assertEqual(len(bars), 10)
        x0, y0, x1, y1 = bars[0].bounds
        self.assertAlmostEqual(y1 - y0, 0.40, 6)
        self.assertAlmostEqual(x1 - x0, 4.0, 6)
        with self.assertRaises(ValueError):
            markings.draw_crosswalk((0, 0), (1, 0), 8.0, gap=1.2)

    def test_a_slanted_crosswalk_is_found_where_it_is(self):
        d, off = np.arange(0.125, 16, 0.25), np.arange(-6, 6.05, 0.1)
        rng = np.random.default_rng(0)
        on = (np.abs(d[:, None] - (7.0 + 0.3 * off)) < 1.8) & (np.abs((off - 0.2 + 0.45) % 0.9 - 0.45) < 0.2)
        img = (on * 2.0 + rng.normal(0, 0.4, on.shape)).astype(np.float32)
        fit = markings.bar_layout(img, d, off, 0.9, np.abs(off) < 5)
        self.assertAlmostEqual(fit["middle"], 7.0, delta=0.3)
        self.assertAlmostEqual(fit["skew"], 0.3, delta=0.06)
        self.assertLess(abs((fit["phase"] - 0.2 + 0.45) % 0.9 - 0.45), 0.08)
        self.assertAlmostEqual(fit["length"], 3.6, delta=0.9)
        bars = markings.draw_crosswalk((0, 0), (1, 0), 6.0, skew=0.3, phase=0.2, gap=0.5)
        self.assertTrue(all(abs((b.centroid.y - 0.2 + 0.45) % 0.9 - 0.45) < 1e-6 for b in bars))
        self.assertTrue(all(abs(b.centroid.x - 0.3 * b.centroid.y) < 1e-6 for b in bars))

    def test_one_crosswalk_with_two_nodes_is_drawn_once(self):
        sites = [{"seen": "photo", "strength": 9}, {"seen": "photo", "strength": 30}, {"seen": "map", "strength": None}]
        self.assertEqual(paint_sites.same_place(sites, [box(0, 0, 4, 9), box(1, 0, 5, 9), box(40, 0, 44, 9)]), [1, 2])

    def test_arrow_size(self):
        a = paint_shapes.arrow("straight", (0, 0), (0, 1))
        x0, y0, x1, y1 = a.bounds
        self.assertTrue(a.is_valid)
        self.assertAlmostEqual(y1 - y0, 5.0, 6)
        self.assertAlmostEqual(x1 - x0, 0.9, 6)

    def test_paint_stays_off_poles(self):
        line = markings.draw_line("road_edge", LineString([(0, 1), (10, 1)]))
        got = markings.allowed(line, box(0, 0, 10, 5), [Point(5, 1).buffer(0.3)])
        self.assertEqual(shapely.union_all(got).intersection(Point(5, 1).buffer(0.29)).area, 0)

    def test_a_line_is_found_and_noise_is_not(self):
        rng = np.random.default_rng(3)
        img = rng.normal(0, 1, (120, 61)).astype(np.float32)
        plain = markings.trace_paint(img, 0.15)
        self.assertLess(plain["value"], 1.25 * plain["chance"])
        img[:, 40:43] += 1.6
        seen = markings.trace_paint(img, 0.15)
        self.assertGreater(seen["value"], 1.4 * seen["chance"])
        self.assertLess(abs(np.median(seen["path"]) - 41), 2)

    def test_dash_rhythm_and_bar_period(self):
        d = np.arange(0.5, 100)
        self.assertTrue(markings.is_dashed(((d % 10) < 4) * 2.0))
        self.assertFalse(markings.is_dashed(np.random.default_rng(0).normal(1, 0.3, 100)))
        self.assertIsNone(markings.is_dashed(np.ones(12)))
        x = np.arange(-5, 5, 0.15)
        ratio, period = markings.bar_period(np.tile(((x % 0.9) < 0.4) * 2.0, (8, 1)), 0.15)
        self.assertGreater(ratio, 4)
        self.assertAlmostEqual(period, 0.9, delta=0.05)


if __name__ == "__main__":
    unittest.main()
