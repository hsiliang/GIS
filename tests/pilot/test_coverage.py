"""Vectorization on synthetic label images with known corners."""
import math
import unittest

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from tests.pilot import helpers  # noqa: F401  (sets the import path)
from pilot.vector import coverage as cov


def rotated(points, deg, at=(150, 150)):
    a = math.radians(deg)
    return [(at[0] + x * math.cos(a) - y * math.sin(a), at[1] + x * math.sin(a) + y * math.cos(a)) for x, y in points]


def paint(shapes, size=(320, 320)):
    """Label image drawn at 16x and sampled down, like an exact renderer."""
    lab = np.zeros(size, np.uint8)
    yy, xx = np.mgrid[0:size[0], 0:size[1]] + 0.5
    for v, pts in shapes.items():
        import shapely
        lab[shapely.contains_xy(Polygon(pts), xx, yy)] = v
    return lab


def worst_corner(poly, truth):
    c = np.asarray(poly.exterior.coords)[:-1]
    return max(min(math.dist(p, q) for q in c) for p in truth)


class CoverageTest(unittest.TestCase):
    def test_rotated_l_shape_gives_six_exact_corners(self):
        for deg in (0, 7, 23, 45, 61):
            pts = rotated([(-80, -60), (80, -60), (80, 0), (10, 0), (10, 70), (-80, 70)], deg)
            c = cov.Coverage(paint({1: pts}))
            p = c.polygons()[1]
            self.assertEqual(len(p.exterior.coords) - 1, 6, deg)
            self.assertLess(worst_corner(p, pts), 0.6, deg)

    def test_row_houses_share_edges_exactly(self):
        units = {i + 1: rotated([(-90 + 45 * i, -50), (-45 + 45 * i, -50), (-45 + 45 * i, 50), (-90 + 45 * i, 50)], 17)
                 for i in range(4)}
        c = cov.Coverage(paint(units))
        faces = c.polygons()
        self.assertEqual(sorted(faces), [1, 2, 3, 4])
        both = unary_union(list(faces.values()))
        self.assertAlmostEqual(both.area, sum(f.area for f in faces.values()), places=5)
        self.assertEqual(both.geom_type, "Polygon")
        self.assertEqual(len(both.interiors), 0)
        for i in range(1, 4):
            self.assertAlmostEqual(faces[i].intersection(faces[i + 1]).area, 0, places=6)
            self.assertGreater(faces[i].intersection(faces[i + 1]).length, 95)
        for i, f in faces.items():
            self.assertLess(worst_corner(f, units[i]), 1.0)

    def test_true_slant_is_kept_and_small_tilt_is_aligned(self):
        a = cov.Line((0, 0), (1, 0), 100)
        slight = cov.Line((0, 0), (math.cos(0.01), math.sin(0.01)), 100)
        slant = cov.Line((0, 0), (math.cos(0.2), math.sin(0.2)), 100)
        cov.align([a, slight, slant], 0.0, 2.0, 1.0)
        self.assertAlmostEqual(slight.u[1], 0)
        self.assertAlmostEqual(slant.u[1], math.sin(0.2))

    def test_alignment_never_moves_a_long_edge_more_than_allowed(self):
        long = cov.Line((0, 0), (math.cos(0.02), math.sin(0.02)), 1000)
        cov.align([long], 0.0, 2.0, 1.0)
        self.assertAlmostEqual(long.u[1], math.sin(0.02))

    def test_courtyard_is_a_hole(self):
        lab = np.zeros((200, 200), np.uint8)
        lab[20:180, 20:180] = 1
        lab[60:120, 70:130] = 0
        p = cov.Coverage(lab).polygons()[1]
        self.assertEqual(len(p.interiors), 1)
        self.assertAlmostEqual(p.area, 160 * 160 - 60 * 60, delta=1)

    def test_long_outline_is_cut_without_changing_the_shape(self):
        pts = [(20, 280)]
        for i in range(13):
            pts += [(20 + 20 * i, 60 if i % 2 else 100), (40 + 20 * i, 60 if i % 2 else 100)]
        pts.append((280, 280))
        c = cov.Coverage(paint({1: pts}))
        self.assertGreater(len(c.arcs), 1)
        p = c.polygons()[1]
        self.assertLess(worst_corner(p, pts), 0.7)
        self.assertAlmostEqual(p.area, Polygon(pts).area, delta=30)

    def test_curve_has_no_short_steps(self):
        lab = cv2.circle(np.zeros((300, 300), np.uint8), (150, 150), 100, 1, -1)
        p = cov.Coverage(lab).polygons()[1]
        c = np.asarray(p.exterior.coords)
        edges = np.hypot(*np.diff(c, axis=0).T)
        self.assertGreater(edges.min(), 8)
        self.assertLess(p.hausdorff_distance(Polygon([(150.5 + 100.5 * math.cos(t), 150.5 + 100.5 * math.sin(t))
                                                      for t in np.linspace(0, 2 * math.pi, 200)])), 2)


class SnapTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((200, 200), bool)
        self.mask[100:102, 20:180] = True

    def test_moves_to_drawn_line(self):
        out = cov.snap(cov.Line((100, 93), (1, 0), 120), self.mask, 13, 0.6)
        self.assertGreater(out.support, 0.95)
        self.assertAlmostEqual(out.c[1], 101, delta=0.3)

    def test_turns_with_the_line(self):
        m = np.zeros((200, 200), np.uint8)
        cv2.line(m, (20, 100), (180, 103), 1, 2)
        out = cov.snap(cov.Line((100, 97), (1, 0), 140), m > 0, 13, 0.6)
        self.assertAlmostEqual(math.degrees(math.atan2(out.u[1], out.u[0])), 1.07, delta=0.35)

    def test_stays_without_enough_support(self):
        self.mask[:, 60:] = False
        out = cov.snap(cov.Line((100, 93), (1, 0), 120), self.mask, 13, 0.6)
        self.assertIsNone(out.shift)
        self.assertEqual(out.c[1], 93)

    def test_does_not_jump_past_reach(self):
        self.assertIsNone(cov.snap(cov.Line((100, 80), (1, 0), 120), self.mask, 13, 0.6).shift)

    def test_snapped_coverage_still_shares_edges(self):
        lab = np.zeros((200, 200), np.uint8)
        lab[40:160, 30:100], lab[40:160, 100:170] = 1, 2
        c = cov.Coverage(lab)
        mask = np.zeros((200, 200), bool)
        mask[46:48, 30:170] = mask[40:160, 104:106] = True
        fitted = [[cov.snap(ln, mask, 10, 0.6) for ln in arc] for arc in c.fitted]
        faces = c.polygons(fitted)
        self.assertAlmostEqual(faces[1].intersection(faces[2]).area, 0, places=6)
        self.assertAlmostEqual(faces[1].bounds[1], 47, delta=0.3)
        self.assertAlmostEqual(faces[1].bounds[2], 105, delta=0.3)


if __name__ == "__main__":
    unittest.main()
