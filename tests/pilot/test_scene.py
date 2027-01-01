"""Draping of map polygons on the terrain."""
import unittest

import numpy as np
import shapely

from tests.pilot import helpers  # noqa: F401  (import path)
from pilot.scene import drape


def area(v, f):
    a, b = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
    return (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2


class Drape(unittest.TestCase):
    def setUp(self):
        self.z = np.random.default_rng(1).uniform(0, 3, (5, 6))
        self.t = drape.Terrain(-10, 20, 10, self.z)

    def test_heights_at_grid_points_and_between(self):
        self.assertAlmostEqual(self.t.at([(0, 30)])[0], self.z[1, 1])
        self.assertAlmostEqual(self.t.at([(40, 60)])[0], self.z[4, 5])
        self.assertAlmostEqual(self.t.at([(5, 35)])[0], (self.z[1, 1] + self.z[2, 2]) / 2)

    def test_surface_keeps_the_area_with_holes_and_faces_up(self):
        p = shapely.box(-7, 23, 31, 51).difference(shapely.box(3, 31, 12, 44))
        v, f = drape.surface(p, self.t)
        self.assertTrue((area(v, f) > 0).all())
        self.assertAlmostEqual(area(v, f).sum(), p.area, places=2)
        mid = v[f].mean(axis=1)  # each face lies in the terrain plane, not only its corners
        np.testing.assert_allclose(mid[:, 2], self.t.at(mid[:, :2]), atol=1e-3)

    def test_neighbours_and_kerb_close_without_a_gap(self):
        road = shapely.box(-10, 33, 40, 41)
        v, f = drape.kerb(road.boundary, self.t, 0.12)
        self.assertAlmostEqual(np.ptp(v[f[0], 2] - self.t.at(v[f[0], :2])), 0.12, places=6)
        a, _ = drape.surface(road, self.t)
        b, _ = drape.surface(self.t.box.difference(road), self.t)
        on = {tuple(p) for p in np.round(a, 3) if abs(p[1] - 33) < 1e-6}
        self.assertTrue(on and on <= {tuple(p) for p in np.round(b, 3)})

    def test_nothing_to_drape(self):
        self.assertEqual(len(drape.surface(shapely.Polygon(), self.t)[1]), 0)


if __name__ == "__main__":
    unittest.main()
