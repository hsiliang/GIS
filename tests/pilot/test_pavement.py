"""Moving the road edge to a kerb that was seen."""
import sys
import unittest
from pathlib import Path

import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from pilot.vector import pavement  # noqa: E402

ROAD, HOUSE = shapely.box(0, 0, 100, 12), shapely.box(10, -4, 90, -2)


class Kerb(unittest.TestCase):
    def test_kerb_inside_the_drawn_road(self):
        road, made = pavement.apply(ROAD, [{"edge": [[20, 2.5], [80, 2.5]], "side": "right", "strip_m": 2.0}], HOUSE)
        self.assertAlmostEqual(road.area, 1200 - 60 * 2.5, delta=1)
        self.assertAlmostEqual(sum(p.area for p in made["strip"]), 120, delta=0.5)
        self.assertAlmostEqual(sum(p.area for p in made["walkway"]), 60 * 2.5, delta=0.5)  # ends at the house
        everything = shapely.union_all([*made["strip"], *made["walkway"]])
        self.assertLess(everything.intersection(shapely.union_all([road, HOUSE])).area, 0.01)

    def test_kerb_outside_the_drawn_road_widens_it(self):
        road, made = pavement.apply(ROAD, [{"edge": [[20, -1.5], [80, -1.5]], "side": "right", "strip_m": 0.0}], HOUSE)
        self.assertAlmostEqual(road.area, 1200 + 90, delta=1)
        self.assertEqual(made["strip"], [])

    def test_left_side(self):
        road, _ = pavement.apply(ROAD, [{"edge": [[20, 10], [80, 10]], "side": "left", "strip_m": 2.0}], HOUSE)
        self.assertAlmostEqual(road.area, 1200 - 120, delta=1)

    def test_nothing_read_changes_nothing(self):
        road, made = pavement.apply(ROAD, [], HOUSE)
        self.assertLess(road.symmetric_difference(ROAD).area, 0.01)
        self.assertEqual(made, {"strip": [], "walkway": []})


if __name__ == "__main__":
    unittest.main()
