import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from pilot.viewer import build  # noqa: E402


def block(x0, y0, x1, y1, **more):
    return {"rings": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], "wall": "wall", "under": False, "z0": 0, "z1": 9, **more}


class Viewer(unittest.TestCase):
    def mask(self, *volumes):
        return build.walk_mask([{"base": 0, "volumes": list(volumes)}], np.array([0, 0]), np.array([20, 20]))

    def test_body_blocks_but_arcade_ceiling_and_floor_do_not(self):
        m = self.mask(block(2, 2, 6, 6), block(10, 2, 14, 6, under=True, z0=3), block(10, 10, 14, 14, wall="walk", z1=0.15))
        self.assertEqual((m[16, 16], m[16, 48], m[48, 48]), (255, 0, 0))

    def test_touching_volumes_do_not_cancel(self):
        self.assertEqual(self.mask(block(2, 2, 6, 6), block(4, 2, 8, 6))[16, 20], 255)

    def test_closed_yard_cannot_be_entered(self):
        m = build.close_gaps(self.mask(block(4, 4, 10, 5), block(4, 9, 10, 10), block(4, 4, 5, 10), block(9, 4, 10, 10)))
        self.assertEqual((m[28, 28], m[60, 60], m[18, 18]), (1, 0, 255))


if __name__ == "__main__":
    unittest.main()
