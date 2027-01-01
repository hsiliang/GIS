"""Straightened fronts: a painted wall photographed from several places comes back flat and with its colour."""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from pilot.footage import fronts  # noqa: E402


class Flat(unittest.TestCase):
    def test_wall_comes_back_flat(self):
        # cameras walk along x and look along +y at a wall 15 m away; camera axes: right x, down -z, ahead y
        look = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])
        centres = np.array([[x, 0, 1.5] for x in np.linspace(0, 8, 8)])
        names = np.array([f"{i}.png" for i in range(8)])
        model = {"names": names, "rotation": np.repeat(look[None], 8, 0), "translation": -centres @ look.T, "camera": np.repeat([[850.0, 960, 540, 0.0]], 8, 0)}
        record = {"from": "0.png", "to": "7.png", "place": {"f": [1.0, 0.0], "t": [0.0, 0.0], "turn": np.eye(3).tolist(), "ground": 0.0}}
        w = fronts.Window(record, model)
        wall = np.array([[0, 15, 8], [8, 15, 8], [8, 15, 0], [0, 15, 0.0]])
        with tempfile.TemporaryDirectory() as t:
            for i, n in enumerate(names):
                im = np.zeros((1080, 1920, 3), np.uint8) + 40
                cv2.fillPoly(im, [np.int32(w.pixels(i, wall)[0].round())], (150, 180, 200))
                left = np.array([[0, 15, 8], [2, 15, 8], [2, 15, 6], [0, 15, 6.0]])
                cv2.fillPoly(im, [np.int32(w.pixels(i, left)[0].round())], (0, 0, 220))
                cv2.imwrite(f"{t}/{n}", im)
            image, views, blur = fronts.flat(w, (0, 15), (8, 15), 8, Path(t))
        self.assertGreaterEqual(views, 4)
        self.assertLess(blur, 0.05)
        np.testing.assert_allclose(image[20, 20], (0, 0, 220), atol=12)
        np.testing.assert_allclose(image[20, 120], (150, 180, 200), atol=12)
        colour, _ = fronts.wall_colour(image, above=2.0, below=2.2)
        np.testing.assert_allclose(colour, (150, 180, 200), atol=12)


if __name__ == "__main__":
    unittest.main()
