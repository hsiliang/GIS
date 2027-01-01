"""Front heights from a walk along a made-up street."""
import sys
import unittest
from pathlib import Path

import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from pilot.footage import street  # noqa: E402


def made_up(seed=0):
    """Two rows of houses with known heights, seen from the pavement; the model has its own scale and direction."""
    rng = np.random.default_rng(seed)
    houses, tops, pts = {}, {}, []
    for side, y0, y1, front in (("n", 12, 30, 12.0), ("s", -28, -10, -10.0)):
        x = -60.0
        while x < 180:
            w = rng.uniform(5, 14)
            if rng.random() < 0.15:  # a side street
                x += 8
                continue
            k = f"{side}{len(houses)}"
            houses[k], tops[k] = shapely.box(x, y0, x + w, y1), float(rng.uniform(6, 18))
            n = int(w * 25)
            pts.append(np.column_stack([rng.uniform(x, x + w, n), np.full(n, front), np.r_[rng.uniform(0, tops[k], n - 8), np.full(8, tops[k])]]))
            x += w
    pts.append(np.column_stack([rng.uniform(-40, 160, 6000), rng.uniform(-9, 11, 6000), np.zeros(6000)]))
    pts = np.vstack(pts) + rng.normal(0, 0.06, (sum(map(len, pts)), 3))
    n = 100
    cen = np.column_stack([np.linspace(0, 120, n), -7 + rng.normal(0, 0.2, n), 1.45 + rng.normal(0, 0.03, n)])
    yaw = rng.normal(0, 0.4, n)
    fwd = np.column_stack([np.cos(yaw), np.sin(yaw), np.zeros(n)])
    down = np.tile([0.0, 0, -1], (n, 1))
    rot = np.stack([np.cross(down, fwd), down, fwd], 1)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    s = 0.8
    cen2, pts2, rot2 = cen @ q.T * s, pts @ q.T * s, rot @ q.T
    model = {"names": np.array([f"{i:05d}.jpg" for i in range(n)]), "rotation": rot2, "translation": -np.einsum("nij,nj->ni", rot2, cen2),
             "points": pts2, "error": np.full(len(pts2), 0.5), "seen": np.full(len(pts2), 6)}
    anchors = [{"picture": "00010.jpg", "x": cen[10, 0] + 5, "y": cen[10, 1] - 4}, {"picture": "00085.jpg", "x": cen[85, 0] + 8, "y": cen[85, 1] + 3}]
    return model, anchors, houses, tops


class Walk(unittest.TestCase):
    def test_heights_come_back(self):
        model, anchors, houses, tops = made_up()
        found, record = street.run(model, anchors, houses)
        self.assertGreater(len(found), 12)
        errors = [max(m, key=lambda e: e["share"])["height"] - tops[b] for b, m in found.items()]
        self.assertLess(np.median(np.abs(errors)), 0.3)
        self.assertLess(np.percentile(np.abs(errors), 90), 0.8)
        # Camera 7 % higher than assumed, and a wrong answer on the back walls fits as well: the scale must still be right.
        self.assertTrue(all(abs(r["metres_per_unit"] - 1.25) < 0.02 for r in record))
        self.assertGreater(min(r["share_on_walls"] for r in record), 0.7)

    def test_only_certain_fronts_across_the_street_count(self):
        m = {"across": 20.0, "rival": 0.7, "points": 60, "filled": 1.0, "height": 12.0, "window": 0}
        self.assertEqual(street.usable([m, {**m, "window": 1, "height": 12.6}]), 12.3)
        self.assertIsNone(street.usable([m]))  # one window only
        self.assertIsNone(street.usable([m, {**m, "window": 1, "height": 15.0}]))
        self.assertIsNone(street.usable([{**m, "across": 3.0}, {**m, "across": 3.0, "window": 1}]))
        self.assertIsNone(street.usable([{**m, "rival": 0.95}, {**m, "rival": 0.95, "window": 1}]))


if __name__ == "__main__":
    unittest.main()
