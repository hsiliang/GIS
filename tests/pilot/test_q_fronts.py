import json
import sys
import tempfile
import unittest
from pathlib import Path

from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from pilot.scene import facade, q_fronts  # noqa: E402


def unit(parts, **more):
    return {"i": 1, "p": [[0, 0], [10, 0], [10, 8], [0, 8]], "H": 12, "f": 4, "a": 0, "shop": None, "d": 270, "parts": parts, **more}


def sides(*units):
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "parts.json").write_text(json.dumps({"units": units}))
        return q_fronts.read(Path(t), (100, 50))


WINDOW = ["put", "glass", 5, 0.02, 5, 0, 2, 1.5, 0.1, "#3c4a52"]
WALL = ["wall", "tileV", 0, 0, 10, 0, 0, 12, "#ff8000", 0]


class QFronts(unittest.TestCase):
    wall = {"a": (100.2, 49.5), "b": (110.2, 49.5), "above": -99, "top": 12, "arcade": 0}

    def dress(self, *parts, **change):
        rows = []
        return q_fronts.Lender(sides(unit([WALL, *parts]))).dress(rows, {**self.wall, **change}, 20, "x"), rows

    def test_part_lands_on_our_wall(self):
        done, rows = self.dress(WINDOW)
        v = facade.meshes(rows)["glass"]["v"]
        self.assertAlmostEqual(done, 6.5, 2)  # top of the only window
        self.assertAlmostEqual(v[:, 0].mean(), 105, 2)  # same place along, pushed out to our wall
        self.assertLess(abs(v[:, 1].mean() - 49.5), 0.15)
        self.assertAlmostEqual(v[:, 2].min(), 25, 2)

    def test_storeys_set_back_come_to_the_wall(self):
        _, rows = self.dress([*WINDOW[:3], 1.6, *WINDOW[4:]])
        self.assertLess(abs(facade.meshes(rows)["glass"]["v"][:, 1].mean() - 49.5), 0.15)

    def test_other_walls_are_left_alone(self):
        for change in ({"a": (100.2, 40), "b": (110.2, 40)}, {"b": (120.2, 49.5)}, {"above": 5}, {"a": (110.2, 49.5), "b": (100.2, 49.5)}, {"top": 40}):
            self.assertEqual(self.dress(WINDOW, **change), (None, []))

    def test_plants_and_nameless_boards_are_not_taken(self):
        _, rows = self.dress(WINDOW, ["put", "plant", 5, -0.5, 4, 0, 1, 1, 1, "#5b7c48"], ["put", "box", 5, -0.14, 3.5, 0, 9, 1.2, 0.22, "#c8372d"])
        self.assertEqual(len(rows), 1)

    def test_storeys_without_windows_are_filled(self):
        rows = []
        facade.bare_storeys(rows, "x", {**self.wall, "top": 30, "kind": "front"}, (200, 200, 200), 0, 10, 3.0, 6.5)
        v = facade.meshes(rows)["glass"]["v"]
        self.assertGreater(v[:, 2].min(), 6)
        self.assertGreater(v[:, 2].max(), 26)

    def test_surface_and_colour_follow_the_walls(self):
        s = sides(unit([WALL, WINDOW]))
        shapes = [("a", box(100, 50, 110, 58)), ("b", box(130, 50, 140, 58))]
        self.assertEqual(q_fronts.skins(shapes, s), {"a": "tileV"})
        self.assertEqual(q_fronts.skins(shapes, s, "colour"), {"a": "#ff8000"})


if __name__ == "__main__":
    unittest.main()
