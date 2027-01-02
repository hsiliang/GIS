"""Things on walls: kinds of walls, where the boxes may be, faces that look outwards, signs without real names."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from pilot.scene import facade, signs  # noqa: E402

HOUSE, NEIGHBOUR = shapely.box(0, 0, 9, 12), shapely.box(9, 0, 18, 12)
ROAD = shapely.box(-20, -12, 40, -2)
STREETS = [(shapely.LineString([(-20, -7), (40, -7)]), "main")]


def walls(arcades=()):
    around = facade.Around([HOUSE, NEIGHBOUR], [14.0, 7.0], ROAD, STREETS)
    return around.walls(0, HOUSE, list(arcades))


def dressed(arcades=(), ident="A"):
    rows, es = [], walls(arcades)
    for e in es:
        e["top"], e["above"] = 14.0, e.pop("above_z")
    facade.dress(rows, ident, es, (200, 200, 200), 0.0, 4, 3.5, 14.0)
    return rows


class WallKinds(unittest.TestCase):
    def test_street_shared_and_rear_walls(self):
        by = {(round(e["a"][0]), round(e["a"][1]), round(e["b"][0]), round(e["b"][1])): e for e in walls()}
        front, shared = by[(0, 0, 9, 0)], by[(9, 0, 9, 12)]
        self.assertEqual((front["kind"], front["shops"]), ("front", 0.95))
        self.assertEqual((shared["kind"], shared["above_z"]), ("blank", 7.0))
        self.assertEqual(by[(9, 12, 0, 12)]["kind"], "back")

    def test_arcade_is_found_in_either_direction(self):
        for edge in ((0, 0), (9, 0), 3.0), ((9, 0), (0, 0), 3.0):
            self.assertEqual(sorted(e["arcade"] for e in walls([edge])), [0, 0, 0, 3.0])

    def test_a_tower_has_windows_above_a_low_neighbour(self):
        for top, kind in (14.0, "blank"), (40.0, "back"):
            around = facade.Around([HOUSE, NEIGHBOUR], [top, 7.0], ROAD, STREETS)
            side = next(e for e in around.walls(0, HOUSE, []) if e["a"][0] == e["b"][0] == 9)
            self.assertEqual((side["kind"], side["above_z"]), (kind, 7.0))


class Boxes(unittest.TestCase):
    def test_no_air_conditioner_before_a_sign(self):
        facade.INVENTED_SIGNS = True
        self.addCleanup(setattr, facade, "INVENTED_SIGNS", False)
        at = lambda r: dict(zip(facade.COLUMNS, r))  # noqa: E731
        for k in range(40):
            rows = [at(r) for r in dressed(ident=f"S{k}")]
            wall = lambda b: (b["ox"], b["oy"])  # noqa: E731
            for a in (b for b in rows if facade.MATERIALS[int(b["material"])] == "ac"):
                for b in (b for b in rows if facade.MATERIALS[int(b["material"])] in ("board", "fin") and wall(b) == wall(a)):
                    self.assertTrue(a["u1"] <= b["u0"] or a["u0"] >= b["u1"] or a["v1"] <= b["v0"] or a["v0"] >= b["v1"])

    def test_same_house_looks_the_same_every_time(self):
        self.assertEqual(dressed(), dressed())

    def test_boxes_stay_on_their_wall_and_signs_clear_the_road(self):
        for k in range(40):
            for r in dressed(ident=f"H{k}"):
                b = dict(zip(facade.COLUMNS, r))
                name = facade.MATERIALS[int(b["material"])]
                length = 9 if b["uy"] == 0 else 12
                self.assertGreaterEqual(b["u0"], -0.3)
                self.assertLessEqual(b["u1"], length + 0.3)
                self.assertLessEqual(b["v1"], 14.01)
                if name == "fin":
                    self.assertGreaterEqual(b["v0"], 4.6)
                elif b["v0"] < 2.4:
                    self.assertLessEqual(b["w1"], 1.0)

    def test_shops_stand_at_the_back_of_the_arcade(self):
        deep = [r for r in dressed([((0, 0), (9, 0), 3.0)]) if facade.MATERIALS[int(r[0])] in ("shutter", "shopglass", "door")]
        self.assertTrue(deep)
        self.assertTrue(all(r[10] <= -2.9 for r in deep))

    def test_faces_look_away_from_the_box(self):
        rows = []
        facade.Wall(rows, (0, 0), (4, 0), 0).box("frame", 1, 2, 1, 2, 0, 0.5)
        v = facade.meshes(rows)["frame"]["v"].reshape(-1, 4, 3)
        centre = v.reshape(-1, 3).mean(0)
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 1])
        self.assertTrue((((v.mean(1) - centre) * n).sum(1) > 0).all())
        self.assertLess(v[0, :, 1].max(), -0.49)  # the wall looks south


class Signs(unittest.TestCase):
    def test_sheets(self):
        with tempfile.TemporaryDirectory() as t:
            try:
                signs.sheets(t)
            except SystemExit:
                self.skipTest("no Chinese font here")
            self.assertEqual({p.name for p in Path(t).iterdir()}, {"boards.png", "fins.png"})
        self.assertEqual(len(signs.WORDS), facade.WIDE)


if __name__ == "__main__":
    unittest.main()
