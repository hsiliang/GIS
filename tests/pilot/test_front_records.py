"""Front records: every kind of part can be built, signs are drawn as told, heights are put right."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from pilot.scene import blender_names, front_mesh, front_record, signart  # noqa: E402

BOX = {"u0": 1.0, "u1": 2.0, "z0": 1.0, "z1": 2.0, "seen": "seen", "colour": "#808080"}
MORE = {"pipe": {"points": [[0, 0], [0, 3]]}, "tank": {"w": -2.0}, "case": {"what": "letter", "count": 3}, "column": {"tile": [0.1, 0.1]}, "steps": {"w1": 0.6, "count": 2}, "awning": {"stripes": "#ffffff", "valance": 0.2}, "ac": {"rack": "#707070", "fans": 2},
        "cage": {"pattern": "diamond", "roof": "#208040"}, "window": {"curtain": "#c0b090", "transoms": [1.6], "sill": True, "hood": 0.3}, "shutter": {"open": 0.4}, "door": {"style": "glass", "leaves": 2}, "railing": {"ends": True, "w": 0.8}}


def record(**k):
    return {"building": "P1-B00001", "captures": [1, 2, 3], "surface": [{**BOX, "u0": 0, "u1": 4, "z0": 0, "z1": 9, "material": "tile", "tile": [0.2, 0.06], "joint": "#ffffff"}], "parts": [], "signs": [], **k}


class Records(unittest.TestCase):
    def test_walk_stays_between_the_rows(self):
        r = {}
        for i in range(12):
            y = i * 10.0
            r[f"l{i}"] = {"a": (0.0, y), "b": (0.0, y + 8), "signs": [0]}            # looks to +x
            r[f"r{i}"] = {"a": (16.0, y + 8), "b": (16.0, y), "signs": [0] * (4 if i > 5 else 1)}
        path = front_mesh.walk(r, 50.0)
        self.assertEqual(len(path), 6)
        for x, _ in path:
            self.assertAlmostEqual(x, 8.0, 3)
        self.assertGreater(min(y for _, y in path), 45)
        self.assertIsNone(front_mesh.walk({k: v for k, v in r.items() if k[0] == "l"}))

    def test_round_sign_has_a_round_body(self):
        sign = {"form": "fin", "u": 1.0, "z0": 3.0, "z1": 4.0, "out0": 0.2, "out1": 1.2, "thick": 0.2, "seen": "seen", "text": [], "art": {"ops": [{"op": "ellipse", "x": 50, "y": 50, "w": 98, "h": 98, "fill": "#ffffff"}]}}
        r = {"building": "P1-B00001", "captures": [], "surface": [], "parts": [], "signs": [sign]}
        body = [f for f in front_record.build(r)[0].faces if f[0] == "plastic"]
        self.assertEqual(len(body), 28)
        for f in body:
            for _, z, w in f[2]:
                self.assertAlmostEqual((z - 3.5) ** 2 + (w - 0.7) ** 2, 0.4925 ** 2, 4)
        r["signs"] = [{**sign, "art": {**sign["art"], "ground": "#ffffff"}}]
        self.assertLess(len([f for f in front_record.build(r)[0].faces if f[0] == "plastic"]), 7)
        r["signs"] = [{**sign, "art": {"ground": "#ffffff", "ops": [{"op": "text", "t": "A", "font": "no_such"}]}}]
        self.assertTrue(front_record.problems(r, 4.0, 9.0))

    def test_wall_that_stands_back(self):
        r = {"building": "P1-B00001", "captures": [], "signs": [], "fit": {"ground": -0.5, "scale": 1.0}, "massing": {"street_top": 4.0, "set_back": 3.0, "seen": "seen"},
             "surface": [{"material": "paint", "colour": "#ffffff", "u0": 0, "u1": 4, "z0": -0.5, "z1": 9, "seen": "seen"}],
             "parts": [{**BOX, "kind": "box", "z0": 6.0, "z1": 7.0}, {**BOX, "kind": "box", "z0": 3.6, "z1": 7.0, "front": True}]}
        self.assertEqual(front_record.problems(r, 4.0, 9.0), [])
        for _, _, pts, *_ in front_record.build(r)[0].faces:
            back = {w < -2.5 for _, _, w in pts}
            self.assertEqual(len(back), 1)
            if back == {True}:
                self.assertGreaterEqual(min(z for _, z, _ in pts), 3.5)
        self.assertEqual(sum(all(w < -2.5 for _, _, w in f[2]) for f in front_record.build(r)[0].faces), 10)
        self.assertTrue(front_record.problems({**r, "massing": {"set_back": 2.0, "seen": "seen"}}, 4.0, 9.0))

    def test_every_part_can_be_built_and_stays_near_its_place(self):
        for kind in front_record.PARTS:
            r = record(parts=[{**BOX, "kind": kind, **MORE.get(kind, {})}])
            self.assertEqual(front_record.problems(r, 4.0, 9.0), [], kind)
            faces = front_record.build(r)[0].faces[5:]
            self.assertGreater(len(faces), 4, kind)
            for _, _, pts, uv, tile in faces:
                self.assertEqual((len(pts), len(uv)), (4, 4))
                self.assertIn(len(tile or range(5)), (5,))
                for u, z, _w in pts:
                    self.assertTrue(-0.8 < u < 3.2 and -0.6 < z < 4.2, (kind, u, z))

    def test_outer_faces_look_outwards(self):
        s = front_record.Solid()
        s.box("paint", "#ffffff", 0, 1, 0, 1, 0, 1)
        want = [(0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
        for (_, _, p, _, _), n in zip(s.faces, want):
            a, b = ([p[k][i] - p[0][i] for i in range(3)] for k in (1, 3))
            # (u, z, w) is a right-handed frame: the cross product of the edges is the outward side
            c = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
            self.assertGreater(sum(x * y for x, y in zip(c, n)), 0.9)

    def test_problems_are_named(self):
        self.assertTrue(front_record.problems(record(parts=[{**BOX, "kind": "car"}]), 4, 9))
        self.assertTrue(front_record.problems(record(parts=[{**BOX, "kind": "box", "u1": 9}]), 4, 9))
        self.assertTrue(front_record.problems(record(parts=[{"kind": "window", "seen": "seen"}]), 4, 9))

    def test_heights(self):
        r = record(fit={"ground": -0.1, "scale": 1.1})
        up = front_mesh.lifted(r, 11.0)
        self.assertAlmostEqual(up(-0.1), 0.0)
        self.assertAlmostEqual(up(2.0), 2.31)      # ground floor: the record's own scale
        self.assertAlmostEqual(up(9.0), 11.0)      # the roof line meets the roof of the model
        self.assertLess(up(4.0), up(4.3))

    def test_wall_is_found_again(self):
        r = {"a": (0.0, 0.0), "b": (5.0, 0.0), "length": 5.0}
        self.assertTrue(front_mesh.same_wall(r, (0.1, 0.1), (4.9, 0.0)))
        self.assertFalse(front_mesh.same_wall(r, (5.0, 0.0), (5.0, 8.0)))
        self.assertEqual(front_mesh.outward(r), (0.0, -1.0))

    def test_materials_agree_with_blender(self):
        self.assertEqual(front_record.MATERIALS, blender_names.NAMES)


class Art(unittest.TestCase):
    def test_path(self):
        ring = signart.path_points("M0 0 h10 v10 h-10 z")[0]
        self.assertEqual(ring, [(0, 0), (10, 0), (10, 10), (0, 10)])
        arc = signart.path_points("M1 0 A1 1 0 1 1 -1 0")[0]
        self.assertTrue(all(abs(math.hypot(*p) - 1) < 1e-9 for p in arc))

    def test_sign(self):
        try:
            im = signart.draw({"ground": "#ff0000", "ops": [{"op": "path", "d": "M10 10 H50 V50 H10 Z M20 20 H40 V40 H20 Z", "fill": "#0000ff"}, {"op": "text", "t": "招牌", "x": 150, "y": 50, "h": 60, "fill": "#ffffff"}]}, 2.0, 1.0, 100)
        except SystemExit:
            self.skipTest("no Chinese font here")
        self.assertEqual(im.size, (200, 100))
        self.assertEqual(im.getpixel((15, 30))[:3], (0, 0, 255))
        self.assertEqual(im.getpixel((30, 30))[:3], (255, 0, 0))  # the hole stays open
        self.assertTrue(any(im.getpixel((x, 50))[1] > 200 for x in range(90, 200)))

    def test_sheet_places(self):
        from PIL import Image
        pics = {str(k): Image.new("RGBA", (300 + 40 * k, 100), (k, 0, 0, 255)) for k in range(9)}
        sheets, where = signart.pack(pics, 1000, 400)
        self.assertGreater(len(sheets), 0)
        for n, (s, u0, v0, u1, v1) in where.items():
            self.assertEqual(sheets[s].getpixel((round((u0 + u1) * 500), round((2 - v0 - v1) * 200)))[0], int(n))


if __name__ == "__main__":
    unittest.main()
