"""The scene: draping on the terrain, building volumes, roofs, plants, viaducts, wires."""
import unittest

import numpy as np
import shapely

from tests.pilot import helpers  # noqa: F401  (import path)
from pilot.scene import decks, drape, green, massing, roofs, wires
from pilot.vector import markings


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


class Massing(unittest.TestCase):
    house = shapely.box(0, 0, 5, 15)

    def raise_it(self, areas=(), roof=None, rooftop=False, edges=(), height=12.0, storeys=4, outline=None):
        return massing.raise_building("P1-B00001", outline or self.house, 10.0, 9.5, height, storeys, "reinforced_concrete", list(areas), roof, rooftop, list(edges))[0]

    def ground(self, vols):
        return shapely.union_all([v["polygon"] for v in vols if v["z0"] <= 9.51])

    def test_ground_floor_open_as_read(self):
        x0, y0, x1, _ = self.house.bounds
        for height, storeys in ((9.0, 3), (4.0, None), (60.0, 18)):
            vols = massing.raise_building("P1-B00001", self.house, 10.0, 9.5, height, storeys, None, [], None, False, [])[0]
            out = massing.hollowed(vols, (x0, y0), (x1, y0), (0, -1), 0.6, 10.0, 13.0)
            inside = shapely.Point((x0 + x1) / 2 + 0.9, y0 + 0.4)
            at = lambda z, among: [v for v in among if v["z0"] < z < v["z1"] and v["polygon"].contains(inside)]  # noqa: E731
            self.assertTrue(at(11.5, vols))
            self.assertFalse(at(11.5, out))
            self.assertTrue(at(13.5, out) and at(10.1, out))
            self.assertAlmostEqual(shapely.union_all([v["polygon"] for v in out]).area, self.house.area, 3)

    def test_low_front_before_the_house(self):
        vols = massing.raise_building("P1-B00001", self.house, 10.0, 9.5, 9.0, 3, "reinforced_concrete", [], None, False, [])[0]
        x0, y0, x1, _ = self.house.bounds
        out, tanks = massing.stepped(vols, [[x0 + 1, y0 + 1, 19.0], [x0 + 1, y0 + 6, 19.0]], (x0, y0), (x1, y0), (0, -1), 3.0, 14.0)
        front = shapely.box(x0, y0, x1, y0 + 2.9)
        self.assertAlmostEqual(max(v["z1"] for v in out if v["polygon"].intersection(front).area > 0.01), 14.0)
        self.assertEqual(max(v["z1"] for v in out), max(v["z1"] for v in vols))
        self.assertAlmostEqual(shapely.union_all([v["polygon"] for v in out]).area, self.house.area, 3)
        self.assertEqual(len(tanks), 1)

    def test_a_low_wing_and_a_stair_house(self):
        v = self.raise_it([(shapely.box(0, 0, 5, 5), 1), (shapely.box(1, 8, 4, 11), 5), (shapely.box(0, 5, 5, 15).difference(shapely.box(1, 8, 4, 11)), 4)])
        self.assertAlmostEqual(self.ground(v).symmetric_difference(self.house).area, 0, places=3)
        tops = {round(x["z1"], 1) for x in v if x["why"] == "map"}
        self.assertEqual(tops, {13.4, 22.0, 24.7})

    def test_thin_seams_do_not_become_fins(self):
        v = self.raise_it([(shapely.box(0.3, 0.3, 4.7, 5), 1)])
        bodies = [x for x in v if x["z0"] <= 9.51]
        self.assertEqual(len(bodies), 2)
        self.assertAlmostEqual(self.ground(v).symmetric_difference(self.house).area, 0, places=3)

    def test_additions_need_evidence(self):
        self.assertFalse([v for v in self.raise_it() if v["wall"] == "sheet"])
        self.assertEqual({v["why"] for v in self.raise_it(rooftop=True) if v["wall"] == "sheet"}, {"count"})
        seen = {"colour": [0.2] * 3, "sheet": "green", "where": shapely.box(0, 0, 5, 9), "sheet_colour": [0.3, 0.5, 0.4]}
        v = [x for x in self.raise_it(roof=seen) if x["wall"] == "sheet"]
        self.assertEqual([x["why"] for x in v], ["photo"])
        self.assertTrue(shapely.box(0, 0, 5, 9).contains(v[0]["polygon"]))
        bright = {**seen, "sheet": "light"}  # may be a coated flat roof: the storey count decides
        self.assertFalse([x for x in self.raise_it(roof=bright) if x["wall"] == "sheet"])

    def test_arcade_keeps_the_outline_and_stands_on_columns(self):
        street = shapely.LineString([(-20, -8), (30, -8)])
        edges = massing.front_edges(self.house, [street], shapely.box(-20, -12, 30, -3), shapely.Polygon())
        self.assertEqual(len(edges), 1)
        v = self.raise_it(edges=edges)
        self.assertAlmostEqual(self.ground(v).symmetric_difference(self.house).area, 0, places=3)
        self.assertEqual(sum(x["wall"] == "column" for x in v), 2)
        self.assertTrue(any(x["under"] and x["z0"] > 12.9 for x in v))
        behind = shapely.box(0, -7, 5, -4)
        self.assertFalse(massing.front_edges(self.house, [street], shapely.box(-20, -12, 30, -3), behind))


class Seen(unittest.TestCase):
    def test_roof_classes(self):
        colours = {1: (176, 187, 155), 3: (200, 60, 50), 4: (198, 182, 167), 0: (107, 97, 94), 255: (40, 50, 62)}
        for want, c in colours.items():
            self.assertEqual(int(roofs.classes(np.full((9, 9, 3), c, np.uint8))[4, 4]), want)

    def test_a_sheet_over_part_of_a_roof_ends_at_a_straight_line(self):
        x, y = (v.ravel() for v in np.meshgrid(np.arange(0.1, 5, 0.25), np.arange(0.1, 15, 0.25)))
        g, fit = roofs.straight_cut(shapely.box(0, 0, 5, 15), x, y, y < 9)
        self.assertGreater(fit, 0.95)
        self.assertLess(g.symmetric_difference(shapely.box(0, 0, 5, 9)).area, 3)

    def test_woods_are_rough_and_lawn_is_not(self):
        rng = np.random.default_rng(0)
        lawn = np.full((60, 60, 3), (88, 98, 72), np.uint8)
        wood = np.clip(lawn + rng.normal(0, 22, (60, 60, 1)), 0, 255).astype(np.uint8)
        for image, want in ((lawn, False), (wood, True)):
            m = np.ones((60, 60), np.uint8)
            self.assertEqual(bool(green.rough(image, m)[30, 30]), want)
        self.assertTrue(green.mask(lawn).all())
        self.assertFalse(green.mask(np.full((60, 60, 3), (176, 187, 155), np.uint8)).any())  # green sheet roof


class Line(unittest.TestCase):
    def test_kinks_go_ends_stay(self):
        line = shapely.LineString([(0, 0), (40, 0), (80, 12)])
        s = markings.smoothed(line)
        self.assertLess(line.hausdorff_distance(s), 0.65)  # 0.6 m per point, 2 cm simplification, chords
        self.assertEqual([tuple(np.round(c, 6)) for c in (s.coords[0], s.coords[-1])], [(0, 0), (80, 12)])
        c = np.diff(np.array(s.coords), axis=0)
        self.assertLess(np.abs(np.diff(np.unwrap(np.arctan2(c[:, 1], c[:, 0])))).max(), 0.1)


class Way:
    def __init__(self, i, nodes, coords, **tags):
        self.id, self.nodes, self.coords, self.tags, self.highway = i, nodes, coords, tags, tags["highway"]
        self.line = shapely.LineString(coords)


class Above(unittest.TestCase):
    def test_deck_passes_the_printed_height_and_comes_down_at_its_end(self):
        ways = [Way(1, [1, 2], [(0, 0), (200, 0)], highway="trunk", bridge="yes", layer="1"), Way(2, [2, 3], [(200, 0), (260, 0)], highway="trunk")]
        paths, rec = decks.solve(ways[:1], ways, [(60, 1, 9.0)], lambda x, y: 1.0)
        p = paths[1]
        self.assertAlmostEqual(p[6, 2], 9.0, delta=0.4)
        self.assertAlmostEqual(p[-1, 2], 1.0, delta=0.4)
        self.assertEqual((rec["spots_used"], rec["ends_on_ground"]), (1, 1))

    def test_wires_join_neighbours_but_not_through_a_house(self):
        street = [shapely.LineString([(0, 0), (100, 0)])]
        poles = [(5, 4), (35, 4), (65, 4), (70, -4)]
        self.assertEqual(wires.join(poles, street, shapely.Polygon()), [(0, 1), (1, 2)])
        self.assertEqual(wires.join(poles, street, shapely.box(45, 2, 50, 8)), [(0, 1)])
        s = wires.strands([(0, 0, 1), (30, 0, 1)], [(0, 1)])
        self.assertEqual(len(s), len(wires.STRANDS))
        self.assertLess(s[0][5][2], s[0][0][2])


if __name__ == "__main__":
    unittest.main()
