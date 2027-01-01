"""Glue of the second pass: heights, road edges, height scale, comparison of sources. Made-up data only."""
import unittest

import numpy as np
from shapely.geometry import Point, Polygon, box, mapping
from shapely.ops import unary_union

from tests.pilot import helpers  # noqa: F401
from pilot import ortho_check, refine, source_compare


class FixedStoreys:
    def estimate(self, floors, structure):
        return (floors * 3.5, 0, 0)


def part(shape, floors, buildings, structure="reinforced_concrete"):
    return {"geometry": mapping(shape), "properties": {"floors": floors, "structure": structure, "buildings": buildings}}


def roof(key, height, kind="part", clear=3.0, floors=5, area=100.0, at_limit=False):
    return {"kind": kind, "key": key, "height": height, "clear": clear, "floors": floors, "area": area, "at_limit": at_limit}


class Heights(unittest.TestCase):
    def test_main_floors_ignores_a_stair_head(self):
        self.assertEqual(refine.main_floors({"6": 0.05, "5": 0.7, "1": 0.2}), 5)
        self.assertEqual(refine.main_floors({"12": 0.4, "2": 0.6}), 12)
        self.assertIsNone(refine.main_floors({}))

    def test_measured_roofs_replace_the_table_of_the_city(self):
        rel = {"roofs": [roof(i, 15.0 + 0.1 * (i % 3)) for i in range(9)] + [roof(99, 40.0, clear=0.1)]}
        video = [{"good": True, "height": 3.0 * f, "floors": f, "part": 0} for f in (4, 5, 6, 5, 4, 7)]
        table, each = refine.storey_table(rel, video, [])
        self.assertEqual((table, each), ({5: 15.1}, 3.0))
        self.assertEqual(refine.storey_height(5, "brick", table, each, FixedStoreys()), (15.1, "roofs_measured_here"))
        self.assertEqual(refine.storey_height(8, "brick", table, each, FixedStoreys()), (24.0, "storey_height_from_video"))
        self.assertEqual(refine.storey_height(1, "metal", table, each, FixedStoreys())[1], "permits_of_the_city")

    def test_the_roof_over_most_of_a_building_counts(self):
        shapes = {"a": box(0, 0, 10, 10), "b": box(20, 0, 30, 10), "c": box(40, 0, 50, 10)}
        parts = [part(box(0, 0, 10, 8), 5, ["a"]), part(box(0, 8, 10, 10), 1, ["a"]), part(box(20, 0, 30, 2), 9, ["b"])]
        rel = {"roofs": [roof(0, 15.2), roof(1, 3.0), roof(2, 27.0), roof("b", 12.0, "building"), roof("c", 9.0, "building", clear=0.1)]}
        got = refine.relief_heights(rel, parts, shapes)
        self.assertEqual({k: v["height"] for k, v in got.items()}, {"a": 15.2, "b": 12.0})

    def test_candidates_keep_every_source_apart(self):
        props = {"height": 30.0, "floors": 9, "structure": "reinforced_concrete"}
        c = refine.height_candidates(props, {"height_from": "permit", "parts": {"8": 0.9}}, {"height": 25.0}, {"height_m": 26.0},
                                     lambda f, s: (f * 3.0, "x"), 1.0, 24.5)
        self.assertEqual({x["source"]: x["value"] for x in c}, {"official": 26, "video": 24.5, "relief": 25, "permit": 30, "floors": 24})

    def test_an_unclear_roof_far_from_the_storeys_does_not_win(self):
        c = [refine.height_model.candidate("relief", 30), refine.height_model.candidate("floors", 15)]
        weak = refine.height_model.merge(c, refine.height_order(c, {"clear": 0.4}))
        self.assertEqual((weak["source"], weak["confidence"]), ("floors", "conflict"))
        self.assertEqual(refine.height_model.merge(c, refine.height_order(c, {"clear": 2.0}))["source"], "relief")
        c[0]["value"] = 16.0
        self.assertEqual(refine.height_model.merge(c, refine.height_order(c, {"clear": 0.4}))["source"], "relief")

    def test_the_register_counts_storeys_and_two_counts_outvote_a_lean(self):
        props = {"height": 3.5, "floors": None, "structure": None}
        row, storeys = {"height_from": "default", "parts": {}}, lambda f, s: (f * 3.0, "x")
        c = refine.height_candidates(props, row, None, None, storeys, 1.0, None, {"height_m": 16.4, "floors": 5})
        self.assertEqual({x["source"]: x["value"] for x in c}, {"register": 15, "default": 3.5})
        c = refine.height_candidates(props, row, None, None, storeys, 1.0, None, {"height_m": 16.4})
        self.assertEqual(c[0]["value"], 16.4)
        row["parts"] = {"4": 0.9}
        c = refine.height_candidates(props, row, None, None, storeys, 1.0, None, {"height_m": 16.4, "floors": 5})
        self.assertEqual([(x["value"], x["rooftop"]) for x in c if x["source"] == "register"], [(12, True)])
        self.assertFalse(refine.height_model.merge(c, refine.height_order(c, None))["review"])
        row["parts"] = {"1": 0.9}
        c = refine.height_candidates(props, row, None, None, storeys, 1.0, None, {"height_m": 42, "floors": 13})
        got = refine.height_model.merge(c, refine.height_order(c, None))
        self.assertEqual((got["source"], got["height"], got["review"]), ("register", 39, True))
        k = refine.height_model.candidate
        c, clear = [k("relief", 60), k("floors", 15), k("register", 16)], {"clear": 3.0}
        got = refine.height_model.merge(c, refine.height_order(c, clear))
        self.assertEqual((got["source"], got["review"]), ("floors", True))
        c[2]["value"] = 58.0
        self.assertEqual(refine.height_model.merge(c, refine.height_order(c, clear))["source"], "relief")

    def test_scale_comes_from_the_video_if_there_is_enough(self):
        items = [{"kind": "part", "key": i} for i in range(8)]
        result = [{"height": 22.0, "clear": 2.0, "at_limit": False}] * 8
        control = [{"part": i, "good": True, "height": 20.0} for i in range(8)]
        self.assertEqual(ortho_check.scale_factor(items, result, control, [17.6] * 8)[:2], (1.1, "drone_video"))
        self.assertEqual(ortho_check.scale_factor(items, result, control[:3], [17.6] * 8)[:2], (1.25, "permit_storey_heights"))
        self.assertEqual(ortho_check.scale_factor(items, [None] * 8, control, [None] * 8)[:2], (1.0, "none"))


class Roads(unittest.TestCase):
    def test_the_road_follows_a_moved_wall(self):
        old, new = {"a": box(0, 0, 10, 10)}, {"a": box(0, 0.2, 10, 10)}
        got = refine.follow_buildings(box(-5, -6, 15, 0).difference(box(100, 0, 101, 1)).union(box(-5, 0, 0, 5)), old, new)
        self.assertEqual(len(got), 1)
        self.assertLess(got[0].intersection(new["a"]).area, 0.05)
        self.assertTrue(got[0].contains(Point(9.5, 0.05)))
        self.assertLess(len(got[0].exterior.coords), 10)  # no trail of tiny edges

    def test_strip_beside_poles_only_on_their_side(self):
        s = refine.outer_strips(box(0, 0, 60, 8), [(Point(30, 1.0), 1.0)])
        self.assertTrue(s.contains(Point(30, 0.7)))
        self.assertFalse(s.intersects(Point(30, 7.5)))
        self.assertFalse(s.intersects(Point(55, 0.5)))


class Sources(unittest.TestCase):
    def test_common_shift_is_told_apart_from_the_rest(self):
        rng = np.random.default_rng(0)
        ang = rng.uniform(0, np.pi, 300)
        nrm = np.column_stack([np.cos(ang), np.sin(ang)])
        rows = np.column_stack([nrm, nrm @ (-0.6, 0.2) + rng.normal(0, 0.1, 300), np.full(300, 5.0)])
        r = source_compare.summary(rows, 400)
        self.assertAlmostEqual(r["shift_x_m"], -0.6, delta=0.05)
        self.assertAlmostEqual(r["shift_y_m"], 0.2, delta=0.05)
        self.assertLess(r["left_median_m"], 0.12)
        self.assertEqual(r["matched_share"], 0.75)
        self.assertEqual(source_compare.summary(rows[:3], 400), {"edges": 400, "matched": 3})

    def test_short_edges_are_left_out(self):
        p = Polygon([(0, 0), (10, 0), (10, 1), (0, 1)])
        self.assertEqual(len(source_compare.ring_edges([p])), 2)


if __name__ == "__main__":
    unittest.main()
