import json
import sys
import tempfile
import unittest
from pathlib import Path

from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from pilot.scene import q_whole  # noqa: E402

FAR = box(900, 900, 901, 901)


def ours(ident, top=12.0, source="lean_in_several_flights"):
    return {"id": ident, "base": 2.0, "top": 2.0 + top, "height_from": source, "volumes": [], "tanks": []}


def house(i, polygon, height=10.0, mark=None):
    return {"i": i, "polygon": polygon, "height": height, "mark": mark}


def plan(builds, polys, old, read=None, road=FAR):
    return q_whole.plan(builds, polys, read or {}, old, road, lambda x, y: 1.5)


class Whole(unittest.TestCase):
    def test_house_replaces_a_guessed_building_on_our_ground_and_height(self):
        away, drawn = plan([ours("a")], [box(0, 0, 10, 10)], [house(1, box(0, 0, 10, 9))])
        self.assertEqual(away, {"a"})
        self.assertEqual((drawn[0]["base"], drawn[0]["scale"], drawn[0]["ours"]), (2.0, 1.2, True))

    def test_height_is_not_forced_when_ours_is_a_guess_or_far_off(self):
        for b in (ours("a", source="default_value"), ours("a", top=30)):
            self.assertEqual(plan([b], [box(0, 0, 10, 10)], [house(1, box(0, 0, 10, 10))])[1][0]["scale"], 1.0)

    def test_front_from_the_video_stays(self):
        read = {"a": {"a": (0, 0), "b": (10, 0)}}
        self.assertEqual(plan([ours("a")], [box(0, 0, 10, 10)], [house(1, box(0, 0, 10, 10))], read), (set(), []))

    def test_large_block_with_a_small_record_is_taken_whole_and_the_record_cut_out(self):
        b, read = ours("a"), {"a": {"a": (0, 0), "b": (6, 0), "length": 6.0, "parts": [{"u1": 7.0, "z1": 11.0}]}}
        b["away"] = plan([b], [box(0, 0, 40, 40)], [house(1, box(0, 0, 40, 40))], read)[0] == {"a"}
        self.assertEqual(q_whole.cuts([b], read), [{"a": (0, 0), "b": (6, 0), "length": 7.0, "top": 13.0}])

    def test_house_on_the_road_is_left_out_and_unknown_one_stands_on_the_ground(self):
        self.assertEqual(plan([ours("a")], [box(50, 50, 60, 60)], [house(1, box(0, 0, 10, 10))], road=box(0, 0, 10, 5))[1], [])
        drawn = plan([ours("a")], [box(50, 50, 60, 60)], [house(1, box(0, 0, 10, 10))])[1]
        self.assertEqual((drawn[0]["base"], drawn[0]["ours"]), (1.5, False))

    def test_needle_beside_a_house_goes(self):
        away, _ = plan([ours("a"), ours("n", top=66)], [box(0, 0, 10, 10), box(10, 0, 15, 8)], [house(1, box(0, 0, 10, 10))])
        self.assertEqual(away, {"a", "n"})

    def test_roof_is_set_on_a_recorded_building(self):
        b = {**ours("a"), "volumes": [{"z0": 2, "why": "map"}, {"z0": 14, "why": "assumed"}], "tanks": [1]}
        lid = q_whole.roofs([b], [box(0, 0, 10, 10)], {"a": {}}, [house(1, box(0, 0, 10, 9)), house(2, box(0, 9, 10, 30))])
        self.assertEqual([(r["i"], r["base"], r["above"]) for r in lid], [(1, 4.03, 9.7)])
        q_whole.bare(b)
        self.assertEqual((len(b["volumes"]), b["tanks"]), (1, []))

    def test_yard_walls_on_our_road_are_found(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "ring1.json").write_text(json.dumps({"units": [], "yd": [[0, 0, 5, 0, 7], [0, 20, 5, 20, 8]], "cy": {"cab": [[2, 0, 1.5]]}}))
            self.assertEqual(q_whole.on_road(t, (100, 50), box(90, 45, 120, 55)), {"yd": [[0, 0]], "cab": [[0, 0]]})

    def test_building_below_a_forecourt_roof_is_open(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "ring1.json").write_text(json.dumps({"units": [{"i": 1, "H": 5, "p": [[-15, -5], [15, -5], [15, 5], [-15, 5]]}], "pl": [["gas", 0, 0, 0]]}))
            old = q_whole.units(t, (0, 0))
        b, g = ours("a", top=5), box(-15, -5, 15, 5)
        away, drawn = plan([b], [g], old)
        self.assertEqual((away, drawn), ({"a"}, []))
        self.assertEqual(q_whole.canopies([{**b, "away": True}], [g], old), {"a"})

    def test_units_are_moved_into_the_scene(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "ring1.json").write_text(json.dumps({"units": [{"i": 1, "H": 9, "p": [[0, 0], [5, 0], [5, 5]]}, {"i": 2, "H": 9, "zh": "x", "p": [[0, 0], [5, 0], [5, 5]]}]}))
            got = q_whole.units(t, (100, 50))
        self.assertEqual([(u["i"], u["polygon"].bounds) for u in got], [(1, (100, 50, 105, 55)), (2, (100, 50, 105, 55))])
        self.assertEqual([u["mark"] for u in got], [None, "canopy"])


if __name__ == "__main__":
    unittest.main()
