import json
import sys
import tempfile
import unittest
from pathlib import Path

from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from pilot.scene import massing, q_model  # noqa: E402


class QModel(unittest.TestCase):
    unit = {"floors": 4, "boxes": [[5, 5, 3, 4, 0, 5]]}
    body = [massing.volume(box(0, 0, 10, 10), 0, 12, "wall", "roof", "map")]

    def test_stair_house_only_on_an_unknown_roof(self):
        got = q_model.stair_houses(self.body, self.unit)
        self.assertEqual([(round(v["polygon"].area), v["z0"], v["why"]) for v in got], [(12, 12, "q_model")])
        for why in ("map", "photo", "count"):
            known = self.body + [massing.volume(box(1, 1, 3, 3), 12, 14, "sheet", "sheet_roof", why)]
            self.assertEqual(q_model.stair_houses(known, self.unit), [])

    def test_box_beyond_the_roof_is_left_out(self):
        self.assertEqual(q_model.stair_houses(self.body, {"floors": 4, "boxes": [[10, 5, 3, 4, 0, 5]]}), [])

    def test_units_are_moved_and_matched(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "link.json").write_text(json.dumps({"folder": ".", "shift_to_scene_m": [100, 50]}))
            (t / "ring1.json").write_text(json.dumps({"units": [{"p": [[0, 0], [10, 0], [10, 10], [0, 10]], "f": 4, "H": 12, "rc": "#ff8000"}]}))
            got = q_model.load(t, t / "link.json", [("a", box(100, 50, 110, 60)), ("b", box(106, 50, 120, 60))])
            self.assertEqual((list(got), got["a"]["colour"]), (["a"], (255, 128, 0)))
            self.assertEqual(q_model.load(t, t / "none.json", []), {})
