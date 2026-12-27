"""The national standards tables: complete, ordered, and honest about what is assumed."""
import copy
import unittest

from tests.pilot import helpers  # noqa: F401  (puts scripts/ on the path)
from pilot.common import standards
from pilot.common.schema import SchemaError, validate


class Tables(unittest.TestCase):
    def test_every_table_loads_and_names_its_articles(self):
        for name in standards.TABLES:
            with self.subTest(name):
                table = standards.load(name)
                self.assertGreater(len(list(standards.walk_params(table))), 10)
                self.assertTrue(table["unverified"], "every table lists what could not be verified")

    def test_known_values(self):
        table = standards.load("road_markings")
        lane = standards.marking("lane_dashed", table)["params"]
        self.assertEqual([lane[k]["value"] for k in ("dash", "gap", "line_width")], [4.0, 6.0, 0.10])
        self.assertEqual(standards.marking("crosswalk_ladder", table)["params"]["bar_width"]["value"], 0.40)
        self.assertEqual(standards.load("road_design")["grade_separation"]["clear_height"]["min"], 4.6)
        self.assertEqual(standards.load("traffic_signals")["mounting"]["mast_arm"]["min"], 4.6)

    def test_codes_are_unique(self):
        for name, key in (("road_markings", "markings"), ("traffic_signs", "signs"), ("traffic_signals", "heads")):
            codes = [m["code"] for m in standards.load(name)[key]]
            self.assertEqual(len(codes), len(set(codes)))

    def test_assumed_values_can_be_refused(self):
        post = standards.load("traffic_signals")["assumed_geometry"]["post_diameter"]
        self.assertGreater(standards.number(post), 0)
        with self.assertRaises(ValueError):
            standards.number(post, allow_assumed=False)

    def test_faults_are_found(self):
        good = standards.load("road_design")
        self.assertEqual(standards.check(good), [])
        for change in ({"min": 9.0, "max": 1.0}, {"typical": 1.0, "min": 2.0}, {"value": 1.0}, {"ref": "somewhere"}):
            bad = copy.deepcopy(good)
            bad["lane_width"]["express"].update(change)
            self.assertTrue(standards.check(bad), change)
        empty = copy.deepcopy(good)
        empty["lane_width"]["express"] = {"unit": "m", "basis": "assumed"}
        self.assertEqual(len(standards.check(empty)), 2)  # no number, and no note

    def test_schema_refuses_an_unknown_basis(self):
        bad = copy.deepcopy(standards.load("road_design"))
        bad["sources"][0]["amended"] = "last year"
        with self.assertRaises(SchemaError):
            validate(bad, "road_standards")
        with self.assertRaises(KeyError):
            standards.load("nothing")


if __name__ == "__main__":
    unittest.main()
