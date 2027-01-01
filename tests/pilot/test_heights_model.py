"""Merging of height sources, and the import of readings from the official viewer."""
import datetime
import unittest

from tests.pilot.helpers import TempCase
from pilot.common import official_heights
from pilot.common.schema import SchemaError
from pilot.vector import height_model as hm

DAY = datetime.date(2026, 12, 28)


class Merge(unittest.TestCase):
    def test_official_reading_overrides_and_reports_the_permit(self):
        r = hm.merge([hm.candidate("permit", 30), hm.candidate("official", 21), hm.candidate("floors", 20)])
        self.assertEqual((r["height"], r["source"], r["confidence"], r["review"]), (21.0, "official", "conflict", True))
        self.assertEqual(r["differ"], [{"source": "permit", "value": 30.0, "difference": 9.0}])
        self.assertEqual(r["agree"], ["floors"])

    def test_confidence_words(self):
        c = hm.candidate
        self.assertEqual(hm.merge([c("floors", 14), c("relief", 15)])["confidence"], "high")
        self.assertEqual(hm.merge([c("floors", 14)])["confidence"], "medium")
        self.assertEqual(hm.merge([c("neighbours", 14)])["confidence"], "low")
        self.assertEqual(hm.merge([c("default", 3.5), c("relief", 9)])["source"], "relief")

    def test_one_family_is_one_witness(self):
        self.assertEqual(hm.merge([hm.candidate("video", 15), hm.candidate("relief", 15.2)])["confidence"], "medium")

    def test_the_register_contradicts_but_never_confirms_storeys(self):
        c = hm.candidate
        r = hm.merge([c("floors", 13), c("register", 13.1)])
        self.assertEqual((r["source"], r["confidence"], r["agree"]), ("floors", "medium", []))
        r = hm.merge([c("floors", 13), c("register", 26)])
        self.assertEqual((r["height"], r["confidence"], r["review"]), (13.0, "conflict", True))
        self.assertEqual(hm.merge([c("default", 3.5), c("register", 16)])["source"], "register")
        self.assertEqual(hm.merge([c("video", 12), c("register", 13)])["confidence"], "high")

    def test_limit_is_the_wider_of_3_m_and_10_percent(self):
        self.assertFalse(hm.apart(50, 54.9))
        self.assertTrue(hm.apart(12, 15.5))
        self.assertFalse(hm.apart(3.5, 6.4))

    def test_bad_input(self):
        for bad in (0, -1, float("nan"), None):
            with self.assertRaises(ValueError):
                hm.candidate("osm", bad)
        with self.assertRaises(ValueError):
            hm.merge([])
        with self.assertRaises(ValueError):
            hm.merge([hm.candidate("osm", 3), hm.candidate("osm", 4)])

    def test_disagreements(self):
        d = hm.disagreements({"a": [hm.candidate("floors", 14), hm.candidate("permit", 12), hm.candidate("default", 3)]})
        self.assertEqual(d, {("permit", "floors"): [2.0]})


class Settle(unittest.TestCase):
    def settle(self, seen, **values):
        c = [hm.candidate(k, v) for k, v in values.items()]
        return hm.settle(c, hm.merge(c), seen)

    def test_a_front_seen_in_the_street_picks_one_source(self):
        r = self.settle(17.5, floors=13.0, register=18.1)
        self.assertEqual((r["height"], r["source"], r["confidence"], r["review"]), (18.1, "register", "medium", False))
        self.assertEqual([d["source"] for d in r["differ"]], ["floors"])
        self.assertEqual(r["settled_by"]["instead_of"], "floors")
        self.assertNotEqual(r["height"], 17.5)  # a witness, never the value

    def test_it_stays_open_when_the_front_fits_none_or_both(self):
        for seen, values in ((14.2, {"floors": 21.7, "relief": 6.9}), (12.9, {"floors": 11.2, "relief": 14.3}), (None, {"floors": 13, "register": 18})):
            self.assertEqual(self.settle(seen, **values)["confidence"], "conflict")

    def test_it_changes_nothing_without_a_contradiction(self):
        self.assertNotIn("settled_by", self.settle(20.0, floors=13.0, relief=13.5))


class Import(TempCase):
    def file(self, text):
        p = self.tmp / "official_heights.csv"
        p.write_text(text, encoding="utf-8")
        return p

    def test_newest_reading_counts_and_unknown_ids_are_listed(self):
        p = self.file("\ufeffbuilding_id,height_m,read_on,note\nP1-B00001,17.4,2026-12-28,\nP1-B00001,17.0,2026-12-27,old\n\n"
                      "P1-B00009,9,2026-12-27,\n")
        got, remarks = official_heights.read(p, {"P1-B00001"}, DAY)
        self.assertEqual(got, {"P1-B00001": {"building_id": "P1-B00001", "height_m": 17.4, "read_on": "2026-12-28"}})
        self.assertEqual(len(remarks), 1)
        self.assertIn("line 5", remarks[0])

    def test_plain_header_words(self):
        got, _ = official_heights.read(self.file("building id,height m,date read\nP1-B00002,12,2026-12-28\n"), None, DAY)
        self.assertEqual(got["P1-B00002"]["height_m"], 12.0)

    def test_bad_lines_stop_the_import_with_the_line_number(self):
        head = "building_id,height_m,read_on\n"
        for body in ("P1-B1,12,2026-12-28", "P1-B00001,high,2026-12-28", "P1-B00001,0,2026-12-28", "P1-B00001,12,28/12/2026",
                     "P1-B00001,12,2027-01-01", "P1-B00001,12", "P1-B00001,12,2026-12-28\nP1-B00001,13,2026-12-28"):
            with self.subTest(body), self.assertRaisesRegex(SchemaError, "line [23]"):
                official_heights.read(self.file(head + body + "\n"), None, DAY)
        with self.assertRaises(SchemaError):
            official_heights.read(self.file("id,height\n1,2\n"), None, DAY)


if __name__ == "__main__":
    unittest.main()
