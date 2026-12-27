"""Floor codes and spot heights drawn with the map's own bitmap font."""
import unittest

import numpy as np

from tests.pilot import helpers  # noqa: F401
from pilot.vector import topo_text as tt


def put(mask, y, x, glyph):
    h, w = glyph.shape
    mask[y:y + h, x:x + w] |= glyph


def write(mask, y, x, text):
    for c in text:
        if c == ".":
            mask[y + 6, x + 1] = True
            x += tt.DOT
        elif c in tt.DIGITS:
            put(mask, y, x + (c == "1"), tt.DIGITS[c])
            x += tt.PITCH
        else:
            put(mask, y, x + tt.LETTER_IN[c], tt.LETTERS[c])


class FloorCodeTest(unittest.TestCase):
    def read(self, text, draw=None):
        m = np.zeros((40, 60), bool)
        write(m, 15, 20, text)
        if draw:
            draw(m)
        return [(r["floors"], r["structure"][0]) for r in tt.floor_codes(m)]

    def test_every_digit_and_letter(self):
        for n in range(1, 36):
            for letter, s in tt.STRUCTURE.items():
                self.assertEqual(self.read(f"{n}{letter}"), [(n, s[0])], f"{n}{letter}")

    def test_line_beside_the_text_does_not_matter(self):
        def draw(m):
            m[:, 42] = True
        self.assertEqual(self.read("12R", draw), [(12, "r")])

    def test_damaged_digit_is_rejected_not_guessed(self):
        def draw(m):
            m[18, 20:25] = False
        self.assertEqual(self.read("5R", draw), [])

    def test_letter_without_number_is_no_code(self):
        self.assertEqual(self.read("R"), [])


class SpotHeightTest(unittest.TestCase):
    def test_height_belongs_to_the_nearest_cross(self):
        m = np.zeros((60, 90), bool)
        put(m, 20, 10, tt.CROSSES[0])
        put(m, 45, 70, tt.CROSSES[1])
        write(m, 20, 20, "14.59")
        self.assertEqual(tt.spot_heights(m), [{"x": 13.5, "y": 23.5, "z": 14.59}])

    def test_lost_first_digit_is_not_read_as_a_small_height(self):
        m = np.zeros((60, 90), bool)
        put(m, 20, 5, tt.CROSSES[0])
        write(m, 20, 20, "11.91")
        m[22, 22] = False
        self.assertEqual(tt.spot_heights(m), [])

    def test_number_without_cross_is_ignored(self):
        m = np.zeros((60, 90), bool)
        write(m, 20, 20, "14.59")
        self.assertEqual(tt.spot_heights(m), [])


if __name__ == "__main__":
    unittest.main()
