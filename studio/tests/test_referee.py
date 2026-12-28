"""The digit referee (referee.py): splitting a cell into glyphs and the agreement rule. Drawn cells only; the network is not needed.
Run: python -m unittest discover -s tests"""
import sys, unittest
from pathlib import Path
from unittest import mock
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import cv2, numpy as np
import referee


def cell(text, w=160, h=60, lines=True):
    """A drawn cell: dark text on white, with a ruled line across the bottom and a frame on the left."""
    g = np.full((h, w), 255, np.uint8)
    cv2.putText(g, text, (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 0, 3)
    if lines: cv2.line(g, (0, h - 4), (w - 1, h - 4), 0, 2); cv2.line(g, (1, 0), (1, h - 1), 0, 2)
    return g


class Glyphs(unittest.TestCase):
    def test_digits_are_found_left_to_right_and_lines_are_dropped(self):
        self.assertEqual(len(referee.glyphs(cell("52"))), 2)
        self.assertEqual(len(referee.glyphs(cell("120"))), 3)
        self.assertTrue(all(a.shape == (28, 28) for a in referee.glyphs(cell("120"))))

    def test_a_bar_separator_adds_a_glyph_so_the_read_is_unsure_not_wrong(self):
        g = cell("12    7", w=220); cv2.line(g, (84, 14), (84, 46), 0, 3)          # a bar the height of the digits, drawn between them
        self.assertEqual(len(referee.glyphs(g)), 4)
        self.assertIsNone(referee.verdict("12/7", {"text": "1217", "confidence": 0.9, "glyphs": 4}))

    def test_an_empty_cell_has_no_glyphs(self):
        self.assertEqual(referee.glyphs(cell("")), [])
        self.assertIsNone(referee.to28(np.full((20, 20), 255, np.uint8)))


class Verdict(unittest.TestCase):
    def r(self, text, conf=0.9): return {"text": text, "confidence": conf, "glyphs": len(text)}

    def test_only_digits_are_compared_and_doubt_is_none(self):
        self.assertTrue(referee.verdict("120/70", self.r("12070")))
        self.assertFalse(referee.verdict("98", self.r("74")))
        self.assertIsNone(referee.verdict("120/70", self.r("1270")))          # a glyph missing: unsure, not a disagreement
        self.assertIsNone(referee.verdict("98", self.r("74", conf=0.3)))      # unsure of a glyph
        self.assertIsNone(referee.verdict("98", None))
        self.assertIsNone(referee.verdict("", self.r("1")))

    def test_without_weights_nothing_is_read(self):
        with mock.patch.object(referee, "available", lambda: False):
            self.assertIsNone(referee.read(cell("52")))

    def test_with_weights_a_read_is_the_glyphs_classified(self):
        with mock.patch.object(referee, "available", lambda: True), mock.patch.object(referee, "classify", lambda arrays: [(5, 0.99), (2, 0.7)][:len(arrays)]):
            self.assertEqual(referee.read(cell("52")), {"text": "52", "confidence": 0.7, "glyphs": 2})


if __name__ == "__main__":
    unittest.main()
