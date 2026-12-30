"""The app-exact scorer: reads, fills and flags a cell by the phone app's rules, not Studio's."""
import math, sys, unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "cardpack")); sys.path.insert(0, str(HERE.parent / "work_phaseA"))
import appscore as A

CLASSES = ["<blank>"] + list("0123456789./-xy")
IDX = {c: i for i, c in enumerate(CLASSES)}
DIGITS = [0] + [IDX[c] for c in "0123456789."]
INK = {"dark_below": 110, "min_dark_pixels": 12, "min_dark_fraction": 0.004}


def rules(fields, names=None, form=None, remove_lines=True):
    return A.Rules({"classes": CLASSES, "blank_idx": 0, "fields": fields}, {"preprocess": {"remove_lines": remove_lines, "ink_gate": INK}}, names=names, form=form)


def scores(text, steps=12, strength=9.0):
    """Reader scores whose best path spells `text`: each character on its own step, a blank between."""
    lg = np.zeros((steps, len(CLASSES))); lg[:, 0] = strength
    for i, ch in enumerate(text): lg[1 + 2 * i, 0] = 0.0; lg[1 + 2 * i, IDX[ch]] = strength
    return lg


WEIGHT = {"key": "weight", "kind": "number", "range": [30, 120], "allowed_idx": DIGITS, "layout": "single"}
MONTH = {"key": "month", "kind": "number", "range": None, "allowed_idx": DIGITS, "layout": "single"}
BP = {"key": "bp", "kind": "bp", "allowed_idx": [0] + [IDX[c] for c in "0123456789/"], "layout": "single", "bp": {"sys": [70, 220], "dia": [40, 130], "sys_above_dia": True}}
TT = {"key": "tt", "kind": "mark", "allowed_idx": [0, IDX["x"], IDX["y"], IDX["-"]], "valid_values": ["y", "x", "-"], "layout": "single"}
NOTE = {"key": "note", "kind": "text", "allowed_idx": list(range(len(CLASSES))), "layout": "single"}


class Read(unittest.TestCase):
    def test_a_ranged_number_is_read_by_its_grammar_whatever_the_pack_says_and_reports_margin_confidence(self):
        r = rules([WEIGHT])
        text, conf, by = A.read_scores(scores("15"), WEIGHT, r)                 # greedy would say 15; the field holds 30 to 120
        self.assertTrue(by); self.assertNotEqual(text, "15"); self.assertTrue(30 <= float(text) <= 120)
        self.assertLess(conf, 0.01)                                              # the forced value is far from what the reader saw: margin confidence collapses
        text, conf, by = A.read_scores(scores("45"), WEIGHT, r)
        self.assertEqual((text, by), ("45", True)); self.assertAlmostEqual(conf, 1.0, places=3)      # margin confidence sits at 1 on a clean read

    def test_the_posterior_is_reported_only_when_the_pack_says_grammar_and_posterior(self):
        both = scores("45"); both[3, IDX["5"]] = both[3, IDX["6"]] = 5.0          # 45 and 46 equally likely
        plain = rules([WEIGHT]); said = rules([{**WEIGHT, "decode": "grammar", "grammar_confidence": "posterior"}])
        half = rules([{**WEIGHT, "decode": "grammar"}])
        self.assertGreater(A.read_scores(both, plain.spec["weight"], plain)[1], 0.4)         # margin: never trips the app's 0.4
        self.assertLess(A.read_scores(both, said.spec["weight"], said)[1], 0.6)             # posterior: about a half
        self.assertGreater(A.read_scores(both, half.spec["weight"], half)[1], 0.4)          # grammar without posterior: margin again

    def test_a_number_without_a_range_and_a_tick_are_read_greedily(self):
        r = rules([MONTH, TT])
        self.assertEqual(A.read_scores(scores("7"), MONTH, r)[::2], ("7", False))
        self.assertEqual(A.read_scores(scores("y"), TT, r)[::2], ("y", False))
        self.assertEqual(A.read_scores(scores(""), TT, r), ("", 0.0, False))

    def test_a_two_line_field_is_refused(self):
        with self.assertRaisesRegex(ValueError, "two-line"): A.read_scores(scores("1"), {**BP, "layout": "diagonal"}, rules([BP]))


class Judge(unittest.TestCase):
    def setUp(self):
        self.r = rules([WEIGHT, BP, TT, MONTH], names={"weight": "weight_kg", "tt": "tt_vaccine", "month": "gestational_month"}, form=A.ANC_FORM)

    def test_a_confident_wrong_number_is_a_silent_wrong_fill(self):
        j = A.judge("weight", "54", "45", 1.0, self.r)
        self.assertEqual((j["fill"], j["wrong_fill"], j["flagged"], j["silent_wrong"], j["exact"]), (True, True, False, True, False))
        self.assertFalse(A.judge("weight", "54", "45", 0.39, self.r)["silent_wrong"])              # under 0.4: the worker is told
        self.assertEqual(A.judge("weight", "54", "54", 1.0, self.r)["wrong_fill"], False)

    def test_bp_is_always_flagged_so_never_silent(self):
        j = A.judge("bp", "110/70", "110/90", 1.0, self.r)
        self.assertEqual((j["wrong_fill"], j["flagged"], j["silent_wrong"]), (True, True, False))

    def test_x_and_dash_are_the_same_value_to_the_form(self):
        self.assertFalse(A.judge("tt", "x", "-", 1.0, self.r)["wrong_fill"])
        self.assertTrue(A.judge("tt", "x", "y", 1.0, self.r)["silent_wrong"])

    def test_an_empty_read_fills_nothing_and_an_invented_value_on_an_empty_cell_is_a_wrong_fill(self):
        j = A.judge("weight", "54", "", 0.0, self.r); self.assertEqual((j["read"], j["fill"], j["flagged"]), (False, False, False))
        self.assertTrue(A.judge("weight", "", "45", 1.0, self.r)["silent_wrong"])

    def test_a_field_the_form_does_not_take_is_never_a_fill(self):
        self.assertFalse(A.judge("month", "7", "9", 1.0, self.r)["fill"])

    def test_values_the_field_cannot_hold_are_flagged(self):
        self.assertFalse(A.plausible(WEIGHT, "12")); self.assertTrue(A.plausible(WEIGHT, "45.5")); self.assertFalse(A.plausible(WEIGHT, "4.5.5"))
        self.assertFalse(A.plausible(BP, "70/110")); self.assertFalse(A.plausible(BP, "300/80")); self.assertTrue(A.plausible(BP, "120/80"))
        self.assertFalse(A.plausible({"kind": "date"}, "31/13/26")); self.assertTrue(A.plausible({"kind": "date"}, "3.4.26")); self.assertFalse(A.plausible(TT, "9"))


class Cells(unittest.TestCase):
    def test_the_ink_gate_and_line_erasure_decide_which_cells_reach_the_reader(self):
        r = rules([WEIGHT]); blank = np.full((60, 200), 255, np.uint8)
        self.assertIsNone(A.cell_input(blank, r))
        ruled = blank.copy(); ruled[30:32, :] = 0                                   # one printed line across the whole cell
        self.assertIsNone(A.cell_input(ruled, r))                                    # erased, so the cell is empty
        self.assertIsNotNone(A.cell_input(ruled, rules([WEIGHT], remove_lines=False)))   # with erasure off the line passes the gate as ink
        inked = blank.copy(); inked[20:40, 90:96] = 0                                # a short pen stroke
        px = A.cell_input(inked, r); self.assertEqual((px.shape, px.dtype), ((48, 192), np.uint8)); self.assertLess(px.min(), 110)

    def test_a_text_field_is_never_read_and_a_table_keeps_empty_cells_apart(self):
        r = rules([WEIGHT, NOTE], names={"weight": "weight_kg"}, form=A.ANC_FORM)
        calls = []
        def scores_of(batch): calls.append(len(batch)); return np.stack([scores("45") for _ in batch])
        import cv2, tempfile
        with tempfile.TemporaryDirectory() as d:
            inked = np.full((60, 200), 255, np.uint8); inked[20:40, 90:96] = 0; p = str(Path(d) / "c.png"); cv2.imwrite(p, inked)
            rows = [{"page": "p1", "row": "weight", "col": "c1", "label": "45", "crop": p}, {"page": "p1", "row": "note", "col": "c1", "label": "abc", "crop": p},
                    {"page": "p1", "row": "weight", "col": "c2", "label": "", "crop": p}]
            reads = A.read_rows(rows, scores_of, r)
        self.assertEqual(calls, [2]); self.assertEqual([x["pred"] for x in reads], ["45", "", "45"])
        t = A.table(reads, r)
        self.assertEqual((t["fields"]["weight"]["cells"], t["fields"]["weight"]["exact"], t["fields"]["note"]["read"]), (1, 1, 0))
        self.assertEqual((t["blank"]["cells"], t["blank"]["silent_wrong"]), (1, 1))                  # a value invented on an empty cell


class AppLog(unittest.TestCase):
    LOG = ('12-30 13:35:01.100 I/flutter (71): LOCALREAD a.jpg card=anc v21 inliers=900 findMs=300 readMs=600 cells=88 withText=3\n'
           '12-30 13:35:01.101 I/flutter (71): LOCALREAD a.jpg v1 weight_kg="45" conf=0.93 ok=true\n'
           '12-30 13:35:01.102 I/flutter (71): LOCALREAD a.jpg v2 bp="110/70" conf=0.39 ok=true\n'
           '12-30 13:35:01.103 I/flutter (71): LOCALREAD a.jpg v2 usg="q" conf=0.10 ok=false\n'
           '12-30 13:35:01.104 I/flutter (71): LOCALREAD b.jpg v1 weight_kg="50" conf=1.00 ok=true\n'
           '12-30 13:35:01.105 I/flutter (71): LOCALREAD a.jpg repo visit1 date=null wt=45.0 bp=null/null hb=null conf=0.93\n')

    def test_the_apps_debug_lines_are_read_cell_by_cell(self):
        a = A.app_lines(self.LOG, "a.jpg")
        self.assertEqual(a, {("weight_kg", "c1"): ("45", 0.93, True), ("bp", "c2"): ("110/70", 0.39, True), ("usg", "c2"): ("q", 0.10, False)})
        self.assertEqual(len(A.app_lines(self.LOG)), 3)                           # without a photo name, a later photo's line for the same cell wins
        self.assertEqual(A.app_lines(self.LOG)[("weight_kg", "c1")][0], "50")
        self.assertEqual(A.app_lines("nothing here"), {})


if __name__ == "__main__":
    unittest.main()
