"""Gold pages: chosen by a stated rule, reserved once, and invisible to everything that trains."""
import sys, tempfile, unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "cardpack")); sys.path.insert(0, str(HERE.parent / "work_phaseA"))
import cards, gold

FIELDS = [{"key": "weight", "kind": "number", "range": [30, 120], "layout": "single"}, {"key": "bp", "kind": "bp", "range": None, "layout": "single"},
          {"key": "tt", "kind": "mark", "range": None, "layout": "single"}]


class Freeze(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name) / "c1"; self.d.mkdir()
        for target, value in (("CARDS", Path(self.tmp.name)),):
            p = mock.patch.object(cards, target, value); p.start(); self.addCleanup(p.stop)
        # 30 scanned pages: p-000..p-019 carry 6 labels each (training), p-020..p-024 carry 2 (thin), p-025..p-029 carry none
        self.rows = [{"page": f"p-{i:03d}", "row": "weight", "col": f"c{j}", "label": "50", "crop": ""} for i in range(20) for j in range(6)]
        self.rows += [{"page": f"p-{i:03d}", "row": "tt", "col": f"c{j}", "label": "y", "crop": ""} for i in range(20, 25) for j in range(2)]
        for name, fn in (("_labels", lambda card, imported=None: (list(self.rows), {})), ("fields", lambda card: FIELDS)):
            q = mock.patch.object(cards, name, fn); q.start(); self.addCleanup(q.stop)
        (self.d / "scans.csv").write_text("page,source\n" + "".join(f"p-{i:03d},s{i}.jpg\n" for i in range(30)))
        cells = ["page,row,col,ink"]
        for i in range(30):
            cells += [f"p-{i:03d},weight,c1,1", f"p-{i:03d},weight,c2,0", f"p-{i:03d},bp,c1,1", f"p-{i:03d},tt,c1,1"]
        (self.d / "cells.csv").write_text("\n".join(cells) + "\n")

    def test_the_pages_with_almost_no_labels_are_frozen_and_leave_training(self):
        self.assertEqual(gold.candidates("c1"), [f"p-{i:03d}" for i in range(20, 30)])
        self.assertEqual(gold.status("c1"), {"frozen": False, "pages": 0, "cells": 0, "by_field": {}})
        out = gold.freeze("c1")
        self.assertEqual(out, {"set": "gold", "pages": 10, "cells": 20, "labeled_cells_given_up": 10})     # inked weight + bp per page; ticks are not read
        train = {r["page"] for r in cards.labels("c1")[0]}
        self.assertEqual(train, {f"p-{i:03d}" for i in range(20)})                                           # no gold page is left to train on
        self.assertEqual(gold.status("c1")["by_field"], {"bp": 10, "weight": 10})
        s = cards.holdout_sets("c1")[0]; self.assertEqual((s["name"], s["role"], s["unit"]), ("gold", "gate", "page")); self.assertIn("at most 3 labeled", s["how"])

    def test_a_second_freeze_is_refused_and_changes_nothing(self):
        gold.freeze("c1"); before = cards.holdout_path("c1").read_text()
        with self.assertRaisesRegex(ValueError, "already has a test set named gold"): gold.freeze("c1", 5)
        self.assertEqual(cards.holdout_path("c1").read_text(), before)

    def test_a_freeze_that_would_starve_training_is_refused(self):
        with self.assertRaisesRegex(ValueError, "labeled pages to train on"): gold.freeze("c1", 6)       # every page qualifies
        self.assertIsNone(cards.holdout("c1"))

    def test_pages_cannot_sit_in_two_sets_and_must_be_the_cards(self):
        gold.freeze("c1")
        with self.assertRaisesRegex(ValueError, "already sit in another test set"): cards.reserve_pages("c1", "second", ["p-020"])
        with self.assertRaisesRegex(ValueError, "not this card's"): cards.reserve_pages("c1", "third", ["nope"])

    def test_a_bad_card_name_or_the_legacy_card_is_refused(self):
        for bad in ("../x", "", cards.LEGACY, "missing"):
            with self.assertRaises(ValueError): gold.candidates(bad)


if __name__ == "__main__":
    unittest.main()
