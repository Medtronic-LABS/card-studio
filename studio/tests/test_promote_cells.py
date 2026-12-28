"""studio/promote.py, the card-cell gate: a significant win on number/date/BP cells, nothing worse, and a person's signature.
Synthetic reads only. Run: python -m unittest discover -s tests"""
import json, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import promote as P

KINDS = {"pulse": "number", "bp": "bp", "usg": "mark"}


def reads(field, right, wrong, start=0):
    """`right` correct reads then `wrong` incorrect ones of one field, one cell per page."""
    return [{"page": f"p-{start + i:03d}", "row": field, "col": "c1", "label": "74", "pred": "74" if i < right else "98"} for i in range(right + wrong)]


class Gate(unittest.TestCase):
    def test_a_clear_win_on_number_cells_passes(self):
        base = reads("pulse", 20, 40) + reads("usg", 50, 0, 100); cand = reads("pulse", 40, 20) + reads("usg", 50, 0, 100)
        d = P.decide_cells(cand, base, KINDS)
        self.assertTrue(d["promoted"]); self.assertEqual((d["hard"]["gain"], d["hard"]["loss"], d["reasons"]), (20, 0, []))
        self.assertLess(d["hard"]["p"], 0.001); self.assertGreater(d["hard"]["ci"][0], 0)

    def test_a_one_cell_gain_is_too_little_evidence(self):
        base = reads("pulse", 20, 40); cand = reads("pulse", 21, 39)
        d = P.decide_cells(cand, base, KINDS)
        self.assertFalse(d["promoted"]); self.assertIn("too little evidence", d["reasons"][0]); self.assertEqual(d["hard"]["gain"] + d["hard"]["loss"], 1)

    def test_many_changes_that_cancel_out_are_not_significant(self):
        base = [dict(r, pred="74" if i % 2 else "98") for i, r in enumerate(reads("pulse", 60, 0))]
        cand = [dict(r, pred="98" if i % 2 else "74") for i, r in enumerate(reads("pulse", 60, 0))]
        d = P.decide_cells(cand, base, KINDS)
        self.assertFalse(d["promoted"]); self.assertEqual((d["hard"]["gain"], d["hard"]["loss"]), (30, 30)); self.assertIn("not significant", d["reasons"][0])

    def test_a_win_on_tick_fields_alone_does_not_count(self):
        base = reads("usg", 20, 40); cand = reads("usg", 60, 0)
        d = P.decide_cells(cand, base, KINDS)
        self.assertFalse(d["accuracy_ok"]); self.assertEqual(d["hard"]["cells"], 0)

    def test_a_field_that_got_worse_blocks_a_win_elsewhere(self):
        base = reads("pulse", 20, 40) + reads("bp", 60, 0, 100); cand = reads("pulse", 60, 0) + reads("bp", 40, 20, 100)
        d = P.decide_cells(cand, base, KINDS)
        self.assertTrue(d["accuracy_ok"]); self.assertFalse(d["no_regression"]); self.assertFalse(d["promoted"])
        self.assertIn("bp", d["reasons"][-1]); self.assertEqual([f["name"] for f in d["fields"] if f["worse"]], ["bp"])

    def test_a_small_drop_is_listed_to_watch_but_does_not_block(self):
        base = reads("pulse", 20, 40) + reads("bp", 40, 0, 100); cand = reads("pulse", 60, 0) + reads("bp", 38, 2, 100)      # bp: 2 lost of 40, not significant
        d = P.decide_cells(cand, base, KINDS)
        self.assertTrue(d["promoted"]); self.assertEqual(d["watch"], ["bp"]); self.assertEqual(d["reasons"], [])
        bp = next(f for f in d["fields"] if f["name"] == "bp"); self.assertEqual((bp["worse"], bp["watch"], bp["p_worse"]), (False, True, 0.25))
        self.assertIn("Look at before approving", P.report({**d, "card": "anc", "candidate": "c", "baseline": "b", "cluster": "page"}))

    def test_a_slice_that_got_worse_blocks_too(self):
        base = reads("pulse", 20, 40) + reads("pulse", 30, 0, 200); cand = reads("pulse", 60, 0) + reads("pulse", 15, 15, 200)
        d = P.decide_cells(cand, base, KINDS, slices={"legacy": {f"p-{i:03d}" for i in range(200, 230)}})
        self.assertFalse(d["promoted"]); self.assertIn("slice legacy", d["reasons"][-1])

    def test_only_cells_both_runs_read_with_the_same_label_are_paired(self):
        base = reads("pulse", 10, 10); cand = reads("pulse", 10, 10) + reads("pulse", 5, 0, 500)
        cand[0] = dict(cand[0], label="75")
        self.assertEqual(P.decide_cells(cand, base, KINDS)["paired_cells"], 19)

    def test_resampling_by_writer_widens_the_interval(self):
        base = reads("pulse", 20, 40); cand = reads("pulse", 40, 20)
        by_page = P.decide_cells(cand, base, KINDS)["hard"]["ci"]
        writers = {f"p-{i:03d}": f"W{i // 20}" for i in range(60)}                    # all the gain sits with one writer
        by_writer = P.decide_cells(cand, base, KINDS, clusters=writers)["hard"]["ci"]
        self.assertGreater(by_writer[1] - by_writer[0], by_page[1] - by_page[0])

    def test_the_one_sided_test(self):
        self.assertEqual(P.mcnemar_greater(0, 0), 1.0); self.assertAlmostEqual(P.mcnemar_greater(10, 0), 1 / 1024)
        self.assertGreater(P.mcnemar_greater(5, 5), 0.5); self.assertGreater(P.mcnemar_greater(0, 10), 0.99)


class Sign(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.runs = Path(self.tmp.name) / "runs"
        p = mock.patch.object(P, "_run", self.fake_run); p.start(); self.addCleanup(p.stop)

    def fake_run(self, name):
        d = self.runs / name
        try: return d, json.loads((d / "results.json").read_text()), json.loads((d / "cv_predictions.json").read_text())
        except (OSError, ValueError): raise ValueError(f"{name} is not a finished run with cross-validation reads")

    def run_dir(self, name, promoted, pack=None):
        d = self.runs / name; d.mkdir(parents=True)
        (d / "results.json").write_text(json.dumps({"card": "anc", **({"pack": {"path": pack}} if pack else {})})); (d / "cv_predictions.json").write_text("[]")
        rec = {**P.decide_cells(reads("pulse", 40, 20) if promoted else reads("pulse", 21, 39), reads("pulse", 20, 40), KINDS), "card": "anc", "candidate": name,
               "baseline": "base", "cluster": "page", "approved_by": None}
        (d / "promotion.json").write_text(json.dumps(rec)); return d

    def test_a_passed_gate_is_signed_and_names_the_pack(self):
        d = self.run_dir("cand", True, pack="cardpack/out/anc_v20.cardpack")
        r = P.approve("cand", "ab")
        self.assertEqual((r["approved_by"], r["promoted_by"], r["pack"]), ("ab", "auto", "cardpack/out/anc_v20.cardpack")); self.assertIn("test phone", r["next"])
        self.assertEqual(json.loads((d / "promotion.json").read_text())["approved_by"], "ab"); self.assertIn("Approved by ab", (d / "promotion.md").read_text())

    def test_a_failed_gate_needs_a_reason_and_records_it(self):
        self.run_dir("cand", False)
        with self.assertRaisesRegex(ValueError, "did not pass"): P.approve("cand", "ab")
        r = P.approve("cand", "ab", "field trial needs it; reviewed by the lead")
        self.assertEqual((r["promoted"], r["promoted_by"], r["overridden_by"]), (True, "human", "ab")); self.assertIn("field trial", r["override_reason"])
        self.assertIn("cross-validation only", r["next"])

    def test_a_name_with_spaces_or_a_run_without_a_check_is_refused(self):
        self.run_dir("cand", True)
        with self.assertRaisesRegex(ValueError, "initials"): P.approve("cand", "Full Name")
        (self.runs / "cand" / "promotion.json").unlink()
        with self.assertRaisesRegex(ValueError, "no promotion check"): P.approve("cand", "ab")
        with self.assertRaisesRegex(ValueError, "not a finished run"): P.approve("nope", "ab")

    def test_the_report_has_no_labels_or_reads(self):
        rec = {**P.decide_cells(reads("pulse", 40, 20), reads("pulse", 20, 40), KINDS), "card": "anc", "candidate": "c", "baseline": "b", "cluster": "page"}
        text = P.report(rec)
        self.assertIn("PASS", text); self.assertIn("| pulse | 60 |", text); self.assertNotIn("74", text.replace("| pulse | 60 | 20 | 0 |", "")); self.assertNotIn("98", text)


if __name__ == "__main__":
    unittest.main()
