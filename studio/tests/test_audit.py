"""The audit of unchanged card-scan labels (audit.py): a stratified sample, its own review list, and the report.
Drawn cards only (test_import_scans.Base): no patient data. Run: python -m unittest discover -s tests"""
import sys, unittest
from pathlib import Path
from unittest import mock
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "tests"))
import audit, import_scans as I, referee, review, scan_review as SR
from test_import_scans import Base, bundle, scan, f, CARD


class Audit(Base):
    def setUp(self):
        super().setUp()
        p = mock.patch.object(referee, "available", lambda: False); p.start(); self.addCleanup(p.stop)

    def imp(self, n=6):
        """n scans; weight left unchanged, bp unchanged, pulse corrected (corrected labels are never audited)."""
        scans = [scan(f"scan-{i:04d}", fields=[f("weight_kg", "unchanged", str(50 + i)), f("bp", "unchanged", "120/70"), f("pulse", "corrected", "74")]) for i in range(n)]
        I.import_bundle(bundle(scans, {f"photos/scan-{i:04d}.jpg": self.photo(i) for i in range(n)}))
        review.sync(CARD)
        return sorted({k[0] for k in SR.scan_rows(CARD)})

    def test_the_sample_takes_each_stratum_in_turn_and_only_unchanged_labels(self):
        pages = self.imp()
        with mock.patch.object(SR, "agreed_cells", lambda card: {(p, "weight_kg", "c2") for p in pages[:2]}):
            rec = audit.draw(CARD, n=5, seed=3)
        strata = [c[3] for c in rec["cells"]]
        self.assertEqual(rec["n"], 5); self.assertNotIn("pulse", {c[1] for c in rec["cells"]})
        self.assertEqual(set(strata), {"bp|not agreed", "weight_kg|agreed", "weight_kg|not agreed"})       # every stratum is in a sample of 5
        with self.assertRaisesRegex(ValueError, "already"): audit.draw(CARD, n=5)
        with mock.patch.object(SR, "agreed_cells", lambda card: {(p, "weight_kg", "c2") for p in pages[:2]}):
            self.assertEqual(audit.draw(CARD, n=5, seed=3, replace=True)["cells"], rec["cells"])            # the same seed draws the same sample

    def test_the_review_list_shows_only_the_sample_and_its_stratum(self):
        self.imp(); rec = audit.draw(CARD, n=4, seed=1)
        got = review.queue(CARD, source="audit", show="all")
        self.assertEqual({(c["page"], c["field"], c["col"]) for c in got}, {tuple(c[:3]) for c in rec["cells"]})
        self.assertTrue(all(c["audit_stratum"].endswith("agreed") for c in got))

    def test_the_report_counts_what_reviewers_did_and_decides_on_agreed_labels(self):
        pages = self.imp(6)
        agreed = {(p, "weight_kg", "c2") for p in pages}
        with mock.patch.object(SR, "agreed_cells", lambda card: agreed):
            rec = audit.draw(CARD, n=12, seed=1)
        self.assertEqual(audit.report(CARD)["decided"], 0); self.assertIn("no agreed cell", audit.report(CARD)["why"])
        weight = [c for c in rec["cells"] if c[1] == "weight_kg"]; bp = [c for c in rec["cells"] if c[1] == "bp"]
        for c in weight[:5]: review.set_status(CARD, c[0], c[1], c[2], "approved", reviewer="r1")
        SR.relabel(CARD, weight[5][0], "weight_kg", "c2", "99", reviewer="r1")
        review.set_status(CARD, bp[0][0], "bp", "c2", "rejected", reviewer="r1")
        rep = audit.report(CARD)
        self.assertEqual({k: rep["by_agreement"]["agreed"][k] for k in ("cells", "decided", "kept", "changed")}, {"cells": 6, "decided": 6, "kept": 5, "changed": 1})
        self.assertEqual({k: rep["by_field"]["bp"][k] for k in ("decided", "rejected", "kept_share")}, {"decided": 1, "rejected": 1, "kept_share": 0.0})
        self.assertFalse(rep["agreed_may_train"]); self.assertIn("under 0.90", rep["why"])                 # 5 of 6 is far too few to trust

    def test_the_rule_needs_a_high_lower_bound(self):
        self.assertGreaterEqual(audit.wilson(37, 37)[0], audit.AGREED_MIN)          # at least about 37 decided agreed cells, all kept
        self.assertLess(audit.wilson(30, 30)[0], audit.AGREED_MIN)
        self.assertLess(audit.wilson(90, 100)[0], audit.AGREED_MIN)                 # 1 in 10 changed is too many
        self.assertEqual(audit.outcome(None), "open")
        self.assertEqual(audit.outcome({"status": "approved", "reason": "corrected by the reviewer (was 5)"}), "changed")

    def test_a_card_name_cannot_leave_the_imports_folder(self):
        for bad in ("../x", "a/b", "", "x" * 41, None, "no-such-card"):
            with self.assertRaisesRegex(ValueError, "bad card name"): audit._path(bad)
            self.assertEqual(audit.cells(bad), {})

    def test_nothing_to_audit_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no card-scan label"): audit.draw(CARD)
        with self.assertRaisesRegex(ValueError, "draw one first"): audit.report(CARD)


if __name__ == "__main__":
    unittest.main()
