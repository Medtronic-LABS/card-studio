"""Cross-visit checks (crosscheck.py) and the A4 experiment's generator options (synthgen.lookalike). Made-up reads only.
Run: python -m unittest discover -s tests"""
import random, sys, unittest
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import crosscheck as X, synthgen as G

FIELDS = {"visit_date": {"kind": "date", "range": None}, "weight": {"kind": "number", "range": [30, 120]}, "bp": {"kind": "bp", "range": None}}


class Cross(unittest.TestCase):
    def test_dates_out_of_order_and_impossible_dates_are_flagged(self):
        f = X.flags({("visit_date", "c1"): "12/03/26", ("visit_date", "c2"): "02/03/26", ("visit_date", "c3"): "30/02/26", ("visit_date", "c4"): "20/04/26"}, FIELDS)
        self.assertEqual(set(f), {("visit_date", "c1"), ("visit_date", "c2"), ("visit_date", "c3")})
        self.assertIn("does not exist", f[("visit_date", "c3")]); self.assertIn("earlier than visit c1", f[("visit_date", "c2")])

    def test_columns_are_ordered_by_number_not_text(self):
        reads = {("visit_date", f"c{i}"): f"{i:02d}/01/26" for i in (2, 10, 1)}
        self.assertEqual(X.flags(reads, FIELDS), {})

    def test_a_big_jump_in_a_ranged_number_flags_both_cells_and_bp_is_left_alone(self):
        f = X.flags({("weight", "c1"): "52", ("weight", "c2"): "98", ("weight", "c3"): "99", ("bp", "c1"): "120/70", ("bp", "c2"): "180/110"}, FIELDS)
        self.assertEqual(set(f), {("weight", "c1"), ("weight", "c2")})

    def test_measure_counts_precision_recall_and_silent_errors(self):
        def p(row, col, label, pred, conf=0.9): return {"page": "p-1", "row": row, "col": col, "label": label, "pred": pred, "conf": conf}
        preds = [p("weight", "c1", "52", "52"), p("weight", "c2", "53", "98"), p("weight", "c3", "54", "54"), p("weight", "c4", "55", "57", 0.3)]
        m = X.measure(preds, FIELDS)
        self.assertEqual({k: m[k] for k in ("reads", "wrong", "flagged", "flagged_wrong", "silent_errors", "silent_caught")},
                         {"reads": 4, "wrong": 2, "flagged": 2, "flagged_wrong": 1, "silent_errors": 1, "silent_caught": 1})          # 52 -> 98 is a jump (over 45); 98 -> 54 is not


class Lookalike(unittest.TestCase):
    def test_swaps_keep_label_and_drawn_parts_in_step(self):
        rng = random.Random(3)
        for kind in ("number", "date", "bp"):
            for _ in range(50):
                label, parts = G.value(kind, rng)
                new, new_parts = G.lookalike(label, parts, rng, 0.6)
                self.assertEqual(len(new), len(label))
                self.assertEqual([c for c in new if c.isdigit()], [c for p in new_parts for c in p if c.isdigit()])
                for a, b in zip(label, new):
                    if a != b: self.assertTrue(any(a in g and b in g for g in G.LOOKALIKE), (a, b))

    def test_rate_zero_changes_nothing(self):
        self.assertEqual(G.lookalike("120/70", ("120", "70"), random.Random(1), 0.0), ("120/70", ("120", "70")))


if __name__ == "__main__":
    unittest.main()
