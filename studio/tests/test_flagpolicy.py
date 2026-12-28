"""Stage D (flagpolicy.py): per-field flag thresholds chosen by reward from outcomes, adopted by a person, used by a pack only when set.
Made-up outcomes, no patient data. Run: python -m unittest discover -s tests"""
import json, os, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import flagpolicy as P


def rows(field, spec, pages=10):
    """spec: [(conf, correct, how many)] spread over `pages` pages."""
    out, i = [], 0
    for conf, ok, n in spec:
        for _ in range(n): out.append({"field": field, "page": f"p-{i % pages:03d}", "conf": conf, "correct": ok}); i += 1
    return out


class Reward(unittest.TestCase):
    def test_the_four_outcomes(self):
        self.assertEqual([P.reward(True, False), P.reward(True, True), P.reward(False, False), P.reward(False, True)], [1.0, -0.2, -5.0, 0.0])
        self.assertEqual(P.table([(0.3, False), (0.3, True), (0.9, False), (0.9, True)], 0.5), {"caught": 1, "needless": 1, "silent": 1, "quiet": 1})

    def test_confident_wrong_reads_push_the_threshold_up(self):
        r = rows("pulse", [(0.95, False, 20), (0.95, True, 20), (0.999, True, 60)])
        got = P.propose_field(r, 0.7)
        self.assertTrue(got["change"]); self.assertEqual(got["proposed"], 0.99); self.assertGreater(got["diff_ci"][0], 0)

    def test_a_reader_that_is_right_when_sure_keeps_or_lowers_it(self):
        r = rows("weight", [(0.4, False, 10), (0.95, True, 90)])
        got = P.propose_field(r, 0.7)
        self.assertEqual(got["at_current"]["silent"], 0); self.assertLessEqual(got["proposed"], 0.7)

    def test_too_few_outcomes_or_a_shaky_gain_changes_nothing(self):
        self.assertFalse(P.propose_field(rows("a", [(0.9, False, 5)]), 0.7)["change"])
        self.assertIn("only 5", P.propose_field(rows("a", [(0.9, False, 5)]), 0.7)["why"])
        noisy = rows("b", [(0.8, False, 1), (0.8, True, 30)], pages=31)          # one wrong read: the gain of flagging it is not reliable
        got = P.propose_field(noisy, 0.7); self.assertFalse(got["change"]); self.assertEqual(got["proposed"], 0.7)

    def test_costs_move_the_answer(self):
        r = rows("pulse", [(0.95, False, 10), (0.95, True, 40), (0.999, True, 50)])
        self.assertEqual(P.best([(x["conf"], x["correct"]) for x in r], silent_cost=5), 0.99)
        self.assertEqual(P.best([(x["conf"], x["correct"]) for x in r], silent_cost=0.5, check_cost=1.0), 0.0)          # checks dear, silent errors cheap: flag nothing


class Adopt(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        p = mock.patch.object(P, "_path", lambda card: Path(self.tmp.name) / card / "flag_policy.json"); p.start(); self.addCleanup(p.stop)
        q = mock.patch.object(P, "current_thresholds", lambda card: {"pulse": 0.7, "weight": 0.7}); q.start(); self.addCleanup(q.stop)
        self.outs = rows("pulse", [(0.95, False, 20), (0.95, True, 20), (0.999, True, 60)]) + rows("weight", [(0.4, False, 10), (0.95, True, 90)])

    def test_a_person_adopts_the_reliable_changes_and_a_pack_uses_them_only_when_set(self):
        prop = P.propose(self.outs, "anc")
        self.assertEqual(prop["changes"], {"pulse": 0.99})
        self.assertLess(prop["per_100_reads"]["proposed"]["silent_errors"], prop["per_100_reads"]["current"]["silent_errors"])
        with self.assertRaisesRegex(ValueError, "initials"): P.adopt("anc", prop, "Full Name")
        rec = P.adopt("anc", prop, "ab"); self.assertEqual((rec["thresholds"], rec["adopted_by"]), ({"pulse": 0.99}, "ab"))
        fields = [{"key": "pulse", "min_confidence": 0.7}, {"key": "weight", "min_confidence": 0.7}]
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CARDSTUDIO_FLAG_POLICY", None)
            self.assertIsNone(P.apply_to_pack("anc", fields)); self.assertEqual(fields[0]["min_confidence"], 0.7)          # default: unchanged
        with mock.patch.dict(os.environ, {"CARDSTUDIO_FLAG_POLICY": "1"}):
            got = P.apply_to_pack("anc", fields)
        self.assertEqual((fields[0]["min_confidence"], fields[1]["min_confidence"], got["adopted_by"]), (0.99, 0.7, "ab"))

    def test_nothing_to_adopt_is_refused(self):
        prop = P.propose(rows("weight", [(0.95, True, 100)]), "anc")
        with self.assertRaisesRegex(ValueError, "nothing to adopt"): P.adopt("anc", prop, "ab")


if __name__ == "__main__":
    unittest.main()
