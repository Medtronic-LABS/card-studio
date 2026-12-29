"""Review of card-scan labels (scan_review.py): the evidence kept at import, the priority order, a reviewer's own label.
Drawn cards only (test_import_scans.Base): no patient data. Run: python -m unittest discover -s tests"""
import sys, unittest
from pathlib import Path
from unittest import mock
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "tests"))
import cards, corrections, import_scans as I, labeling, referee, review, scan_review as SR
from test_import_scans import Base, bundle, scan, CARD


def fv(key, disposition, final, model="", votes="", agree=None):
    return {"key": key, "model_value": model, "disposition": disposition, "final_value": final, "vote_values": votes, "votes_agree": agree}


class Evidence(unittest.TestCase):
    def test_priority_groups(self):
        row = {"origin": "unchanged"}; read = lambda t: {"text": t, "confidence": 0.9, "reader": "r v1"}
        e = lambda sig, rd, label="52": SR.evidence(label, row, sig, rd)
        self.assertEqual(e({"votes_agree": "0"}, read("52"))["priority_reason"], "votes disagree")
        self.assertEqual(e({"votes_agree": "1"}, read("57"))["priority_reason"], "reader reads it differently")
        self.assertEqual(e({"votes_agree": "1"}, None)["priority_reason"], "no second opinion")
        self.assertEqual(e(None, read("52"))["priority_reason"], "no second opinion")          # the reader alone is not agreement
        got = e({"votes_agree": "1", "model_value": "52", "vote_values": "52 | 52 | 52"}, read("52"))
        self.assertEqual((got["priority_reason"], got["agreed"], got["votes_agree"], got["origin"]), ("agreed", True, True, "unchanged"))

    def test_the_referee_breaks_ties_and_its_disagreement_comes_before_no_second_opinion(self):
        row = {"origin": "unchanged"}; read = lambda t: {"text": t, "confidence": 0.9, "reader": "r v1"}
        ref = lambda agrees: {"text": "52", "confidence": 0.9, "glyphs": 2, "agrees": agrees}
        e = lambda sig, rd, rf: SR.evidence("52", row, sig, rd, rf)
        self.assertEqual(e({"votes_agree": "1"}, None, ref(True))["priority_reason"], "agreed")                  # votes and referee, no reader
        self.assertEqual(e({"votes_agree": "1"}, read("52"), ref(False))["priority_reason"], "referee reads it differently")
        self.assertFalse(e({"votes_agree": "1"}, read("52"), ref(False))["agreed"])
        self.assertEqual(e({"votes_agree": "1"}, None, ref(None))["priority_reason"], "no second opinion")        # an unsure referee is no opinion
        self.assertEqual(e({"votes_agree": "1"}, read("57"), ref(True))["priority_reason"], "reader reads it differently")
        self.assertFalse(e({"votes_agree": "1"}, read("57"), ref(True))["agreed"])                                # one reader against is not agreement
        self.assertEqual(e(None, None, ref(True))["priority_reason"], "no second opinion")                         # the referee alone is not agreement
        got = e({"votes_agree": "1"}, None, ref(True)); self.assertEqual((got["referee_text"], got["referee_agrees"]), ("52", True))

    def test_votes_agree_is_read_from_a_number_a_boolean_or_text(self):
        self.assertEqual([SR._agree(v) for v in (1, 0, True, False, "1", "0", "true", None, "", "maybe")], ["1", "0", "1", "0", "1", "0", "1", "", "", ""])


class Queue(Base):
    def setUp(self):
        super().setUp()
        p = mock.patch.object(referee, "available", lambda: False); p.start(); self.addCleanup(p.stop)          # never the referee weights of this machine

    def imp(self):
        fields = [fv("weight_kg", "unchanged", "52", "52", "52 | 52 | 52", 1), fv("bp", "unchanged", "120/70", "120/70", "120/70 | 120/90 | 120/70", 0)]
        I.import_bundle(bundle([scan(fields=fields)], {"photos/scan-0001.jpg": self.photo()}))
        return self.rows()["bp"]["page"]

    def test_the_import_keeps_the_model_value_and_votes_beside_the_labels(self):
        page = self.imp(); sig = SR.signals()
        self.assertEqual(sig[(page, "bp", "c2")], {"page": page, "row": "bp", "col": "c2", "model_value": "120/70", "vote_values": "120/70 | 120/90 | 120/70", "votes_agree": "0"})
        self.assertEqual(sig[(page, "weight_kg", "c2")]["votes_agree"], "1")
        self.assertEqual(set(sig), {(page, "bp", "c2"), (page, "weight_kg", "c2")})               # only the fields the scan names

    def test_the_queue_carries_the_evidence_and_puts_disagreeing_votes_first(self):
        page = self.imp()
        cells = review.queue(CARD, source="scan", order="priority")
        self.assertEqual([c["field"] for c in cells], ["bp", "weight_kg"])
        bp = cells[0]
        self.assertEqual((bp["source"], bp["origin"], bp["vote_values"], bp["votes_agree"], bp["priority_reason"], bp["reader_text"], bp["status"]),
                         ("scan", "unchanged", "120/70 | 120/90 | 120/70", False, "votes disagree", None, "pending"))
        self.assertEqual(cells[1]["priority_reason"], "no second opinion")                        # the card has no reader of its own yet
        self.assertEqual({c["source"] for c in review.queue(CARD)}, {"scan"})                    # the plain queue lists them too
        with self.assertRaisesRegex(ValueError, "order"): review.queue(CARD, order="random")
        with self.assertRaisesRegex(ValueError, "source"): review.queue(CARD, source="phone")

    def test_the_referee_reads_number_cells_once_and_its_verdict_reaches_the_queue(self):
        page = self.imp(); seen = []
        def fake_read(gray): seen.append(gray.shape); return {"text": "57", "confidence": 0.95, "glyphs": 2}
        with mock.patch.object(referee, "available", lambda: True), mock.patch.object(referee, "read", fake_read), \
             mock.patch.object(referee, "weights_path", lambda: Path(__file__)):
            cells = {c["field"]: c for c in review.queue(CARD, source="scan", order="priority")}
            self.assertEqual((cells["weight_kg"]["referee_text"], cells["weight_kg"]["referee_agrees"], cells["weight_kg"]["priority_reason"]),
                             ("57", False, "referee reads it differently"))
            self.assertIsNone(cells["bp"]["referee_agrees"])                                           # 5 digits in the label, 2 read: unsure
            n = len(seen); review.queue(CARD, source="scan"); self.assertEqual(len(seen), n)          # cached per weights file
            self.assertIn((page, "weight_kg", "c2"), SR._load(SR._ref_path()))
        SR.drop_pages({page}); self.assertEqual(SR._load(SR._ref_path()), {})

    def test_agreed_cells_need_agreeing_votes_and_a_second_reader(self):
        page = self.imp()
        self.assertEqual(SR.agreed_cells(CARD), set())                                                 # votes agree on weight, but nothing else read it
        SR._store(SR._ref_path(), SR.REF_COLS, [{"page": page, "row": "weight_kg", "col": "c2", "text": "52", "confidence": 0.9, "glyphs": 2, "weights": "w"},
                                                {"page": page, "row": "bp", "col": "c2", "text": "12070", "confidence": 0.9, "glyphs": 5, "weights": "w"}])
        self.assertEqual(SR.agreed_cells(CARD), {(page, "weight_kg", "c2")})                          # bp: the votes disagree

    def test_a_reviewer_corrects_a_label_and_it_is_approved_and_trains(self):
        page = self.imp()
        out = SR.relabel(CARD, page, "bp", "c2", "120/90", reviewer="r1")
        self.assertEqual((out["label"], out["was"]), ("120/90", "120/70"))
        row = self.rows()["bp"]; self.assertEqual((row["label"], row["origin"], row["source"]), ("120/90", "reviewed", "scan-bundle"))
        rv = review.read(CARD)[(page, "bp", "c2")]
        self.assertEqual((rv["status"], rv["reviewer"], rv["reason"]), ("approved", "r1", "corrected by the reviewer (was 120/70)"))
        self.assertEqual([(r["row"], r["label"]) for r in cards.labels(CARD)[0]], [("bp", "120/90")])
        self.assertEqual(SR.relabel(CARD, page, "weight_kg", "c2", "52", reviewer="r1")["was"], "52")
        self.assertEqual(review.read(CARD)[(page, "weight_kg", "c2")]["reason"], "confirmed by the reviewer")

    def test_a_label_the_field_cannot_hold_an_empty_one_or_an_unknown_cell_is_refused(self):
        page = self.imp()
        with self.assertRaises(ValueError): SR.relabel(CARD, page, "bp", "c2", "abc")
        with self.assertRaisesRegex(ValueError, "empty"): SR.relabel(CARD, page, "bp", "c2", "  ")
        with self.assertRaises(KeyError): SR.relabel(CARD, page, "bp", "c9", "120/90")
        self.assertEqual(self.rows()["bp"]["label"], "120/70")

    def test_importing_the_bundle_again_leaves_a_reviewers_label_alone(self):
        page = self.imp(); SR.relabel(CARD, page, "bp", "c2", "120/90", reviewer="r1")
        fields = [fv("weight_kg", "unchanged", "52", "52", "52 | 52 | 52", 1), fv("bp", "unchanged", "120/70", "120/70", "120/70 | 120/90 | 120/70", 0)]
        rep = I.import_bundle(bundle([scan(fields=fields)], {"photos/scan-0001.jpg": self.photo()}))
        self.assertEqual(rep["kept_reviewed"], 1)
        self.assertEqual((self.rows()["bp"]["label"], review.read(CARD)[(page, "bp", "c2")]["status"]), ("120/90", "approved"))

    def test_an_imported_cells_crop_is_served(self):
        page = self.imp()
        p = labeling.crop_path(CARD, "bp", "c2", page)
        self.assertTrue(p.exists()); self.assertEqual(p.parent.parent.parent, corrections.IMPORTS / "crops")
        with self.assertRaises(KeyError): labeling.crop_path(CARD, "bp", "c9", page)


if __name__ == "__main__":
    unittest.main()
