"""Gold pages: chosen by a stated rule, reserved once, and invisible to everything that trains."""
import sys, tempfile, unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "cardpack")); sys.path.insert(0, str(HERE.parent / "work_phaseA"))
import cards, gold

FIELDS = [{"key": "weight", "kind": "number", "range": [30, 120], "layout": "single"}, {"key": "bp", "kind": "bp", "range": None, "layout": "single"},
          {"key": "tt", "kind": "mark", "range": None, "layout": "single"}]


class CardFixture:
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


class Freeze(CardFixture, unittest.TestCase):
    def test_the_pages_with_almost_no_labels_are_frozen_and_leave_training(self):
        self.assertEqual(gold.candidates("c1"), [f"p-{i:03d}" for i in range(20, 30)])
        self.assertEqual(gold.status("c1"), {"frozen": False, "pages": 0, "cells": 0, "by_field": {}, "tasks": 0})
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


class Reading(CardFixture, unittest.TestCase):
    def setUp(self):
        super().setUp(); gold.freeze("c1")

    def test_a_reader_is_shown_a_cell_and_nothing_else(self):
        n = gold.next_cells("c1", "ab", limit=3)
        self.assertEqual((n["done"], n["total"], len(n["cells"])), (0, 20, 3))
        self.assertEqual(set(n["cells"][0]), {"page", "field", "col", "kind"})             # no label, no model read, no other reader's answer
        self.assertEqual([c["field"] for c in gold.next_cells("c1", "ab", limit=20)["cells"]][:10], ["bp"] * 10)      # field by field

    def test_reads_are_kept_per_reader_and_gold_is_what_two_agree_on(self):
        a = gold.save_read("c1", "ab", "p-020", "weight", "c1", "৫২")                      # Bangla digits are stored as 0-9
        self.assertEqual((a["text"], a["done"], a["total"]), ("52", 1, 20))
        self.assertEqual(gold.labels("c1"), {})                                              # one reader is not gold
        gold.save_read("c1", "cd", "p-020", "weight", "c1", "52")
        self.assertEqual(gold.labels("c1"), {("p-020", "weight", "c1"): "52"})
        gold.save_read("c1", "ab", "p-021", "weight", "c1", "60"); gold.save_read("c1", "cd", "p-021", "weight", "c1", "66")
        self.assertEqual(gold.disputed("c1"), [("p-021", "weight", "c1")]); self.assertNotIn(("p-021", "weight", "c1"), gold.labels("c1"))
        third = gold.next_cells("c1", "ef", only_disputed=True); self.assertEqual((third["total"], third["cells"][0]["page"]), (1, "p-021"))
        gold.save_read("c1", "ef", "p-021", "weight", "c1", "66")
        self.assertEqual(gold.labels("c1")[("p-021", "weight", "c1")], "66"); self.assertEqual(gold.disputed("c1"), [])
        gold.save_read("c1", "ab", "p-021", "weight", "c1", "66")                           # a reader's later answer replaces the earlier one
        self.assertEqual(len(gold.reads("c1")[("p-021", "weight", "c1")]), 3)

    def test_empty_and_unreadable_cells(self):
        for who in ("ab", "cd"):
            gold.save_read("c1", who, "p-022", "weight", "c1", "", "empty"); gold.save_read("c1", who, "p-023", "weight", "c1", "", "unreadable")
        lab = gold.labels("c1"); self.assertEqual(lab.get(("p-022", "weight", "c1")), ""); self.assertNotIn(("p-023", "weight", "c1"), lab)
        self.assertEqual(gold.report("c1")["unreadable"], 1)

    def test_what_cannot_be_saved(self):
        for args, why in ((("x", "p-020", "weight", "c1", "52"), "initials"), (("ab", "p-000", "weight", "c1", "52"), "not a gold cell"),
                          (("ab", "p-020", "tt", "c1", "y"), "not a gold cell"), (("ab", "p-020", "weight", "c1", "5x"), "cannot hold"),
                          (("ab", "p-020", "weight", "c1", ""), "type what the cell says"), (("ab", "p-020", "weight", "c1", "52", "empty"), "has no value"),
                          (("ab", "p-020", "weight", "c1", "52", "maybe"), "note is")):
            with self.assertRaisesRegex(ValueError, why): gold.save_read("c1", *args)
        self.assertEqual(gold.reads("c1"), {})

    def test_the_report_counts_agreement_and_kappa(self):
        vals = {"p-020": ("52", "52"), "p-021": ("60", "60"), "p-022": ("60", "66"), "p-023": ("52", "52")}
        for page, (a, b) in vals.items():
            gold.save_read("c1", "ab", page, "weight", "c1", a); gold.save_read("c1", "cd", page, "weight", "c1", b)
        gold.save_read("c1", "ab", "p-024", "weight", "c1", "70")
        r = gold.report("c1")
        self.assertEqual((r["cells"], r["read_twice"], r["agree"], r["agreement"], r["disputed"], r["gold"], r["read_once"]), (20, 4, 3, 0.75, 1, 3, 1))
        self.assertEqual(r["readers"], {"AB": 5, "CD": 4}); self.assertTrue(0.5 < r["kappa"] < 0.75)
        self.assertEqual(r["by_field"]["weight"], {"cells": 10, "read_twice": 4, "agree": 3, "gold": 3})
        self.assertEqual(gold._kappa([("a", "a"), ("b", "b")]), 1.0); self.assertEqual(gold._kappa([("a", "b"), ("b", "a")]), -1.0)


class Verdict(unittest.TestCase):
    def cells(self, n_pages=35, per_page=5, silent=0, flagged=0, wrong=0):
        out = [{"page": f"p{i}", "exact": True, "silent_wrong": False, "flagged": False, "wrong_fill": False} for i in range(n_pages) for _ in range(per_page)]
        for r in out[:silent]: r.update(exact=False, silent_wrong=True, wrong_fill=True)
        for r in out[silent:silent + wrong]: r.update(exact=False, wrong_fill=True, flagged=True)
        for r in out[-flagged:] if flagged else []: r["flagged"] = True
        return out

    def test_a_field_returns_only_with_enough_gold_and_few_silent_errors(self):
        self.assertIn("too little gold", gold.verdict("pulse", self.cells(n_pages=10))["why"])
        ok = gold.verdict("pulse", self.cells()); self.assertTrue(ok["may_read"]); self.assertEqual(ok["silent_upper"], 0.0)
        bad = gold.verdict("pulse", self.cells(silent=20)); self.assertFalse(bad["may_read"]); self.assertGreater(bad["silent_upper"], 5.0)
        self.assertFalse(gold.verdict("hemoglobin", self.cells(silent=4))["may_read"])           # the tighter limit for a clinical value
        self.assertIn("checks per 100", gold.verdict("pulse", self.cells(flagged=80))["why"])

    def test_bp_and_dates_are_judged_on_what_they_prefill(self):
        self.assertTrue(gold.verdict("bp", self.cells(wrong=10))["may_read"])                   # 5.7 wrong per 100, all flagged
        v = gold.verdict("bp", self.cells(wrong=60)); self.assertFalse(v["may_read"]); self.assertIn("always flagged", v["why"])


class Http(CardFixture, unittest.TestCase):
    def setUp(self):
        import http.client, threading, server
        super().setUp(); gold.freeze("c1"); self.http = http.client
        self.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.H); self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close); self.addCleanup(self.httpd.shutdown)

    def call(self, method, path, body=None):
        import json
        c = self.http.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request(method, path, body=json.dumps(body).encode() if body is not None else b"", headers={"X-Card-Studio": "1"}); r = c.getresponse(); data = r.read(); c.close()
        return r.status, json.loads(data)

    def test_the_blind_reading_routes(self):
        st, o = self.call("GET", "/api/card/c1/gold"); self.assertEqual((st, o["frozen"], o["tasks"], o["report"]["gold"]), (200, True, 20, 0))
        st, n = self.call("GET", "/api/card/c1/gold/next?reader=ab"); self.assertEqual((st, n["total"]), (200, 20))
        cell = n["cells"][0]; self.assertEqual(set(cell), {"page", "field", "col", "kind"})              # nothing a reader could copy from
        body = {"reader": "ab", "page": cell["page"], "field": cell["field"], "col": cell["col"], "text": "120/80", "note": ""}
        st, r = self.call("POST", "/api/card/c1/gold/read", body); self.assertEqual((st, r["text"], r["done"]), (200, "120/80", 1))
        for bad in ({**body, "reader": "a b"}, {**body, "page": "p-000"}, {**body, "text": "12x"}, {**body, "note": "empty"}):
            self.assertEqual(self.call("POST", "/api/card/c1/gold/read", bad)[0], 400)
        self.assertEqual(self.call("GET", "/api/card/c1/gold/next")[0], 400)                              # no reader named
        self.assertEqual(self.call("GET", "/api/card/nope/gold")[0], 400)
        st, n = self.call("GET", "/api/card/c1/gold/next?reader=ab&disputed=1"); self.assertEqual((st, n["total"], n["cells"]), (200, 0, []))


if __name__ == "__main__":
    unittest.main()
