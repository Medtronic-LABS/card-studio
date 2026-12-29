"""Page-level card-scan bundles (import_scans.py): cut the visit's cells, labels and statuses from dispositions, skips, safety.
Drawn cards only (test_scans.draw_card): no patient data, no real photos. Run: python -m unittest discover -s tests"""
import contextlib, http.client, io, json, sys, tempfile, threading, unittest, zipfile
from unittest import mock
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "tests"))
import cards, corrections, gridconv, import_scans as I, review, scans, server
from test_scans import draw_card, fill, COLS

CARD = "ncd_brac"
KEYS = ["visit_date", "weight_kg", "bp", "eye_exam", "note"]          # the drawn card's five rows, renamed to real field keys
SKIPPED_NONE = {"misaligned": 0, "invalid_label": 0, "unmatched": 0, "unknown_card": 0}
KINDS = {"visit_date": "date", "weight_kg": "number", "bp": "bp", "eye_exam": "mark", "note": "text"}


def bundle(scans_, photos, extra=None):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("scans.jsonl", "\n".join(json.dumps(s) for s in scans_))
        for n, b in photos.items(): z.writestr(n, b)
        for n, b in (extra or {}).items(): z.writestr(n, b)
    return buf.getvalue()


def scan(sid="scan-0001", visit=2, matched=True, fields=None, writer="W07", ext="jpg"):
    return {"scan_id": sid, "card": CARD, "visit_number": visit, "photo": f"photos/{sid}.{ext}", "captured_on": "2026-01-02", "writer": writer,
            "card_recognised": True, "matched": matched, "fields": fields if fields is not None else [], "raw": {"ignored": True}}


def f(key, disposition, final="", model=""):
    return {"key": key, "model_value": model, "disposition": disposition, "final_value": final}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); t = Path(self.tmp.name)
        self.old = (cards.TEMPLATES, cards.CARDS, cards.PACKS, corrections.IMPORTS)
        cards.TEMPLATES, cards.CARDS, cards.PACKS, corrections.IMPORTS = t / "templates", t / "cards", t / "out", t / "imports"
        scans._targets.clear()
        img, layout = draw_card(3)
        for fl in layout["fields"]:
            if fl["name"].startswith("f3_"): fl["name"] = KEYS[int(fl["name"][3:])]
        d = cards.TEMPLATES / CARD / "v1"; d.mkdir(parents=True)
        cv2.imwrite(str(d / "template.png"), img); (d / "layout.json").write_text(json.dumps(layout))
        g, _ = gridconv.layout_to_grid(layout, label_cols=1, data_cols=COLS); (d / "grid.json").write_text(json.dumps(g))
        (cards.CARDS / CARD).mkdir(parents=True)
        (cards.CARDS / CARD / "fields.json").write_text(json.dumps({"fields": {k: {"kind": v} for k, v in KINDS.items() if v != "text"}}))
        self.card = (img, layout)

    def tearDown(self):
        cards.TEMPLATES, cards.CARDS, cards.PACKS, corrections.IMPORTS = self.old; scans._targets.clear(); self.tmp.cleanup()

    def photo(self, seed=0, ext=".jpg"):
        return cv2.imencode(ext, fill(*self.card, [(1, 1), (2, 1)], cv2.ROTATE_90_CLOCKWISE, seed))[1].tobytes()

    def rows(self):
        return {r["row"]: r for r in corrections.read_imported()}


class Import(Base):
    def test_happy_path_writes_the_visit_cells_with_pack_col_writer_and_labels(self):
        fields = [f("weight_kg", "unchanged", "52"), f("bp", "corrected", "120/70", "120/79"), f("eye_exam", "corrected_no_value"), f("visit_date", "not_in_telemetry")]
        rep = I.import_bundle(bundle([scan(fields=fields)], {"photos/scan-0001.jpg": self.photo()}))
        self.assertEqual({k: rep[k] for k in ("scans", "matched", "cells_written", "queued_first", "skipped")},
                         {"scans": 1, "matched": 1, "cells_written": 5, "queued_first": 1, "skipped": SKIPPED_NONE}, rep)
        rows = self.rows(); self.assertEqual(set(rows), set(KEYS))
        for r in rows.values():
            self.assertEqual((r["col"], r["pack"], r["pack_version"], r["source"], r["created"]), ("c2", CARD, "1", "scan-bundle", "2026-01-02"))
            crop = cv2.imread(str(corrections.IMPORTS / r["crop"]), cv2.IMREAD_GRAYSCALE); self.assertIsNotNone(crop); self.assertGreater(crop.size, 400)
        self.assertEqual({k: (r["label"], r["status"]) for k, r in rows.items()},
                         {"weight_kg": ("52", "pending"), "bp": ("120/70", "pending"), "eye_exam": ("", "queued"), "visit_date": ("", "unlabelled"), "note": ("", "unlabelled")})
        self.assertEqual({k: r["origin"] for k, r in rows.items()}, {"weight_kg": "unchanged", "bp": "corrected", "eye_exam": "", "visit_date": "", "note": ""})
        self.assertEqual(len({r["page"] for r in rows.values()}), 1)
        self.assertEqual(cards.writers(CARD), {rows["bp"]["page"]: "W07"})

    def test_the_cut_is_the_scans_py_cut_of_the_same_photo(self):
        ph = self.photo(seed=4)
        I.import_bundle(bundle([scan()], {"photos/scan-0001.jpg": ph}))
        res = scans.add(CARD, ph, "same.jpg")[0]
        mine = cv2.imread(str(corrections.IMPORTS / self.rows()["weight_kg"]["crop"]), cv2.IMREAD_GRAYSCALE)
        theirs = cv2.imread(str(cards.crops_dir(CARD) / "weight_kg" / "c2" / f"{res['page']}.png"), cv2.IMREAD_GRAYSCALE)
        self.assertTrue(np.array_equal(mine, theirs))

    def test_queue_lists_corrected_no_value_first(self):
        I.import_bundle(bundle([scan(fields=[f("visit_date", "not_in_telemetry"), f("note", "corrected_no_value"), f("bp", "corrected", "")])], {"photos/scan-0001.jpg": self.photo()}))
        q = corrections.label_queue()
        self.assertEqual([(c["field"], c["status"]) for c in q][:2], [("bp", "queued"), ("note", "queued")])
        self.assertEqual({c["status"] for c in q[2:]}, {"unlabelled"})
        self.assertNotIn("weight_kg", [c["field"] for c in q if c["status"] == "queued"])

    def two_labels(self):
        I.import_bundle(bundle([scan(fields=[f("weight_kg", "unchanged", "52"), f("bp", "corrected", "120/70")])], {"photos/scan-0001.jpg": self.photo()}))
        return self.rows()["bp"]["page"]

    def test_no_scan_label_trains_or_scores_until_a_reviewer_approves_it(self):
        page = self.two_labels(); review.sync(CARD)
        self.assertEqual(cards.labels(CARD)[0], [])                                                  # the default: neither the unchanged nor the corrected value
        self.assertEqual(cards.labels(CARD, min_status="approved")[0], [])
        self.assertEqual({r["row"] for r in cards.labels(CARD, scan_labels="all")[0]}, {"weight_kg", "bp"})
        self.assertEqual(cards.unreviewed_scan_cells(CARD), {(page, "weight_kg", "c2"), (page, "bp", "c2")})
        review.set_status(CARD, page, "bp", "c2", "approved", reviewer="r1")
        self.assertEqual({r["row"] for r in cards.labels(CARD)[0]}, {"bp"})
        self.assertEqual({r["row"] for r in cards.labels(CARD, min_status="approved")[0]}, {"bp"})
        self.assertEqual(cards.unreviewed_scan_cells(CARD), {(page, "weight_kg", "c2")})

    def test_the_trainer_merges_only_approved_scan_labels_and_lists_the_rest_as_unscored(self):
        import trainer
        page = self.two_labels(); review.sync(CARD); out = Path(self.tmp.name) / "merged.csv"
        self.assertEqual(trainer.merge_labels(out, CARD, {}), []); self.assertEqual(trainer.merge_labels.unscored, set())
        rows = trainer.merge_labels(out, CARD, {}, "all")
        self.assertEqual({r["row"] for r in rows}, {"weight_kg", "bp"})
        self.assertEqual(trainer.merge_labels.unscored, {(page, "weight_kg", "c2"), (page, "bp", "c2")})
        review.set_status(CARD, page, "bp", "c2", "approved", reviewer="r1")
        self.assertEqual({r["row"] for r in trainer.merge_labels(out, CARD, {})}, {"bp"})
        trainer.merge_labels(out, CARD, {}, "all"); self.assertEqual(trainer.merge_labels.unscored, {(page, "weight_kg", "c2")})

    def test_scan_labels_are_left_out_before_the_card_has_a_review_file(self):
        self.two_labels()
        self.assertFalse(review.exists(CARD)); self.assertEqual(cards.labels(CARD)[0], [])

    def test_an_unknown_scan_labels_value_is_refused(self):
        with self.assertRaisesRegex(ValueError, "scan_labels"): cards.labels(CARD, scan_labels="unchecked")

    def test_agreed_scan_labels_train_unscored_and_disagreeing_ones_stay_out(self):
        import scan_review, trainer
        from unittest import mock
        page = self.two_labels(); review.sync(CARD); out = Path(self.tmp.name) / "merged.csv"
        with mock.patch.object(scan_review, "agreed_cells", lambda card: {(page, "weight_kg", "c2")}):
            self.assertEqual({r["row"] for r in cards.labels(CARD, scan_labels="agreed")[0]}, {"weight_kg"})
            rows = trainer.merge_labels(out, CARD, {}, "agreed")
            self.assertEqual(({r["row"] for r in rows}, trainer.merge_labels.unscored), ({"weight_kg"}, {(page, "weight_kg", "c2")}))
            review.set_status(CARD, page, "bp", "c2", "approved", reviewer="r1")
            self.assertEqual({r["row"] for r in cards.labels(CARD, scan_labels="agreed")[0]}, {"weight_kg", "bp"})     # approved always counts
            trainer.merge_labels(out, CARD, {}, "agreed"); self.assertEqual(trainer.merge_labels.unscored, {(page, "weight_kg", "c2")})

    def test_review_rows_say_what_the_app_reported_and_none_is_approved(self):
        page = self.two_labels(); review.sync(CARD); rv = review.read(CARD)
        self.assertEqual({k[1]: (v["status"], v["reason"]) for k, v in rv.items()},
                         {"weight_kg": ("pending", "imported: unchanged in the app"), "bp": ("pending", "imported: corrected in the app")})

    def test_migrate_leaves_both_imported_labels_pending(self):
        self.two_labels()
        self.assertEqual(review.migrate(CARD), {"approved": 0, "pending": 2})

    def test_a_scan_row_an_older_import_wrote_as_approved_counts_as_a_pending_correction(self):
        page = self.two_labels()
        csvp, _ = corrections._paths(); text = csvp.read_text().splitlines()
        head = text[0].split(","); si, oi = head.index("status"), head.index("origin")
        out = [text[0]]
        for line in text[1:]:
            c = line.split(",")
            if c[1] == "bp": c[si], c[oi] = "approved", ""
            out.append(",".join(c))
        csvp.write_text("\n".join(out) + "\n")
        review.sync(CARD)
        self.assertEqual(review.read(CARD)[(page, "bp", "c2")]["status"], "pending")
        self.assertEqual(review.read(CARD)[(page, "bp", "c2")]["reason"], "imported: corrected in the app")
        self.assertEqual(cards.labels(CARD)[0], [])

    def test_a_corrected_value_the_card_cannot_hold_is_still_a_pending_label_and_an_empty_one_is_queued(self):
        I.import_bundle(bundle([scan(fields=[f("bp", "corrected", ""), f("weight_kg", "unchanged", "")])], {"photos/scan-0001.jpg": self.photo()}))
        rows = self.rows()
        self.assertEqual((rows["bp"]["status"], rows["bp"]["origin"]), ("queued", ""))
        self.assertEqual((rows["weight_kg"]["status"], rows["weight_kg"]["origin"]), ("blank", ""))

    def test_unmatched_scans_are_skipped_and_counted(self):
        rep = I.import_bundle(bundle([scan(), scan("scan-0002", matched=False, fields=[f("weight_kg", "unchanged", "60")])],
                                     {"photos/scan-0001.jpg": self.photo(), "photos/scan-0002.jpg": self.photo(seed=2)}))
        self.assertEqual((rep["scans"], rep["matched"], rep["skipped"]["unmatched"], rep["cells_written"]), (2, 1, 1, 5))
        self.assertEqual(len({r["page"] for r in corrections.read_imported()}), 1)

    def test_bangla_digits_are_stored_as_latin(self):
        I.import_bundle(bundle([scan(fields=[f("weight_kg", "unchanged", "৫২"), f("visit_date", "corrected", "২০/৯/২৫")])], {"photos/scan-0001.jpg": self.photo()}))
        self.assertEqual((self.rows()["weight_kg"]["label"], self.rows()["visit_date"]["label"]), ("52", "20/9/25"))

    def test_invalid_labels_are_rejected_and_counted(self):
        fields = [f("weight_kg", "unchanged", "5a2"), f("note", "corrected", "y" * 41), f("bp", "unchanged", "120/70"), f("no_such_field", "unchanged", "1"),
                  f("eye_exam", "maybe", "y")]
        rep = I.import_bundle(bundle([scan(fields=fields)], {"photos/scan-0001.jpg": self.photo()}))
        self.assertEqual(rep["skipped"]["invalid_label"], 4, rep["rejected"])
        self.assertEqual(rep["cells_written"], 2)       # bp and visit_date; weight, note and eye_exam are refused
        self.assertEqual(set(self.rows()), {"bp", "visit_date"})

    def test_a_misaligned_photo_is_skipped_and_counted(self):
        noise = cv2.imencode(".png", np.random.default_rng(0).integers(0, 255, (600, 800), dtype=np.uint8))[1].tobytes()
        rep = I.import_bundle(bundle([scan(ext="png"), scan("scan-0002")], {"photos/scan-0001.png": noise, "photos/scan-0002.jpg": self.photo()}))
        self.assertEqual((rep["skipped"]["misaligned"], rep["cells_written"]), (1, 5))
        self.assertTrue(any(r["scan_id"] == "scan-0001" and r["reason"].startswith("misaligned") for r in rep["rejected"]))

    def test_unknown_card_and_bad_records(self):
        recs = [dict(scan(), card="no_such_card"), dict(scan("scan-0002"), visit_number=0), dict(scan("scan-0003"), writer="A Person Name"),
                dict(scan("scan-0004"), visit_number=9), scan("scan-0005")]
        rep = I.import_bundle(bundle(recs, {f"photos/scan-000{i}.jpg": self.photo() for i in (1, 2, 3, 4)}))
        self.assertEqual((rep["matched"], rep["skipped"]["unknown_card"], rep["skipped"]["misaligned"], rep["cells_written"], len(rep["rejected"])), (3, 1, 0, 0, 5), rep["rejected"])

    def test_an_unknown_card_is_counted_apart_and_looked_up_once(self):
        recs = [dict(scan(), card="no_such_card"), dict(scan("scan-0002"), card="no_such_card"), scan("scan-0003")]
        with mock.patch.object(I, "Card", wraps=I.Card) as made:
            rep = I.import_bundle(bundle(recs, {f"photos/scan-000{i}.jpg": self.photo() for i in (1, 2, 3)}))
        self.assertEqual((rep["skipped"]["unknown_card"], rep["skipped"]["misaligned"], rep["cells_written"]), (2, 0, 5), rep["rejected"])
        self.assertEqual(sorted(c.args[0] for c in made.call_args_list), [CARD, "no_such_card"])

    def test_unchanged_with_an_empty_final_value_is_a_confirmed_blank(self):
        I.import_bundle(bundle([scan(fields=[f("weight_kg", "unchanged", ""), f("bp", "unchanged", None)])], {"photos/scan-0001.jpg": self.photo()}))
        self.assertEqual({k: (self.rows()[k]["label"], self.rows()[k]["status"]) for k in ("weight_kg", "bp")}, {"weight_kg": ("", "blank"), "bp": ("", "blank")})
        self.assertNotIn("weight_kg", [c["field"] for c in corrections.label_queue()])

    def test_an_unchanged_model_value_the_card_cannot_hold_is_queued_not_labelled(self):
        I.import_bundle(bundle([scan(fields=[f("weight_kg", "unchanged", "52.75"), f("bp", "unchanged", "120/70")])], {"photos/scan-0001.jpg": self.photo()}))
        rows = self.rows()
        self.assertEqual({k: (rows[k]["label"], rows[k]["status"]) for k in ("weight_kg", "bp")}, {"weight_kg": ("", "queued"), "bp": ("120/70", "pending")})
        self.assertIn("weight_kg", [c["field"] for c in corrections.label_queue()])

    def test_not_in_telemetry_and_model_null_are_unlabelled(self):
        I.import_bundle(bundle([scan(fields=[f("weight_kg", "not_in_telemetry", "52"), f("bp", "model_null")])], {"photos/scan-0001.jpg": self.photo()}))
        self.assertEqual({k: (self.rows()[k]["label"], self.rows()[k]["status"]) for k in ("weight_kg", "bp")},
                         {"weight_kg": ("", "unlabelled"), "bp": ("", "unlabelled")})

    def test_an_unchanged_value_the_export_marks_unusable_is_queued(self):
        I.import_bundle(bundle([scan(fields=[{**f("weight_kg", "unchanged", "52"), "label_usable": False}, {**f("bp", "unchanged", "120/70"), "label_usable": True}])],
                               {"photos/scan-0001.jpg": self.photo()}))
        self.assertEqual({k: (self.rows()[k]["label"], self.rows()[k]["status"]) for k in ("weight_kg", "bp")},
                         {"weight_kg": ("", "queued"), "bp": ("120/70", "pending")})

    def test_malformed_field_entries_reject_the_scan_not_the_import(self):
        for bad in ({"key": ["bp"], "disposition": "unchanged", "final_value": "1"}, {"key": "bp", "disposition": {"x": 1}, "final_value": "1"},
                    {"key": "bp", "disposition": "unchanged", "final_value": ["1"]}):
            with self.subTest(bad=bad):
                rep = I.import_bundle(bundle([scan(fields=[bad]), scan("scan-0002")], {"photos/scan-0001.jpg": self.photo(), "photos/scan-0002.jpg": self.photo(seed=2)}))
                self.assertEqual((rep["matched"], rep["cells_written"]), (1, 5), rep["rejected"])
                self.assertEqual([r["scan_id"] for r in rep["rejected"]], [None], rep["rejected"])

    def test_more_cells_than_one_corrections_batch_are_written_in_batches(self):
        recs = [scan(f"scan-000{i}", fields=[f("bp", "corrected_no_value")]) for i in (1, 2, 3)]
        with mock.patch.object(corrections, "MAX_RECORDS", 6), mock.patch.object(corrections, "import_phone", wraps=corrections.import_phone) as writer:
            rep = I.import_bundle(bundle(recs, {f"photos/scan-000{i}.jpg": self.photo(seed=i) for i in (1, 2, 3)}))
        self.assertEqual((writer.call_count, rep["cells_written"], rep["queued_first"], rep["rejected"]), (3, 15, 3, []))
        self.assertEqual(len({r["page"] for r in corrections.read_imported()}), 3)

    def test_reimport_is_idempotent(self):
        b = bundle([scan(fields=[f("bp", "corrected", "120/70")])], {"photos/scan-0001.jpg": self.photo()})
        I.import_bundle(b); I.import_bundle(b)
        self.assertEqual(len(corrections.read_imported()), 5)


class Safety(Base):
    def test_path_traversal_and_absolute_paths_refuse_the_whole_bundle(self):
        for bad in ("../evil.txt", "photos/../../evil.txt", "/etc/evil.txt", "C:/evil.txt", "photos\\..\\evil.txt"):
            with self.subTest(bad=bad):
                with self.assertRaises(I.BadBundle): I.import_bundle(bundle([scan()], {"photos/scan-0001.jpg": self.photo()}, {bad: b"x"}))
        self.assertFalse(corrections.IMPORTS.exists())

    def test_size_and_entry_caps(self):
        old = I.MAX_ENTRIES, I.MAX_PHOTO
        try:
            I.MAX_ENTRIES = 2
            with self.assertRaises(I.BadBundle): I.import_bundle(bundle([scan()], {"photos/scan-0001.jpg": b"x", "photos/b.jpg": b"y"}))
            I.MAX_ENTRIES, I.MAX_PHOTO = old[0], 10
            with self.assertRaises(I.BadBundle): I.import_bundle(bundle([scan()], {"photos/scan-0001.jpg": self.photo()}))
        finally: I.MAX_ENTRIES, I.MAX_PHOTO = old
        with self.assertRaises(I.BadBundle): I.import_bundle(b"not a zip")
        with self.assertRaises(I.BadBundle): I.import_bundle(_zip({"other.txt": b"x"}))          # no scans.jsonl

    def test_photo_must_be_the_scans_own_member(self):
        rep = I.import_bundle(bundle([dict(scan(), photo="photos/other-1.jpg")], {"photos/other-1.jpg": self.photo()}))
        self.assertEqual((rep["cells_written"], len(rep["rejected"])), (0, 1))


class Cli(Base):
    def test_a_bundle_file_is_imported_and_the_report_printed(self):
        p = Path(self.tmp.name) / "bundle.zip"; p.write_bytes(bundle([scan(fields=[f("bp", "corrected", "120/70")])], {"photos/scan-0001.jpg": self.photo()}))
        out = io.StringIO()
        with contextlib.redirect_stdout(out): I.main([str(p)])
        self.assertEqual(json.loads(out.getvalue())["cells_written"], 5)

    def test_a_missing_or_refused_file_exits_non_zero_with_a_message(self):
        for p in (Path(self.tmp.name) / "no_such.zip", Path(self.tmp.name)):
            with self.subTest(p=p), self.assertRaises(SystemExit) as e: I.main([str(p)])
            self.assertIsInstance(e.exception.code, str); self.assertTrue(e.exception.code.startswith("refused:"), e.exception.code)
        with self.assertRaises(SystemExit) as e: I.main([])
        self.assertIn("import_scans", str(e.exception.code))


def _zip(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, b in members.items(): z.writestr(n, b)
    return buf.getvalue()


class Endpoint(Base):
    def setUp(self):
        super().setUp(); self.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.H); self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        self.httpd.shutdown(); self.httpd.server_close(); super().tearDown()

    def post(self, body, ctype):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("POST", "/api/import/scans", body=body, headers={"X-Card-Studio": "1", "Content-Type": ctype}); r = c.getresponse(); data = json.loads(r.read()); c.close()
        return r.status, data

    def test_multipart_bundle_field(self):
        b = bundle([scan(fields=[f("bp", "corrected", "120/70")])], {"photos/scan-0001.jpg": self.photo()})
        form = (b"--XyZ\r\nContent-Disposition: form-data; name=\"bundle\"; filename=\"bundle.zip\"\r\nContent-Type: application/zip\r\n\r\n" + b + b"\r\n--XyZ--\r\n")
        st, r = self.post(form, "multipart/form-data; boundary=XyZ")
        self.assertEqual((st, r["cells_written"], r["skipped"]), (200, 5, SKIPPED_NONE), r)

    def test_the_zip_as_the_body_is_streamed_and_has_its_own_cap(self):
        b = bundle([scan(fields=[f("bp", "corrected", "120/70")])], {"photos/scan-0001.jpg": self.photo()})
        self.assertGreater(I.MAX_HTTP_BUNDLE, server.MAX_BODY)
        st, r = self.post(b, "application/zip"); self.assertEqual((st, r["cells_written"]), (200, 5), r)
        with mock.patch.object(I, "MAX_HTTP_BUNDLE", len(b) - 1):
            st, r = self.post(b, "application/zip")
        self.assertEqual(st, 413, r)

    def test_the_api_spec_documents_the_bundle_upload_and_every_report_key(self):
        op = json.loads((HERE / "static" / "openapi.json").read_text())["paths"]["/api/import/scans"]["post"]
        self.assertEqual(set(op["requestBody"]["content"]), {"application/zip", "multipart/form-data"})
        props = op["responses"]["200"]["content"]["application/json"]["schema"]["properties"]
        rep = I.import_bundle(bundle([scan()], {"photos/scan-0001.jpg": self.photo()}))
        self.assertEqual((set(props), set(props["skipped"]["properties"])), (set(rep), set(rep["skipped"])))

    def test_refused_bundle_is_a_400(self):
        st, r = self.post(_zip({"scans.jsonl": b"", "../x": b"x"}), "application/zip")
        self.assertEqual(st, 400); self.assertIn("unsafe path", r["error"])
        st, r = self.post(b"--XyZ\r\nContent-Disposition: form-data; name=\"other\"\r\n\r\nx\r\n--XyZ--\r\n", "multipart/form-data; boundary=XyZ")
        self.assertEqual(st, 400); self.assertIn("bundle", r["error"])


if __name__ == "__main__":
    unittest.main()
