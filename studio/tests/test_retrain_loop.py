"""The dataset sync (bucket_sync.py) and the retraining loop (retrain_loop.py), against an object store kept in memory.
Drawn cards only (test_import_scans.Base): no patient data, no network. Run: python -m unittest discover -s tests"""
import hashlib, io, json, os, sys, unittest
from pathlib import Path
from unittest import mock
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "tests"))
import autotrain, bucket_sync as B, cards, corrections, promote, retrain_loop as L, review, scan_review, trainlock
from test_import_scans import Base, bundle, scan, f, CARD

CFG = {"bucket": "b", "prefix": "card-scans", "endpoint": "http://127.0.0.1:9", "region": "us-east-1", "access_key": None, "secret_key": None, "require_manifest": False}
BASE = f"card-scans/datasets/{CARD}/"


class Store:
    """The two S3 calls the sync makes, over a dict of key -> bytes."""
    def __init__(self): self.objects = {}; self.gets = []
    def put(self, name, data): self.objects[BASE + name] = data if isinstance(data, bytes) else json.dumps(data).encode()
    def list_objects_v2(self, Bucket, Prefix, **kw):
        return {"Contents": [{"Key": k, "Size": len(v), "ETag": '"' + hashlib.md5(v).hexdigest() + '"'} for k, v in sorted(self.objects.items()) if k.startswith(Prefix)], "IsTruncated": False}
    def get_object(self, Bucket, Key):
        self.gets.append(Key); v = self.objects[Key]; return {"Body": io.BytesIO(v), "ContentLength": len(v)}


class Config(unittest.TestCase):
    def test_off_without_a_url_and_https_unless_local(self):
        with self.assertRaises(B.NotConfigured): B.config({})
        ok = B.config({"CARDSTUDIO_DATASET_URL": "s3://bkt/card-scans", "CARDSTUDIO_DATASET_ENDPOINT": "https://storage.googleapis.com"})
        self.assertEqual((ok["bucket"], ok["prefix"], ok["require_manifest"]), ("bkt", "card-scans", False))
        self.assertEqual(B.config({"CARDSTUDIO_DATASET_URL": "s3://bkt/p", "CARDSTUDIO_DATASET_ENDPOINT": "http://127.0.0.1:9000"})["endpoint"], "http://127.0.0.1:9000")
        for bad in ({"CARDSTUDIO_DATASET_URL": "gs://bkt/p"}, {"CARDSTUDIO_DATASET_URL": "s3://bkt/p", "CARDSTUDIO_DATASET_ENDPOINT": "http://example.org"},
                    {"CARDSTUDIO_DATASET_URL": "s3://bkt/p", "CARDSTUDIO_DATASET_ACCESS_KEY": "only-one"}):
            with self.assertRaises(B.SyncError): B.config(bad)

    def test_an_error_never_names_the_bucket(self):
        try: B.config({"CARDSTUDIO_DATASET_URL": "s3://secret-bucket/p", "CARDSTUDIO_DATASET_ENDPOINT": "http://example.org"})
        except B.SyncError as e: self.assertNotIn("secret-bucket", str(e))


class LoopBase(Base):
    def setUp(self):
        super().setUp(); t = Path(self.tmp.name)
        for obj, name, val in ((B, "LEDGER", t / "datasets" / "ledger.json"), (B, "DOWNLOADS", t / "dl"), (L, "LAST", t / "datasets" / "last.json"), (L, "PURGES", t / "datasets" / "purges.json"),
                               (L, "RUNS", t / "runs"), (autotrain, "DATASETS", t / "datasets"), (trainlock, "LOCK", t / "runs" / ".train.lock")):
            p = mock.patch.object(obj, name, val); p.start(); self.addCleanup(p.stop)
        p = mock.patch.object(B, "config", lambda env=None: dict(CFG)); p.start(); self.addCleanup(p.stop)
        self.store = Store(); self.trained = []

    def part(self, sid="scan-0001", fields=None, seed=0):
        fields = fields if fields is not None else [f("weight_kg", "unchanged", "52"), f("bp", "corrected", "120/70")]
        return bundle([scan(sid, fields=fields)], {f"photos/{sid}.jpg": self.photo(seed)})

    def go(self, **kw):
        return L.run(CARD, client=self.store, train=self.train, **kw)

    def train(self, name, card, pages, max_epochs):
        self.trained.append((name, None if pages is None else sorted(pages))); return True, "done"


class Sync(LoopBase):
    def test_a_new_part_is_imported_once_recorded_and_its_zip_deleted(self):
        self.store.put("2026-12-part-001.zip", self.part())
        rec = self.go()
        self.assertEqual(rec["steps"]["sync"]["new_or_changed"], ["2026-12-part-001.zip"])
        self.assertEqual({k: rec["steps"]["import"][0][k] for k in ("part", "scans", "matched", "cells_written")}, {"part": "2026-12-part-001.zip", "scans": 1, "matched": 1, "cells_written": 5})
        self.assertEqual((rec["stopped_at"], rec["steps"]["trigger"]["scan_labels_waiting_for_review"]), ("trigger", 2)); self.assertIn("waiting in Review", rec["next"])
        self.assertEqual(list(B.DOWNLOADS.glob("*")), [])                                       # no zip and no .part left behind
        led = B.read_ledger()["parts"][f"{CARD}/2026-12-part-001.zip"]; self.assertEqual((led["manifest"], led["report"]["cells_written"]), (False, 5))
        self.assertEqual(json.loads(L.LAST.read_text())["stopped_at"], "trigger"); self.assertIsNone(trainlock.holder())
        again = self.go(); self.assertEqual((again["steps"]["sync"]["new_or_changed"], again["steps"]["import"]), ([], []))
        self.assertEqual(self.trained, [])                                                      # unreviewed scan labels never start a run

    def test_a_part_that_changed_in_the_store_is_imported_again(self):
        self.store.put("2026-12-part-001.zip", self.part()); self.go()
        self.store.put("2026-12-part-001.zip", self.part(fields=[f("weight_kg", "unchanged", "60")]))
        rec = self.go(); self.assertEqual(rec["steps"]["sync"]["new_or_changed"], ["2026-12-part-001.zip"])
        self.assertEqual({r["row"]: r["label"] for r in corrections.read_imported()}["weight_kg"], "60")

    def test_a_manifest_names_the_parts_to_take_and_a_wrong_hash_stops_the_pass(self):
        good = self.part(); self.store.put("2026-12-part-001.zip", good); self.store.put("2026-12-part-002.zip", self.part("scan-0002", seed=1))
        self.store.put("2026-12.json", {"parts": [{"name": "2026-12-part-001.zip", "bytes": len(good), "sha256": hashlib.sha256(good).hexdigest()}]})
        rec = self.go()
        self.assertEqual((rec["steps"]["sync"]["new_or_changed"], rec["steps"]["sync"]["stale_ignored"], rec["steps"]["sync"]["months_without_manifest"]),
                         (["2026-12-part-001.zip"], ["2026-12-part-002.zip"], []))
        self.assertTrue(B.read_ledger()["parts"][f"{CARD}/2026-12-part-001.zip"]["manifest"])
        bad = self.part(seed=2); self.store.put("2027-01-part-001.zip", bad)
        self.store.put("2027-01.json", {"parts": [{"name": "2027-01-part-001.zip", "bytes": len(bad), "sha256": "0" * 64}]})
        rec = self.go(); self.assertEqual(rec["stopped_at"], "import"); self.assertIn("sha256", rec["reason"])
        self.assertNotIn(f"{CARD}/2027-01-part-001.zip", B.read_ledger()["parts"]); self.assertEqual(list(B.DOWNLOADS.glob("*")), [])

    def test_a_month_without_a_manifest_is_refused_when_one_is_required(self):
        self.store.put("2026-12-part-001.zip", self.part())
        with mock.patch.object(B, "config", lambda env=None: {**CFG, "require_manifest": True}): rec = self.go()
        self.assertEqual(rec["stopped_at"], "sync"); self.assertIn("no manifest for 2026-12", rec["reason"]); self.assertEqual(corrections.read_imported(), [])

    def test_a_bundle_the_importer_refuses_stops_the_pass_and_is_not_kept(self):
        self.store.put("2026-12-part-001.zip", b"not a zip")
        rec = self.go(); self.assertEqual(rec["stopped_at"], "import"); self.assertIn("refused", rec["reason"]); self.assertEqual(list(B.DOWNLOADS.glob("*")), [])

    def test_a_dry_run_lists_what_it_would_do_and_changes_nothing(self):
        self.store.put("2026-12-part-001.zip", self.part())
        rec = self.go(dry=True)
        self.assertEqual((rec["stopped_at"], rec["steps"]["import"]), ("dry-run", [{"part": "2026-12-part-001.zip", "would_import": True}]))
        self.assertEqual(corrections.read_imported(), []); self.assertFalse(L.LAST.exists()); self.assertEqual(self.store.gets, []); self.assertEqual(B.read_ledger()["parts"], {})

    def test_the_sync_is_skipped_when_it_is_not_configured(self):
        def off(env=None): raise B.NotConfigured("CARDSTUDIO_DATASET_URL is not set: the dataset sync is off")
        with mock.patch.object(B, "config", off): rec = self.go()
        self.assertIn("not set", rec["steps"]["sync"]["skipped"]); self.assertEqual(rec["stopped_at"], "trigger")

    def test_a_store_error_is_reported_without_its_message(self):
        class Broken(Store):
            def list_objects_v2(self, **kw): raise RuntimeError("AccessDenied on bucket secret-bucket")
        rec = L.run(CARD, client=Broken(), train=self.train)
        self.assertEqual(rec["stopped_at"], "sync"); self.assertNotIn("secret-bucket", json.dumps(rec)); self.assertIn("RuntimeError", rec["reason"])


class Purge(LoopBase):
    def test_a_scan_listed_as_purged_loses_its_cells_crops_review_rows_and_signals(self):
        self.store.put("2026-12-part-001.zip", self.part()); self.store.put("2026-12-part-002.zip", self.part("scan-0002", seed=1)); self.go()
        page = L.scan_page(CARD, "scan-0001"); review.sync(CARD)
        crops = [corrections.IMPORTS / r["crop"] for r in corrections.read_imported() if r["page"] == page]
        self.assertEqual(len(crops), 5); self.assertTrue(all(c.exists() for c in crops))
        scan_review.write_signals([{"page": page, "row": "bp", "col": "c2", "model_value": "1", "vote_values": "", "votes_agree": ""}])
        self.store.put("purged.json", {"scan_ids": ["scan-0001", "scan-9999"]})
        rec = self.go()
        self.assertEqual({k: rec["steps"]["purge"][k] for k in ("scans", "cells", "pages")}, {"scans": 2, "cells": 5, "pages": 1})
        left = corrections.read_imported(); self.assertEqual({r["page"] for r in left}, {L.scan_page(CARD, "scan-0002")}); self.assertEqual(len(left), 5)
        self.assertFalse(any(c.exists() for c in crops)); self.assertFalse(any(k[0] == page for k in scan_review.signals())); self.assertTrue(scan_review.signals())      # the other scan's signals stay
        self.assertFalse(any(k[0] == page for k in review.read(CARD)))
        self.assertEqual(B.read_ledger()["purged"][CARD], ["scan-0001", "scan-9999"]); self.assertEqual(json.loads(L.PURGES.read_text())[0]["cells"], 5)
        self.assertEqual(self.go()["steps"]["purge"]["scans"], 0)                                # the same list purges nothing twice

    def test_a_purge_list_that_is_not_scan_ids_stops_the_pass(self):
        self.store.put("purged.json", {"scan_ids": ["../etc"]})
        rec = self.go(); self.assertEqual(rec["stopped_at"], "sync"); self.assertIn("purged.json", rec["reason"])


class Train(LoopBase):
    def test_a_first_snapshot_trains_a_candidate_only_and_the_next_one_compares(self):
        rec = self.go(manual=True, sync=False)
        self.assertEqual((rec["stopped_at"], self.trained), ("train", [(f"loop-{CARD}-v1-cand", None)])); self.assertIn("first snapshot", rec["reason"])
        (autotrain.DATASETS / CARD / "v1.json").write_text(json.dumps({**json.loads((autotrain.DATASETS / CARD / "v1.json").read_text()), "pages": ["p-001", "p-002"]}))
        dec = {"promoted": True, "reasons": [], "watch": ["bp"], "hard": {"gain": 12, "loss": 2}}
        with mock.patch.object(promote, "compare", lambda c, b: dec) as _:
            rec = self.go(manual=True, sync=False)
        self.assertEqual(self.trained[1:], [(f"loop-{CARD}-v2-cand", None), (f"loop-{CARD}-v2-base", ["p-001", "p-002"])])
        self.assertEqual((rec["stopped_at"], rec["steps"]["compare"]["promoted"], rec["steps"]["train"]["baseline_snapshot"]), ("approval", True, 1))
        self.assertIn(f"promote.py approve loop-{CARD}-v2-cand --by INITIALS", rec["next"]); self.assertNotIn("--override", rec["next"])

    def test_a_failed_gate_or_a_failed_run_is_reported_and_nothing_is_approved(self):
        self.go(manual=True, sync=False)
        with mock.patch.object(promote, "compare", lambda c, b: {"promoted": False, "reasons": ["too little evidence"], "watch": [], "hard": {}}):
            rec = self.go(manual=True, sync=False)
        self.assertEqual(rec["stopped_at"], "approval"); self.assertIn("did not pass", rec["reason"]); self.assertIn("--override", rec["next"])
        rec = L.run(CARD, manual=True, sync=False, train=lambda *a: (False, "out of memory"))
        self.assertEqual(rec["stopped_at"], "train"); self.assertIn("out of memory", rec["reason"]); self.assertNotIn("compare", rec["steps"])

    def test_the_pass_waits_when_a_training_job_holds_the_lock(self):
        self.assertTrue(trainlock.acquire("training started in Studio", os.getpid()))
        with mock.patch.object(trainlock, "release", lambda pid=None: None):
            rec = self.go(manual=True, sync=False)
        self.assertEqual((rec["stopped_at"], self.trained), ("lock", []))

    def test_a_lock_left_by_a_dead_process_is_taken_over(self):
        trainlock.LOCK.parent.mkdir(parents=True, exist_ok=True); trainlock.LOCK.write_text(json.dumps({"pid": 2 ** 22 + 12345, "owner": "gone", "started": "x"}))
        self.assertIsNone(trainlock.holder()); self.assertEqual(self.go(manual=True, sync=False)["stopped_at"], "train")

    def test_status_reports_the_last_pass_and_no_secrets(self):
        self.store.put("2026-12-part-001.zip", self.part()); self.go()
        st = L.status(CARD)
        self.assertEqual((st["last"]["stopped_at"], st["sync"]["configured"], st["sync"]["imported_parts"], st["scan_labels_waiting_for_review"], st["lock"]), ("trigger", True, 1, 2, None))
        self.assertNotIn('"b"', json.dumps(st["sync"])); self.assertEqual(st["sync"]["endpoint_host"], "127.0.0.1")


if __name__ == "__main__":
    unittest.main()
