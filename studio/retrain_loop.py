"""The retraining loop: new card-scan datasets in, a candidate reader and a promotion check out. A person decides the rest.

    python retrain_loop.py --card anc [--dry-run] [--manual] [--no-sync] [--max-epochs N]

One pass, each step skipped when it has nothing to do:
    1. sync     list the object store (bucket_sync.py) and download the parts not imported yet. Off when CARDSTUDIO_DATASET_URL is unset.
    2. purge    delete the cells of scans the store lists in purged.json (their labels, crops, review rows and reader reads), and
                note which dataset snapshots had them.
    3. import   import_scans.import_bundle on each downloaded part; the zip is deleted afterwards (it holds card photos).
    4. trigger  autotrain.check_and_snapshot: enough newly approved labels since the last snapshot? If not, the pass stops here.
                Imported scan labels are pending until a reviewer approves them, so new data alone never triggers a run.
    5. train    two cross-validation runs from the same base weights: the candidate on today's labels, the baseline on the pages of
                the previous snapshot. The first snapshot has no baseline: only the candidate is trained.
    6. compare  promote.compare writes the promotion check into the candidate's run folder.
Then it STOPS. It never approves, builds a pack for phones, publishes or uploads: `python promote.py approve RUN --by INITIALS` is a
person's step. `--dry-run` lists what steps 1 to 4 would do and changes nothing.

The pass holds the training lock (trainlock.py), so it does not run beside a training started from Studio. Its record is
studio/datasets/loop_last.json (counts and names only), which GET /api/loop/status returns.
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "work_phaseA")); sys.path.insert(0, str(HERE.parent / "cardpack")); sys.path.insert(0, str(HERE))
import autotrain, bucket_sync, cards, corrections, import_scans, promote, review, scan_review, trainlock

RUNS = HERE / "runs"
LAST = HERE / "datasets" / "loop_last.json"
PURGES = HERE / "datasets" / "purges.json"


def scan_page(pack, scan_id):
    """The page id import_scans gives a scan's cells."""
    return "ph-" + hashlib.sha256(f"{pack}:{scan_id}".encode()).hexdigest()[:12]


def purge(card, pack, scan_ids, dry=False):
    """Delete everything kept of the given scans. -> {scans, cells, affected_snapshots}. Scans already purged, or never imported, count 0."""
    led = bucket_sync.read_ledger(); done = set(led.get("purged", {}).get(pack, []))
    todo = [s for s in scan_ids if s not in done]
    pages = {scan_page(pack, s) for s in todo}
    have = {r["page"] for r in corrections.read_imported() if r.get("pack") == pack and r.get("source") == corrections.SCAN_SOURCE}
    hit = pages & have
    snaps = [v for v in autotrain.snapshot_versions(card)
             if hit & set(json.loads((autotrain._dir(card) / f"v{v}.json").read_text()).get("pages", []))]
    if dry or not todo: return {"scans": len(todo), "cells": 0, "pages": len(hit), "affected_snapshots": snaps}
    cells = corrections.remove_pages(hit, pack) if hit else 0
    scan_review.drop_pages(hit)
    if hit and review.exists(card): review.sync(card)
    led.setdefault("purged", {})[pack] = sorted(done | set(todo)); bucket_sync.write_ledger(led)
    if hit:
        try: log = json.loads(PURGES.read_text())
        except (OSError, ValueError): log = []
        log.append({"when": time.strftime("%Y-%m-%d %H:%M"), "card": card, "scans": len(todo), "pages": len(hit), "cells": cells, "affected_snapshots": snaps})
        PURGES.parent.mkdir(parents=True, exist_ok=True); PURGES.write_text(json.dumps(log, indent=1))
    return {"scans": len(todo), "cells": cells, "pages": len(hit), "affected_snapshots": snaps}


def _train(name, card, pages=None, max_epochs=None):
    """Run one cross-validation-only training to the end. -> (ok, detail from its status.json)."""
    d = RUNS / name; d.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(HERE / "trainer.py"), str(d), "--card", card, "--cv-only", "--pretrained", "auto"]
    if pages is not None:
        (d / "only_pages.json").write_text(json.dumps(sorted(pages))); cmd += ["--only-pages", str(d / "only_pages.json")]
    if max_epochs: cmd += ["--max-epochs", str(max_epochs)]
    with open(d / "log.txt", "w") as log: rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE)).returncode
    try: st = json.loads((d / "status.json").read_text())
    except (OSError, ValueError): st = {}
    return rc == 0 and st.get("stage") == "done", st.get("detail") or f"trainer exited with {rc}"


def run(card, dry=False, manual=False, sync=True, max_epochs=None, client=None, train=_train):
    """One pass of the loop for a Studio card. -> the record also written to loop_last.json. client: an S3 client to use (tests).
    train(name, card, pages, max_epochs) -> (ok, detail): how a cross-validation run is made (tests)."""
    if not cards.exists(card): raise ValueError("no such card")
    pack = cards.pack_id(card)
    rec = {"card": card, "started": time.strftime("%Y-%m-%d %H:%M"), "dry_run": dry, "steps": {}, "stopped_at": None, "next": None}

    def stop(step, why, nxt=None):
        rec.update(stopped_at=step, reason=why, next=nxt, finished=time.strftime("%Y-%m-%d %H:%M"))
        if not dry: LAST.parent.mkdir(parents=True, exist_ok=True); LAST.write_text(json.dumps(rec, indent=1))
        return rec

    if not dry and not trainlock.acquire("retraining loop"): return stop("lock", "a training job is running: one heavy job at a time")
    try:
        # 1. sync
        parts, purged = [], []
        if not sync: rec["steps"]["sync"] = {"skipped": "--no-sync"}
        else:
            try:
                cfg = bucket_sync.config(); cl = client or bucket_sync.client(cfg); ls = bucket_sync.listing(cl, cfg, pack)
                if cfg["require_manifest"] and ls["no_manifest"]: return stop("sync", f"no manifest for {', '.join(ls['no_manifest'])} and CARDSTUDIO_DATASET_REQUIRE_MANIFEST is set")
                parts = bucket_sync.pending(ls["parts"], pack); purged = ls["purged"]
                rec["steps"]["sync"] = {"listed": len(ls["parts"]), "new_or_changed": [p["name"] for p in parts], "stale_ignored": ls["stale"],
                                        "months_without_manifest": ls["no_manifest"], "purge_list": len(purged)}
            except bucket_sync.NotConfigured as e: rec["steps"]["sync"] = {"skipped": str(e)}
            except bucket_sync.SyncError as e: return stop("sync", str(e))
            except Exception as e: return stop("sync", f"the object store could not be read ({type(e).__name__})")          # the message could name the bucket: only the class is kept
        # 2. purge
        rec["steps"]["purge"] = purge(card, pack, purged, dry) if purged else {"scans": 0}
        # 3. import
        imp = []
        for p in parts:
            if dry: imp.append({"part": p["name"], "would_import": True}); continue
            try: path, sha = bucket_sync.fetch(cl, cfg, p)
            except bucket_sync.SyncError as e: return stop("import", str(e))
            except Exception as e: return stop("import", f"{p['name']} could not be downloaded ({type(e).__name__})")
            try:
                rep = import_scans.import_bundle(path); bucket_sync.mark_imported(pack, p, sha, rep)
                imp.append({"part": p["name"], **{k: rep[k] for k in ("scans", "matched", "cells_written", "queued_first", "kept_reviewed")}, "rejected": len(rep["rejected"])})
            except import_scans.BadBundle as e: return stop("import", f"{p['name']} was refused: {e}")
            finally: path.unlink(missing_ok=True)          # the zip holds card photos: it is never kept
        rec["steps"]["import"] = imp
        waiting = len(cards.unreviewed_scan_cells(card))
        # 4. trigger
        if dry:
            should, why = (True, "manual") if manual else autotrain.should_trigger(card)
            rec["steps"]["trigger"] = {"would_train": should, "reason": why, "scan_labels_waiting_for_review": waiting}
            return stop("dry-run", "nothing was changed")
        prev = autotrain.latest_snapshot(card)
        snap = autotrain.check_and_snapshot(card, manual=manual)
        if snap is None:
            rec["steps"]["trigger"] = {"trained": False, "scan_labels_waiting_for_review": waiting}
            return stop("trigger", "not enough newly approved labels since the last snapshot",
                        f"{waiting} scan label(s) are waiting in Review" if waiting else "import more scans, or pass --manual to train anyway")
        rec["steps"]["trigger"] = {"trained": True, "snapshot": snap["version"], "reason": snap["reason"], "cells": snap["n_cells"], "pages": snap["n_pages"]}
        # 5. train
        tag = f"loop-{card}-v{snap['version']}"; cand = f"{tag}-cand"
        ok, detail = train(cand, card, None, max_epochs)
        rec["steps"]["train"] = {"candidate": cand, "candidate_ok": ok}
        if not ok: return stop("train", f"the candidate run did not finish: {detail}")
        if prev is None: return stop("train", "first snapshot: there is no earlier one to compare with", f"look at runs/{cand} in Studio; the next pass will have a baseline")
        base = f"{tag}-base"; ok, detail = train(base, card, set(prev["pages"]), max_epochs)
        rec["steps"]["train"].update(baseline=base, baseline_ok=ok, baseline_snapshot=prev["version"])
        if not ok: return stop("train", f"the baseline run did not finish: {detail}")
        # 6. compare
        try: dec = promote.compare(cand, base)
        except ValueError as e: return stop("compare", str(e))
        rec["steps"]["compare"] = {"promoted": dec["promoted"], "reasons": dec["reasons"], "watch": dec["watch"], "hard": dec["hard"], "report": f"runs/{cand}/promotion.md"}
        return stop("approval", "the candidate passed the gate" if dec["promoted"] else "the candidate did not pass the gate",
                    f"read runs/{cand}/promotion.md, then: python promote.py approve {cand} --by INITIALS" + ("" if dec["promoted"] else ' --override "why"'))
    finally:
        if not dry: trainlock.release()


def status(card=None):
    """The last pass's record, the sync state and who holds the training lock."""
    try: last = json.loads(LAST.read_text())
    except (OSError, ValueError): last = None
    pack = cards.pack_id(card) if card and cards.exists(card) else None
    return {"last": last, "sync": bucket_sync.status(pack), "lock": trainlock.holder(),
            "scan_labels_waiting_for_review": len(cards.unreviewed_scan_cells(card)) if pack else None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="One pass of the retraining loop. It stops before any approval.")
    ap.add_argument("--card", required=True); ap.add_argument("--dry-run", action="store_true", help="list what would be synced, purged, imported and whether a run would start; change nothing")
    ap.add_argument("--manual", action="store_true", help="train even when too few labels are new"); ap.add_argument("--no-sync", action="store_true", help="skip the object store")
    ap.add_argument("--max-epochs", type=int, default=None, help="cap per fold (a quick trial)")
    a = ap.parse_args()
    try: print(json.dumps(run(a.card, dry=a.dry_run, manual=a.manual, sync=not a.no_sync, max_epochs=a.max_epochs), indent=1))
    except ValueError as e: sys.exit(str(e))
