"""Import corrected labels into Studio. Local only; never touches work/labels.csv.

Three sources, one destination (studio/imports/labels_imported.csv; crops that arrive with a correction go to
studio/imports/crops/<field>/<col>/<page>.png, the same layout as work/crops so the trainer reads them the same way):

1. Phone corrections: a zip (or a folder pulled off the phone) with
     corrections.jsonl    one JSON object per line: {"id", "pack_id", "pack_version", "field", "col", "label", "crop", "created"}
                          and optionally "card" (one id per photographed card: the cells of one card share a page here) and "writer"
                          (a code such as W07, never a name: recorded for the card's pack so cross-validation can split by writer)
     crops/<name>.png     the cell image the person looked at (crop = member name)
   `col` is the visit as "c<N>" (c1 = first visit: a column, or a row on a card whose fields run down the columns). `field` is the pack's field key.
   Optional "status" (import_scans.py sets it; a phone correction leaves it out):
     ""           the default: a labeled cell, as before
     pending      labeled, waiting for a reviewer (review.py adds it to review.csv as pending)
     approved     labeled and already checked by a reviewer in another tool: review.py adds it as approved. import_scans.py does not
                  use it: a value an SK typed in the app is a label, not a review, so it arrives as pending
     queued       no label yet, to be labeled before anything else (label_queue lists these first)
     unlabelled   no label yet (cut, nothing known about it)
     blank        no label: a person confirmed the cell is empty
   The last three carry an empty label, are never trained on (cards.labels skips empty labels) and wait in label_queue (blank excepted).
   Optional "origin" (import_scans.py sets it): what the app reported for the cell, "unchanged" (the SK left the model's value) or
   "corrected" (the SK typed another value). It is kept beside the label so a reviewer and the training filter can tell the two apart.
2. Label Studio JSON export: tasks whose image file is named <field>_<col>_<page>.png (as the Studio's own Label Studio
   project names them); the cell image is the existing work/crops file, so only the label is imported.
3. Card-scan bundles (import_scans.py): whole photos are aligned and the visit's cells cut, then written here as phone corrections
   with source "scan-bundle" and a status.

A re-import is safe: rows are keyed by (page, field, col) and the newest wins.
CLI: python corrections.py import-phone <zip|folder>   |   python corrections.py import-ls <export.json>   |   python corrections.py summary
"""
import csv, io, json, re, sys, time, zipfile
from pathlib import Path, PurePosixPath

import cards, labeling

HERE = Path(__file__).resolve().parent
IMPORTS = HERE / "imports"
CSV_COLS = ["page", "row", "col", "label", "crop", "source", "pack", "pack_version", "created", "status", "origin"]   # status, then origin: added last, "" in older files
SCAN_SOURCE = "scan-bundle"                      # rows written by import_scans.py (cards.labels filters these by review status)
UNCHANGED, CORRECTED, REVIEWED = "unchanged", "corrected", "reviewed"      # reviewed: a reviewer typed the label (scan_review.relabel)
ORIGINS = ("", UNCHANGED, CORRECTED, REVIEWED)
PENDING, APPROVED, QUEUED, UNLABELLED, BLANK = "pending", "approved", "queued", "unlabelled", "blank"
LABELED = (PENDING, APPROVED)                    # statuses that carry a label
NO_LABEL = (QUEUED, UNLABELLED, BLANK)           # statuses whose label is empty
STATUSES = ("", *LABELED, *NO_LABEL)
QUEUE_ORDER = (QUEUED, UNLABELLED)               # label_queue: queued cells first
FIELD = re.compile(r"^[A-Za-z0-9_]{1,40}$")
COL = re.compile(r"^c[1-9][0-9]?$")
ID = re.compile(r"^[0-9A-Za-z-]{8,64}$")
CROPNAME = re.compile(r"^[A-Za-z0-9_.-]{1,80}\.png$")
PNG = b"\x89PNG\r\n\x1a\n"
MAX_RECORDS, MAX_CROP = 5000, 400_000
MAX_ZIP_MEMBER = 5_000_000                       # bytes per member of a phone corrections zip
MAX_ZIP_ENTRIES = 2 * MAX_RECORDS + 16           # corrections.jsonl, a crop per record, a little slack for folder entries
LSNAME = re.compile(r"^(?:[0-9a-f]{8}-)?(?P<row>[A-Za-z0-9_]+?)_(?P<col>c[1-9][0-9]?)_(?P<page>p-\d+)\.png$")


def _paths():
    return IMPORTS / "labels_imported.csv", IMPORTS / "crops"


def read_imported():
    csvp, _ = _paths()
    if not csvp.exists(): return []
    with open(csvp, newline="") as fh:
        return list(csv.DictReader(fh))


def _merge(new_rows):
    """Write imported labels keyed by (page,row,col); newest wins. Returns (added, changed)."""
    csvp, _ = _paths(); csvp.parent.mkdir(parents=True, exist_ok=True)
    cur = {(r["page"], r["row"], r["col"]): r for r in read_imported()}
    added = changed = 0
    for r in new_rows:
        k = (r["page"], r["row"], r["col"])
        if k not in cur: added += 1
        elif cur[k]["label"] != r["label"]: changed += 1
        cur[k] = {c: r.get(c, "") for c in CSV_COLS}
    with open(csvp, "w", newline="") as fh:
        w = csv.DictWriter(fh, CSV_COLS); w.writeheader(); w.writerows(cur.values())
    return added, changed


def remove_pages(pages, pack):
    """Delete the imported cells of these pages of one pack: their rows and their stored crops. -> how many cells were removed.
    Used when a scan is purged upstream (retrain_loop.purge)."""
    pages = set(pages); csvp, _ = _paths(); keep, gone = [], []
    for r in read_imported():
        (gone if r["page"] in pages and r.get("pack") == pack else keep).append(r)
    if not gone: return 0
    for r in gone:
        if r.get("crop"):
            p = (IMPORTS / r["crop"]).resolve()
            if IMPORTS.resolve() in p.parents: p.unlink(missing_ok=True)
    with open(csvp, "w", newline="") as fh:
        w = csv.DictWriter(fh, CSV_COLS); w.writeheader(); w.writerows({c: r.get(c, "") for c in CSV_COLS} for r in keep)
    return len(gone)


def _clean_label(v):
    if not isinstance(v, str): raise ValueError("label must be text")
    v = v.strip()
    if not v or len(v) > labeling.MAX_LABEL: raise ValueError(f"label empty or longer than {labeling.MAX_LABEL}")
    if any(ord(c) < 32 for c in v): raise ValueError("label has control characters")
    return v


def import_phone(read_member, names, jsonl_name="corrections.jsonl", source="phone"):
    """read_member(name)->bytes, names = member names. source: what the rows are marked as coming from. Returns a report; bad records are skipped with a reason."""
    if jsonl_name not in names: raise ValueError("no corrections.jsonl in the upload")
    lines = [l for l in read_member(jsonl_name).decode("utf-8").splitlines() if l.strip()]
    if len(lines) > MAX_RECORDS: raise ValueError(f"too many records (limit {MAX_RECORDS})")
    _, cropdir = _paths(); good, bad = [], []; writers = {}      # writers: {(pack_id, writer): [pages]}
    for n, line in enumerate(lines, 1):
        try:
            r = json.loads(line)
            if not isinstance(r, dict): raise ValueError("not an object")
            if not ID.match(str(r.get("id", ""))): raise ValueError("bad id")
            if not FIELD.match(str(r.get("field", ""))): raise ValueError("bad field key")
            if not COL.match(str(r.get("col", ""))): raise ValueError("col must be c1, c2, ...")
            if not isinstance(r.get("pack_version"), int) or not FIELD.match(str(r.get("pack_id", ""))): raise ValueError("pack_id / pack_version missing")
            status = str(r.get("status") or "")
            if status not in STATUSES: raise ValueError(f"status must be one of {', '.join(s for s in STATUSES if s)}")
            if status in NO_LABEL:
                if str(r.get("label") or "").strip(): raise ValueError(f"a {status} cell has no label")
                label = ""
            else: label = _clean_label(r.get("label"))
            origin = str(r.get("origin") or "")
            if origin not in ORIGINS: raise ValueError(f"origin must be one of {', '.join(o for o in ORIGINS if o)}")
            card = r.get("card")
            if card is not None and not ID.match(str(card)): raise ValueError("bad card id")
            writer = str(r.get("writer") or "")
            if writer and not cards.WRITER.match(writer): raise ValueError("writer must be a code (letters, digits, _ or -, at most 24), not a name")
            cn = str(r.get("crop", ""))
            member = f"crops/{cn}"
            if not CROPNAME.match(cn) or member not in names: raise ValueError("crop missing or has an unsafe name")
            png = read_member(member)
            if not png.startswith(PNG) or len(png) > MAX_CROP: raise ValueError("crop is not a small PNG")
            page = "ph-" + str(card if card is not None else r["id"]).replace("-", "")[:12]
            out = cropdir / r["field"] / r["col"] / f"{page}.png"
            out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(png)
            good.append({"page": page, "row": r["field"], "col": r["col"], "label": label, "crop": str(out.relative_to(IMPORTS)),
                         "source": source, "pack": r["pack_id"], "pack_version": r["pack_version"], "created": str(r.get("created", ""))[:32], "status": status, "origin": origin})
            if writer: writers.setdefault((r["pack_id"], writer), set()).add(page)
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as e:
            bad.append({"line": n, "reason": str(e)})
    added, changed = _merge(good)
    noted = _record_writers(writers)
    return {"records": len(lines), "imported": len(good), "new": added, "changed": changed, "rejected": bad, "writers_recorded": noted}


def _record_writers(writers):
    """Say who wrote the imported cards, for the card each pack belongs to. -> number of pages that got a writer; a pack with no card here is skipped."""
    n = 0
    for (pack_id, writer), pages in writers.items():
        card = cards.card_for_pack(pack_id)
        if card is not None: n += cards.set_writers(card, writer, sorted(pages))
    return n


def label_queue(pack=None):
    """Imported cells that still need a label, `queued` ones first, then `unlabelled`; within each by pack, field, visit, page.
    -> [{page, field, col, pack, pack_version, crop, status}]. pack: only that pack's cells."""
    rows = [r for r in read_imported() if r.get("status") in QUEUE_ORDER and (pack is None or r["pack"] == pack)]
    rows.sort(key=lambda r: (QUEUE_ORDER.index(r["status"]), r["pack"], r["row"], int(r["col"][1:]), r["page"]))
    return [{"page": r["page"], "field": r["row"], "col": r["col"], "pack": r["pack"], "pack_version": r["pack_version"], "crop": r["crop"], "status": r["status"]} for r in rows]


def unsafe_name(name):
    """True for a zip member name that could point outside the folder it belongs in: absolute, a drive letter, a backslash, `..` or a NUL."""
    return name.startswith("/") or "\\" in name or re.match(r"^[A-Za-z]:", name) is not None or ".." in PurePosixPath(name).parts or "\x00" in name


def zip_members(z, max_entries, max_bytes):
    """The files of an open zip after the safety checks every zip import shares. max_bytes(name): the size limit of that member.
    -> ({name: ZipInfo}, [unsafe names]): a member with an unsafe name (unsafe_name) is left out and listed, so the caller decides whether
    that refuses the zip or only skips the member. Raises ValueError for more than max_entries entries or a member over its limit."""
    infos = z.infolist()
    if len(infos) > max_entries: raise ValueError(f"zip has {len(infos)} entries (limit {max_entries})")
    members, unsafe = {}, []
    for i in infos:
        if unsafe_name(i.filename): unsafe.append(i.filename); continue
        if i.is_dir(): continue
        if i.file_size > max_bytes(i.filename): raise ValueError(f"{i.filename[:80]} is too large")
        members[i.filename] = i
    return members, unsafe


def import_phone_zip(data: bytes):
    """A phone corrections zip: a member with an unsafe name is skipped, an oversized member or too many entries refuse the zip."""
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ValueError("not a zip file")
    members, _ = zip_members(z, MAX_ZIP_ENTRIES, lambda name: MAX_ZIP_MEMBER)
    return import_phone(z.read, set(members))


def import_phone_folder(folder):
    folder = Path(folder).resolve()
    names = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}
    return import_phone(lambda n: (folder / n).read_bytes(), names)


def import_label_studio(export: bytes, crops_root=None):
    """Label Studio JSON export -> labels for existing crops (work/crops by default)."""
    crops_root = Path(crops_root) if crops_root else HERE.parent / "work" / "crops"
    tasks = json.loads(export)
    if not isinstance(tasks, list): raise ValueError("expected the JSON export (a list of tasks)")
    rows, skipped = [], []
    for t in tasks:
        name = Path(str((t.get("data") or {}).get("image", ""))).name
        m = LSNAME.match(name)
        if not m: skipped.append({"task": t.get("id"), "reason": f"file name {name!r} is not <field>_<col>_<page>.png"}); continue
        anns = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
        if not anns: skipped.append({"task": t.get("id"), "reason": "no annotation"}); continue
        try:
            text = next(v for r in anns[-1].get("result", []) if r.get("type") == "textarea" for v in r["value"]["text"])
            label = _clean_label(text)
        except (StopIteration, KeyError, ValueError) as e:
            skipped.append({"task": t.get("id"), "reason": f"no usable text ({e})"}); continue
        if not (crops_root / m["row"] / m["col"] / f"{m['page']}.png").exists():
            skipped.append({"task": t.get("id"), "reason": "no matching crop in work/crops"}); continue
        rows.append({"page": m["page"], "row": m["row"], "col": m["col"], "label": label, "crop": "", "source": "label-studio",
                     "pack": "", "pack_version": "", "created": time.strftime("%Y-%m-%d %H:%M")})
    added, changed = _merge(rows)
    return {"tasks": len(tasks), "imported": len(rows), "new": added, "changed": changed, "skipped": skipped}


def summary():
    rows = read_imported(); by = {}
    for r in rows:
        k = (r["source"], r["pack"] or "-", r["pack_version"] or "-"); by[k] = by.get(k, 0) + 1
    return {"total": len(rows), "by_source": [{"source": s, "pack": p, "pack_version": v, "labels": n} for (s, p, v), n in sorted(by.items())]}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if cmd == "import-phone":
        a = Path(sys.argv[2]); print(json.dumps(import_phone_folder(a) if a.is_dir() else import_phone_zip(a.read_bytes()), indent=1))
    elif cmd == "import-ls": print(json.dumps(import_label_studio(Path(sys.argv[2]).read_bytes()), indent=1))
    else: print(json.dumps(summary(), indent=1))
