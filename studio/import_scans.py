"""Import a page-level card-scan bundle (the training export of spice_next_ai, leapwell#36) into Studio. Local only.

The bundle is a zip:
    scans.jsonl                   one JSON object per scan: {"scan_id", "card" (a pack id: anc, ncd_brac), "visit_number" (1-based),
                                  "photo" ("photos/<scan_id>.<ext>"), "captured_on", "writer" (a code such as W07, never a name),
                                  "card_recognised", "matched", "fields": [{"key", "model_value", "disposition", "final_value"}], "raw"}
    photos/<scan_id>.<jpg|png|webp>   the photo as taken
`raw` and `card_recognised` are not used here.

Each matched scan's photo is aligned to its card's template and the cells of its visit are cut with the steps scans.py and the phone use
(cleanup.align, cleanup.warp, cleanup.cut_cells, scans.downscale): nothing about alignment or cutting lives in this file. The visit is c<N>
for visit_number N: a column, or a row on a card whose fields run down the columns (scans.visit_of). The cells then go through
corrections.import_phone with source "scan-bundle", so they land in studio/imports/ in the phone-corrections format (labels_imported.csv
plus crops/<field>/<col>/<page>.png) and the writer is recorded for the card. One scan is one page ("ph-" + a hash of card and scan_id).
Importing a bundle again after a grid improves cuts every cell again with the new grid: rows are keyed by (page, field, col), newest wins.

The template: a Studio card whose pack id is the scan's `card` (studio/templates; pack_version = the template version), else the newest
installed .cardpack with that id (cardpack/out; pack_version = the pack's version), which is how `anc` is found.

Label and status from `disposition` (status is the `status` column of labels_imported.csv, see corrections.py and review.py):
    unchanged            label = final_value, pending (a reviewer still has to approve it); an empty final_value is a confirmed blank cell
    corrected            label = final_value, pending as well: the SK typed it, but nobody has checked it against the card (the SK may have
                         entered what was measured today, not what is written). With no final_value it counts as corrected_no_value
    corrected_no_value   no label, queued: corrections.label_queue lists these first
    model_null           no label, unlabelled (the SK left the field as it was, but the model read nothing for it: never a label)
    not_in_telemetry     no label, unlabelled (the app never reported what the SK did with that field, or the scan is unmatched)
An unchanged final_value that the export marks label_usable false, or that its field's checks warn about (labeling.check: a shape, range or
more than labeling.MAX_DECIMALS decimals the card cannot hold, such as a model's 6.76), is not trusted as a label: the cell is queued for a
person instead. `model_value`, `vote_values` and `votes_agree` of each field entry are kept beside the labels (scan_review.py,
studio/imports/scan_signals.csv) for the review screen; `form_field_ids` is not used here. A cell whose label a reviewer has typed
(origin "reviewed") is left as it is by a later import of the same scan and counted under `kept_reviewed`.
A cell of the visit that the scan names no field for is written unlabelled. Each labeled cell keeps its disposition in the `origin`
column. No scan label is trained on or scored against until a reviewer approves it (cards.labels, `scan_labels`): approval comes only
from review.py, never from this import.

Skipped and counted: scans with matched false (`unmatched`: the photo is not aligned or cut and no labels are taken, even when the scan
names fields; the app could not place it on a card, so neither can its labels be trusted), scans whose `card` has no Studio template and no
installed pack (`unknown_card`), photos that do not align or cover less than scans.MIN_COVER percent of the visit's cells (`misaligned`),
and single labels with a character their field cannot hold, longer than labeling.MAX_LABEL characters, an unknown field key or disposition
(`invalid_label`: that cell is not imported). Bangla digits are stored as 0-9. A scan record that is malformed (including a field entry
whose key or disposition is not text, or whose final_value is not text, a number or null) is listed under `rejected`.

Safety: the zip is read in place, never extracted. A bundle with an absolute path, a drive letter, a backslash or `..` in any entry is
refused whole (corrections.zip_members), as is one over MAX_BUNDLE bytes, MAX_ENTRIES entries or MAX_PHOTO bytes per photo. Photos stay in
the zip; only cell crops are written (studio/imports/ is gitignored and refused by tools/leakcheck.py).

HTTP (POST /api/import/scans, server.py): the zip as the body (application/zip) is streamed to an unnamed temporary file, up to
MAX_HTTP_BUNDLE bytes; a multipart/form-data upload (field `bundle`) is parsed in memory, so it is held to the server's MAX_BODY like any
other upload. Use the zip body, or the CLI, for a large bundle.

CLI: python -m studio.import_scans <bundle.zip>
"""
import hashlib, io, json, re, sys, tempfile, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cv2, numpy as np
import cards, cleanup, corrections, gridconv, labeling, review, scan_review, scans

SOURCE = corrections.SCAN_SOURCE
JSONL = "scans.jsonl"
MAX_BUNDLE = 2 * 1024 ** 3            # bytes of zip, however it arrives
MAX_HTTP_BUNDLE = 512 * 1024 ** 2     # bytes of zip sent to the HTTP route as the body (server.py refuses a larger body before reading it)
HTTP_CHUNK = 1024 ** 2                # bytes read from the request at a time while spooling it to disk
MAX_SCANS = 5000
MAX_ENTRIES = 2 * MAX_SCANS + 16      # scans.jsonl, one photo per scan, a little slack for folder entries
MAX_PHOTO = 40 * 1024 ** 2
MAX_JSONL = 64 * 1024 ** 2
PHOTO = re.compile(r"^photos/([A-Za-z0-9][A-Za-z0-9-]{0,63})\.(jpg|jpeg|png|webp)$")
SCAN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,63}$")
STATUS = {"unchanged": corrections.PENDING, "corrected": corrections.PENDING, "corrected_no_value": corrections.QUEUED, "model_null": corrections.UNLABELLED,
          "not_in_telemetry": corrections.UNLABELLED}


class BadBundle(ValueError):
    """The bundle as a whole is refused (unsafe or too large); nothing is imported."""


def open_bundle(src):
    """src: the zip's bytes, a path, or a binary file open for reading. -> (ZipFile, {member name: ZipInfo}) after the safety checks in
    the module text. Raises OSError when a path cannot be read."""
    if isinstance(src, (bytes, bytearray)): size, src = len(src), io.BytesIO(src)
    elif hasattr(src, "read"): size = src.seek(0, 2); src.seek(0)
    else: size = Path(src).stat().st_size
    if size > MAX_BUNDLE: raise BadBundle(f"bundle is larger than {MAX_BUNDLE} bytes")
    try: z = zipfile.ZipFile(src)
    except zipfile.BadZipFile: raise BadBundle("not a zip file")
    try: members, unsafe = corrections.zip_members(z, MAX_ENTRIES, lambda name: MAX_JSONL if name == JSONL else MAX_PHOTO)
    except ValueError as e: raise BadBundle(str(e))
    if unsafe: raise BadBundle(f"unsafe path in bundle: {unsafe[0][:80]!r}")
    if JSONL not in members: raise BadBundle(f"no {JSONL} in the bundle")
    return z, members


class Card:
    """One bundle `card` (a pack id): what cleanup aligns and cuts with, the pack version written with each cell, and every grid field.
    Raises LookupError when there is neither a Studio template nor an installed pack for it."""
    def __init__(self, pack_id):
        studio = cards.card_for_pack(pack_id)
        if studio not in (None, cards.LEGACY) and cards.template_version(studio) is not None:
            self.target = scans.target(studio); known = {f["key"]: f for f in cards.fields(studio)}
        else:
            newest = cards.newest_pack(pack_id)
            if newest is None: raise LookupError(f"no Studio template and no installed pack for card {pack_id!r}")
            self.target = cleanup.load_pack(newest); known = {k: {"key": k, "kind": f["kind"], "range": f.get("range")} for k, f in self.target.spec.items()}
        self.fields = {k: known.get(k, {"key": k, "kind": cards.DEFAULT_KIND, "range": None}) for k in gridconv.field_names(self.target.grid)}
        self.version, self.pack_id = self.target.version, pack_id

    def visit_cells(self, bgr, visit):
        """Align a photo and cut the cells of one visit (the scans.py steps). -> {field: crop}, None when the card has no such visit,
        or the reason the photo is misaligned (str)."""
        bgr = scans.downscale(bgr)
        H, _, why = scans.align_checked(bgr, self.target)
        if why: return why
        aligned, covered = cleanup.warp(bgr, H, self.target)
        cells = scans.visit_cells(aligned, self.target, visit)
        if not cells: return None
        mask = np.concatenate([m.ravel() for m in scans.visit_cells(covered, self.target, visit).values()])
        if scans.coverage(mask) < scans.MIN_COVER: return f"the photo does not cover visit {visit}"
        return cells


def _cell(field, entry):
    """(label, status, origin) for one bundle field entry (None: the scan names no such field). origin: the disposition of a labeled cell
    ("unchanged" or "corrected"), else "". Raises ValueError for an invalid label."""
    if entry is None: return "", corrections.UNLABELLED, ""
    disp = entry.get("disposition")
    if disp not in STATUS: raise ValueError(f"unknown disposition {disp[:24]!r}")
    if STATUS[disp] in corrections.NO_LABEL: return "", STATUS[disp], ""
    value = entry.get("final_value")
    label, warning = labeling.validate(field, "" if value is None else value)
    unchanged = disp == corrections.UNCHANGED
    if label and unchanged and (warning or entry.get("label_usable") is False): return "", corrections.QUEUED, ""
    if label: return label, STATUS[disp], disp
    return "", (corrections.BLANK if unchanged else corrections.QUEUED), ""


def _field_entry(e):
    """Check one entry of a record's `fields`. Raises ValueError when its key or disposition is not text or its final_value is not text, a number or null."""
    if not isinstance(e, dict): raise ValueError("fields must be a list of objects")
    if not isinstance(e.get("key"), str) or not isinstance(e.get("disposition"), str): raise ValueError("a field's key and disposition must be text")
    v = e.get("final_value")
    if v is not None and (isinstance(v, bool) or not isinstance(v, (str, int, float))): raise ValueError("a field's final_value must be text, a number or null")


def _record(rec):
    """Check one scans.jsonl record. -> the record. Raises ValueError with the reason."""
    if not isinstance(rec, dict): raise ValueError("not an object")
    if not SCAN_ID.match(str(rec.get("scan_id", ""))): raise ValueError("bad scan_id")
    if not cards.PACK_ID.match(str(rec.get("card", ""))): raise ValueError("bad card")
    v = rec.get("visit_number")
    if not isinstance(v, int) or isinstance(v, bool) or not 1 <= v <= 99: raise ValueError("visit_number must be 1 to 99")
    w = rec.get("writer") or ""
    if w and not cards.WRITER.match(str(w)): raise ValueError("writer must be a code (letters, digits, _ or -, at most 24), not a name")
    if not isinstance(rec.get("fields", []), list): raise ValueError("fields must be a list of objects")
    for e in rec.get("fields", []): _field_entry(e)
    if not isinstance(rec.get("matched"), bool): raise ValueError("matched must be true or false")
    return rec


class _Import:
    """One import run: the counts, the cards met so far, and the cells waiting for the corrections writer."""
    def __init__(self, scans_total):
        self.out = {"scans": scans_total, "matched": 0, "cells_written": 0, "queued_first": 0, "kept_reviewed": 0,
                    "skipped": {"misaligned": 0, "invalid_label": 0, "unmatched": 0, "unknown_card": 0}, "rejected": []}
        self.cards, self.packs, self.recs, self.crops, self.signals = {}, set(), [], {}, []
        self.reviewed = {(r["page"], r["row"], r["col"]) for r in corrections.read_imported() if r.get("origin") == corrections.REVIEWED}

    def reject(self, line, sid, reason, count=None):
        if count: self.out["skipped"][count] += 1
        self.out["rejected"].append({"line": line, "scan_id": sid, "reason": reason})

    def card(self, pack_id):
        """The Card for a pack id, or the LookupError it raised: either is looked up once per import."""
        if pack_id not in self.cards:
            try: self.cards[pack_id] = Card(pack_id)
            except LookupError as e: self.cards[pack_id] = e
        return self.cards[pack_id]

    def scan(self, n, rec, photo):
        """Cut one matched scan's visit and queue its cells. photo: the photo's bytes."""
        sid, visit = rec["scan_id"], f"c{rec['visit_number']}"
        card = self.card(rec["card"])
        if isinstance(card, LookupError): return self.reject(n, sid, str(card), "unknown_card")
        cells = card.visit_cells(next(scans.pages_from(photo)), visit)
        if cells is None: return self.reject(n, sid, f"visit {rec['visit_number']} is not on the {card.pack_id} card")
        if isinstance(cells, str): return self.reject(n, sid, f"misaligned: {cells}", "misaligned")
        entries = {}
        for e in rec.get("fields", []):
            if e["key"] in cells: entries[e["key"]] = e
            else: self.reject(n, sid, f"field {e['key'][:40]!r} is not on the card", "invalid_label")
        page_key = hashlib.sha256(f"{card.pack_id}:{sid}".encode()).hexdigest()[:16]
        recs, crops = [], {}; page = "ph-" + page_key[:12]       # the page corrections.import_phone names these cells
        for field, crop in cells.items():
            if (page, field, visit) in self.reviewed: self.out["kept_reviewed"] += 1; continue
            if field in entries: self.signals.append(scan_review.signal_row(page, field, visit, entries[field]))
            try: label, status, origin = _cell(card.fields[field], entries.get(field))
            except ValueError as e:
                self.reject(n, sid, f"{field}: {e}", "invalid_label"); continue
            name = f"{page_key}_{field}_{visit}.png"; crops[f"crops/{name}"] = cv2.imencode(".png", crop)[1].tobytes()
            recs.append({"id": hashlib.sha256(f"{page_key}:{field}".encode()).hexdigest()[:16], "pack_id": card.pack_id, "pack_version": int(card.version),
                         "field": field, "col": visit, "label": label, "status": status, "origin": origin, "crop": name,
                         "created": str(rec.get("captured_on") or "")[:10], "card": page_key, "writer": str(rec.get("writer") or "")})
        if len(self.recs) + len(recs) > corrections.MAX_RECORDS: self.flush()
        self.recs += recs; self.crops.update(crops); self.packs.add(card.pack_id)

    def flush(self):
        """Hand the cells gathered so far to corrections.import_phone (the one writer of studio/imports)."""
        scan_review.write_signals(self.signals); self.signals = []
        if not self.recs: return
        mem = dict(self.crops); mem["corrections.jsonl"] = "\n".join(json.dumps(r) for r in self.recs).encode()
        rep = corrections.import_phone(mem.__getitem__, set(mem), source=SOURCE)
        refused = {b["line"] for b in rep["rejected"]}
        self.out["cells_written"] += rep["imported"]
        self.out["queued_first"] += sum(r["status"] == corrections.QUEUED for i, r in enumerate(self.recs, 1) if i not in refused)
        for b in rep["rejected"]: self.reject(None, None, f"cell refused by the corrections writer: {b['reason']}")
        self.recs, self.crops = [], {}


def import_bundle(src):
    """Import a bundle (bytes, a path or an open binary file). -> {scans, matched, cells_written, queued_first, kept_reviewed,
    skipped: {misaligned, invalid_label, unmatched, unknown_card}, rejected}.
    rejected: [{line, scan_id, reason}]: each scan that was not imported and each cell that was refused, with the reason.
    Raises BadBundle when the bundle as a whole is refused."""
    z, members = open_bundle(src)
    with z:
        lines = [l for l in z.read(members[JSONL]).decode("utf-8").splitlines() if l.strip()]
        if len(lines) > MAX_SCANS: raise BadBundle(f"too many scans (limit {MAX_SCANS})")
        run = _Import(len(lines))
        for n, line in enumerate(lines, 1):
            sid = None
            try:
                rec = _record(json.loads(line)); sid = rec["scan_id"]
                if not rec["matched"]: run.out["skipped"]["unmatched"] += 1; continue
                run.out["matched"] += 1
                m = PHOTO.match(str(rec.get("photo", "")))
                if not m or m[1] != sid or m[0] not in members: raise ValueError("photo missing or not photos/<scan_id>.<jpg|png|webp>")
                run.scan(n, rec, z.read(members[m[0]]))
            except (ValueError, UnicodeDecodeError) as e:      # json.JSONDecodeError is a ValueError
                run.reject(n, sid, str(e))
        run.flush()
    for pack_id in run.packs: _sync_review(pack_id)
    return run.out


def import_stream(fh, size):
    """Import a bundle of `size` bytes read from a stream (the HTTP request body), spooled to an unnamed temporary file so it is never held
    in memory whole. Raises BadBundle when size is over MAX_HTTP_BUNDLE or the stream ends early."""
    if size > MAX_HTTP_BUNDLE: raise BadBundle(f"bundle is larger than {MAX_HTTP_BUNDLE} bytes: use the CLI")
    with tempfile.TemporaryFile() as tmp:
        left = size
        while left:
            chunk = fh.read(min(HTTP_CHUNK, left))
            if not chunk: raise BadBundle("the upload ended early")
            tmp.write(chunk); left -= len(chunk)
        return import_bundle(tmp)


def _sync_review(pack_id):
    """Bring the card's review.csv up to date (imported labels enter as pending) when the card already has one. A card without
    one is left to review.migrate, which treats imported labels the same way."""
    card = cards.card_for_pack(pack_id)
    if card is not None and review.exists(card): review.sync(card)


def main(argv):
    """CLI: import the bundle named in argv and print the report. Exits with a message (non-zero) when the bundle is refused or unreadable."""
    if len(argv) != 1: sys.exit(__doc__.split("CLI:")[1].strip())
    try: print(json.dumps(import_bundle(Path(argv[0])), indent=1))
    except (BadBundle, OSError) as e: sys.exit(f"refused: {e}")


if __name__ == "__main__":
    main(sys.argv[1:])
