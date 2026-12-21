"""Import a page-level card-scan bundle (the training export of spice_next_ai, leapwell#36) into Studio. Local only.

The bundle is a zip:
    scans.jsonl                   one JSON object per scan: {"scan_id", "card" (a pack id: anc, ncd_brac), "visit_number" (1-based),
                                  "photo" ("photos/<scan_id>.<ext>"), "captured_on", "writer" (a code such as W07, never a name),
                                  "card_recognised", "matched", "fields": [{"key", "model_value", "disposition", "final_value"}], "raw"}
    photos/<scan_id>.<jpg|png|webp>   the photo as taken
`raw`, `model_value` and `card_recognised` are not used here.

Each matched scan's photo is aligned to its card's template and the cells of its visit are cut with the steps scans.py and the phone use
(cleanup.align, cleanup.warp, cleanup.cut_cells, scans.downscale): nothing about alignment or cutting lives in this file. The visit is c<N>
for visit_number N: a column, or a row on a card whose fields run down the columns (scans._visit). The cells then go through
corrections.import_phone with source "scan-bundle", so they land in studio/imports/ in the phone-corrections format (labels_imported.csv
plus crops/<field>/<col>/<page>.png) and the writer is recorded for the card. One scan is one page ("ph-" + a hash of card and scan_id).
Importing a bundle again after a grid improves cuts every cell again with the new grid: rows are keyed by (page, field, col), newest wins.

The template: a Studio card whose pack id is the scan's `card` (studio/templates; pack_version = the template version), else the newest
installed .cardpack with that id (cardpack/out; pack_version = the pack's version), which is how `anc` is found.

Label and status from `disposition` (status is the `status` column of labels_imported.csv, see corrections.py and review.py):
    unchanged            label = final_value, pending (a reviewer still has to approve it); an empty final_value is a confirmed blank cell
    corrected            label = final_value, approved (a person corrected it in the app); with no final_value it counts as corrected_no_value
    corrected_no_value   no label, queued: corrections.label_queue lists these first
    not_scanned          no label, unlabelled
A cell of the visit that the scan names no field for is written unlabelled. Training uses pending and approved labels; the audit gate
(cards.labels(min_status="approved")) only approved ones.

Skipped and counted: scans with matched false (`unmatched`: not cut, no labels taken), photos that do not align or do not cover the visit
(`misaligned`), and single labels with a character their field cannot hold, longer than 40 characters, an unknown field key or disposition
(`invalid_label`: that cell is not imported). Bangla digits are stored as 0-9. A scan record that is malformed is listed under `rejected`.

Safety: the zip is read in memory, never extracted. A bundle with an absolute path, a drive letter, a backslash or `..` in any entry is
refused whole, as is one over MAX_BUNDLE bytes, MAX_ENTRIES entries or MAX_PHOTO bytes per photo. Photos stay in the zip; only cell crops are
written (studio/imports/ is gitignored and refused by tools/leakcheck.py).

CLI: python -m studio.import_scans <bundle.zip>
"""
import hashlib, io, json, re, sys, zipfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cv2
import cards, cleanup, corrections, labeling, review, scans

SOURCE = "scan-bundle"
JSONL = "scans.jsonl"
MAX_BUNDLE = 2 * 1024 ** 3            # bytes of zip (the CLI path; the HTTP route is capped by server.MAX_BODY first)
MAX_SCANS = 5000
MAX_ENTRIES = 2 * MAX_SCANS + 16      # scans.jsonl, one photo per scan, a little slack for folder entries
MAX_PHOTO = 40 * 1024 ** 2
MAX_JSONL = 64 * 1024 ** 2
MIN_COVER = 0.9                       # share of the visit's cells the photo has to cover, else the scan counts as misaligned
PHOTO = re.compile(r"^photos/([A-Za-z0-9][A-Za-z0-9-]{0,63})\.(jpg|jpeg|png|webp)$")
SCAN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,63}$")
STATUS = {"unchanged": "pending", "corrected": "approved", "corrected_no_value": "queued", "not_scanned": "unlabelled"}
LABELED = ("pending", "approved")


class BadBundle(ValueError):
    """The bundle as a whole is refused (unsafe or too large); nothing is imported."""


def _unsafe(name):
    p = PurePosixPath(name)
    return name.startswith("/") or "\\" in name or re.match(r"^[A-Za-z]:", name) is not None or ".." in p.parts or "\x00" in name


def open_bundle(src):
    """src: the zip's bytes or a path. -> (ZipFile, {member name: ZipInfo}) after the safety checks in the module text."""
    try:
        if isinstance(src, (bytes, bytearray)):
            if len(src) > MAX_BUNDLE: raise BadBundle(f"bundle is larger than {MAX_BUNDLE} bytes")
            z = zipfile.ZipFile(io.BytesIO(src))
        else:
            if Path(src).stat().st_size > MAX_BUNDLE: raise BadBundle(f"bundle is larger than {MAX_BUNDLE} bytes")
            z = zipfile.ZipFile(src)
    except zipfile.BadZipFile:
        raise BadBundle("not a zip file")
    infos = z.infolist()
    if len(infos) > MAX_ENTRIES: raise BadBundle(f"bundle has {len(infos)} entries (limit {MAX_ENTRIES})")
    members = {}
    for i in infos:
        if _unsafe(i.filename): raise BadBundle(f"unsafe path in bundle: {i.filename[:80]!r}")
        if i.is_dir(): continue
        if i.file_size > (MAX_JSONL if i.filename == JSONL else MAX_PHOTO): raise BadBundle(f"{i.filename[:80]} is too large")
        members[i.filename] = i
    if JSONL not in members: raise BadBundle(f"no {JSONL} in the bundle")
    return z, members


class Card:
    """One bundle `card` (a pack id): what cleanup aligns and cuts with, the pack version written with each cell, and the fields."""
    def __init__(self, pack_id):
        studio = corrections.card_for_pack(pack_id)
        if studio not in (None, cards.LEGACY) and cards.template_version(studio) is not None:
            self.target = scans.target(studio); self.version = self.target.version
            self.fields = {f["key"]: f for f in cards.fields(studio)}
        else:
            versions = cards.pack_versions(pack_id)
            if not versions: raise LookupError(f"no Studio template and no installed pack for card {pack_id!r}")
            self.target = cleanup.load_pack(cards.PACKS / f"{pack_id}_v{versions[-1]}.cardpack"); self.version = self.target.version
            self.fields = {k: {"key": k, "kind": f["kind"], "range": f.get("range")} for k, f in self.target.spec.items()}
        self.pack_id = pack_id

    def visit_cells(self, bgr, visit):
        """Align a photo and cut the cells of one visit. -> {field: crop}, or a reason the photo is misaligned (str)."""
        bgr = scans.downscale(bgr)
        H, inliers, bad = cleanup.align(bgr, self.target)
        if H is None or bad or inliers < scans.MIN_INLIERS: return bad or f"only {inliers} matching features, needs {scans.MIN_INLIERS}"
        aligned, covered = cleanup.warp(bgr, H, self.target)
        cells = {f: crop for ri, c, f, crop in cleanup.cut_cells(aligned, self.target, "none") if scans._visit(self.target, ri, c) == visit}
        if not cells: return None
        cover = [float((m != 0).mean()) for ri, c, f, m in cleanup.cut_cells(covered, self.target, "none") if scans._visit(self.target, ri, c) == visit]
        if sum(cover) / len(cover) < MIN_COVER: return f"the photo does not cover visit {visit}"
        return cells


def label_for(field, value):
    """The label a final value becomes: Bangla digits as 0-9, spaces collapsed. Raises ValueError when the field cannot hold it."""
    v = labeling.normalize(value if isinstance(value, str) else "" if value is None else str(value))
    if len(v) > corrections.MAX_LABEL: raise ValueError(f"longer than {corrections.MAX_LABEL} characters")
    if v:
        err, _ = labeling.check(field, v)
        if err: raise ValueError(err)
    return v


def _cell(field, entry):
    """(label, status) for one bundle field entry (None: the scan names no such field). Raises ValueError for an invalid label."""
    if entry is None: return "", "unlabelled"
    disp = entry.get("disposition")
    if disp not in STATUS: raise ValueError(f"unknown disposition {str(disp)[:24]!r}")
    if disp in ("corrected_no_value", "not_scanned"): return "", STATUS[disp]
    label = label_for(field, entry.get("final_value"))
    if label: return label, STATUS[disp]
    return "", ("blank" if disp == "unchanged" else "queued")


def _record(rec):
    """Check one scans.jsonl record. -> the record. Raises ValueError with the reason."""
    if not isinstance(rec, dict): raise ValueError("not an object")
    if not SCAN_ID.match(str(rec.get("scan_id", ""))): raise ValueError("bad scan_id")
    if not cards.PACK_ID.match(str(rec.get("card", ""))): raise ValueError("bad card")
    v = rec.get("visit_number")
    if not isinstance(v, int) or isinstance(v, bool) or not 1 <= v <= 99: raise ValueError("visit_number must be 1 to 99")
    w = rec.get("writer") or ""
    if w and not cards.WRITER.match(str(w)): raise ValueError("writer must be a code (letters, digits, _ or -, at most 24), not a name")
    if not isinstance(rec.get("fields", []), list) or not all(isinstance(f, dict) for f in rec.get("fields", [])): raise ValueError("fields must be a list of objects")
    if not isinstance(rec.get("matched"), bool): raise ValueError("matched must be true or false")
    return rec


class _Import:
    """One import run: the counts, the cards met so far, and the cells waiting for the corrections writer."""
    def __init__(self, scans_total):
        self.out = {"scans": scans_total, "matched": 0, "cells_written": 0, "queued_first": 0,
                    "skipped": {"misaligned": 0, "invalid_label": 0, "unmatched": 0}, "rejected": []}
        self.cards, self.packs, self.recs, self.crops = {}, set(), [], {}

    def reject(self, line, sid, reason, count=None):
        if count: self.out["skipped"][count] += 1
        self.out["rejected"].append({"line": line, "scan_id": sid, "reason": reason})

    def card(self, pack_id):
        if pack_id not in self.cards: self.cards[pack_id] = Card(pack_id)
        return self.cards[pack_id]

    def scan(self, n, rec, photo):
        """Cut one matched scan's visit and queue its cells. photo: the photo's bytes."""
        sid, visit = rec["scan_id"], f"c{rec['visit_number']}"
        try: card = self.card(rec["card"])
        except LookupError as e: return self.reject(n, sid, str(e), "misaligned")
        cells = card.visit_cells(next(scans.pages_from(photo)), visit)
        if cells is None: return self.reject(n, sid, f"visit {rec['visit_number']} is not on the {card.pack_id} card")
        if isinstance(cells, str): return self.reject(n, sid, f"misaligned: {cells}", "misaligned")
        entries = {}
        for e in rec.get("fields", []):
            if e.get("key") in cells: entries[e["key"]] = e
            else: self.reject(n, sid, f"field {str(e.get('key'))[:40]!r} is not on the card", "invalid_label")
        page_key = hashlib.sha256(f"{card.pack_id}:{sid}".encode()).hexdigest()[:16]
        recs, crops = [], {}
        for field, crop in cells.items():
            try: label, status = _cell(card.fields.get(field, {"key": field, "kind": "text", "range": None}), entries.get(field))
            except ValueError as e:
                self.reject(n, sid, f"{field}: {e}", "invalid_label"); continue
            name = f"{page_key}_{field}_{visit}.png"; crops[f"crops/{name}"] = cv2.imencode(".png", crop)[1].tobytes()
            recs.append({"id": hashlib.sha256(f"{page_key}:{field}".encode()).hexdigest()[:16], "pack_id": card.pack_id, "pack_version": int(card.version),
                         "field": field, "col": visit, "label": label, "status": status, "crop": name,
                         "created": str(rec.get("captured_on") or "")[:10], "card": page_key, "writer": str(rec.get("writer") or "")})
        if len(self.recs) + len(recs) > corrections.MAX_RECORDS: self.flush()
        self.recs += recs; self.crops.update(crops); self.packs.add(card.pack_id)

    def flush(self):
        """Hand the cells gathered so far to corrections.import_phone (the one writer of studio/imports)."""
        if not self.recs: return
        mem = dict(self.crops); mem["corrections.jsonl"] = "\n".join(json.dumps(r) for r in self.recs).encode()
        rep = corrections.import_phone(mem.__getitem__, set(mem), source=SOURCE)
        refused = {b["line"] for b in rep["rejected"]}
        self.out["cells_written"] += rep["imported"]
        self.out["queued_first"] += sum(r["status"] == "queued" for i, r in enumerate(self.recs, 1) if i not in refused)
        for b in rep["rejected"]: self.reject(None, None, f"cell refused by the corrections writer: {b['reason']}")
        self.recs, self.crops = [], {}


def import_bundle(src):
    """Import a bundle (bytes or a path). -> {scans, matched, cells_written, queued_first, skipped: {misaligned, invalid_label, unmatched}, rejected}.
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


def _sync_review(pack_id):
    """Bring the card's review.csv up to date (approved imports enter as approved) when the card already has one. A card without
    one is left to review.migrate, which honours the imported statuses too."""
    card = corrections.card_for_pack(pack_id)
    if card is not None and review._path(card).exists(): review.sync(card)


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__.split("CLI:")[1].strip())
    try: print(json.dumps(import_bundle(Path(sys.argv[1])), indent=1))
    except BadBundle as e: sys.exit(f"refused: {e}")
