"""What a reviewer needs beside a card-scan label, and the one action the review screen adds for it. Local only.

A card-scan label (import_scans.py) is the value a health worker left unchanged or typed in the app; nobody has checked it against the
card. For each such cell this module gathers the evidence there is, so the review screen can show it and put the cells most likely
wrong first:

    origin        what the app reported: "unchanged" or "corrected" (labels_imported.csv)
    model_value   what the online model put in the form                         } studio/imports/scan_signals.csv, written at import
    vote_values   the model's independent reads of the cell, "a | b | c"        } from the bundle's per-field entries
    votes_agree   1 when those reads were all the same, 0 when not, "" unknown  }
    reader_text   what this Studio's own newest reader of the card says about the stored crop, with its confidence
                  (studio/imports/scan_reader.csv: read once per cell and reader, like suggest.py's suggestions)
    referee_text  the digits the digit referee (referee.py) reads in a number, date or BP cell, and whether they match the label's digits:
                  True, False, or None when it is unsure (studio/imports/scan_referee.csv, read once per cell and weights file)
    agreed        the votes agree, the reader or the referee says the same as the label, and neither of them says something else

Order ("priority"): cells whose votes disagree, then cells the reader reads differently from the label, then cells the referee reads
differently, then cells with no second opinion, then agreed cells; inside each group active.queue_order takes one cell per field in
turn, least confident first.

`relabel` is the reviewer writing what the card really says: the imported label is replaced, marked origin "reviewed" (a later
re-import of the same bundle leaves it alone) and approved in review.csv under the reviewer's initials.

None of this trains anything by itself: cards.labels still returns a scan label only once it is approved.
"""
import csv

import active, cards, corrections, labeling, review

SIG_COLS = ["page", "row", "col", "model_value", "vote_values", "votes_agree"]
READ_COLS = ["page", "row", "col", "text", "confidence", "reader"]
REF_COLS = ["page", "row", "col", "text", "confidence", "glyphs", "weights"]
MAX_SIGNAL = 120                    # characters kept of a model value or of the votes
PRIORITY = ("votes disagree", "reader reads it differently", "referee reads it differently", "no second opinion", "agreed")


def _sig_path(): return corrections.IMPORTS / "scan_signals.csv"
def _read_path(): return corrections.IMPORTS / "scan_reader.csv"
def _ref_path(): return corrections.IMPORTS / "scan_referee.csv"


def _load(path):
    if not path.exists(): return {}
    with open(path, newline="") as fh:
        return {(r["page"], r["row"], r["col"]): r for r in csv.DictReader(fh)}


def _store(path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows({c: r.get(c, "") for c in cols} for r in rows)
    tmp.replace(path)


def _agree(v):
    """The bundle's votes_agree as "1", "0" or "" (unknown): it arrives as a number, a boolean or text."""
    if isinstance(v, bool): return "1" if v else "0"
    s = str(v).strip().lower() if v is not None else ""
    return "1" if s in ("1", "true") else "0" if s in ("0", "false") else ""


def signal_row(page, field, col, entry):
    """The scan_signals.csv row of one bundle field entry."""
    text = lambda v: "" if v is None else str(v).replace("\n", " ").replace("\r", " ")[:MAX_SIGNAL]
    return {"page": page, "row": field, "col": col, "model_value": text(entry.get("model_value")), "vote_values": text(entry.get("vote_values")),
            "votes_agree": _agree(entry.get("votes_agree"))}


def write_signals(rows):
    """Keep the newest signals per cell (a re-import replaces a cell's row). -> how many rows were written."""
    if not rows: return 0
    cur = _load(_sig_path())
    for r in rows: cur[(r["page"], r["row"], r["col"])] = r
    _store(_sig_path(), SIG_COLS, cur.values()); return len(rows)


def drop_pages(pages):
    """Delete the stored signals and reader reads of these pages (a purged scan)."""
    pages = set(pages)
    for path, cols in ((_sig_path(), SIG_COLS), (_read_path(), READ_COLS), (_ref_path(), REF_COLS)):
        cur = _load(path)
        if any(k[0] in pages for k in cur): _store(path, cols, [r for k, r in cur.items() if k[0] not in pages])


def signals():
    return _load(_sig_path())


def agreed_cells(card):
    """{(page,row,col)} of the card's labeled card-scan cells that are "agreed" (see the module text) by the stored evidence alone: the
    signals kept at import, the cached reader reads and referee reads. Nothing is read here, so a cell read by no reader yet is not agreed."""
    scans = scan_rows(card); sigs = signals(); reads = _load(_read_path()); refs = _load(_ref_path())
    out = set()
    import referee
    for k, (row, _) in scans.items():
        label = (row.get("label") or "").strip()
        if not label: continue
        read = reads.get(k); ref = refs.get(k)
        r = None if ref is None else {"text": ref["text"], "confidence": float(ref["confidence"] or 0), "glyphs": int(ref["glyphs"] or 0)}
        if evidence(label, row, sigs.get(k), None if read is None else {"text": read["text"], "confidence": float(read["confidence"] or 0), "reader": read["reader"]},
                    None if r is None else {**r, "agrees": referee.verdict(label, r)})["agreed"]:
            out.add(k)
    return out


def scan_rows(card):
    """{(page,row,col): (labels_imported.csv row, crop path)} of the card's card-scan cells."""
    return {(r["page"], r["row"], r["col"]): (r, crop) for r, crop in cards._imported(card) if r.get("source") == corrections.SCAN_SOURCE}


def reader_reads(card, keys):
    """{key: {"text", "confidence", "reader"}} for the card-scan cells in `keys`, read by the card's own newest reader. A cell is read
    once per reader and kept in scan_reader.csv. {} when the card has no pack of its own yet, or its cells cannot be read here."""
    import cleanup, suggest
    try:
        own = cards.pack_versions(card)
        if not own: return {}
        pk = cleanup.load_pack(cards.PACKS / f"{cards.pack_id(card)}_v{own[-1]}.cardpack")
        cached = _load(_read_path()); scans = scan_rows(card)
        todo = [(k, scans[k][1]) for k in keys if k in scans and scans[k][1] and (k not in cached or cached[k]["reader"] != pk.name)]
        if todo:
            for r in suggest.read_cells(pk, card, todo, app=True): cached[(r["page"], r["row"], r["col"])] = {**r, "reader": pk.name}          # as the app reads the cell
            _store(_read_path(), READ_COLS, cached.values())
        return {k: {"text": cached[k]["text"], "confidence": float(cached[k]["confidence"] or 0), "reader": cached[k]["reader"]}
                for k in keys if k in cached and cached[k]["reader"] == pk.name}
    except (KeyError, ValueError, OSError):
        return {}


def referee_reads(card, keys):
    """{key: {"text", "confidence", "glyphs", "agrees"}} for the number, date and BP card-scan cells in `keys`, read by the digit referee
    (referee.py). A cell is read once per weights file and kept in scan_referee.csv. {} without the referee's weights or torch."""
    import referee
    try:
        if not referee.available(): return {}
        kinds = {f["key"]: f["kind"] for f in cards.fields(card)}; scans = scan_rows(card)
        st = referee.weights_path().stat(); wid = f"{st.st_size}-{int(st.st_mtime)}"
        cached = _load(_ref_path())
        todo = [k for k in keys if k in scans and scans[k][1] and kinds.get(k[1]) in referee.KINDS and (k not in cached or cached[k]["weights"] != wid)]
        if todo:
            import cv2
            for k in todo:
                g = cv2.imread(str(scans[k][1]), cv2.IMREAD_GRAYSCALE)
                if g is None: continue
                r = referee.read(g); cached[k] = {"page": k[0], "row": k[1], "col": k[2], **r, "weights": wid}
            _store(_ref_path(), REF_COLS, cached.values())
        out = {}
        for k in keys:
            if k in cached and cached[k]["weights"] == wid:
                r = {"text": cached[k]["text"], "confidence": float(cached[k]["confidence"] or 0), "glyphs": int(cached[k]["glyphs"] or 0)}
                out[k] = {**r, "agrees": referee.verdict(scans[k][0]["label"], r)}
        return out
    except (ImportError, KeyError, ValueError, OSError, RuntimeError):
        return {}


def evidence(label, row, sig, read, ref=None):
    """What the review screen shows for one card-scan cell, and its priority group (index into PRIORITY). ref: referee_reads' entry or None."""
    agree = (sig or {}).get("votes_agree", "")
    same = None if read is None else read["text"] == label
    ref_says = None if ref is None else ref["agrees"]
    agreed = agree == "1" and same is not False and ref_says is not False and (same is True or ref_says is True)
    priority = 0 if agree == "0" else 1 if same is False else 2 if ref_says is False else 4 if agreed else 3
    return {"source": "scan", "origin": row.get("origin") or "", "model_value": (sig or {}).get("model_value", ""), "vote_values": (sig or {}).get("vote_values", ""),
            "votes_agree": {"1": True, "0": False}.get(agree), "reader_text": None if read is None else read["text"],
            "reader_confidence": None if read is None else round(read["confidence"], 4), "reader": None if read is None else read["reader"],
            "referee_text": None if ref is None else ref["text"], "referee_agrees": ref_says,
            "agreed": agreed, "priority": priority, "priority_reason": PRIORITY[priority]}


def enrich(card, cells, only_scan=False, order="field"):
    """review.queue's cells with the evidence of every card-scan cell added. only_scan: leave the other cells out.
    order "priority": the groups of PRIORITY in turn (cells that are not from a card scan come last, in their own order)."""
    scans = scan_rows(card); sigs = signals()
    keys = [(c["page"], c["field"], c["col"]) for c in cells]
    reads = reader_reads(card, [k for k in keys if k in scans]); refs = referee_reads(card, [k for k in keys if k in scans])
    out = []
    for c, k in zip(cells, keys):
        if k in scans: out.append({**c, **evidence(c["label"], scans[k][0], sigs.get(k), reads.get(k), refs.get(k))})
        elif not only_scan: out.append({**c, "source": ""})
    if order != "priority": return out
    ordered = []
    for p in range(len(PRIORITY)):
        group = [dict(c, _score=1.0 - (c["reader_confidence"] or 0.0)) for c in out if c["source"] == "scan" and c["priority"] == p]
        ordered += [{k: v for k, v in c.items() if k != "_score"} for c in active.queue_order(group, "field", "_score")]
    return ordered + [c for c in out if c["source"] != "scan"]


def relabel(card, page, field, col, label, reviewer=""):
    """The reviewer says what the card-scan cell really reads. The label replaces the imported one (origin "reviewed") and is approved.
    -> {page, field, col, label, was, warning}. KeyError when there is no such card-scan cell; ValueError for a label the field cannot hold
    or an empty one (reject the cell instead)."""
    import import_scans
    key = (page, field, col); scans = scan_rows(card)
    if key not in scans: raise KeyError("no such card-scan cell")
    row = scans[key][0]
    new, warning = labeling.validate(import_scans.Card(cards.pack_id(card)).fields[field], label)
    if not new: raise ValueError("the label is empty: reject the cell if it cannot be read")
    was = row["label"]
    corrections._merge([{**{c: row.get(c, "") for c in corrections.CSV_COLS}, "label": new, "status": corrections.PENDING, "origin": corrections.REVIEWED}])
    review.sync(card)
    review.set_status(card, page, field, col, "approved", reviewer, f"corrected by the reviewer (was {was})" if was != new else "confirmed by the reviewer")
    return {"page": page, "field": field, "col": col, "label": new, "was": was, "warning": warning}
