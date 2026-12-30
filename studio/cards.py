"""Card types Studio can train: where each card's labels, cell crops, aligned scans and pack come from. Local only.

`anc` is the first card and keeps its original places (work/labels.csv + labels_new.csv, work/crops, work/aligned; fields from
model_meta.json; pack derived from the latest anc pack). Every other card is a saved Studio template that has a grid. Its data is in
studio/cards/<name>/ (patient data: gitignored):
    labels.csv                     one row per labeled cell, columns: page, row, col, label (row = field key, col = visit c1..cN)
    crops/<row>/<col>/<page>.png   the cell image, same layout as work/crops
    aligned/<page>.png             scans warped onto the template at the grid's resolution (scans.py writes these and the crops)
    scans.csv, cells.csv           what scans.py recorded per scan and per cut cell (which cells have ink)
    writers.csv                    page, writer: who wrote each card, as a code (W07, a clinic id), never a name. Used to keep every card of one
                                   writer on one side of a train/test split (anc: work/writers.csv)
    fields.json                    optional, {"fields": {"<field>": {"kind": "number", "range": [30, 150], "layout": "single"}}}; a field not listed is `text`.
                                   layout (subcells.py): `stacked` for a date written on two lines, `diagonal` for a blood pressure split by a printed diagonal

A cell is always keyed (field, visit). On most cards a field is a grid row and a visit is a grid column; on a card whose grid says
axis "columns" (one row per visit, like the NCD card) the field is the column and visit cN is the N-th row. Files keep the names row / col.

All cards share one class list (model_meta.json) and one pretrained reader; a card only chooses which classes each field may emit."""
import csv, json, re, time
from pathlib import Path

import subcells

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMPLATES, CARDS, PACKS, WORK = HERE / "templates", HERE / "cards", ROOT / "cardpack" / "out", ROOT / "work"
META = ROOT / "model_meta.json"
LEGACY = "anc"
NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
PACK_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
COL = re.compile(r"^c[1-9][0-9]?$")
PAGE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
WRITER = re.compile(r"^[A-Za-z0-9_-]{1,24}$")
MIN_WRITER_UNITS = 5     # a writer-disjoint 5-fold split needs at least this many writers
KINDS = ("number", "date", "bp", "mark", "text")
DEFAULT_KIND = "text"   # the kind of a field fields.json says nothing about
KIND_CHARS = {"number": "-.0123456789", "date": "-./0123456789", "bp": "/0123456789", "mark": "-xy"}   # text = every class
META_KIND = {"numeric": "number", "date": "date", "bp": "bp", "mark": "mark", "text": "text"}
MIN_PAGES = 10          # 5 folds by page, and each fold still needs validation and training pages
CELL_MARGIN = 12
INK_GATE = {"dark_below": 110, "min_dark_pixels": 40, "min_dark_fraction": 0.006}
GRID_LONG_SIDE = 2000   # a card is read at about this many pixels on its long side (the ANC grid is 2338), whatever size the template photo is


def meta():
    return json.loads(META.read_text())


def allowed_idx(kind, classes, blank):
    """Class indices a field of this kind may emit (always includes the blank)."""
    if kind not in KINDS:
        raise ValueError(f"unknown field kind {kind!r} (use one of {', '.join(KINDS)})")
    if kind == "text":
        return list(range(len(classes)))
    return sorted({blank} | {classes.index(c) for c in KIND_CHARS[kind]})


def pack_id(card):
    return card.lower()


def template_version(card):
    """Newest version of the template that has a grid, or None."""
    d = TEMPLATES / card
    vs = sorted((int(p.name[1:]) for p in d.glob("v*") if p.name[1:].isdigit() and (p / "grid.json").exists()), reverse=True) if d.is_dir() else []
    return vs[0] if vs else None


def template_dir(card):
    v = template_version(card)
    if v is None:
        raise ValueError(f"card {card!r} has no template with a saved grid")
    return TEMPLATES / card / f"v{v}"


def pack_grid(card):
    """-> (grid, scale): the template's grid at reading resolution. A template photo is often small (Studio caps it for the editor), so the
    grid is scaled by a whole number and the pack says so in template.grid_scale; scans are warped to this size before cells are cut."""
    g = json.loads((template_dir(card) / "grid.json").read_text())
    k = min(3, max(1, round(GRID_LONG_SIDE / max(g["image_size"]))))
    f = lambda v: round(v * k, 1)
    out = {"image_size": [g["image_size"][0] * k, g["image_size"][1] * k], "rows": g["rows"], "y_ref_top": f(g["y_ref_top"]), "y_ref_bot": f(g["y_ref_bot"]),
           "col_lines_top": [f(v) for v in g["col_lines_top"]], "col_lines_bot": [f(v) for v in g["col_lines_bot"]],
           "row_lines_by_col": [[f(v) for v in col] for col in g["row_lines_by_col"]]}
    if g.get("axis") == "columns": out["axis"], out["cols"] = "columns", g["cols"]
    return out, float(k)


def grid_shape(g):
    """{rows, cols, axis, fields, visits} of a grid, for display."""
    r, c = len(g["rows"]), len(g["col_lines_top"]) - 1; by_col = g.get("axis") == "columns"
    return {"rows": r, "cols": c, "axis": "columns" if by_col else "rows", "fields": c if by_col else r, "visits": r if by_col else c}


def pack_versions(card):
    pid = pack_id(card)
    return sorted(int(p.stem[len(pid) + 2:]) for p in PACKS.glob(f"{pid}_v*.cardpack") if p.stem[len(pid) + 2:].isdigit())


def newest_pack(card):
    """The newest installed .cardpack of a card (or of a pack id with no Studio card), or None when none is installed."""
    vs = pack_versions(card)
    return PACKS / f"{pack_id(card)}_v{vs[-1]}.cardpack" if vs else None


def fields(card):
    """[{key, kind, range, layout}] in grid order (rows, or columns when the grid's fields run down the columns). `anc`: every field in model_meta.json."""
    if card == LEGACY:
        return [{"key": k, "kind": META_KIND[v["type"]], "range": None, "layout": "single"} for k, v in meta()["fields"].items()]
    import gridconv
    rows = gridconv.field_names(json.loads((template_dir(card) / "grid.json").read_text()))
    fp = CARDS / card / "fields.json"
    spec = json.loads(fp.read_text()).get("fields", {}) if fp.exists() else {}
    unknown = sorted(set(spec) - set(rows))
    if unknown:
        raise ValueError(f"fields.json names fields that are not in the grid: {', '.join(unknown)}")
    out = []
    for r in rows:
        s = spec.get(r, {}); kind = s.get("kind", DEFAULT_KIND); rng = s.get("range"); layout = s.get("layout", "single")
        if kind not in KINDS:
            raise ValueError(f"{r}: unknown field kind {kind!r}")
        if rng is not None and (kind != "number" or len(rng) != 2 or not rng[0] < rng[1]):
            raise ValueError(f"{r}: range needs kind number and [low, high]")
        try: subcells.check_layout(kind, layout)
        except ValueError as e: raise ValueError(f"{r}: {e}")
        out.append({"key": r, "kind": kind, "range": rng, "layout": layout})
    return out


def checks(card):
    """The card-level checks a card asks for (cardlogic.py): {"same_day": [fields], "increasing": [fields]}, from "checks" in the card's fields.json; {} when
    it asks for none. Studio-side only: a card pack has no place for them. Every field named must be in the card's grid."""
    fp = CARDS / card / "fields.json"
    if card == LEGACY or not fp.exists(): return {}
    raw = json.loads(fp.read_text()).get("checks") or {}
    unknown = sorted(set(raw) - {"same_day", "increasing"})
    if unknown: raise ValueError(f"fields.json checks: unknown rule {', '.join(unknown)} (same_day, increasing)")
    import cardlogic
    keys = {f["key"] for f in fields(card)}; out = {}
    for rule, names in raw.items():
        names = cardlogic.parse_fields(names); bad = sorted(set(names) - keys)
        if bad: raise ValueError(f"fields.json checks.{rule} names fields that are not in the grid: {', '.join(bad)}")
        if rule == "same_day" and len(names) < 2: raise ValueError("fields.json checks.same_day needs at least two fields")
        out[rule] = names
    return out


HOLDOUT_FRACTION = 0.2
HOLDOUT_MIN_TRAIN_PAGES = MIN_PAGES


def holdout_path(card):
    return (WORK if card == LEGACY else CARDS / card) / "holdout.json"


def holdout(card):
    """The card's held-out test pages, or None: {pages, unit ("writer" or "page"), units, fraction, seed, created, labeled_cells, sets}.
    Reserved once; no training, tuning or comparison reads these pages. `pages` is every held-out page; `sets` lists the named test sets
    they belong to (holdout_sets). The other keys describe the first set, as they did when a card had only one."""
    p = holdout_path(card)
    try: return json.loads(p.read_text())
    except (OSError, ValueError): return None


HOLDOUT_ROLES = ("gate", "forgetting-slice")      # gate: decides whether a candidate ships. forgetting-slice: indicative only (cells an earlier reader trained on)
HOLDOUT_SOURCES = (None, "scan")                   # scan: only pages that came from card scans (import_scans.py)
HOLDOUT_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,23}$")
EXTEND_MIN_NEW_WRITERS = 5


def holdout_sets(card):
    """The card's named test sets: [{name, role, source, pages, unit, units, seen_units, fraction, seed, created, extended}]. A file written
    before sets had names is one set called "main" (role gate)."""
    h = holdout(card)
    if not h: return []
    if h.get("sets"): return h["sets"]
    return [{"name": "main", "role": "gate", "source": None, "pages": h["pages"], "unit": h.get("unit"), "units": h.get("units"), "seen_units": None,
             "fraction": h.get("fraction"), "seed": h.get("seed"), "created": h.get("created"), "extended": []}]


def holdout_pages(card, name=None):
    """Every held-out page, or the pages of one named set (KeyError when the card has no such set)."""
    if name is None:
        h = holdout(card)
        return set(h["pages"]) if h else set()
    for s in holdout_sets(card):
        if s["name"] == name: return set(s["pages"])
    raise KeyError(f"no test set named {name}")


def _write_holdout(card, sets):
    first = sets[0]; pages = sorted({p for s in sets for p in s["pages"]})
    rec = {"pages": pages, "unit": first["unit"], "units": first["units"], "fraction": first["fraction"], "seed": first["seed"], "created": first["created"],
           "labeled_cells": first.get("labeled_cells", 0), "sets": sets}
    p = holdout_path(card); p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1)); tmp.replace(p)
    return rec


def _scan_pages(card):
    import corrections
    return {r["page"] for r, _ in _imported(card) if r.get("source") == corrections.SCAN_SOURCE}


def make_holdout(card, fraction=HOLDOUT_FRACTION, seed=20261103, name="main", role="gate", source=None):
    """Reserve a test set: whole writers when every labeled page has a writer code (and there are enough writers), else whole pages, drawn once with a fixed seed. Refused when a set
    of that name already exists (drawing again after looking would defeat it: delete holdout.json by hand if you really mean to) or when too few pages would be left to train on.
    name: a card may hold several sets, each drawn once from the pages no other set holds. role: "gate" (decides whether a candidate ships)
    or "forgetting-slice" (indicative only: cells an earlier reader trained on). source "scan": drawn only from card-scan pages; since
    labels() returns a scan label only once a reviewer approved it, such a set holds reviewer-verified cells only. -> the set's record."""
    import random
    if not HOLDOUT_NAME.match(name): raise ValueError("a test set's name is lower-case letters, digits, _ or -, starting with a letter (at most 24)")
    if role not in HOLDOUT_ROLES: raise ValueError(f"role must be one of {', '.join(HOLDOUT_ROLES)}")
    if source not in HOLDOUT_SOURCES: raise ValueError("source must be scan or left out")
    sets = holdout_sets(card)
    if any(s["name"] == name for s in sets): raise ValueError("this card already has a test set" + ("" if name == "main" else f" named {name}") + "; drawing a new one after seeing results would make it a tuning set")
    if not 0.05 <= fraction <= 0.5: raise ValueError("the test set is 5% to 50% of the pages")
    rows, _ = labels(card)
    if source == "scan":
        scan = _scan_pages(card); rows = [r for r in rows if r["page"] in scan]
    pages = sorted({r["page"] for r in rows})
    units, unit, n = split_units(card, pages)
    order = sorted(set(units.values())); k = max(1, round(len(order) * fraction))
    if len(order) - k < 5: raise ValueError(f"only {len(order)} {unit}s: a test set would leave fewer than 5 to train and cross-validate on")
    pick = set(random.Random(seed).sample(order, k)); test = sorted(p for p in pages if units[p] in pick)
    if len(pages) - len(test) < HOLDOUT_MIN_TRAIN_PAGES: raise ValueError(f"a test set of {len(test)} pages would leave {len(pages) - len(test)} to train on (need {HOLDOUT_MIN_TRAIN_PAGES})")
    rec = {"name": name, "role": role, "source": source, "pages": test, "unit": unit, "units": k, "seen_units": order if unit == "writer" else None,
           "fraction": fraction, "seed": seed, "created": time.strftime("%Y-%m-%d %H:%M"), "labeled_cells": sum(r["page"] in set(test) for r in rows), "extended": []}
    _write_holdout(card, sets + [rec])
    return rec


def extend_holdout(card, name="main", fraction=HOLDOUT_FRACTION, seed=20261103):
    """Grow a test set with writers that have appeared since it was drawn (or last extended): a share of the NEW writers goes to the test
    set, the rest stay for training. No page already in a set, and no writer the set has seen before, is ever moved, so a reader trained
    earlier stays clean of the pages it was scored on. Needs writer codes on every labeled page and at least EXTEND_MIN_NEW_WRITERS new
    writers. -> {name, added_writers, added_pages, new_writers}."""
    import random
    sets = holdout_sets(card)
    s = next((x for x in sets if x["name"] == name), None)
    if s is None: raise ValueError(f"this card has no test set named {name}: reserve one first")
    if s["unit"] != "writer" or s.get("seen_units") is None: raise ValueError("this test set was drawn by page, not by writer: it cannot be extended with new writers")
    if not 0.05 <= fraction <= 0.5: raise ValueError("the share of new writers that goes to the test set is 5% to 50%")
    rows, _ = labels(card)                                   # pages no set holds yet
    if s.get("source") == "scan":
        scan = _scan_pages(card); rows = [r for r in rows if r["page"] in scan]
    pages = sorted({r["page"] for r in rows})
    units, unit, _ = split_units(card, pages)
    if unit != "writer": raise ValueError("some labeled pages have no writer code: add the codes before extending the test set")
    new = sorted(set(units.values()) - set(s["seen_units"]))
    if len(new) < EXTEND_MIN_NEW_WRITERS: raise ValueError(f"only {len(new)} new writer(s) since this test set was drawn (need {EXTEND_MIN_NEW_WRITERS})")
    k = max(1, round(len(new) * fraction)); pick = set(random.Random(f"{seed}:{len(s['extended'])}").sample(new, k))
    add = sorted(p for p in pages if units[p] in pick)
    s["pages"] = sorted(set(s["pages"]) | set(add)); s["units"] = (s["units"] or 0) + k; s["seen_units"] = sorted(set(s["seen_units"]) | set(new))
    s["labeled_cells"] = s.get("labeled_cells", 0) + sum(r["page"] in set(add) for r in rows)
    s["extended"] = s["extended"] + [{"when": time.strftime("%Y-%m-%d %H:%M"), "writers": sorted(pick), "pages": len(add)}]
    _write_holdout(card, sets)
    return {"name": name, "added_writers": sorted(pick), "added_pages": len(add), "new_writers": len(new)}


def reserve_pages(card, name, pages, role="gate", how=""):
    """Reserve a named test set from pages chosen by a stated rule, not drawn at random (gold.py: the pages that carry almost no labels,
    so reserving them costs training next to nothing). The same promises as make_holdout: refused when the name is taken, when a page is
    not one of the card's or already sits in another set, or when too few labeled pages would be left to train on. `how` says, in words,
    how the pages were chosen; it is kept in the record. -> the set's record."""
    if not HOLDOUT_NAME.match(name): raise ValueError("a test set's name is lower-case letters, digits, _ or -, starting with a letter (at most 24)")
    if role not in HOLDOUT_ROLES: raise ValueError(f"role must be one of {', '.join(HOLDOUT_ROLES)}")
    sets = holdout_sets(card)
    if any(s["name"] == name for s in sets): raise ValueError(f"this card already has a test set named {name}; choosing its pages again after seeing results would make it a tuning set")
    pages = sorted(set(pages))
    if not pages: raise ValueError("no pages to reserve")
    taken = {p for s in sets for p in s["pages"]}; known = set(known_pages(card)) | taken
    if unknown := [p for p in pages if p not in known]: raise ValueError(f"{len(unknown)} page(s) are not this card's (first: {unknown[0]})")
    if both := [p for p in pages if p in taken]: raise ValueError(f"{len(both)} page(s) already sit in another test set (first: {both[0]})")
    rows, _ = labels(card)                                   # labeled cells on pages no set holds yet
    left = {r["page"] for r in rows} - set(pages)
    if len(left) < HOLDOUT_MIN_TRAIN_PAGES: raise ValueError(f"reserving these {len(pages)} pages would leave {len(left)} labeled pages to train on (need {HOLDOUT_MIN_TRAIN_PAGES})")
    rec = {"name": name, "role": role, "source": None, "pages": pages, "unit": "page", "units": len(pages), "seen_units": None, "fraction": None, "seed": None,
           "created": time.strftime("%Y-%m-%d %H:%M"), "labeled_cells": sum(r["page"] in set(pages) for r in rows), "extended": [], "how": str(how)[:300]}
    _write_holdout(card, sets + [rec])
    return rec


def holdout_status(card):
    """For the panel: {exists, pages, unit, units, cells, train_pages} (the numbers of the test set and of what is left to train on)."""
    h = holdout(card); held = set(h["pages"]) if h else set()
    train = {r["page"] for r in labels(card)[0]}; test = {r["page"] for r in labels(card, holdout=True)[0]}
    return {"exists": bool(h), "created": h and h["created"], "unit": h and h["unit"], "units": h and h["units"], "test_pages": len(test), "test_cells": len(labels(card, holdout=True)[0]),
            "train_pages": len(train), "train_cells": len(labels(card)[0]),
            "sets": [{"name": s["name"], "role": s["role"], "source": s.get("source"), "pages": len(s["pages"]), "unit": s["unit"], "created": s["created"], "extended": len(s.get("extended") or [])} for s in holdout_sets(card)]}


def masks(card):
    """{field key: allowed class indices}: what the trainer and the decoder restrict each field to."""
    m = meta()
    if card == LEGACY:
        return {k: sorted(v["allowed_idx"]) for k, v in m["fields"].items()}
    out = {}
    for f in fields(card):
        out[f["key"]] = allowed_idx(f["kind"], m["classes"], m["blank_idx"])
        if f["layout"] != "single":        # the pieces a two-line cell is read as have tighter masks of their own
            for suffix, idx in subcells.piece_masks(f["layout"], m["classes"], m["blank_idx"]).items(): out[f["key"] + suffix] = idx
    return out


def crops_dir(card):
    return WORK / "crops" if card == LEGACY else CARDS / card / "crops"


def aligned_dir(card):
    return WORK / "aligned" if card == LEGACY else CARDS / card / "aligned"


def _imported(card):
    """Labels imported from phones / Label Studio that belong to this card (a phone correction names its pack; Label Studio rows are ANC)."""
    import corrections
    pid = pack_id(card)
    return [(r, str(corrections.IMPORTS / r["crop"]) if r["crop"] else "") for r in corrections.read_imported()
            if (r.get("pack") or LEGACY) == pid]


SCAN_LABELS = ("approved", "agreed", "all")          # which card-scan labels (corrections.SCAN_SOURCE) labels() returns


def imported_crop(card, page, field, col):
    """The stored crop of a cell that came with an import (phone correction, card-scan bundle: studio/imports/crops), or None. Looked up by
    the cell's key among the card's imported rows, so no path is built from the arguments."""
    for r, crop in _imported(card):
        if (r["page"], r["row"], r["col"]) == (page, field, col) and crop and Path(crop).exists(): return Path(crop)
    return None


def labels(card, holdout=False, min_status=None, scan_labels="approved"):
    """-> (rows, problems). rows: [{page,row,col,label,crop}], sorted, one per cell, later sources win (labels.csv, labels_new.csv, imports).
    `anc` rows keep crop "" (the trainer reads work/crops) unless the crop was imported. Other cards carry the crop path and are checked:
    a row whose field is not in the grid, whose crop is missing or whose label has a character the field cannot emit is left out and counted.
    Pages in the card's held-out test set (holdout.json) are NOT returned, so no training, tuning, learning curve or comparison can see them; holdout=True returns only those.
    min_status: None (default, unchanged) returns every labeled cell regardless of review status; "approved" returns only cells
    `review.py` has approved; "pending" returns approved, pending and flagged cells (excludes only rejected). A cell with no row in
    review.csv counts as pending. See `review.sync`/`review.migrate` for how that file gets populated.
    scan_labels: a label that came from a card scan (import_scans.py: the value an SK left or typed in the app, which nobody has checked
    against the card) is returned only once a reviewer approved it ("approved", the default), so training, cross-validation scores, the
    ship gate and every comparison leave unreviewed scan labels out. "agreed" also returns the unreviewed ones the evidence agrees on
    (scan_review.agreed_cells: the model's votes agree and the card reader or the digit referee reads the same). "all" returns every one.
    With "agreed" or "all", trainer.py keeps the unreviewed ones out of the scores. Use "agreed" only once the audit (review.py audit)
    shows agreed labels are right often enough."""
    if scan_labels not in SCAN_LABELS: raise ValueError(f"scan_labels must be one of {', '.join(SCAN_LABELS)}")
    rows, bad = _labels(card)
    held = holdout_pages(card)
    rows = [r for r in rows if r["page"] in held] if holdout else [r for r in rows if r["page"] not in held]
    status = None
    if scan_labels != "all":
        unreviewed = unreviewed_scan_cells(card)
        if unreviewed and scan_labels == "agreed":
            import scan_review
            unreviewed -= scan_review.agreed_cells(card)
        if unreviewed: rows = [r for r in rows if (r["page"], r["row"], r["col"]) not in unreviewed]
    if min_status is not None:
        import review
        status = review.read(card)
        allowed = review.MIN_STATUS_ALLOWS[min_status]
        rows = [r for r in rows if status.get((r["page"], r["row"], r["col"]), {"status": "pending"})["status"] in allowed]
    return rows, bad


def unreviewed_scan_cells(card, imported=None):
    """{(page,row,col)} of the card's labeled card-scan cells that no reviewer has approved (review.csv; a cell with no row there is not approved)."""
    import corrections, review
    imported = _imported(card) if imported is None else imported
    scan = {(r["page"], r["row"], r["col"]) for r, _ in imported if r.get("source") == corrections.SCAN_SOURCE and (r.get("label") or "").strip()}
    if not scan: return set()
    status = review.read(card)
    return {k for k in scan if status.get(k, {}).get("status") != "approved"}


def _labels(card, imported=None):
    """-> (rows, problems) of labels(), before the held-out and review filters. imported: _imported(card), when the caller has read it already."""
    imported = _imported(card) if imported is None else imported
    cells = {}
    if card == LEGACY:
        for f in ("labels.csv", "labels_new.csv"):
            p = WORK / f
            if p.exists():
                for r in csv.DictReader(open(p, newline="")):
                    cells[(r["page"], r["row"], r["col"])] = (r["label"], "")
        for r, crop in imported:
            cells[(r["page"], r["row"], r["col"])] = (r["label"], crop)
        return [{"page": k[0], "row": k[1], "col": k[2], "label": v[0], "crop": v[1]} for k, v in sorted(cells.items()) if v[0].strip() != ""], {}
    p = CARDS / card / "labels.csv"
    if p.exists():
        with open(p, newline="") as fh:
            for r in csv.DictReader(fh):
                cells[(r["page"], r["row"], r["col"])] = (r["label"], "")
    for r, crop in imported:
        cells[(r["page"], r["row"], r["col"])] = (r["label"], crop)
    m = meta(); allowed = {k: {m["classes"][i] for i in v} for k, v in masks(card).items()}
    bn = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    rows, bad = [], {"unknown_field": 0, "bad_cell": 0, "missing_crop": 0, "bad_characters": 0}
    for (page, row, col), (label, crop) in sorted(cells.items()):
        if label.strip() == "":
            continue
        if row not in allowed: bad["unknown_field"] += 1; continue
        if not PAGE.match(page) or not COL.match(col): bad["bad_cell"] += 1; continue
        crop = crop or str(crops_dir(card) / row / col / f"{page}.png")
        if not Path(crop).exists(): bad["missing_crop"] += 1; continue
        if any(c not in allowed[row] for c in label.strip().translate(bn)): bad["bad_characters"] += 1; continue
        rows.append({"page": page, "row": row, "col": col, "label": label, "crop": crop})
    return rows, {k: v for k, v in bad.items() if v}


def pack_field(key, kind, rng, classes, blank, reason="not trained yet", layout="single"):
    e = {"key": key, "kind": kind, "allowed_idx": allowed_idx(kind, classes, blank), "range": list(rng) if rng and kind == "number" else None,
         "min_confidence": 0.5 if kind == "mark" else 0.7, "status": "needs-review", "status_reason": reason}
    if kind == "bp": e["bp"] = {"sys": [70, 220], "dia": [40, 130], "sys_above_dia": True}
    if kind == "mark": e["valid_values"] = ["y", "x", "-"]
    if layout != "single": e["layout"] = layout
    if kind == "bp" and layout == "single": e["decode"] = "grammar"      # a one-line sys/dia is read as the likeliest pressure the field can hold (grammar_decode.dart), not letter by letter
    if layout == "single" and (kind == "date" or (kind == "number" and rng)): e["decode"] = "grammar"      # a ranged number or a date: only values the field can hold (no 62 for a glucose of 6.2)
    return e


def base_members(card):
    """The pack members a training run starts from. `anc`: the latest anc pack. Other cards: built from the template as it is now (template
    image, grid, field kinds), numbered after the card's latest pack, so a grid or field edit reaches the next pack. The reader member is
    empty until the trainer fills it. Match and preprocessing settings are the ANC pack's; they have not been tuned on other cards."""
    import cardpack as cp
    if card == LEGACY:
        newest = newest_pack(LEGACY)
        if newest is None: raise ValueError(f"no {LEGACY} pack is installed")
        return cp.read(newest)
    import cv2
    pid = pack_id(card)
    if not PACK_ID.match(pid):
        raise ValueError(f"card name {card!r} cannot be a pack id (lower-case letters, digits, _ or -, starting with a letter or digit, max 32)")
    d = template_dir(card); m = meta()
    gray = cv2.imread(str(d / "template.png"), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("template image is missing or unreadable")
    th, tw = gray.shape
    if json.loads((d / "grid.json").read_text())["image_size"] != [tw, th]:
        raise ValueError(f"grid is for a different image size than the template ({[tw, th]}): save the grid again")
    grid, scale = pack_grid(card)
    fld = [pack_field(f["key"], f["kind"], f["range"], m["classes"], m["blank_idx"], layout=f["layout"]) for f in fields(card)]
    mem = {"template.png": cv2.imencode(".png", gray)[1].tobytes(), "grid.json": json.dumps(grid, indent=1).encode(),
           "fields.json": json.dumps({"schema": "cardpack-fields/1", "classes": m["classes"], "blank_idx": m["blank_idx"], "fields": fld}, indent=1, ensure_ascii=False).encode(),
           "reader.onnx": b"",
           "fallback.json": json.dumps({"engine": "qwen3-vl", "when": "flagged", "image_px": 256, "prompt": "short", "apply_field_checks": True}, indent=1).encode()}
    man = {"format": "cardpack/1", "id": pid, "version": (pack_versions(card) or [0])[-1], "name": card, "created": time.strftime("%Y-%m-%d"),
           "template": {"file": "template.png", "width": tw, "height": th, "grid_scale": scale},
           "match": {"method": "sift-ransac", "detect_long_side": 1600, "ratio": 0.75, "ransac_px": 4.0, "min_matches": 10, "min_inliers": 40},
           "grid": {"file": "grid.json", "type": "ruled-rows-v1" if grid.get("axis") == "columns" else "ruled-columns-v1", "cell_margin": CELL_MARGIN},
           "preprocess": {"flatten_kernel": 61, "remove_lines": True, "ink_gate": dict(INK_GATE)},
           "reader": {"file": "reader.onnx", "input": {"name": "image", "height": m["img_h"], "width": m["img_w"], "mean": 0.5, "std": 0.5},
                      "output": {"name": "logits", "layout": "TBV"}, "decode": "ctc-greedy-masked", "confidence": "min-char-softmax"},
           "fields": "fields.json", "fallback": "fallback.json", "metrics": {"heldout": None}, "files": {}}
    mem["manifest.json"] = json.dumps(man, indent=1).encode()
    return mem


def describe(card):
    """One row for the card list: what exists for this card and, if it cannot be trained yet, why."""
    out = {"id": card, "pack_id": pack_id(card), "source": "legacy" if card == LEGACY else "template", "template_version": None, "grid": None,
           "labels": {"cells": 0, "pages": 0}, "label_problems": {}, "pack_versions": [], "trainable": False, "blocker": ""}
    try:
        out["pack_versions"] = pack_versions(card)
        if card != LEGACY:
            v = template_version(card)
            if v is None:
                out["blocker"] = "no grid saved for this template yet (Cards tab, Grid)"; return out
            g = json.loads((TEMPLATES / card / f"v{v}" / "grid.json").read_text())
            out["template_version"] = v; out["grid"] = grid_shape(g)
            if not PACK_ID.match(pack_id(card)):
                out["blocker"] = "the template name cannot be used as a pack id"; return out
        elif not out["pack_versions"]:
            out["blocker"] = "no anc pack in cardpack/out to start from"; return out
        rows, problems = labels(card)
        pages = len({r["page"] for r in rows})
        out["labels"] = {"cells": len(rows), "pages": pages}; out["label_problems"] = problems
        if pages < MIN_PAGES:
            out["blocker"] = f"{pages} labeled page(s); training needs at least {MIN_PAGES}"; return out
        out["trainable"] = True
    except (ValueError, OSError, KeyError) as e:
        out["blocker"] = f"{type(e).__name__}: {e}"
    return out


def list_cards():
    names = sorted(d.name for d in TEMPLATES.glob("*") if d.is_dir() and NAME.match(d.name) and d.name != LEGACY) if TEMPLATES.exists() else []
    return [describe(LEGACY)] + [describe(n) for n in names]


def exists(card):
    return card == LEGACY or (bool(NAME.match(card)) and (TEMPLATES / card).is_dir())


def card_for_pack(pid):
    """The Studio card whose pack id is `pid`, or None."""
    return next((c["id"] for c in list_cards() if pack_id(c["id"]) == pid), None)


# ---------------------------------------------------------------- who wrote each card
def writers_path(card):
    return WORK / "writers.csv" if card == LEGACY else CARDS / card / "writers.csv"


def writers(card):
    """{page: writer code}."""
    p = writers_path(card)
    if not p.exists(): return {}
    with open(p, newline="") as fh:
        return {r["page"]: r["writer"] for r in csv.DictReader(fh) if r.get("writer")}


def known_pages(card):
    """Pages of a card that have labels or scans: what a writer can be assigned to."""
    pages = {r["page"] for r in labels(card)[0]}
    p = CARDS / card / "scans.csv"
    if card != LEGACY and p.exists():
        with open(p, newline="") as fh: pages |= {r["page"] for r in csv.DictReader(fh)}
    return sorted(pages)


def set_writers(card, writer, pages):
    """Say that `writer` wrote these pages (an empty writer removes the assignment). A writer is a code, not a name: letters, digits, _ and -,
    at most 24 characters. -> number of pages changed."""
    if writer and not WRITER.match(writer): raise ValueError("a writer is a code of letters, digits, _ or - (at most 24 characters): use W07 or a clinic id, never a name")
    pages = list(pages)
    if not pages: raise ValueError("no pages to assign")
    for pg in pages:
        if not PAGE.match(pg): raise ValueError(f"bad page id {pg!r}")
    cur = writers(card); changed = 0
    for pg in pages:
        if (cur.get(pg) or "") != writer: changed += 1
        if writer: cur[pg] = writer
        else: cur.pop(pg, None)
    p = writers_path(card); p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["page", "writer"]); w.writerows(sorted(cur.items()))
    tmp.replace(p)
    return changed


def pages_between(card, first, last):
    """Known pages from `first` to `last` inclusive, in page order."""
    if first > last: first, last = last, first
    return [p for p in known_pages(card) if first <= p <= last]


def split_units(card, pages):
    """How to keep a train/test split honest. -> ({page: unit}, "writer" | "page", number of units). Every page of one writer is one unit when every
    page given has a writer and there are at least MIN_WRITER_UNITS writers; otherwise each page is its own unit, and the split is by page only."""
    w = writers(card)
    if pages and all(p in w for p in pages) and len({w[p] for p in pages}) >= MIN_WRITER_UNITS:
        return {p: w[p] for p in pages}, "writer", len({w[p] for p in pages})
    return {p: p for p in pages}, "page", len(set(pages))


def writer_status(card):
    """For the Train tab: how many of this card's pages have a writer, and what a split would be by."""
    pages = known_pages(card); w = writers(card); has = [p for p in pages if p in w]
    units, unit, n = split_units(card, [r for r in {r["page"] for r in labels(card)[0]}])
    return {"pages": len(pages), "assigned": len(has), "writers": len({w[p] for p in has}), "split_unit": unit, "units": n, "min_writers": MIN_WRITER_UNITS}
