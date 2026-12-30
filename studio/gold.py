"""Gold labels: a frozen set of pages whose cells two people read blind, to score a reader against what the card really says.

Why: almost every number, date and blood-pressure label a card has today was written by a model and accepted by people who do not read
the script. A reader scored on those labels is scored on agreement with a model. Gold cells are read by two readers of the script, each
without seeing any label, any model read or the other's answer; a third settles the cells they disagree on.

    python gold.py freeze CARD [--max-labeled 3]     reserve the gold pages as the test set "gold" (once)
    python gold.py status CARD                       pages, cells to read, how many each reader has read
    python gold.py report CARD                       how often two readers agree (and Cohen's kappa), what is left for a third reader
    python gold.py score CARD PACK.cardpack --by XX  read the gold cells with a pack's reader, the way the app does; one logged look

Which pages: every scanned page that carries at most `--max-labeled` labeled cells. Those pages hold most of the card's unlabeled
handwriting and almost none of its training labels, so reserving them costs training next to nothing. Once frozen, cards.labels() leaves
them out, so no training run, cross-validation or comparison can read a gold page (cards.reserve_pages).

Which cells: every cell of a number, date or blood-pressure field on a gold page that scans.py found ink in (cells.csv), plus a fixed
sample of cells it found none in, so a value a reader invents on an empty cell is counted too. The list is written once
(gold_cells.json) and does not move afterwards.

Reading: the Review tab's "Gold (blind)" list shows one crop at a time and nothing else. A reader types what the cell says, or marks it
empty or unreadable. Reads are kept per reader in gold_reads.csv. A cell's gold label is the answer two readers gave independently;
when the first two differ, a third reads it (still blind) and the label is whatever two of the three agree on. A cell no two readers
agree on has no gold label and is left out of every score.

Scoring: the pack's own reader reads the gold crops the way the phone app does (appscore.py). The pack never trained on a gold page,
so this is a held-out score. A cell that also carries a training-era label is left out. Every look is logged (gold_looks.json): a test
set looked at many times turns into a tuning set.
"""
import argparse, csv, hashlib, json, random, re, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "work_phaseA")); sys.path.insert(0, str(HERE.parent / "cardpack")); sys.path.insert(0, str(HERE))
import cards

SET = "gold"
MAX_LABELED = 3
HARD_KINDS = ("number", "date", "bp")
BLANK_SAMPLE, BLANK_SEED = 300, 7
READER = re.compile(r"^[A-Za-z]{2,6}$")                  # initials, never a name
NOTES = ("", "empty", "unreadable")
READ_COLS = ["page", "row", "col", "reader", "text", "note", "when"]
# A field may be read by the app again when, on gold cells, the wrong values it would put in the form without telling anyone stay under
# this many per 100 (one-sided 95% upper bound, pages resampled). Haemoglobin and glucose drive clinical decisions and get a tighter one.
MIN_CELLS, MIN_PAGES = 140, 30
SILENT_MAX, SILENT_MAX_CRITICAL, FLAGS_MAX, ALWAYS_FLAGGED_WRONG_MAX = 5.0, 3.0, 30.0, 15.0
CRITICAL = frozenset({"hemoglobin", "glucose"})
BOOT = 2000


def _card_dir(card):
    """studio/cards/<card> for a card Studio knows by that folder; ValueError otherwise (the legacy card has no scans to draw from)."""
    if not cards.NAME.match(card or "") or card == cards.LEGACY: raise ValueError("gold pages are drawn from a card's scans: name a card under studio/cards")
    for d in sorted(cards.CARDS.iterdir()) if cards.CARDS.is_dir() else []:
        if d.is_dir() and d.name == card: return d
    raise ValueError("bad card name")


def _read(card, name):
    p = _card_dir(card) / name
    if not p.exists(): return []
    with open(p, newline="") as fh: return list(csv.DictReader(fh))


def candidates(card, max_labeled=MAX_LABELED):
    """Scanned pages with at most `max_labeled` labeled cells, sorted. Counts every label the card has, whatever its review status."""
    if not 0 <= max_labeled <= 20: raise ValueError("max-labeled is 0 to 20")
    scanned = sorted({r["page"] for r in _read(card, "scans.csv")})
    if not scanned: raise ValueError("this card has no scans")
    labeled = {}
    for r in cards._labels(card)[0]: labeled[r["page"]] = labeled.get(r["page"], 0) + 1
    return [p for p in scanned if labeled.get(p, 0) <= max_labeled]


def hard_fields(card):
    return {f["key"] for f in cards.fields(card) if f["kind"] in HARD_KINDS}


def _pages(card):
    try: return cards.holdout_pages(card, SET)
    except KeyError: return set()


def cells(card):
    """[(page, field, col)] with ink to read: the inked number, date and BP cells on the gold pages, sorted. [] before the freeze."""
    pages = _pages(card); hard = hard_fields(card)
    return sorted({(r["page"], r["row"], r["col"]) for r in _read(card, "cells.csv") if r["page"] in pages and r["row"] in hard and r.get("ink") == "1"})


def tasks(card):
    """Every cell a reader is shown: cells() plus the fixed sample of cells scans.py found no ink in. Written once to gold_cells.json."""
    if not _pages(card): return []
    p = _card_dir(card) / "gold_cells.json"
    if p.exists(): return [tuple(c) for c in json.loads(p.read_text())["cells"]]
    pages = _pages(card); hard = hard_fields(card)
    empty = sorted({(r["page"], r["row"], r["col"]) for r in _read(card, "cells.csv") if r["page"] in pages and r["row"] in hard and r.get("ink") == "0"
                    and (_card_dir(card) / "crops" / r["row"] / r["col"] / f"{r['page']}.png").exists()})
    pick = sorted(random.Random(BLANK_SEED).sample(empty, min(BLANK_SAMPLE, len(empty))))
    out = sorted(set(cells(card)) | set(pick))
    tmp = p.with_suffix(".json.tmp"); tmp.write_text(json.dumps({"made": time.strftime("%Y-%m-%d %H:%M"), "inked": len(cells(card)), "empty_sample": len(pick), "cells": out})); tmp.replace(p)
    return out


def freeze(card, max_labeled=MAX_LABELED):
    """Reserve the gold pages. -> {set, pages, cells, labeled_cells_given_up}. ValueError when the card already has a gold set."""
    pages = candidates(card, max_labeled)
    rec = cards.reserve_pages(card, SET, pages, role="gate", how=f"every scanned page with at most {max_labeled} labeled cells (gold.py freeze)")
    return {"set": rec["name"], "pages": len(rec["pages"]), "cells": len(cells(card)), "labeled_cells_given_up": rec["labeled_cells"]}


# ---- blind reads --------------------------------------------------------------------------------------------------------------------
def reads(card):
    """{(page, field, col): {reader: (text, note)}}: each reader's last answer for each cell."""
    out = {}
    for r in _read(card, "gold_reads.csv"): out.setdefault((r["page"], r["row"], r["col"]), {})[r["reader"]] = (r["text"], r.get("note", ""))
    return out


def _reader(reader):
    if not READER.match(reader or ""): raise ValueError("reader is 2 to 6 letters: initials, never a name")
    return reader.upper()


def disputed(card, got=None):
    """Cells two readers have answered differently and no two readers agree on yet: what a third reader settles."""
    got = reads(card) if got is None else got
    return sorted(k for k, by in got.items() if len(by) >= 2 and _agreed(by) is None)


def _agreed(by):
    """The answer at least two readers gave, or None."""
    seen = {}
    for ans in by.values(): seen[ans] = seen.get(ans, 0) + 1
    best = [a for a, n in seen.items() if n >= 2]
    return best[0] if len(best) == 1 else None


def next_cells(card, reader, limit=1, only_disputed=False):
    """What a reader is shown next, and how far they are. -> {cells: [{page, field, col, kind}], done, total}. Blind by construction: a cell
    carries its place and its field's kind and nothing else (no label, no model read, no other reader's answer). only_disputed: a third
    reader's list, the cells the first two differ on. Cells come field by field so a reader stays in one kind of value."""
    who = _reader(reader); got = reads(card); kinds = {f["key"]: f["kind"] for f in cards.fields(card)}
    pool = disputed(card, got) if only_disputed else tasks(card)
    todo = [k for k in pool if who not in got.get(k, {})]
    todo.sort(key=lambda k: (k[1], k[0], k[2]))
    return {"cells": [{"page": p, "field": f, "col": c, "kind": kinds[f]} for p, f, c in todo[:max(1, min(int(limit), 50))]], "done": len(pool) - len(todo), "total": len(pool)}


def save_read(card, reader, page, field, col, text, note=""):
    """One reader's answer for one gold cell. note: "" (text is what the cell says), "empty" or "unreadable" (text must then be empty).
    -> {text, note, warning, done, total}. ValueError for a cell that is not a gold cell, a bad reader, or a value the field cannot hold."""
    import labeling
    who = _reader(reader)
    if note not in NOTES: raise ValueError("note is empty, 'empty' or 'unreadable'")
    if (page, field, col) not in set(tasks(card)): raise ValueError("not a gold cell")
    spec = next(f for f in cards.fields(card) if f["key"] == field)
    label, warn = labeling.validate(spec, text)
    if note and label: raise ValueError("an empty or unreadable cell has no value: clear the box or the mark")
    if not note and not label: raise ValueError("type what the cell says, or mark it empty or unreadable")
    rows = _read(card, "gold_reads.csv")
    rows = [r for r in rows if not ((r["page"], r["row"], r["col"]) == (page, field, col) and r["reader"] == who)]
    rows.append({"page": page, "row": field, "col": col, "reader": who, "text": label, "note": note, "when": time.strftime("%Y-%m-%d %H:%M")})
    p = _card_dir(card) / "gold_reads.csv"; tmp = p.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=READ_COLS); w.writeheader(); w.writerows(rows)
    tmp.replace(p)
    n = next_cells(card, who)
    return {"text": label, "note": note, "warning": warn, "done": n["done"], "total": n["total"]}


def labels(card):
    """{(page, field, col): gold label}: the answer two readers gave. "" for a cell two readers call empty. A cell two readers call
    unreadable, or that no two agree on, has no gold label."""
    out = {}
    for k, by in reads(card).items():
        a = _agreed(by)
        if a is not None and a[1] != "unreadable": out[k] = a[0]
    return out


def _kappa(pairs):
    """Cohen's kappa of two readers' answers [(a, b)]: agreement beyond what their own answer frequencies would give by chance."""
    n = len(pairs)
    if not n: return None
    po = sum(a == b for a, b in pairs) / n
    fa, fb = {}, {}
    for a, b in pairs: fa[a] = fa.get(a, 0) + 1; fb[b] = fb.get(b, 0) + 1
    pe = sum(fa[c] * fb.get(c, 0) for c in fa) / (n * n)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def report(card):
    """Where the reading stands. -> {cells, readers: {reader: cells read}, read_once, read_twice, agree, agreement, kappa, disputed, gold,
    unreadable, by_field: {field: {cells, read_twice, agree, gold}}, reference: {cells, differ}}. agreement and kappa are over the first two
    readers of each cell. reference: gold cells that also carry a label from before, and how many of those labels differ from gold."""
    todo = tasks(card); got = reads(card); gold = labels(card); who = {}
    for by in got.values():
        for r in by: who[r] = who.get(r, 0) + 1
    pairs = []; by_field = {}
    for k in todo:
        f = by_field.setdefault(k[1], {"cells": 0, "read_twice": 0, "agree": 0, "gold": 0}); f["cells"] += 1; by = got.get(k, {})
        if len(by) >= 2:
            a, b = (by[r] for r in sorted(by)[:2]); pairs.append((a, b)); f["read_twice"] += 1; f["agree"] += a == b
        f["gold"] += k in gold
    ref = {(r["page"], r["row"], r["col"]): r["label"] for r in cards._labels(card)[0]}
    both = [k for k in gold if k in ref]
    return {"cells": len(todo), "readers": dict(sorted(who.items())), "read_once": sum(len(got.get(k, {})) == 1 for k in todo), "read_twice": len(pairs),
            "agree": sum(a == b for a, b in pairs), "agreement": round(sum(a == b for a, b in pairs) / len(pairs), 3) if pairs else None, "kappa": _kappa(pairs),
            "disputed": len(disputed(card, got)), "gold": len(gold), "unreadable": sum(1 for by in got.values() if (_agreed(by) or ("", ""))[1] == "unreadable"),
            "by_field": dict(sorted(by_field.items())), "reference": {"cells": len(both), "differ": sum(ref[k] != gold[k] for k in both)}}


def status(card):
    """{frozen, pages, cells, by_field: {field: inked cells}, tasks}."""
    todo = cells(card); by = {}
    for _, f, _ in todo: by[f] = by.get(f, 0) + 1
    pages = len(_pages(card))
    return {"frozen": bool(pages), "pages": pages, "cells": len(todo), "by_field": dict(sorted(by.items())), "tasks": len(tasks(card))}


# ---- scoring a pack on gold ----------------------------------------------------------------------------------------------------------
def _upper(by_page, key, boot=BOOT, seed=0):
    """One-sided 95% upper bound of `key` per 100 cells, whole pages resampled. by_page: {page: [cell dicts]}."""
    pages = list(by_page); rng = random.Random(seed); vals = []
    if not pages: return None
    for _ in range(boot):
        pick = [by_page[rng.choice(pages)] for _ in pages]; n = sum(len(c) for c in pick)
        vals.append(100.0 * sum(bool(x[key]) for c in pick for x in c) / n if n else 0.0)
    vals.sort()
    return round(vals[int(0.95 * (len(vals) - 1))], 1)


def verdict(app_key, cells_read):
    """May the app read this field? cells_read: appscore rows of the field's gold cells. -> {cells, pages, exact_pct, silent_per_100,
    silent_upper, flagged_per_100, wrong_per_100, may_read, why}."""
    import appscore
    n = len(cells_read); by_page = {}
    for r in cells_read: by_page.setdefault(r["page"], []).append(r)
    per = lambda key: round(100.0 * sum(bool(r[key]) for r in cells_read) / n, 1) if n else None
    out = {"cells": n, "pages": len(by_page), "exact_pct": per("exact"), "silent_per_100": per("silent_wrong"), "silent_upper": _upper(by_page, "silent_wrong"),
           "flagged_per_100": per("flagged"), "wrong_per_100": per("wrong_fill")}
    if n < MIN_CELLS or len(by_page) < MIN_PAGES:
        return {**out, "may_read": False, "why": f"too little gold: {n} cells on {len(by_page)} pages (need {MIN_CELLS} on {MIN_PAGES})"}
    if app_key in appscore.ALWAYS_CHECK:          # the app always tells the worker to check these, so nothing is silent: judge what it prefills
        ok = out["wrong_per_100"] <= ALWAYS_FLAGGED_WRONG_MAX
        return {**out, "may_read": ok, "why": f"always flagged by the app; {out['wrong_per_100']} wrong values per 100 prefilled ({'within' if ok else 'over'} {ALWAYS_FLAGGED_WRONG_MAX:g})"}
    limit = SILENT_MAX_CRITICAL if app_key in CRITICAL else SILENT_MAX
    if out["silent_upper"] > limit: return {**out, "may_read": False, "why": f"up to {out['silent_upper']} silent wrong values per 100 (limit {limit:g})"}
    if out["flagged_per_100"] > FLAGS_MAX: return {**out, "may_read": False, "why": f"{out['flagged_per_100']} checks per 100 cells (limit {FLAGS_MAX:g})"}
    return {**out, "may_read": True, "why": f"at most {out['silent_upper']} silent wrong values per 100 (limit {limit:g}), {out['flagged_per_100']} checks per 100"}


def score(card, pack_path, by):
    """Read the gold cells with a pack's reader, the way the app does, and say field by field whether the app may read it.
    -> {pack, sha256, cells, fields: {app key: verdict()}, look}. Logs the look. A gold cell that also has a label from before is left out."""
    import appscore
    who = _reader(by); gold = labels(card)
    if not gold: raise ValueError("no gold labels yet: a cell needs the same answer from two readers")
    had = {(r["page"], r["row"], r["col"]) for r in cards._labels(card)[0]}
    rules = appscore.Rules.from_pack(pack_path)
    full = appscore.Rules.from_card(card, grammar_everywhere=False)          # for the field names: the pack's fields are named as the app names them
    back = {v: k for k, v in full.names.items()}
    rules.spec = {back.get(k, k): v for k, v in rules.spec.items()}; rules.names = dict(full.names)
    rows = [{"page": p, "row": f, "col": c, "label": lab, "crop": str(_card_dir(card) / "crops" / f / c / f"{p}.png")} for (p, f, c), lab in sorted(gold.items()) if (p, f, c) not in had]
    got = appscore.pack_reads(pack_path, rows, rules)
    fields = {}
    for f in sorted({r["row"] for r in got}):
        fields[rules.app_key(f)] = {"kind": rules.spec[f]["kind"], **verdict(rules.app_key(f), [r for r in got if r["row"] == f])}
    sha = hashlib.sha256(Path(pack_path).read_bytes()).hexdigest()
    p = _card_dir(card) / "gold_looks.json"; looks = json.loads(p.read_text()) if p.exists() else []
    looks.append({"when": time.strftime("%Y-%m-%d %H:%M"), "by": who, "pack": Path(pack_path).name, "sha256": sha, "cells": len(got)})
    tmp = p.with_suffix(".json.tmp"); tmp.write_text(json.dumps(looks, indent=1)); tmp.replace(p)
    return {"pack": Path(pack_path).name, "sha256": sha, "cells": len(got), "fields": fields, "look": len(looks), "looks_at_this_pack": sum(x["sha256"] == sha for x in looks)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze"); f.add_argument("card"); f.add_argument("--max-labeled", type=int, default=MAX_LABELED)
    for name in ("status", "report"): sub.add_parser(name).add_argument("card")
    s = sub.add_parser("score"); s.add_argument("card"); s.add_argument("pack"); s.add_argument("--by", required=True, help="your initials: every look at the gold set is logged")
    a = ap.parse_args()
    try:
        out = (freeze(a.card, a.max_labeled) if a.cmd == "freeze" else status(a.card) if a.cmd == "status" else report(a.card) if a.cmd == "report" else score(a.card, a.pack, a.by))
        print(json.dumps(out, indent=1))
    except ValueError as e:
        sys.exit(str(e))
