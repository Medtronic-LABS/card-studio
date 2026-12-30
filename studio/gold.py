"""Gold labels: a frozen set of pages whose cells two people read blind, to score a reader against what the card really says.

Why: almost every number, date and blood-pressure label a card has today was written by a model and accepted by people who do not read
the script. A reader scored on those labels is scored on agreement with a model. Gold cells are read by two readers of the script, each
without seeing any label, any model read or the other's answer; a third settles the cells they disagree on.

    python gold.py freeze CARD [--max-labeled 3]     reserve the gold pages as the test set "gold" (once)
    python gold.py status CARD                       pages, cells to read, how many each reader has read

Which pages: every scanned page that carries at most `--max-labeled` labeled cells. Those pages hold most of the card's unlabeled
handwriting and almost none of its training labels, so reserving them costs training next to nothing. Once frozen, cards.labels() leaves
them out, so no training run, cross-validation or comparison can read a gold page (cards.reserve_pages).

Which cells: every cell of a number, date or blood-pressure field on a gold page that scans.py found ink in (cells.csv).
"""
import argparse, csv, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "work_phaseA")); sys.path.insert(0, str(HERE.parent / "cardpack")); sys.path.insert(0, str(HERE))
import cards

SET = "gold"
MAX_LABELED = 3
HARD_KINDS = ("number", "date", "bp")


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


def cells(card):
    """[(page, field, col)] to read: the inked number, date and BP cells on the gold pages, sorted. [] before the freeze."""
    try: pages = cards.holdout_pages(card, SET)
    except KeyError: return []
    hard = hard_fields(card)
    return sorted({(r["page"], r["row"], r["col"]) for r in _read(card, "cells.csv") if r["page"] in pages and r["row"] in hard and r.get("ink") == "1"})


def freeze(card, max_labeled=MAX_LABELED):
    """Reserve the gold pages. -> {set, pages, cells, labeled_cells_given_up}. ValueError when the card already has a gold set."""
    pages = candidates(card, max_labeled)
    rec = cards.reserve_pages(card, SET, pages, role="gate", how=f"every scanned page with at most {max_labeled} labeled cells (gold.py freeze)")
    return {"set": rec["name"], "pages": len(rec["pages"]), "cells": len(cells(card)), "labeled_cells_given_up": rec["labeled_cells"]}


def status(card):
    """{frozen, pages, cells, by_field: {field: cells}}."""
    todo = cells(card); by = {}
    for _, f, _ in todo: by[f] = by.get(f, 0) + 1
    try: pages = len(cards.holdout_pages(card, SET)); frozen = True
    except KeyError: pages, frozen = 0, False
    return {"frozen": frozen, "pages": pages, "cells": len(todo), "by_field": dict(sorted(by.items()))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze"); f.add_argument("card"); f.add_argument("--max-labeled", type=int, default=MAX_LABELED)
    s = sub.add_parser("status"); s.add_argument("card")
    a = ap.parse_args()
    try:
        print(json.dumps(freeze(a.card, a.max_labeled) if a.cmd == "freeze" else status(a.card), indent=1))
    except ValueError as e:
        sys.exit(str(e))
