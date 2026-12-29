"""How often is a card-scan label the health worker left unchanged actually right? A stratified sample for a reviewer, and the answer.

    python audit.py draw CARD [--n 250] [--seed 7]     draw the sample (once; drawing again needs --replace)
    python audit.py report CARD                         per field, and agreed against not agreed: how often the reviewer kept the label

The sample is drawn from the card's labelled card-scan cells whose origin is "unchanged" (import_scans.py), split into strata by field and
by whether the evidence agrees on them (scan_review.agreed_cells), and taken in turn from each stratum so a field with few cells is still in
it. It is kept in studio/imports/audit_<card>.json and shown on the review screen as its own list ("Audit sample"). Nothing about the
cells changes: the reviewer approves, corrects or rejects them as usual, and the report reads those decisions.

What the report decides: whether "agreed" labels may train unreviewed (trainer.py --scan-labels agreed). They may when, among audited
agreed cells a reviewer decided, the 95% lower bound of the share kept is at least AGREED_MIN. Until then, keep the default (approved only).
"""
import argparse, json, math, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "work_phaseA")); sys.path.insert(0, str(HERE.parent / "cardpack")); sys.path.insert(0, str(HERE))
import cards, corrections, review, scan_review

AGREED_MIN = 0.90
DEFAULT_N = 250
CORRECTED = "corrected by the reviewer"          # review.csv reason scan_review.relabel writes when the label changed


def _known(card):
    """The card's name as Studio lists it (the legacy card, or a folder name under studio/templates), never the caller's text; ValueError
    for anything else. The file name is built from this, so a request can never point it outside studio/imports."""
    names = [cards.LEGACY] + (sorted(d.name for d in cards.TEMPLATES.iterdir() if d.is_dir() and cards.NAME.match(d.name)) if cards.TEMPLATES.is_dir() else [])
    for name in names:
        if name == card: return name
    raise ValueError("bad card name")


def _path(card):
    """studio/imports/audit_<card>.json for a card Studio knows."""
    return corrections.IMPORTS / f"audit_{_known(card)}.json"


def sample(card):
    """The stored sample {card, seed, n, drawn, cells: [[page,row,col,stratum]]} or None."""
    p = _path(card)
    return json.loads(p.read_text()) if p.exists() else None


def cells(card):
    """{(page,row,col): stratum} of the stored sample, {} when none (or for a name that is not a card's)."""
    try: s = sample(card)
    except ValueError: return {}
    return {(c[0], c[1], c[2]): c[3] for c in (s or {}).get("cells", [])}


def draw(card, n=DEFAULT_N, seed=7, replace=False):
    """Draw the sample. -> the record. ValueError when one exists (without replace) or there is nothing to draw from."""
    if sample(card) and not replace: raise ValueError("this card already has an audit sample: report on it, or draw again with replace")
    if not 1 <= n <= 5000: raise ValueError("n is 1 to 5000")
    agreed = scan_review.agreed_cells(card)
    strata = {}
    for k, (row, _) in sorted(scan_review.scan_rows(card).items()):
        if row.get("origin") != corrections.UNCHANGED or not (row.get("label") or "").strip(): continue
        strata.setdefault(f"{k[1]}|{'agreed' if k in agreed else 'not agreed'}", []).append(k)
    if not strata: raise ValueError("no card-scan label the health worker left unchanged to audit")
    rng = random.Random(seed)
    for v in strata.values(): rng.shuffle(v)
    picked, order = [], sorted(strata)
    while len(picked) < n and any(strata.values()):
        for s in order:
            if strata[s] and len(picked) < n: picked.append([*strata[s].pop(), s])
    rec = {"card": card, "seed": seed, "n": len(picked), "asked": n, "drawn": time.strftime("%Y-%m-%d %H:%M"), "cells": picked}
    _path(card).parent.mkdir(parents=True, exist_ok=True); _path(card).write_text(json.dumps(rec, indent=1))
    return rec


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def outcome(st):
    """What a reviewer did with an audited cell: "kept", "changed", "rejected" or "open" (not decided yet)."""
    s = (st or {}).get("status", "pending")
    if s == "rejected": return "rejected"
    if s == "approved": return "changed" if (st.get("reason") or "").startswith(CORRECTED) else "kept"
    return "open"


def _summary(rows):
    k = sum(r == "kept" for r in rows); dec = sum(r != "open" for r in rows)
    return {"cells": len(rows), "decided": dec, "kept": k, "changed": sum(r == "changed" for r in rows), "rejected": sum(r == "rejected" for r in rows),
            "kept_share": round(k / dec, 4) if dec else None, "ci95": list(wilson(k, dec)) if dec else None}


def report(card):
    """-> {card, n, decided, by_field: {field: summary}, by_agreement: {"agreed": summary, "not agreed": summary}, agreed_may_train, why}."""
    s = sample(card)
    if not s: raise ValueError("no audit sample for this card: draw one first")
    status = review.read(card)
    got = {(c[0], c[1], c[2]): (c[3], outcome(status.get((c[0], c[1], c[2])))) for c in s["cells"]}
    by_field, by_agree = {}, {}
    for (page, field, col), (stratum, out) in got.items():
        by_field.setdefault(field, []).append(out); by_agree.setdefault(stratum.split("|", 1)[1], []).append(out)
    agreed = _summary(by_agree.get("agreed", []))
    may = bool(agreed["ci95"]) and agreed["ci95"][0] >= AGREED_MIN
    why = (f"agreed labels were kept {agreed['kept']} of {agreed['decided']} times; the 95% lower bound {agreed['ci95'][0]:.2f} is "
           f"{'at least' if may else 'under'} {AGREED_MIN:.2f}" if agreed["decided"] else "no agreed cell has been decided by a reviewer yet")
    return {"card": card, "n": s["n"], "drawn": s["drawn"], "decided": sum(o != "open" for _, o in got.values()),
            "by_field": {f: _summary(v) for f, v in sorted(by_field.items())}, "by_agreement": {a: _summary(v) for a, v in sorted(by_agree.items())},
            "agreed_may_train": may, "why": why}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("draw", "report")); ap.add_argument("card")
    ap.add_argument("--n", type=int, default=DEFAULT_N); ap.add_argument("--seed", type=int, default=7); ap.add_argument("--replace", action="store_true")
    a = ap.parse_args()
    try: print(json.dumps(draw(a.card, a.n, a.seed, a.replace) if a.cmd == "draw" else report(a.card), indent=1))
    except ValueError as e: sys.exit(str(e))
