"""Cross-visit checks: a read that contradicts the same card's other visits is flagged for a person. Flags only; no read is changed.

One card holds several visits, one per column (c1, c2, ...), in order. Two rules, per field, across a page's visits:
    date     visits happen in order: a date earlier than an earlier visit's date is suspect (both cells are flagged; which one is
             wrong cannot be told). A date that does not exist (31/02) is suspect on its own.
    number   a field with a range (weight, fundal height, haemoglobin...) does not jump between consecutive visits by more than
             JUMP_SHARE of its range: both cells of such a jump are flagged.
Blood pressure and tick boxes are left alone: pressures move, and ticks have no order.

`measure` scores the rules on held-out reads (a run's cv_predictions.json): how many cells they flag, how many of those are wrong reads
(precision) and how many wrong reads they catch (recall), against the wrong-read rate of all reads. Run:
    python crosscheck.py measure --run RUN
"""
import argparse, json, re, sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "work_phaseA")); sys.path.insert(0, str(HERE.parent / "cardpack")); sys.path.insert(0, str(HERE))
JUMP_SHARE = 0.5
COL = re.compile(r"^c(\d{1,2})$")
DATE = re.compile(r"^(\d{1,2})[/.|-](\d{1,2})[/.|-](\d{2}|\d{4})$")


def parse_date(text):
    """A date read (day/month/year, year as 2 or 4 digits) -> date, False when it cannot exist, None when it is not a date at all."""
    m = DATE.match((text or "").strip())
    if not m: return None
    d, mo, y = int(m[1]), int(m[2]), int(m[3])
    y = 2000 + y if y < 100 else y
    try: return date(y, mo, d)
    except ValueError: return False


def _number(text):
    try: return float((text or "").strip())
    except ValueError: return None


def flags(reads, fields):
    """reads: {(row, col): text} of one page. fields: {row: {"kind", "range"}}. -> {(row, col): reason}."""
    out, by_row = {}, {}
    for (row, col), text in reads.items():
        m = COL.match(col)
        if m and row in fields: by_row.setdefault(row, []).append((int(m[1]), col, text))
    for row, seq in by_row.items():
        seq.sort(); kind = fields[row]["kind"]
        if kind == "date":
            latest = None
            for _, col, text in seq:
                d = parse_date(text)
                if d is False: out[(row, col)] = "a date that does not exist"; continue
                if d is None: continue
                if latest is not None and d < latest[0]:
                    out[(row, col)] = f"earlier than visit {latest[1]}"; out.setdefault((row, latest[1]), f"later than visit {col}")
                if latest is None or d > latest[0]: latest = (d, col)
        elif kind == "number" and fields[row].get("range"):
            lo, hi = fields[row]["range"]; limit = JUMP_SHARE * (hi - lo)
            vals = [(col, _number(t)) for _, col, t in seq]; vals = [(c, v) for c, v in vals if v is not None]
            for (c1, v1), (c2, v2) in zip(vals, vals[1:]):
                if abs(v2 - v1) > limit:
                    out.setdefault((row, c1), f"jumps to {c2}"); out.setdefault((row, c2), f"jumps from {c1}")
    return out


def measure(preds, fields, min_confidence=0.7):
    """Score the rules on held-out reads. -> {reads, wrong, wrong_rate, flagged, flagged_wrong, precision, recall, silent_errors,
    silent_caught, by_kind}. silent errors: wrong reads at or above min_confidence, which the app accepts without asking today."""
    pages = {}
    for p in preds:
        if p.get("pred"): pages.setdefault(p["page"], {})[(p["row"], p["col"])] = p
    n = wrong = fl = flw = silent = silent_hit = 0; by = {}
    for page, cells in pages.items():
        f = flags({k: v["pred"] for k, v in cells.items()}, fields)
        for k, p in cells.items():
            kind = fields.get(k[0], {}).get("kind")
            if kind not in ("date", "number"): continue
            bad = p["pred"] != p["label"]; hit = k in f
            n += 1; wrong += bad; fl += hit; flw += hit and bad
            quiet = bad and float(p.get("conf") or 0) >= min_confidence; silent += quiet; silent_hit += quiet and hit
            b = by.setdefault(kind, [0, 0, 0, 0]); b[0] += 1; b[1] += bad; b[2] += hit; b[3] += hit and bad
    r = lambda a, b: round(a / b, 4) if b else None
    return {"reads": n, "wrong": wrong, "wrong_rate": r(wrong, n), "flagged": fl, "flagged_wrong": flw, "precision": r(flw, fl), "recall": r(flw, wrong),
            "silent_errors": silent, "silent_caught": silent_hit, "by_kind": {k: {"reads": v[0], "wrong": v[1], "flagged": v[2], "flagged_wrong": v[3], "precision": r(v[3], v[2]), "recall": r(v[3], v[1])} for k, v in by.items()}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("measure",)); ap.add_argument("--run", required=True); ap.add_argument("--runs-dir", default=str(HERE / "runs"))
    a = ap.parse_args()
    d = Path(a.runs_dir) / a.run
    import cards
    res = json.loads((d / "results.json").read_text())
    fields = {f["key"]: {"kind": f["kind"], "range": f.get("range")} for f in cards.fields(res["card"])}
    print(json.dumps(measure(json.loads((d / "cv_predictions.json").read_text()), fields), indent=1))
