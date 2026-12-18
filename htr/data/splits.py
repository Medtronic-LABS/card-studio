"""Writer-independent train/validation/test splits: no writer's lines cross a split, so validation and test measure generalization to
an unseen hand, not memorization of one.

A row is a dict with at least `writer_id` and `document_type` (an importer's job to fill in; see `importers/cards.py`). The split unit
is `writer_id` when every row has one, else `f"{document_type}:{doc_id}"` using the row's `doc_id` (falls back to its own `line_id` -
one unit per line - when even that is missing, so a split never crashes on sparse metadata, it just degenerates to a page/line split)."""
import hashlib
import random


def unit_of(row):
    if row.get("writer_id"): return row["writer_id"]
    doc = row.get("doc_id") or row.get("line_id")
    return f"{row.get('document_type', '?')}:{doc}"


def assign_units(rows):
    """-> {unit: [row, ...]}."""
    out = {}
    for r in rows: out.setdefault(unit_of(r), []).append(r)
    return out


def split(rows, seed=20261103, fractions=(0.8, 0.1, 0.1), balance_key="document_type", forced=None):
    """-> {"train": [...], "validation": [...], "test": [...]}. Units (never individual rows) are shuffled with a seeded RNG and
    assigned round-robin within each `balance_key` bucket so every document type is represented in every split (when it has enough
    units) instead of one type landing wholly in train by chance.

    `forced`: optional {unit: split_name}, e.g. a card's holdout pages pinned to "test" (importers/cards.py). A forced unit is placed
    first and does not count against the bucket's fraction of the remaining, unforced units."""
    if abs(sum(fractions) - 1.0) > 1e-6: raise ValueError("fractions must sum to 1.0")
    names = ("train", "validation", "test")
    forced = forced or {}
    units = assign_units(rows)
    buckets = {}
    for unit, unit_rows in units.items():
        if unit in forced: continue
        key = unit_rows[0].get(balance_key, "?")
        buckets.setdefault(key, []).append(unit)
    out = {n: [] for n in names}
    for unit, name in forced.items():
        if unit in units: out[name].extend(units[unit])
    for key in sorted(buckets):
        order = sorted(buckets[key])
        random.Random(f"{seed}:{key}").shuffle(order)
        n = len(order)
        cut1 = round(n * fractions[0])
        cut2 = cut1 + max(0 if n - cut1 == 0 else 1, round(n * fractions[1])) if n - cut1 > 0 else cut1
        cut2 = min(cut2, n)
        assigned = {u: names[0] for u in order[:cut1]}
        assigned.update({u: names[1] for u in order[cut1:cut2]})
        assigned.update({u: names[2] for u in order[cut2:]})
        for u, name in assigned.items():
            out[name].extend(units[u])
    return out


def manifest_sha(rows):
    """A stable fingerprint of a split's rows (path + text + writer), independent of row order."""
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: (r.get("image_path", ""), r.get("line_id", ""))):
        h.update(f"{r.get('image_path')}\x1f{r.get('text')}\x1f{r.get('writer_id')}\x1e".encode("utf-8"))
    return h.hexdigest()
