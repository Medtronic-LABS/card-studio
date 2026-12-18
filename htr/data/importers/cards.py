"""Import Studio's labeled card cells (`studio/cards.py`) as line-dataset rows. Today this is the only Bengali text data the lab has:
every text-kind field of every card Studio knows about, one row per labeled cell.

`writer_id` is `f"{card}:{writer}"` (a writer code is only unique within a card: "W07" on `anc` is a different hand than "W07" on
`ncd`). A card's held-out test pages (`cards.holdout_pages`) are returned separately as `forced` so `htr.data.splits.split(forced=...)`
pins every cell on those pages to the test split, the same guarantee the card's own holdout gives its CRNN."""
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parent.parent.parent.parent / "studio"


def _cards():
    if str(STUDIO) not in sys.path: sys.path.insert(0, str(STUDIO))
    if str(STUDIO.parent / "cardpack") not in sys.path: sys.path.insert(0, str(STUDIO.parent / "cardpack"))
    import cards
    return cards


def import_card(card, kinds=("text",)):
    """-> (rows, forced). rows: list of manifest rows (htr.data.manifest.COLS, minus text_sha which `manifest.write_csv` fills in) for
    every labeled cell whose field kind is in `kinds` (default: free-text fields only - number/date/bp/mark cells are short, highly
    templated strings better served by rule-based validation than a line-recognition CER). forced: {writer_id: "test"} for the card's
    holdout writers, to hand to `htr.data.splits.split`."""
    cards = _cards()
    field_kind = {f["key"]: f["kind"] for f in cards.fields(card)}
    rows_csv, _problems = cards.labels(card, min_status="approved")
    writer = cards.writers(card)
    held = cards.holdout_pages(card)
    out, forced = [], {}
    for r in rows_csv:
        kind = field_kind.get(r["row"])
        if kind not in kinds: continue
        w = writer.get(r["page"])
        writer_id = f"{card}:{w}" if w else f"{card}:page:{r['page']}"
        crop = r["crop"] or str(cards.crops_dir(card) / r["row"] / r["col"] / f"{r['page']}.png")
        out.append({
            "image_path": crop, "text": r["label"], "writer_id": writer_id, "document_type": "card_cell",
            "source": card, "line_id": f"{card}:{r['page']}:{r['row']}:{r['col']}", "kind": kind,
        })
        if r["page"] in held: forced[writer_id] = "test"
    return out, forced


def import_all_cards(kinds=("text",)):
    """-> (rows, forced) across every card Studio knows about (`cards.list_cards`), `anc` included."""
    cards = _cards()
    names = [c["id"] for c in cards.list_cards()]
    rows, forced = [], {}
    for name in names:
        r, f = import_card(name, kinds)
        rows.extend(r); forced.update(f)
    return rows, forced
