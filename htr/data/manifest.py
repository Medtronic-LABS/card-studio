"""Write a dataset version to disk: `annotations/{train,validation,test}.csv` plus `metadata/dataset_version.json` recording what went
into it, so a training run can cite exactly which data it saw and a later run can tell whether it changed.

Row columns (`COLS`): image_path, text, writer_id, document_type, source, line_id, kind, width, height, text_sha."""
import csv, hashlib, json, time
from pathlib import Path

COLS = ["image_path", "text", "writer_id", "document_type", "source", "line_id", "kind", "width", "height", "text_sha"]


def text_sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def finalize_row(row):
    """Fill in text_sha (and width/height as "" when unknown) so every row importers hand in has every column."""
    out = {c: row.get(c, "") for c in COLS}
    out["text_sha"] = out["text_sha"] or text_sha(out["text"])
    return out


def write_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, COLS); w.writeheader()
        for r in rows: w.writerow(finalize_row(r))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def images_manifest_sha(rows):
    """One hash standing in for every image file a dataset version touches (recomputing a per-file sha for every image on every run
    would be slow; this hashes the sorted list of paths + sizes instead, which still catches an added, removed or resized image)."""
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r["image_path"]):
        p = Path(r["image_path"])
        size = p.stat().st_size if p.exists() else -1
        h.update(f"{r['image_path']}\x1f{size}\x1e".encode("utf-8"))
    return h.hexdigest()


def build(out_dir, splits, vocab, sources, version):
    """splits: {"train"|"validation"|"test": [row, ...]}. vocab: htr.vocab.Vocabulary. sources: [{"name","licence","url","sha"}].
    Writes annotations/*.csv and metadata/dataset_version.json; -> the manifest dict."""
    out_dir = Path(out_dir)
    for name, rows in splits.items():
        write_csv(out_dir / "annotations" / f"{name}.csv", rows)
    all_rows = [r for rows in splits.values() for r in rows]
    counts = {name: len(rows) for name, rows in splits.items()}
    counts_by_type = {}
    for r in all_rows: counts_by_type.setdefault(r.get("document_type", "?"), 0)
    for r in all_rows: counts_by_type[r.get("document_type", "?")] += 1
    manifest = {
        "version": version,
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "sources": sources,
        "counts": counts,
        "counts_by_document_type": counts_by_type,
        "csv_sha": {name: sha256_file(out_dir / "annotations" / f"{name}.csv") for name in splits},
        "images_sha": images_manifest_sha(all_rows),
        "vocab": {"version": vocab.version, "sha256": vocab.sha256},
    }
    meta_dir = out_dir / "metadata"; meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "dataset_version.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    return manifest


def load_split(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))
