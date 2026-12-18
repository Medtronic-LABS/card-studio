"""Shared reading for the public line-level corpora (`banglawriting.py`, `bnhtrd.py`): most line-recognition benchmarks ship an index
file of `image_path<TAB>transcription` (optionally more tab-separated columns), one line per row, relative to some image root. This
module reads that shape once; a per-dataset wrapper only needs to say where its index file and image root are, and what to call its
`document_type`/`source`/licence. If a particular download's index file is CSV, JSON or differently delimited, adjust `sep` (or
pre-convert it to this format - it is the lowest common denominator these benchmarks already export)."""
from pathlib import Path


def read_index(index_path, image_root, document_type, source, sep="\t", writer_of=None):
    """index_path: the dataset's own transcription list, each line `<image path><sep><transcription>` (a path already absolute, or
    relative to `image_root`); blank lines and lines starting with '#' are skipped. writer_of(row_image_path) -> a writer/document id
    for the split unit, or None to use `source` itself (every line then one unit - acceptable for a dataset with no writer metadata,
    but it means the whole dataset lands in one split). -> [manifest-shaped row, ...] (minus text_sha, which manifest.write_csv fills in).
    Raises FileNotFoundError when index_path doesn't exist (pointing at the plan's manual-download step, not a silent empty import)."""
    index_path = Path(index_path)
    if not index_path.exists():
        raise FileNotFoundError(f"{index_path} not found: download {source} and point this at its transcription index "
                                 f"(see {__name__}.__doc__ for the expected format)")
    root = Path(image_root)
    rows = []
    for i, line in enumerate(index_path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line or line.startswith("#"): continue
        parts = line.split(sep)
        if len(parts) < 2: raise ValueError(f"{index_path}:{i + 1}: expected '<image path>{sep!r}<transcription>', got {line!r}")
        rel, text = parts[0], sep.join(parts[1:])
        path = Path(rel) if Path(rel).is_absolute() else root / rel
        writer = writer_of(rel) if writer_of else source
        rows.append({"image_path": str(path), "text": text, "writer_id": writer, "document_type": document_type, "source": source,
                      "line_id": f"{source}:{rel}", "kind": "text"})
    return rows
