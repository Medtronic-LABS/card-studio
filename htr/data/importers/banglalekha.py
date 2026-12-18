"""BanglaLekha-Isolated: handwritten isolated Bengali characters/digits, one folder per class. Per the plan this dataset is for
synthetic-line generation only (a handwriting glyph pool to compose lines from, the way `studio/synthgen.py` already does for
NumtaDB digits), not a line-level importer - there is no line-level transcription here to import.

Expected layout once downloaded and extracted: `root/<class>/<image>.png` (or .jpg), one subdirectory per character class. Some
redistributions name the class folders with a numeric code rather than the literal character; pass `class_map` ({folder name:
character}) when yours does. Manual download only; this module reads whatever is already on disk."""
from pathlib import Path

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def load_pool(root, class_map=None):
    """-> {character: [image_path, ...]}. Paths only (not pixels: this dataset is large and most of it goes unused in any one run);
    a caller loads an image the moment it actually draws it (`cv2.imread`, as `studio/synthgen.py`'s digit pool does)."""
    root = Path(root)
    if not root.is_dir(): raise FileNotFoundError(f"{root} not found: download BanglaLekha-Isolated and extract it there first")
    class_map = class_map or {}
    pool = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        ch = class_map.get(d.name, d.name)
        paths = sorted(str(p) for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if paths: pool[ch] = paths
    return pool


def sample_glyph(pool, char, rng):
    """One random image path for `char`, or None when the pool has nothing for it (the caller falls back to another generator -
    a font render, say - rather than fail the whole line)."""
    paths = pool.get(char)
    return paths[rng.randrange(len(paths))] if paths else None
