"""BanglaWriting (handwritten Bengali sentences/words by multiple writers; licence: check the dataset's own terms on download -
record it in the dataset_version manifest's `sources`, this module does not assume one). Manual download only (the plan's dataset
engineering step); nothing here fetches it.

Expected layout once downloaded and extracted: a transcription index (default name `index.tsv` at the archive's root, or pass your
own path) of `<image path><TAB><transcription>` lines, paths relative to an image root (default: the index file's own directory).
If your copy of the archive ships a different index format (its own CSV, or per-writer XML), convert it to this index.tsv once
rather than teaching every tool a bespoke parser - see `htr.data.importers.public.read_index` for the exact rule.

Writer id: the image path's first directory component (most redistributions group pages by writer: `writer_03/page_012.png` ->
writer "writer_03"), so a split never splits one writer's pages across train/validation/test."""
from pathlib import Path

from . import public

SOURCE = "banglawriting"
DOCUMENT_TYPE = "banglawriting_line"


def _writer_of(rel_path):
    parts = Path(rel_path).parts
    return parts[0] if len(parts) > 1 else SOURCE


def import_dataset(root, index_file="index.tsv"):
    """root: the extracted dataset's directory. index_file: relative to `root`, or an absolute path elsewhere. -> rows (see
    `public.read_index`)."""
    index_path = Path(index_file)
    if not index_path.is_absolute(): index_path = Path(root) / index_file
    return public.read_index(index_path, image_root=Path(root), document_type=DOCUMENT_TYPE, source=SOURCE, writer_of=_writer_of)
