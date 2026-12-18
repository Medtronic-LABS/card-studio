"""BN-HTRd (handwritten Bengali line images, CC BY 4.0 - record that licence string in the dataset_version manifest's `sources`
when importing it). Manual download only; see `htr.data.importers.banglawriting` for why this reads the same `index.tsv` shape
(`<image path><TAB><transcription>`, paths relative to an image root) rather than a bespoke parser, and how to produce one from
whatever the archive actually ships if it differs.

Writer id: same convention as banglawriting - the image path's first directory component, so a split keeps one writer's lines on
one side."""
from pathlib import Path

from . import public
from .banglawriting import _writer_of

SOURCE = "bnhtrd"
DOCUMENT_TYPE = "bnhtrd_line"
LICENCE = "CC BY 4.0"


def import_dataset(root, index_file="index.tsv"):
    """root: the extracted dataset's directory. index_file: relative to `root`, or an absolute path elsewhere. -> rows (see
    `public.read_index`)."""
    index_path = Path(index_file)
    if not index_path.is_absolute(): index_path = Path(root) / index_file
    return public.read_index(index_path, image_root=Path(root), document_type=DOCUMENT_TYPE, source=SOURCE, writer_of=_writer_of)
