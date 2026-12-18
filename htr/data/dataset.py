"""A line dataset for the training loop: reads a manifest split CSV (`manifest.py`), preprocesses each image to dynamic width
(`preprocess.py`), and collates a batch to one padded tensor plus the pixel `input_lengths` and CTC `target_lengths` the new
dynamic-width engine (`htr.nn.compile`) needs.

Needs torch; `htr/__init__.py` does not import this module eagerly."""
import math

import numpy as np
import torch
from torch.utils.data import Dataset

from .. import text as T
from . import manifest as M
from . import preprocess as P


class LineDataset(Dataset):
    def __init__(self, csv_path, vocab, preprocess_config=None, augment=None, width_stride=4):
        self.rows = M.load_split(csv_path)
        self.vocab = vocab
        self.preprocess_config = preprocess_config
        self.augment = augment
        self.width_stride = width_stride
        self.rows = [r for r in self.rows if self._fits(r)]

    def _fits(self, row):
        """CTC needs T >= 2*len(target)+1; drop a row too long for its own line (an importer should rarely produce one, but training
        must not crash on it)."""
        text = T.normalize(row["text"], kind=row.get("kind") or "text")
        min_t = 2 * len(self.vocab.encode(text, kind=row.get("kind") or "text")) + 1
        max_t = math.ceil(P.MAX_WIDTH / self.width_stride)
        return min_t <= max_t

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        kind = row.get("kind") or "text"
        im = P.load_image(row["image_path"], self.preprocess_config)
        if self.augment is not None: im = self.augment(im)
        text = T.normalize(row["text"], kind=kind)
        ids = self.vocab.encode(text, kind=kind)
        return {"image": P.to_input(im), "width": im.shape[1], "target": ids, "kind": kind, "text": text, "row": row}


def collate(batch, width_stride=4):
    """-> {images [B,1,H,W], input_lengths [B] (pixel), targets [sum(target_lengths)] (concatenated, CTCLoss convention),
    target_lengths [B], kinds [str,...]}. Width padded to the batch max, rounded up to `width_stride` so every bucket's output length
    formula (`ceil(W/width_stride)`) matches what the padded tensor will actually produce."""
    height = batch[0]["image"].shape[0]
    max_w = max(b["width"] for b in batch)
    max_w = math.ceil(max_w / width_stride) * width_stride
    images = np.full((len(batch), 1, height, max_w), -1.0, np.float32)
    for i, b in enumerate(batch): images[i, 0, :, : b["width"]] = b["image"]
    targets = [t for b in batch for t in b["target"]]
    return {
        "images": torch.from_numpy(images),
        "input_lengths": torch.tensor([b["width"] for b in batch], dtype=torch.long),
        "targets": torch.tensor(targets, dtype=torch.long),
        "target_lengths": torch.tensor([len(b["target"]) for b in batch], dtype=torch.long),
        "kinds": [b["kind"] for b in batch],
        "rows": [b["row"] for b in batch],
    }
