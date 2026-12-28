"""The digit referee: an independent reader of the digits in a number, date or BP cell, for review evidence. Local only; needs torch.

A small ResNet (677k parameters) that classifies one isolated Bengali digit (docs/architecture.md, section 4; trained by
work/khulna-labelling/digit_v2.py on NumtaDB and BanglaDigit: 99.8% on a random hold-out, 98.9% mean on held-out NumtaDB sources).
It never trained on card cells and shares no weights with the card reader, so where it agrees with a label that is a second opinion.

How a cell is read: ruled lines and long strokes are removed, the remaining ink is split into connected components, components the size
of a digit are taken left to right, and each is classified. The answer is digits only and is compared with the label's digits only; a
separator drawn as a bar or slash looks like a 1 and adds a glyph, which makes the read "unsure" rather than wrong. Touching or broken digits split wrongly, so an answer whose length differs from the
label's digit count is "unsure" and never counts as a disagreement.

The weights are not in the repository. Point CARDSTUDIO_REFEREE at the model.pt (default studio/referee/model.pt); without them every
read is None and the review screen shows no referee column.
"""
import os
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "referee" / "model.pt"
KINDS = ("number", "date", "bp")
MIN_CONF = 0.6                     # a glyph the referee is less sure of than this makes the whole cell "unsure"
_model = {"path": None, "net": None}


def weights_path():
    return Path(os.environ.get("CARDSTUDIO_REFEREE") or DEFAULT)


def available():
    return weights_path().is_file()


def to28(g):
    """White strokes on black, tight crop, aspect kept, centred in a 28x28 frame (MNIST style): the preprocessing the referee was trained
    with (work/khulna-labelling/digit_classifier.to28). g: dark ink on light paper, or white on black. None when there is too little ink."""
    if g.mean() > 127: g = 255 - g
    lo, hi = np.percentile(g, 50), np.percentile(g, 99.5)
    g = np.clip((g.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    ys, xs = np.where(g > 80)
    if len(ys) < 8: return None
    g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = 20.0 / max(g.shape)
    g = cv2.resize(g, (max(1, round(g.shape[1] * s)), max(1, round(g.shape[0] * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((28, 28), np.uint8); y0, x0 = (28 - g.shape[0]) // 2, (28 - g.shape[1]) // 2
    out[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g
    return out


def glyphs(gray):
    """The digit-sized ink components of a cell crop, left to right, as 28x28 arrays. Ruled lines, the cell frame, a printed diagonal and specks are
    dropped (the same rules as work/khulna-labelling/first_glyph.py, applied to every component instead of the first). A dot is a speck
    and goes; a tall bar or a slash cannot be told from a written 1 and stays, so a date's glyph count rarely matches and verdict() is unsure."""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = ink.shape
    hl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(w * .5)), 1)))
    vl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, int(h * .8)))))          # a ruled line spans the cell; a written 1 does not
    ink = cv2.subtract(ink, cv2.dilate(cv2.bitwise_or(hl, vl), np.ones((5, 5), np.uint8)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    comps = []
    for i in range(1, n):
        x, y, cw, ch, area = st[i]
        fill = area / float(cw * ch)
        if area < 25 or ch < 0.18 * h: continue                          # specks and ink fragments
        if fill < 0.14 and max(cw, ch) > 0.45 * w: continue               # the printed diagonal, or a long ruled-line remnant
        if x <= 2 and cw <= 6: continue                                   # the cell frame at the left edge
        comps.append((x, i, (x, y, cw, ch)))
    out = []
    for _, i, (x, y, cw, ch) in sorted(comps):
        a = to28(np.where(lab[y:y + ch, x:x + cw] == i, 255, 0).astype(np.uint8))
        if a is not None: out.append(a)
    return out


def _net():
    import torch, torch.nn as nn, torch.nn.functional as F

    class Block(nn.Module):
        def __init__(self, i, o, stride):
            super().__init__()
            self.a, self.b = nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.Conv2d(o, o, 3, 1, 1, bias=False)
            self.na, self.nb = nn.BatchNorm2d(o), nn.BatchNorm2d(o)
            self.skip = None if (i == o and stride == 1) else nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))

        def forward(self, x):
            y = self.nb(self.b(F.relu(self.na(self.a(x)))))
            return F.relu(y + (x if self.skip is None else self.skip(x)))

    w = 32          # work/khulna-labelling/digit_v2.py net(width=32): its layer names are the state dict's keys
    return nn.Sequential(nn.Conv2d(1, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(), Block(w, w, 1), Block(w, 2 * w, 2), Block(2 * w, 2 * w, 1),
                         Block(2 * w, 4 * w, 2), Block(4 * w, 4 * w, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(4 * w, 10))


def _load():
    import torch
    p = weights_path()
    if _model["path"] != p:
        net = _net(); net.load_state_dict(torch.load(p, map_location="cpu")); net.eval()
        _model.update(path=p, net=net)
    return _model["net"]


def classify(arrays):
    """[(digit, confidence)] for 28x28 glyph arrays."""
    if not arrays: return []
    import torch, torch.nn.functional as F
    with torch.no_grad():
        p = F.softmax(_load()(torch.from_numpy(np.stack(arrays)).float().div(255).unsqueeze(1)), 1)
    conf, digit = p.max(1)
    return [(int(d), float(c)) for d, c in zip(digit, conf)]


def read(gray):
    """{"text": the cell's digits as read, "confidence": the least sure glyph's, "glyphs": how many} for a cell crop (gray, dark ink on light).
    None when the weights are missing. text "" when no digit-sized ink was found."""
    if not available(): return None
    got = classify(glyphs(gray))
    return {"text": "".join(str(d) for d, _ in got), "confidence": round(min((c for _, c in got), default=0.0), 4), "glyphs": len(got)}


def verdict(label, r):
    """Does the referee agree with a label? True, False, or None (no read, no digits in the label, a glyph count that differs from the
    label's digit count, or a glyph it is unsure of). Only the digits are compared."""
    digits = "".join(ch for ch in (label or "") if ch.isdigit())
    if r is None or not digits or len(r["text"]) != len(digits) or r["confidence"] < MIN_CONF: return None
    return r["text"] == digits
