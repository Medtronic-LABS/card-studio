"""Synthetic lines, for pretraining before enough real labeled Bengali lines exist. Two generators:

- font: renders a random writable Bengali "word"/line with a TrueType/OpenType font via Pillow. Correct shaping (conjuncts;
  reordering a vowel sign like ি/ে/ৈ that is written before its consonant) needs libraqm; `shaping_support()` says whether Pillow
  has it, and every row this generator makes carries that flag, rather than silently shipping glyph soup as if it were correct.
  Fonts are not bundled (OFL licence: the user downloads Noto Sans/Serif Bengali, Siyam Rupali, Hind Siliguri, Lohit, Kalpurush -
  `available_fonts` just looks under a directory for .ttf/.otf files).
- digits: the existing numeric/date/bp card-cell compositor (`studio/synthgen.py`: digit glyph pool, grammars, real card
  backgrounds, photocopy/phone damage) - reused here as the plan asks, not reimplemented. Needs that module's own environment
  (OpenCV, a NumtaDB digit pool, a card with a blank-card background).

Needs Pillow (font) or studio/synthgen's deps (digits); neither is imported by htr/__init__.py."""
import random
from pathlib import Path

import numpy as np

from .. import text as T

FONT_EXTS = (".ttf", ".otf")


def shaping_support():
    """-> (ok, reason). ok False means Pillow has no libraqm: a font-rendered line with a conjunct or a pre-base vowel sign may come
    out as separate, unshaped glyphs instead of the correct ligature/reordering."""
    try:
        import PIL.features
    except ImportError:
        return False, "Pillow is not installed"
    if PIL.features.check("raqm"): return True, ""
    return False, "Pillow has no libraqm support: conjuncts and reordering vowel signs will not shape correctly"


def available_fonts(fonts_dir):
    """.ttf/.otf files under `fonts_dir` (any depth). [] when the directory does not exist or has none yet."""
    d = Path(fonts_dir)
    return sorted(str(p) for p in d.rglob("*") if p.suffix.lower() in FONT_EXTS) if d.is_dir() else []


# ---------------------------------------------------------------- random writable text
def random_word(vocab, rng, min_len=2, max_len=8, tries=50):
    """A random 'word' (not a real one: random graphemes from the vocabulary's own groups, retried until `htr.text.problems` says
    it is writable) - a consonant run with occasional vowel signs and virama-joined conjuncts, sometimes starting on an independent
    vowel. Raises RuntimeError if `tries` all come out unwritable (should not happen for the default vocabulary)."""
    consonants = [vocab.classes[i] for i in vocab.groups["consonant"]]
    vowels = [vocab.classes[i] for i in vocab.groups["independent_vowel"]]
    signs = [vocab.classes[i] for i in vocab.groups["vowel_sign"]]
    for _ in range(tries):
        n, out = rng.randint(min_len, max_len), []
        for i in range(n):
            if i == 0 and vowels and rng.random() < 0.15:
                out.append(rng.choice(vowels)); continue
            out.append(rng.choice(consonants))
            if signs and i + 1 == n: out.append(rng.choice(signs))                       # a cluster never ends mid-conjunct
            elif consonants and rng.random() < 0.25 and i + 1 < n: out.append(T.VIRAMA)   # a conjunct: next loop turn adds its second consonant
            elif signs and rng.random() < 0.45: out.append(rng.choice(signs))
        s = T.normalize("".join(out))
        if s and not T.problems(s): return s
    raise RuntimeError(f"could not generate a writable random word in {tries} tries")


def random_line(vocab, rng, n_words=(1, 4)):
    return " ".join(random_word(vocab, rng) for _ in range(rng.randint(*n_words)))


# ---------------------------------------------------------------- font rendering
def render_line(text, font_path, height=48, font_size=None):
    """text -> (image, used_raqm): one grayscale line, dark strokes on white, scaled to `height`. used_raqm says whether this
    specific render actually got RAQM shaping (Pillow silently falls back to basic layout when it was not built with libraqm)."""
    from PIL import Image, ImageDraw, ImageFont
    from . import preprocess as P
    size = font_size or int(height * 0.8)
    used_raqm = False
    font = None
    layout = getattr(getattr(ImageFont, "Layout", None), "RAQM", None)
    if layout is not None:
        try: font = ImageFont.truetype(font_path, size, layout_engine=layout); used_raqm = shaping_support()[0]
        except (OSError, ValueError, ImportError): font = None
    if font is None: font = ImageFont.truetype(font_path, size)
    probe = Image.new("L", (1, 1), 255)
    bbox = ImageDraw.Draw(probe).textbbox((0, 0), text, font=font)
    w, h = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    pad = max(2, size // 6)
    img = Image.new("L", (w + 2 * pad, h + 2 * pad), 255)
    ImageDraw.Draw(img).text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=0)
    arr = np.array(img, dtype=np.uint8)
    if arr.shape[0] != height: arr = P.resize_to_height(arr, height=height, max_width=max(1, arr.shape[1] * 4))
    return arr, used_raqm


def generate_font_lines(vocab, fonts_dir, out_dir, n, height=48, seed=0):
    """Write `n` synthetic line images under `out_dir` and -> (rows, report). rows: manifest-shaped (`htr.data.manifest.COLS`,
    document_type "synthetic", writer_id "font:<font name>" - one synthetic writer per font, so a split never mixes a font's lines
    across train/validation/test). report: {shaping_support, shaping_reason, fonts_used}. Raises FileNotFoundError when
    `fonts_dir` has no .ttf/.otf files yet."""
    import cv2
    fonts = available_fonts(fonts_dir)
    if not fonts:
        raise FileNotFoundError(f"no .ttf/.otf fonts under {fonts_dir}: download OFL Bengali fonts there first "
                                 f"(Noto Sans/Serif Bengali, Siyam Rupali, Hind Siliguri, Lohit, Kalpurush)")
    ok, reason = shaping_support()
    rng = random.Random(seed)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows, used_any_raqm = [], False
    for i in range(n):
        text = random_line(vocab, rng)
        font = fonts[rng.randrange(len(fonts))]
        img, used_raqm = render_line(text, font, height)
        used_any_raqm = used_any_raqm or used_raqm
        path = out_dir / f"synth_{i:06d}.png"
        cv2.imwrite(str(path), img)
        rows.append({"image_path": str(path), "text": text, "writer_id": f"font:{Path(font).stem}", "document_type": "synthetic",
                     "source": Path(font).stem, "line_id": f"synth:{i:06d}", "kind": "text", "width": img.shape[1], "height": img.shape[0]})
    return rows, {"shaping_support": ok, "shaping_reason": reason, "shaping_used": used_any_raqm, "fonts_used": sorted({Path(f).stem for f in fonts})}


# ---------------------------------------------------------------- digit compositor (studio/synthgen.py, reused)
def generate_digit_cells(card, out_dir, n, seed=0, mix=None):
    """Delegates to `studio/synthgen.py`'s existing numeric/date/bp cell compositor for one card - the generator the plan keeps as
    one of this module's, not reimplemented. -> (rows, report). rows: manifest-shaped, document_type "synthetic_cell", kind one of
    number/date/bp, writer_id "synth:<card>". Raises whatever `synthgen.load_pool`/`synthgen.backgrounds` raise when the NumtaDB
    pool or the card's blank-card background are not available (OSError / ValueError - same as `studio/tests/test_subcells.py`
    already expects and skips on)."""
    import sys
    import cv2
    studio_dir = str(Path(__file__).resolve().parent.parent.parent / "studio")
    if studio_dir not in sys.path: sys.path.insert(0, studio_dir)
    import synthgen as G
    pool = G.load_pool()
    bgs = G.backgrounds(card)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        s = G.sample(rng, pool, bgs, mix)
        for img, label, suffix in G.pieces(s):
            path = out_dir / f"synth_{card}_{i:06d}{suffix}.png"
            cv2.imwrite(str(path), img)
            rows.append({"image_path": str(path), "text": label, "writer_id": f"synth:{card}", "document_type": "synthetic_cell",
                         "source": card, "line_id": f"synth:{card}:{i:06d}{suffix}", "kind": s["kind"], "width": img.shape[1], "height": img.shape[0]})
    return rows, {"card": card, "n_samples": n}
