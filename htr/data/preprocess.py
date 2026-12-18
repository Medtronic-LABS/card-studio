"""Image -> model input. Dynamic width (unlike the legacy fixed 48x192 canvas): height is fixed, width scales with the line and is
capped at `max_width`; padding to a batch or bucket width is `dataset.collate`'s job, not this module's, so a line's `input_lengths`
stays meaningful.

`load_image` keeps the legacy grayscale-resize-by-height behavior (cv2.INTER_AREA) and adds: an optional CLAHE/stretch contrast step,
deskew (small-angle, via the text's minAreaRect), denoise (median blur), and invert-if-dark (a photo with light ink on a dark page, or a
scan with the scale flipped, is inverted so ink is dark-on-light like every training image)."""
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

HEIGHT = 48
MAX_WIDTH = 1024
DEFAULT_CONFIG = {"height": HEIGHT, "max_width": MAX_WIDTH, "contrast": "none", "deskew": False, "denoise": False, "invert_if_dark": True}


def _require_cv2():
    if cv2 is None: raise ImportError("opencv-python is required for htr.data.preprocess")


def resize_to_height(im, height=HEIGHT, max_width=MAX_WIDTH):
    """Grayscale image -> same aspect ratio at this height, width capped at max_width (never upscaled past it)."""
    h, w = im.shape[:2]
    width = min(max_width, max(1, round(w * height / h)))
    return cv2.resize(im, (width, height), interpolation=cv2.INTER_AREA)


def invert_if_dark(im):
    """Flip polarity when the image is mostly dark (ink should be dark strokes on a light background)."""
    return 255 - im if im.mean() < 127 else im


def apply_contrast(im, mode="none"):
    if mode == "none" or mode is None: return im
    if mode == "clahe": return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(im)
    if mode == "stretch":
        lo, hi = np.percentile(im, (1, 99))
        if hi <= lo: return im
        return np.clip((im.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    raise ValueError(f"unknown contrast mode {mode!r} (use none, clahe or stretch)")


def deskew(im):
    """Rotate by the small angle of the ink's minimum-area bounding box. A no-op on a mostly-blank or already-straight image."""
    ink = np.column_stack(np.where(im < 200))
    if len(ink) < 20: return im
    angle = cv2.minAreaRect(ink.astype(np.float32))[-1]
    if angle < -45: angle = 90 + angle
    if abs(angle) < 0.5 or abs(angle) > 15: return im
    h, w = im.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def denoise(im):
    return cv2.medianBlur(im, 3)


def preprocess(im, config=None):
    """Grayscale array (any size) -> grayscale array at fixed height, dynamic width, dark-ink-on-light convention. `config` overlays
    DEFAULT_CONFIG; unset keys keep their default."""
    _require_cv2()
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    if cfg["invert_if_dark"]: im = invert_if_dark(im)
    if cfg["denoise"]: im = denoise(im)
    if cfg["deskew"]: im = deskew(im)
    im = apply_contrast(im, cfg["contrast"])
    return resize_to_height(im, cfg["height"], cfg["max_width"])


def load_image(path, config=None):
    _require_cv2()
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None: raise ValueError(f"cannot read image {path}")
    return preprocess(im, config)


def to_input(im):
    """uint8 grayscale -> float32 in roughly [-1, 1] (mean 0.5, std 0.5), the network's expected input."""
    return (im.astype(np.float32) / 255.0 - 0.5) / 0.5
