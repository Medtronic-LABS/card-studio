"""What the reader is fed must be what the app feeds it. The app (uhis_lf_mobile lib/features/visit/local_reader/anc_reader.dart) erases
the printed ruled lines of a cell (_removeLines), then fits it to 48 high with the width rounded (_prepare). This test writes those steps
out again from the Dart source and checks the Python paths against them: cleanup.remove_lines, common.app_input (training with
CARDSTUDIO_TRAIN_INPUT=app) and suggest._input(app=True) (Studio's own reads for review evidence). Drawn cells only.
Run: python -m unittest discover -s tests"""
import math, os, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "work_phaseA"))
import cv2, numpy as np
import cleanup, suggest


def dart_remove_lines(gray):
    """anc_reader.dart _removeLines, step for step."""
    _, ink = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    kh = max(9, round_half_up(gray.shape[1] * 0.6)); kv = max(9, round_half_up(gray.shape[0] * 0.6))
    h = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kh, 1)))
    v = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, kv)))
    lines = cv2.dilate(cv2.bitwise_or(h, v), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    return cv2.bitwise_or(gray, lines)


def round_half_up(x):
    """Dart's num.round() for the positive sizes used here."""
    return int(math.floor(x + 0.5))


def dart_fit(gray, model_h=48, model_w=192):
    """anc_reader.dart _prepare after the ink gate: scale = modelH / rows, width rounded, INTER_AREA, white padding on the right."""
    nw = min(model_w, max(1, round_half_up(gray.shape[1] * (model_h / gray.shape[0]))))
    canvas = np.full((model_h, model_w), 255, np.uint8); canvas[:, :nw] = cv2.resize(gray, (nw, model_h), interpolation=cv2.INTER_AREA)
    return canvas


def cell(w=143, h=57, seed=0):
    """A drawn cell: ruled lines on the edges, a pale paper ground, two handwritten-ish strokes."""
    rng = np.random.default_rng(seed)
    g = np.clip(235 + rng.normal(0, 6, (h, w)), 0, 255).astype(np.uint8)
    cv2.line(g, (0, 3), (w - 1, 3), 60, 2); cv2.line(g, (0, h - 4), (w - 1, h - 4), 60, 2); cv2.line(g, (2, 0), (2, h - 1), 60, 2)
    cv2.putText(g, "74", (30, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 20, 3)
    return g


class AppInput(unittest.TestCase):
    def test_line_removal_is_the_apps(self):
        for seed, (w, h) in enumerate([(143, 57), (90, 40), (220, 61), (31, 30)]):
            g = cell(w, h, seed)
            self.assertTrue(np.array_equal(cleanup.remove_lines(g), dart_remove_lines(g)), (w, h))

    def test_training_input_with_app_mode_is_the_apps(self):
        import common
        for seed, (w, h) in enumerate([(143, 57), (90, 40), (221, 61)]):
            g = cell(w, h, seed)
            expect = dart_fit(dart_remove_lines(g))
            got = np.full((48, 192), 255, np.uint8); a = common.app_input(g); got[:, :a.shape[1]] = a
            self.assertTrue(np.array_equal(got, expect), (w, h))
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "c.png"; cv2.imwrite(str(p), g)
                with mock.patch.dict(os.environ, {"CARDSTUDIO_TRAIN_INPUT": "app"}):
                    self.assertTrue(np.array_equal(common.load_image(p), expect))
                os.environ.pop("CARDSTUDIO_TRAIN_INPUT", None)
                self.assertFalse(np.array_equal(common.load_image(p), expect))          # the default stays the stored crop, lines and all

    def test_studios_own_reads_for_review_are_the_apps(self):
        g = cell()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.png"; cv2.imwrite(str(p), g)
            x = suggest._input(p, 48, 192, app=True)
            self.assertTrue(np.allclose(x, (dart_fit(dart_remove_lines(g)).astype(np.float32) / 255.0 - 0.5) / 0.5))
            self.assertFalse(np.allclose(suggest._input(p, 48, 192), x))          # suggestions keep reading the stored crop as before


if __name__ == "__main__":
    unittest.main()
