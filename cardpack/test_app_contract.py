"""The app contract: one failing pack per rule, and a pack that fits. Run: python cardpack/test_app_contract.py"""
import copy, json, sys, tempfile, unittest, zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app_contract as AC

try:
    import onnx, onnxruntime  # noqa: F401
    HAVE_ONNX = True
except ImportError:
    HAVE_ONNX = False

CLASSES = ["<blank>"] + list("0123456789./-xy")
NUMBERS = {"weight_kg": [30, 120], "temp_f": [94, 106], "pulse": [40, 180], "glucose": [2, 30], "hemoglobin": [3, 18], "gestational_month": [1, 10]}
MARKS = {"edema", "urine_albumin", "urine_bilirubin", "usg", "tt_vaccine", "iron_tablet", "calcium_tablet"}


def docs():
    """manifest.json and fields.json of a pack that fits the app: the 22 ANC fields, numbers read by grammar with the posterior."""
    fields = []
    for key in AC.APP_FIELDS["anc"]:
        if key in NUMBERS: f = {"key": key, "kind": "number", "range": NUMBERS[key], "decode": "grammar", "grammar_confidence": "posterior"}
        elif key == "bp": f = {"key": key, "kind": "bp", "range": None, "decode": "grammar", "grammar_confidence": "posterior"}
        elif key == "visit_date": f = {"key": key, "kind": "date", "range": None, "decode": "grammar", "grammar_confidence": "posterior"}
        elif key in MARKS: f = {"key": key, "kind": "mark", "range": None, "valid_values": ["y", "x", "-"]}
        else: f = {"key": key, "kind": "text", "range": None}
        fields.append({"allowed_idx": list(range(len(CLASSES))), "layout": "single", **f})
    man = {"format": "cardpack/1", "id": "anc", "version": 21, "reader": {"input": {"name": "image", "height": 48, "width": 192}, "output": {"name": "logits"}},
           "preprocess": {"remove_lines": True, "ink_gate": {"dark_below": 110, "min_dark_pixels": 12, "min_dark_fraction": 0.004}},
           "metrics": {"heldout": {"per_field": {"weight_kg": {"n": 70, "correct": 40}, "edema": {"n": 50, "correct": 49}}}}}
    return man, {"classes": CLASSES, "blank_idx": 0, "fields": fields}


def reader(blank_score=9.0, opset=17, ir=8, input_name="image", classes=len(CLASSES), steps=48):
    """A tiny ONNX reader that says "blank" on every step with the given score, whatever the cell."""
    from onnx import TensorProto as TP, helper as h, numpy_helper as nh
    base = np.zeros((steps, 1, classes), np.float32); base[:, :, 0] = blank_score
    nodes = [h.make_node("ReduceMean", [input_name], ["m"], keepdims=0), h.make_node("Mul", ["m", "zero"], ["z"]), h.make_node("Add", ["base", "z"], ["logits"])]
    g = h.make_graph(nodes, "reader", [h.make_tensor_value_info(input_name, TP.FLOAT, [1, 1, 48, 192])], [h.make_tensor_value_info("logits", TP.FLOAT, [steps, 1, classes])],
                     [nh.from_array(base, "base"), nh.from_array(np.zeros((), np.float32), "zero")])
    m = h.make_model(g, opset_imports=[h.make_opsetid("", opset)]); m.ir_version = ir
    return m.SerializeToString()


class Docs(unittest.TestCase):
    def found(self, change, names=AC.MEMBERS):
        man, fld = docs(); change(man, fld)
        return AC.check_docs(man, fld, names=names)

    def field(self, fld, key): return next(f for f in fld["fields"] if f["key"] == key)

    def test_a_pack_that_fits_has_no_findings(self):
        self.assertEqual(self.found(lambda m, f: None), [])
        self.assertEqual(self.found(lambda m, f: None, names=AC.MEMBERS + AC.OPTIONAL), [])

    def test_one_failing_pack_per_rule(self):
        cases = {
            "a reader only for": lambda m, f: m.update(id="anc_brac"),
            "names the app's anc reader asks for": lambda m, f: self.field(f, "pulse").update(key="row_06"),
            "manifest reader input": lambda m, f: m["reader"]["input"].update(name="input"),
            "the app feeds 'image' 48x192": lambda m, f: m["reader"]["input"].update(width=256),
            "remove_lines is not true": lambda m, f: m["preprocess"].update(remove_lines=False),
            "line_span is 0.9": lambda m, f: m["preprocess"].update(line_span=0.9),
            "a text field is never read": lambda m, f: self.field(f, "height_cm").update(decode="grammar"),
            "two-line fields are not covered": lambda m, f: self.field(f, "bp").update(layout="diagonal", decode="greedy"),
            "does not allow it on": lambda m, f: self.field(f, "edema").update(decode="grammar"),
            "never flagged": lambda m, f: self.field(f, "glucose").pop("grammar_confidence"),
            "take y, x and - only": lambda m, f: self.field(f, "usg").update(valid_values=["y", "n"]),
            "must be whole numbers": lambda m, f: m["metrics"]["heldout"]["per_field"]["weight_kg"].update(correct=40.0),
            "the app does not read this field": lambda m, f: m["metrics"]["heldout"]["per_field"].update(fundal_height_cm={"n": 69, "correct": 0}),
            "under the app's 5% floor": lambda m, f: m["metrics"]["heldout"]["per_field"].update(weight_kg={"n": 70, "correct": 1}, edema={"n": 50, "correct": 1}),
        }
        for want, change in cases.items():
            got = self.found(change)
            self.assertTrue(any(want in x for x in got), f"no finding with {want!r} in {got}")

    def test_a_ranged_number_read_greedily_is_the_same_finding(self):
        got = self.found(lambda m, f: self.field(f, "pulse").pop("decode"))
        self.assertEqual(len(got), 1); self.assertIn("pulse", got[0])

    def test_line_span_at_the_apps_value_and_an_extra_member(self):
        self.assertEqual(self.found(lambda m, f: m["preprocess"].update(line_span=0.6)), [])
        got = self.found(lambda m, f: None, names=AC.MEMBERS + ("notes.txt",))
        self.assertTrue(any("unexpected member" in x and "notes.txt" in x for x in got))


@unittest.skipUnless(HAVE_ONNX, "needs onnx and onnxruntime")
class Reader(unittest.TestCase):
    def test_a_decisive_reader_passes_and_each_fault_is_found(self):
        n = len(CLASSES)
        self.assertEqual(AC.check_reader(reader(), n), [])
        for want, blob in {"blank-cell probe": reader(blank_score=0.0), "opset 21": reader(opset=21), "ONNX IR 10": reader(ir=10),
                           "one tensor named 'image'": reader(input_name="input"), "does not end in the pack's": reader(classes=n + 1),
                           "not a readable ONNX model": b"not a model"}.items():
            got = AC.check_reader(blob, n)
            self.assertTrue(any(want in x for x in got), f"no finding with {want!r} in {got}")

    def test_the_probe_is_the_apps_measure(self):
        flat = np.zeros((48, 16)); self.assertAlmostEqual(AC.probe_peak(flat), 1 / 16)
        sure = flat.copy(); sure[:, 0] = 20; self.assertGreater(AC.probe_peak(sure), 0.99)

    def test_a_whole_file_is_checked_and_an_extra_member_is_seen(self):
        man, fld = docs()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "anc_v21.cardpack"
            def write(extra=None):
                with zipfile.ZipFile(p, "w") as z:
                    z.writestr("manifest.json", json.dumps(man)); z.writestr("fields.json", json.dumps(fld)); z.writestr("reader.onnx", reader())
                    for name in ("template.png", "grid.json", "fallback.json"): z.writestr(name, b"{}")
                    if extra: z.writestr(extra, b"x")
            write(); self.assertEqual(AC.check(p), [])
            write("crops.zip"); self.assertTrue(any("unexpected member" in x for x in AC.check(p)))
            p.write_bytes(b"not a zip"); self.assertTrue(AC.check(p)[0].startswith("archive"))

    def test_documents_that_are_not_a_card_packs_are_a_finding_not_a_crash(self):
        self.assertIn("cannot be read", AC.check_members({})[0])
        found = AC.check_members({"manifest.json": json.dumps({"format": "cardpack/1", "id": "anc"}), "fields.json": json.dumps({"fields": {}})})
        self.assertEqual(len(found), 1); self.assertIn("is not a card pack's", found[0])


class AppPack(unittest.TestCase):
    def members(self):
        man, fld = docs(); man["files"] = {"fields.json": "x"}
        return {"manifest.json": json.dumps(man).encode(), "fields.json": json.dumps(fld).encode()}

    def test_a_manual_field_becomes_one_the_app_does_not_read_and_loses_its_evidence(self):
        import app_pack as AP
        out = AP.set_manual(self.members(), ["weight_kg", "bp"]); man = json.loads(out["manifest.json"]); fld = {f["key"]: f for f in json.loads(out["fields.json"])["fields"]}
        for k in ("weight_kg", "bp"):
            self.assertEqual((fld[k]["kind"], fld[k]["range"], fld[k]["status"]), ("text", None, "needs-review"))
            self.assertFalse({"decode", "grammar_confidence", "bp"} & set(fld[k])); self.assertIn("manual entry", fld[k]["status_reason"])
        self.assertEqual(fld["pulse"]["kind"], "number")                                    # the others are untouched
        self.assertEqual(sorted(man["metrics"]["heldout"]["per_field"]), ["edema"])
        self.assertNotEqual(man["files"]["fields.json"], "x")                               # the hash follows the new fields.json
        self.assertEqual(AC.check_docs(man, json.loads(out["fields.json"])), [])            # and the pack still fits the app
        with self.assertRaisesRegex(ValueError, "no such field"): AP.set_manual(self.members(), ["nope"])

    def test_evidence_becomes_the_app_exact_counts_and_never_covers_a_field_the_app_skips(self):
        import app_pack as AP
        reads = [{"row": "row_03", "label": "45", "exact": True}, {"row": "row_03", "label": "50", "exact": False}, {"row": "row_03", "label": "", "exact": False},
                 {"row": "row_08", "label": "30", "exact": False}, {"row": "usg", "label": "y", "exact": True}]
        pf = json.loads(AP.set_evidence(self.members(), reads)["manifest.json"])["metrics"]["heldout"]["per_field"]
        self.assertEqual(sorted(pf), ["usg", "weight_kg"])                                   # row_08 is fundal height: a text field here
        self.assertEqual((pf["weight_kg"]["n"], pf["weight_kg"]["correct"]), (2, 1))       # the empty-label cell is not a labeled cell
        self.assertEqual(len(pf["usg"]["ci95"]), 2)
        m = self.members(); man = json.loads(m["manifest.json"]); man["metrics"]["heldout"]["per_field"]["height_cm"] = {"n": 5, "correct": 0, "ci95": [0, 1]}
        m["manifest.json"] = json.dumps(man).encode()
        self.assertNotIn("height_cm", json.loads(AP.set_evidence(m)["manifest.json"])["metrics"]["heldout"]["per_field"])


class Validate(unittest.TestCase):
    def test_validate_reports_the_contract_only_when_asked(self):
        import cardpack as cp, synthetic
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.cardpack"; cp.build(synthetic.build_members(), p)
            self.assertEqual(cp.validate(p, check_reader=False), [])
            got = cp.validate(p, check_reader=False, app_compat=True)
            self.assertTrue(any("the app has a reader only for" in x for x in got), got)


if __name__ == "__main__":
    unittest.main()
