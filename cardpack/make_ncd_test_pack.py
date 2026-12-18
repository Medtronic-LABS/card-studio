"""TEST ONLY: ncd_brac_v1.cardpack = the NCD template, grid and field list from Studio + the ANC reader weights from anc_brac_v3.
The reader has never seen an NCD card, so every field is needs-review and no held-out number exists. It exists to exercise the app's
import and NCD scan path end to end. Replace it with a pack trained on labeled NCD cells (walkthrough/ncd) before real use."""
import json, sys, time
from pathlib import Path
import cv2
import cardpack as cp

ROOT = cp.HERE.parent
TPL = ROOT / "studio" / "templates" / "ncd_brac" / "v1"
FIELDS = json.loads((ROOT / "studio" / "cards" / "ncd_brac" / "fields.json").read_text())["fields"]
KIND = {"number": "number", "date": "date", "bp": "bp", "mark": "mark", "text": "text"}

SRC = Path(sys.argv[2]) if len(sys.argv) > 2 else cp.HERE / "out" / "anc_brac_v3.cardpack"   # the reader weights to borrow
VERSION = int(sys.argv[3]) if len(sys.argv) > 3 else 1
src = cp.read(SRC)
man = json.loads(src["manifest.json"])
classes_doc = json.loads(src["fields.json"])
classes, blank = classes_doc["classes"], classes_doc["blank_idx"]
ci = {c: i for i, c in enumerate(classes)}
ALLOWED = {"number": "0123456789./", "date": "0123456789./.-", "bp": "0123456789/", "mark": "yx-", "text": None}

grid = json.loads((TPL / "grid.json").read_text())
fields = []
for key in grid["cols"]:
    spec = FIELDS.get(key, {"kind": "text"}); kind = KIND[spec["kind"]]
    chars = ALLOWED[kind]
    idx = list(range(len(classes))) if chars is None else sorted({blank} | {ci[c] for c in chars if c in ci})
    e = {"key": key, "kind": kind, "allowed_idx": idx, "range": spec.get("range"), "min_confidence": 0.5 if kind == "mark" else 0.7,
         "status": "needs-review", "status_reason": "test pack: an ANC reader that has never been trained on NCD cells"}
    if kind == "bp": e["bp"] = {"sys": [70, 220], "dia": [40, 130], "sys_above_dia": True}; e["layout"] = "diagonal"
    if kind == "mark": e["valid_values"] = ["y", "x", "-"]
    fields.append(e)

tmpl = (TPL / "template.png").read_bytes()
th, tw = cv2.imread(str(TPL / "template.png"), 0).shape
members = {"template.png": tmpl, "grid.json": json.dumps(grid).encode(), "reader.onnx": src["reader.onnx"], "fallback.json": src["fallback.json"],
           "fields.json": json.dumps({"schema": "cardpack-fields/1", "classes": classes, "blank_idx": blank, "fields": fields}, indent=1, ensure_ascii=False).encode()}
if "reader.tflite" in src: members["reader.tflite"] = src["reader.tflite"]   # same weights, TFLite form
man.update(id="ncd_brac", version=VERSION, name="NCD card (TEST: ANC reader, untrained on NCD)", created=time.strftime("%Y-%m-%d"))
man["template"] = {"file": "template.png", "width": tw, "height": th, "grid_scale": grid["image_size"][0] / tw}
man["grid"] = {"file": "grid.json", "type": "ruled-rows-v1", "cell_margin": man["grid"].get("cell_margin", 12)}
man["metrics"] = {"heldout": None, "note": f"TEST PACK. Reader weights borrowed from {SRC.name}, trained on ANC cards only. No NCD evaluation exists."}
man["files"] = {n: cp.sha256(members[n]) for n in cp.hashed(members)}
members["manifest.json"] = json.dumps(man, indent=1).encode()
out = Path(sys.argv[1]) if len(sys.argv) > 1 else cp.HERE / "out" / f"ncd_brac_v{VERSION}.cardpack"
cp.build(members, out)
errs = cp.validate(out, check_reader=True)
print(f"wrote {out} ({out.stat().st_size} bytes); validation errors: {errs or 'none'}")
