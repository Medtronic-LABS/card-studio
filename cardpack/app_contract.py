"""Will the phone app, as it is today, load this pack and read cards the way Studio scored it? Run on the final file, after any re-keying.

    python app_contract.py PACK.cardpack [PACK...]         exit 0 = every rule holds

`cardpack.validate` says a pack is well-formed. This says more: that the app's own parser and reader (uhis_lf_mobile,
lib/features/visit/local_reader) will accept it and behave as studio/appscore.py assumed when it scored the reader. Each rule names the
app behaviour it protects against; docs/app-contract.md has the reasons in full.

  loads at all      only the members the app knows; a pack id the app has a reader for, with the field names that reader asks for;
                    a reader input named `image`, 1 x 1 x 48 x 192; an ONNX file the app's runtime can open (IR and opset limits);
                    whole-number held-out counts (the app casts them to int); `decode: grammar` only where the app allows it.
  keeps reading     the newest version of a pack id wins and there is no falling back to an older one, so a pack that passes import
                    but fails the app's blank-cell probe, or whose own held-out numbers are under the app's floor, switches card
                    reading off until someone deletes it.
  reads as scored   ruled lines erased (the app's span is fixed; `preprocess.line_span` is ignored, so a reader trained at another
                    span is misread); every ranged one-line number says `decode: grammar` + `grammar_confidence: posterior` (the app
                    decodes those by grammar whatever the pack says, and without the two keys reports a confidence that sits at 1,
                    so no number is ever flagged); one-line layouts only; held-out evidence only for fields the app reads.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rekey_anc_brac_to_anc as rekey

MEMBERS = ("manifest.json", "template.png", "grid.json", "fields.json", "reader.onnx", "fallback.json")       # card_pack.dart kPackMembers
OPTIONAL = ("reader.tflite",)
APP_FIELDS = {"anc": list(rekey.NAMES)}           # pack id -> the field names the app's reader for that card asks for, in grid order
INPUT_NAME, INPUT_H, INPUT_W = "image", 48, 192   # anc_reader.dart: the tensor name and size it feeds
MAX_IR, MAX_OPSET = 8, 19                         # the app bundles ONNX Runtime 1.15.1
MIN_PROBE_PEAK = 0.25                             # reader_probe.dart kMinProbePeak: mean best-class probability on a white cell
MIN_HELDOUT_EXACT = 0.05                          # card_pack.dart minUsableExact
LINE_SPAN = 0.6                                   # anc_reader.dart _removeLines


def _ranged_number(f):
    return f["kind"] == "number" and f.get("range") is not None and f.get("layout", "single") == "single"


def check_docs(man, fld, names=None):
    """The rules that need only manifest.json and fields.json. -> list of findings (empty: all hold)."""
    out = []; names = set(names) if names is not None else None
    pid = man.get("id")
    if pid not in APP_FIELDS: out.append(f"pack id {pid!r}: the app has a reader only for {', '.join(sorted(APP_FIELDS))}")
    else:
        keys = [f["key"] for f in fld["fields"]]
        if keys != APP_FIELDS[pid]: out.append(f"fields are not the {len(APP_FIELDS[pid])} names the app's {pid} reader asks for, in order (first difference: "
                                               f"{next((f'{a!r} where {b!r} is expected' for a, b in zip(keys, APP_FIELDS[pid]) if a != b), 'a different number of fields')})")
    if names is not None:
        extra = sorted(names - set(MEMBERS) - set(OPTIONAL))
        if extra: out.append(f"unexpected member(s) {extra}: the app refuses a pack that holds anything but {', '.join(MEMBERS + OPTIONAL)}")
    r = man["reader"]["input"]
    if (r.get("name"), r.get("height"), r.get("width")) != (INPUT_NAME, INPUT_H, INPUT_W):
        out.append(f"manifest reader input is {r.get('name')!r} {r.get('height')}x{r.get('width')}: the app feeds {INPUT_NAME!r} {INPUT_H}x{INPUT_W}")
    pp = man["preprocess"]
    if pp.get("remove_lines") is not True: out.append("preprocess.remove_lines is not true: with ruled lines left in, the app's ink gate passes empty cells and the reader invents values on them")
    if "line_span" in pp and float(pp["line_span"]) != LINE_SPAN:
        out.append(f"preprocess.line_span is {pp['line_span']}: this app ignores it and erases at {LINE_SPAN}, so a reader trained at another span is misread")
    read = []
    for f in fld["fields"]:
        k, kind, layout = f["key"], f["kind"], f.get("layout", "single")
        if kind == "text":
            if "decode" in f or "grammar_confidence" in f: out.append(f"{k}: a text field is never read by the app; it must not carry decode or grammar_confidence")
            continue
        read.append(k)
        if layout != "single": out.append(f"{k}: layout {layout}: two-line fields are not covered by the app-exact score, so this pack's numbers would not describe the phone")
        if f.get("decode") == "grammar" and not (layout == "single" and (kind in ("date", "bp") or _ranged_number(f))):
            out.append(f"{k}: decode grammar on a field the app does not allow it on (the whole pack is refused)")
        if _ranged_number(f) and (f.get("decode") != "grammar" or f.get("grammar_confidence") != "posterior"):
            out.append(f"{k}: a ranged number without decode grammar + grammar_confidence posterior: the app reads it by grammar anyway and reports a confidence that stays at 1, so it is never flagged")
        if kind == "mark" and set(f.get("valid_values") or []) != {"y", "x", "-"}: out.append(f"{k}: the app's tick fields take y, x and - only")
    pf = ((man.get("metrics") or {}).get("heldout") or {}).get("per_field") or {}
    n = k_ = 0
    for key, v in pf.items():
        if not all(isinstance(v.get(x), int) and not isinstance(v.get(x), bool) for x in ("n", "correct")):
            out.append(f"held-out evidence for {key}: n and correct must be whole numbers (the app casts them, and a pack that fails the cast is refused)"); continue
        if key not in read: out.append(f"held-out evidence for {key}: the app does not read this field, so its cells say nothing about what the pack does on the phone")
        n += v["n"]; k_ += v["correct"]
    if n and k_ / n < MIN_HELDOUT_EXACT: out.append(f"pooled held-out exact match {k_ / n:.1%} is under the app's {MIN_HELDOUT_EXACT:.0%} floor: the app treats the pack as unable to read")
    return out


def probe_peak(scores):
    """reader_probe.dart meanPeakProbability on scores [steps, classes]."""
    import numpy as np
    z = np.asarray(scores, np.float64); z = z - z.max(1, keepdims=True)
    return float((1.0 / np.exp(z).sum(1)).mean())


def check_reader(onnx_bytes, n_classes):
    """The rules about reader.onnx itself. -> list of findings."""
    out = []
    try:
        import onnx
        model = onnx.load_model_from_string(onnx_bytes)
        opset = max((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), default=0)
        if model.ir_version > MAX_IR: out.append(f"reader.onnx is ONNX IR {model.ir_version}: the app's runtime opens up to IR {MAX_IR}")
        if opset > MAX_OPSET: out.append(f"reader.onnx uses opset {opset}: the app's runtime runs up to opset {MAX_OPSET}")
    except ImportError:
        out.append("cannot check the reader's ONNX version: the onnx package is not installed")
    except Exception as e:
        return out + [f"reader.onnx is not a readable ONNX model: {type(e).__name__}"]
    try:
        import numpy as np, onnxruntime as ort
        s = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
        ins = [i.name for i in s.get_inputs()]
        if ins != [INPUT_NAME]: return out + [f"reader.onnx inputs are {ins}: the app feeds one tensor named {INPUT_NAME!r}"]
        y = s.run(None, {INPUT_NAME: np.ones((1, 1, INPUT_H, INPUT_W), np.float32)})[0]          # a white cell, as the app's probe feeds it
        if y.size % n_classes or y.shape[-1] != n_classes: return out + [f"reader.onnx output {tuple(y.shape)} does not end in the pack's {n_classes} classes"]
        peak = probe_peak(y.reshape(-1, n_classes))
        if peak < MIN_PROBE_PEAK: out.append(f"reader.onnx fails the app's blank-cell probe ({peak:.3f}, needs {MIN_PROBE_PEAK}): the app drops the reader, and with no older pack to fall back to card reading stops")
    except ImportError:
        out.append("cannot run the reader: onnxruntime is not installed")
    except Exception as e:
        out.append(f"reader.onnx does not run on a {INPUT_H}x{INPUT_W} cell: {type(e).__name__}")
    return out


def check_members(members):
    """Every rule, on a pack's members {name: bytes}. -> list of findings."""
    try: man = json.loads(members["manifest.json"]); fld = json.loads(members["fields.json"])
    except (KeyError, ValueError) as e: return [f"manifest.json or fields.json cannot be read: {type(e).__name__}"]
    try: out = check_docs(man, fld, names=members.keys())
    except (KeyError, TypeError, AttributeError) as e:          # not the documents a card pack has: say so instead of failing
        return [f"manifest.json or fields.json is not a card pack's ({type(e).__name__}: {e}); run cardpack.validate for the details"]
    if "reader.onnx" in members: out += check_reader(members["reader.onnx"], len(fld["classes"]))
    return out


def check(path):
    """-> list of findings for a .cardpack file. The zip is listed directly, so a member cardpack.read would skip is still seen."""
    import zipfile
    try:
        with zipfile.ZipFile(path) as z: members = {n: z.read(n) for n in z.namelist()}
    except (OSError, zipfile.BadZipFile) as e:
        return [f"archive: {type(e).__name__}"]
    return check_members(members)


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit("usage: python app_contract.py PACK.cardpack [PACK...]")
    bad = 0
    for p in sys.argv[1:]:
        found = check(p)
        print(f"{p}: {'fits the app' if not found else 'DOES NOT FIT THE APP'}")
        for x in found: print("  -", x)
        bad += bool(found)
    sys.exit(1 if bad else 0)
