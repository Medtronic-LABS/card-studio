"""Score a reader the way the phone app reads, fills and flags a card. Local only.

Studio's other scores read a stored crop greedily. The app does more, and this module follows it step by step
(uhis_lf_mobile, lib/features/visit/local_reader; the file each step comes from is named):

  1. A field of kind "text" is never read: the cell stays empty for the worker (card_pipeline.dart).
  2. Printed ruled lines are erased at the app's fixed span, when the pack says remove_lines (anc_reader.dart _removeLines).
  3. Ink gate on the cell's interior: too little ink and the cell is not read (anc_reader.dart _prepare).
  4. The cell is fitted to 48 x 192 and scored by the reader.
  5. A ranged one-line number is decoded against the values it can hold whatever the pack says; so is any field the pack marks
     `decode: grammar`. When no value fits, the read falls back to greedy. Confidence is the posterior only when the pack says both
     `decode: grammar` and `grammar_confidence: posterior`; otherwise min(1, exp(margin)), which is 1 for nearly every read
     (anc_reader.dart read, numberGrammar).
  6. The form takes a value when it parses: a number, sys/dia, D/M/YY, or a tick (y = yes; x and - both = no)
     (local_anc_visit_extraction_repository.dart).
  7. The worker is told to check a field when it is `bp` or `visit_date`, when the value is not one the field can hold, or when
     confidence is under 0.4. The pack's min_confidence, status and fallback play no part in that.

What is counted per cell: exact (text equals the label), fill (the form took a value), wrong fill (it took a value other than the
label's), and silent wrong fill (a wrong fill nobody was told to check). Silent wrong fills per 100 cells is the number that matters for
safety. Two-line fields (stacked, diagonal) are not scored here.

    python appscore.py run RUN [--card CARD] [--blank N]     a training run's held-out cells, each read by the fold that never saw its page
    python appscore.py pack PACK.cardpack RUN [--card CARD]  the same cells read by a pack's own reader (it trained on them: for parity, not accuracy)
"""
import argparse, csv, json, math, random, re, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "work_phaseA")); sys.path.insert(0, str(HERE.parent / "cardpack")); sys.path.insert(0, str(HERE))
import grammar

LOW_CONFIDENCE = 0.4                                   # local_anc_visit_extraction_repository.dart lowConfidence
ALWAYS_CHECK = frozenset({"bp", "visit_date"})         # the same file's alwaysCheck
ANC_FORM = frozenset({"visit_date", "weight_kg", "bp", "fundal_height_cm", "hemoglobin", "glucose", "pulse", "temp_f", "urine_albumin",
                      "urine_bilirubin", "edema", "tt_vaccine", "usg"})          # the fields the ANC visit form takes from a scan
TWO_LINE = ("stacked", "diagonal")
HARD_KINDS = ("number", "date", "bp")
CLEAN_NUMBER = re.compile(r"^\d+(\.\d+)?$")            # card_pack.dart _cleanNumber
BP = re.compile(r"^(\d{2,3})/(\d{2,3})$")              # card_pack.dart _bp, and the form's own pattern
DATE_CHECK = re.compile(r"^(\d{1,2})[./](\d{1,2})[./](\d{2,4})$")      # plausibility.dart checkDate
DATE_FORM = re.compile(r"^(\d{1,2})[./](\d{1,2})[./](\d{2})$")         # the form's pattern for visit_date
DART_DOUBLE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")   # what double.tryParse takes of the strings a reader can emit


def grammar_eligible(spec):
    """May this field say `decode: grammar`? card_pack.dart refuses it on anything else."""
    return spec.get("layout", "single") == "single" and (spec["kind"] in ("date", "bp") or (spec["kind"] == "number" and bool(spec.get("range"))))


class Rules:
    """What the app takes from a pack to read and flag a cell. names: {field key in the rows being scored: the key the app knows the field
    by}, for runs whose fields are still called row_NN. form: the app keys the visit form takes (None: every field)."""
    def __init__(self, fields_doc, manifest, names=None, form=None):
        self.classes = fields_doc["classes"]; self.blank = fields_doc["blank_idx"]
        self.spec = {f["key"]: f for f in fields_doc["fields"]}
        pp = manifest["preprocess"]; self.remove_lines = bool(pp["remove_lines"]); self.ink = pp["ink_gate"]
        self.names = dict(names or {}); self.form = None if form is None else frozenset(form)

    @classmethod
    def from_pack(cls, path, form=None):
        import cardpack as cp
        m = cp.read(path); man = json.loads(m["manifest.json"])
        return cls(json.loads(m["fields.json"]), man, form=ANC_FORM if form is None and man.get("id") == "anc" else form)

    @classmethod
    def from_card(cls, card, grammar_everywhere=True):
        """The rules of the pack a run on this card would make, with every eligible field read by its grammar and reporting the posterior
        (what the app contract asks of a pack). anc_brac's fields get the names the app knows them by."""
        import cards
        mem = cards.base_members(card); fld = json.loads(mem["fields.json"]); names = form = None
        for f in fld["fields"]:
            if grammar_everywhere and grammar_eligible(f): f["decode"] = "grammar"; f["grammar_confidence"] = "posterior"
        keys = [f["key"] for f in fld["fields"]]
        import rekey_anc_brac_to_anc as rk
        if keys == rk.OLD: names, form = dict(rk.REN), ANC_FORM
        return cls(fld, json.loads(mem["manifest.json"]), names=names, form=form)

    def app_key(self, field): return self.names.get(field, field)
    def in_form(self, field): return self.form is None or self.app_key(field) in self.form


def cell_input(gray, rules):
    """A cell crop as the app hands it to the reader: uint8 48 x 192, or None when the ink gate calls the cell empty."""
    import cleanup
    return cleanup.prepare(cleanup.remove_lines(gray) if rules.remove_lines else gray, rules)


def _greedy(lg, allowed, rules):
    ok = np.zeros(len(rules.classes), bool); ok[allowed] = True
    z = np.where(ok[None, :], lg, -np.inf); best = z.argmax(1)
    out, confs, prev = [], [], -1
    for t, b in enumerate(best):
        if b != rules.blank and b != prev:
            out.append(rules.classes[int(b)]); confs.append(float(1.0 / np.exp(z[t][ok] - z[t, b]).sum()))
        prev = b
    return "".join(out), (min(confs) if confs else 0.0)


def read_scores(lg, spec, rules):
    """AncReader.read on the reader's scores lg [T, classes] for a one-line field. -> (text, confidence, by_grammar)."""
    if spec.get("layout", "single") in TWO_LINE: raise ValueError(f"{spec['key']}: two-line fields are not scored here")
    allowed = sorted(spec["allowed_idx"]); by_pack = spec.get("decode") == "grammar"
    if by_pack or (spec["kind"] == "number" and spec.get("range")):
        rng = spec.get("range"); years = (spec.get("date") or {}).get("years")
        text, margin, post = grammar.decode_full(np.asarray(lg, np.float64)[:, allowed], [rules.classes[i] for i in allowed], allowed.index(rules.blank), spec["kind"],
                                                 [int(round(rng[0])), int(round(rng[1]))] if rng else None, years)
        if text: return text, float(grammar.confidence(margin, post, (spec.get("grammar_confidence") or "margin") if by_pack else "margin")), True
    text, conf = _greedy(np.asarray(lg), allowed, rules)
    return text, conf, False


def plausible(spec, text):
    """Can the field hold this value? CardPack.check with the confidence test switched off, as AncReader.plausible calls it."""
    t = text.replace(" ", "")
    if not t: return False
    kind = spec["kind"]
    if kind == "mark": return t in (spec.get("valid_values") or [])
    if kind == "number":
        rng = spec.get("range")
        if not rng: return True
        return bool(CLEAN_NUMBER.match(t)) and rng[0] <= float(t) <= rng[1]
    if kind == "bp":
        m = BP.match(t)
        if not m: return False
        b = spec.get("bp")
        if not b: return True
        s, d = int(m.group(1)), int(m.group(2))
        return b["sys"][0] <= s <= b["sys"][1] and b["dia"][0] <= d <= b["dia"][1] and not (b.get("sys_above_dia") and s <= d)
    if kind == "date":
        m = DATE_CHECK.match(t)
        return bool(m) and 1 <= int(m.group(2)) <= 12 and 1 <= int(m.group(1)) <= 31
    return True


def applied(kind, text):
    """The value the visit form takes from this text, or None when it takes nothing."""
    t = text or ""
    if kind == "mark": return True if t == "y" else (False if t in ("x", "-") else None)
    if kind == "bp":
        m = BP.match(t); return (int(m.group(1)), int(m.group(2))) if m else None
    if kind == "date":
        m = DATE_FORM.match(t); return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
    if kind == "number": return float(t) if DART_DOUBLE.match(t) else None
    return None


def judge(field, label, text, conf, rules):
    """What happens to one cell. -> {read, exact, fill, wrong_fill, flagged, silent_wrong}. A field the form does not take is never a fill."""
    spec = rules.spec[field]; kind = spec["kind"]; read = bool(text)
    flagged = read and (rules.app_key(field) in ALWAYS_CHECK or not plausible(spec, text) or conf < LOW_CONFIDENCE)
    value = applied(kind, text) if read and rules.in_form(field) else None
    wrong = value is not None and value != applied(kind, label)
    return {"read": read, "exact": text == label, "fill": value is not None, "wrong_fill": wrong, "flagged": flagged, "silent_wrong": wrong and not flagged}


def read_rows(rows, scores_of, rules):
    """rows [{page,row,col,label,crop}] -> the same rows with pred, conf, by_grammar and judge()'s keys. scores_of(batch of uint8 48x192
    arrays) -> scores [B, T, classes]. A text field, or a cell the ink gate rejects, is an empty read."""
    import cv2
    out = []; todo = []
    for r in rows:
        spec = rules.spec[r["row"]]; px = None
        if spec["kind"] != "text":
            gray = r["gray"] if r.get("gray") is not None else cv2.imread(str(r["crop"]), 0)          # gray: a crop already in memory
            if gray is None: raise ValueError(f"no crop for {r['page']} {r['row']} {r['col']}")
            px = cell_input(gray, rules)
        out.append(dict(page=r["page"], row=r["row"], col=r["col"], label=r["label"], pred="", conf=0.0, by_grammar=False, gated=px is None and spec["kind"] != "text"))
        if px is not None: todo.append((len(out) - 1, px))
    for i in range(0, len(todo), 64):
        batch = todo[i:i + 64]; lg = scores_of(np.stack([px for _, px in batch]))
        for (k, _), s in zip(batch, lg):
            text, conf, by = read_scores(s, rules.spec[out[k]["row"]], rules); out[k].update(pred=text, conf=round(float(conf), 6), by_grammar=by)
    for o in out: o.update(judge(o["row"], o["label"], o["pred"], o["conf"], rules))
    return out


def _to_input(batch):
    return ((batch.astype(np.float32) / 255.0 - 0.5) / 0.5)[:, None, :, :]


def fold_reads(run_dir, card, rules, blank=0, seed=0):
    """A run's labeled cells, each read by the fold whose training never saw its page. blank: also read up to this many cells per fold that
    scans.py found no ink in (label ""), to count values the app would invent on empty cells."""
    import torch
    import cards, common as C, train as T, trainsettings
    run = Path(run_dir)
    sett = (trainsettings.load(json.loads((run / "settings.json").read_text())) if (run / "settings.json").exists()
            else json.loads((run / "trainer_args.json").read_text())["settings"])          # a run started from a settings file kept elsewhere
    C.use_fields(cards.masks(card)); rows = C.read_labels(run / "merged_labels.csv"); folds = json.loads((run / "folds.json").read_text())["folds"]
    for r in rows:
        if not r.get("crop"): r["crop"] = str(C.CROPS / r["row"] / r["col"] / f"{r['page']}.png")
    empties = machine_blank_rows(card) if blank else []
    out = []
    for k, test in enumerate(folds):
        m = T.new_model(sett["arch"]); m.load_state_dict(torch.load(run / "checkpoints" / f"fold-{k}-best.pt", map_location="cpu")); m.eval()
        def scores_of(batch, m=m):
            with torch.no_grad(): return m(torch.from_numpy(_to_input(batch))).permute(1, 0, 2).numpy()
        held = set(test); te = [r for r in rows if r["page"] in held]
        if blank:
            pool = [r for r in empties if r["page"] in held]; random.Random(f"{seed}:{k}").shuffle(pool); te = te + pool[:blank]
        out += read_rows(te, scores_of, rules)
    return out


def pack_reads(pack_path, rows, rules=None):
    """rows read by a pack's own reader, under the pack's own rules unless others are given."""
    import onnxruntime as ort
    import cardpack as cp
    m = cp.read(pack_path); rules = rules or Rules.from_pack(pack_path)
    sess = ort.InferenceSession(m["reader.onnx"], providers=["CPUExecutionProvider"]); name = sess.get_inputs()[0].name
    def scores_of(batch):
        return np.stack([sess.run(None, {name: _to_input(b[None])})[0].reshape(-1, len(rules.classes)) for b in batch])
    return read_rows(rows, scores_of, rules)


def card_reads(pack_path, card_png):
    """Every cell of an aligned card image, cut and read as the app does with this pack. card_png: the card as the app's debug reader
    dumps it (CardPipeline.debugDumpDir/card.png: warped to the template and normalised). -> the read_rows rows, `row` the pack's field
    key and `col` the visit as c1, c2..."""
    import cv2
    import cleanup
    pk = cleanup.load_pack(pack_path); rules = Rules.from_pack(pack_path)
    card = cv2.imread(str(card_png), 0)
    if card is None: raise ValueError("the card image cannot be read")
    rows = [{"page": Path(card_png).stem, "row": field, "col": f"c{c + 1}", "label": "", "gray": crop} for _, c, field, crop in cleanup.cut_cells(card, pk, pk.default)]
    return pack_reads(pack_path, rows, rules)


APP_LINE = re.compile(r'LOCALREAD (?P<photo>\S+) v(?P<visit>\d+) (?P<field>\w+)="(?P<text>[^"]*)" conf=(?P<conf>[0-9.]+) ok=(?P<ok>true|false)')
CONF_TOLERANCE = 0.015          # the app prints two decimals: 0.01 of real difference plus the rounding


def app_lines(log_text, photo=None):
    """The cells the app's debug reader logged (lib/local_reader_debug_main.dart). -> {(field, visit as c1..): (text, confidence, plausible)},
    of one photo when named. A cell logged more than once keeps its last line."""
    out = {}
    for m in APP_LINE.finditer(log_text):
        if photo is None or m["photo"] == photo: out[(m["field"], f"c{m['visit']}")] = (m["text"], float(m["conf"]), m["ok"] == "true")
    return out


NOISE_DRAWS, NOISE_LEVELS = 16, 2          # how a cell is shaken to see whether its read is stable: this many times, by up to this many grey levels


def parity(pack_path, card_png, log_text, photo=None, seed=0):
    """Does Studio read the card the way the app did? A cell counts when either side read something.
    -> {cells, same, fragile: [...], mismatch: [...]}, each entry {field, visit, app, studio}.
    same: equal text and plausible flag, confidences within CONF_TOLERANCE.
    fragile: the two differ, and so does Studio from itself when the cell's pixels move by a grey level or two (of 255). The phone's image
      library and this machine's round differently by about that much, so such a read cannot be the same on both; it says the reader is
      unsure of the cell, not that the two pipelines differ.
    mismatch: the two differ on a read that such a change does not move, or one side read a cell the other's ink gate rejected.
      Any mismatch means Studio's score does not describe the phone."""
    import cv2
    import onnxruntime as ort
    import cardpack as cp
    import cleanup
    app = app_lines(log_text, photo); rules = Rules.from_pack(pack_path); pk = cleanup.load_pack(pack_path)
    card = cv2.imread(str(card_png), 0)
    if card is None: raise ValueError("the card image cannot be read")
    crops = {(f, f"c{c + 1}"): crop for _, c, f, crop in cleanup.cut_cells(card, pk, pk.default)}
    sess = ort.InferenceSession(cp.read(pack_path)["reader.onnx"], providers=["CPUExecutionProvider"]); name = sess.get_inputs()[0].name

    def read(px, field):
        text, conf, _ = read_scores(sess.run(None, {name: _to_input(px[None])})[0].reshape(-1, len(rules.classes)), rules.spec[field], rules)
        return text, conf, plausible(rules.spec[field], text)

    inputs = {k: (None if rules.spec[k[0]]["kind"] == "text" else cell_input(crop, rules)) for k, crop in crops.items()}
    mine = {k: read(px, k[0]) for k, px in inputs.items() if px is not None}; mine = {k: v for k, v in mine.items() if v[0]}
    rng = np.random.default_rng(seed); same = 0; fragile = []; mismatch = []
    for k in sorted(set(app) | set(mine)):
        a, s = app.get(k), mine.get(k)
        if a is not None and s is not None and a[0] == s[0] and a[2] == s[2] and abs(a[1] - s[1]) <= CONF_TOLERANCE: same += 1; continue
        entry = {"field": k[0], "visit": k[1], "app": a and [a[0], a[1], a[2]], "studio": s and [s[0], round(s[1], 3), s[2]]}
        px = inputs.get(k)
        if a is None or s is None or px is None: mismatch.append(entry); continue
        noisy = [read(np.clip(px.astype(np.int16) + rng.integers(-NOISE_LEVELS, NOISE_LEVELS + 1, px.shape), 0, 255).astype(np.uint8), k[0]) for _ in range(NOISE_DRAWS)]
        moved = any(t != s[0] for t, _, _ in noisy) or max(abs(c - s[1]) for _, c, _ in noisy) > CONF_TOLERANCE
        (fragile if moved else mismatch).append(entry)
    return {"cells": len(set(app) | set(mine)), "app_cells": len(app), "studio_cells": len(mine), "same": same, "fragile": fragile, "mismatch": mismatch}


def machine_blank_rows(card):
    """Cells scans.py found no ink in, as rows with an empty label, for the fields a reader reads. They are blank by a machine's ink test,
    not by a person's eye."""
    import cards
    d = cards.CARDS / card; p = d / "cells.csv"
    if card == cards.LEGACY or not p.exists(): return []
    kinds = {f["key"]: f["kind"] for f in cards.fields(card)}; out = []
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            crop = cards.crops_dir(card) / r["row"] / r["col"] / f"{r['page']}.png"
            if r.get("ink") == "0" and kinds.get(r["row"]) not in (None, "text") and crop.exists():
                out.append({"page": r["page"], "row": r["row"], "col": r["col"], "label": "", "crop": str(crop)})
    return out


COUNTS = ("read", "exact", "fill", "wrong_fill", "flagged", "silent_wrong")


def _tally(cells):
    n = len(cells); t = {"cells": n, **{k: sum(bool(c[k]) for c in cells) for k in COUNTS}}
    t["exact_pct"] = round(100 * t["exact"] / n, 1) if n else None
    t["silent_wrong_per_100"] = round(100 * t["silent_wrong"] / n, 1) if n else None
    t["flagged_per_100"] = round(100 * t["flagged"] / n, 1) if n else None
    return t


def table(reads, rules):
    """-> {fields: {field: tally}, kinds: {kind: tally}, form: tally over the fields the form takes, blank: tally of the empty-label cells}.
    Labeled cells and empty-label cells are tallied apart: an empty-label cell can only be right (left empty) or an invented value."""
    lab = [r for r in reads if r["label"] != ""]; emp = [r for r in reads if r["label"] == ""]
    kind = lambda r: rules.spec[r["row"]]["kind"]
    return {"fields": {f: {"app_key": rules.app_key(f), "kind": rules.spec[f]["kind"], **_tally([r for r in lab if r["row"] == f])} for f in sorted({r["row"] for r in lab})},
            "kinds": {k: _tally([r for r in lab if kind(r) == k]) for k in sorted({kind(r) for r in lab})},
            "hard": _tally([r for r in lab if kind(r) in HARD_KINDS]),
            "form": _tally([r for r in lab if rules.in_form(r["row"])]),
            "all": _tally(lab), "blank": _tally(emp)}


def _print(t):
    row = lambda name, x: f"{name:<26}{x['cells']:>6}{str(x['exact_pct']):>8}{x['fill']:>7}{x['wrong_fill']:>7}{x['flagged']:>8}{x['silent_wrong']:>8}{str(x['silent_wrong_per_100']):>9}"
    print(f"{'':<26}{'cells':>6}{'exact%':>8}{'fills':>7}{'wrong':>7}{'flagged':>8}{'silent':>8}{'/100':>9}")
    for f, x in t["fields"].items(): print(row(f"{f} ({x['app_key']})"[:25] if x["app_key"] != f else f, x))
    for k, x in t["kinds"].items(): print(row(f"kind {k}", x))
    for k in ("hard", "form", "all"): print(row({"hard": "number + date + bp", "form": "fields the form takes", "all": "all labeled cells"}[k], t[k]))
    if t["blank"]["cells"]: print(row("empty cells (machine)", t["blank"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("run"); r.add_argument("--card", default=None); r.add_argument("--blank", type=int, default=0); r.add_argument("--json", action="store_true")
    p = sub.add_parser("pack"); p.add_argument("pack"); p.add_argument("run"); p.add_argument("--card", default=None); p.add_argument("--json", action="store_true")
    q = sub.add_parser("parity", help="compare Studio's reads of an aligned card with what the app's debug reader logged for it")
    q.add_argument("pack"); q.add_argument("card_png"); q.add_argument("log"); q.add_argument("--photo", default=None)
    c = sub.add_parser("compare", help="two runs as the phone runs them: is the candidate better, by page, without more silent wrong values?")
    c.add_argument("candidate"); c.add_argument("baseline"); c.add_argument("--card", default=None)
    a = ap.parse_args()
    if a.cmd == "compare":
        import promote
        dirs = [Path(x) if Path(x).is_dir() else HERE / "runs" / x for x in (a.candidate, a.baseline)]
        card = a.card or json.loads((dirs[0] / "trainer_args.json").read_text())["args"]["card"]; rules = Rules.from_card(card); both = []
        for d in dirs:
            f = d / "app_reads.json"
            if not f.exists(): f.write_text(json.dumps(fold_reads(d, card, rules)))
            both.append(json.loads(f.read_text()))
        kinds = {k: v["kind"] for k, v in rules.spec.items()}
        rec = promote.decide_app(both[0], both[1], kinds, form={k for k in rules.spec if rules.in_form(k)})
        rec.update(candidate=dirs[0].name, baseline=dirs[1].name, card=card, labels="team-reviewed or model-made, not verified by a reader of the script")
        (dirs[0] / "app_promotion.json").write_text(json.dumps(rec, indent=1))
        h, n, s = rec["hard"], rec["numbers"], rec["silent"]
        print(f"{'PASS' if rec['promoted'] else 'NOT PASSED'}: {rec['candidate']} against {rec['baseline']}, {rec['paired_cells']} cells read by both, page-level test")
        print(f"  number + date + bp: {h['gain']} only the candidate right, {h['loss']} only the baseline; p by page {h['p_page']} (by cell {h['p']}); difference {100 * h['diff']:+.1f} points (95% {100 * h['ci'][0]:+.1f} to {100 * h['ci'][1]:+.1f})")
        print(f"  numbers alone: {n['gain']} against {n['loss']}; p by page {n['p_page']}")
        print(f"  silent wrong values on the form's fields: candidate {s['candidate']}, baseline {s['baseline']} ({s['cells']} cells)")
        for r in rec["reasons"]: print("  -", r)
        if rec["watch"]: print("  watch:", ", ".join(rec["watch"]))
        sys.exit(0 if rec["promoted"] else 1)
    if a.cmd == "parity":
        res = parity(a.pack, a.card_png, Path(a.log).read_text(errors="replace"), a.photo)
        print(f"{res['cells']} cells (app {res['app_cells']}, Studio {res['studio_cells']}): {res['same']} the same, {len(res['fragile'])} fragile "
              f"(the read moves when the pixels move by a grey level or two), {len(res['mismatch'])} mismatch")
        for d in res["mismatch"]: print("   MISMATCH", json.dumps(d))
        for d in res["fragile"]: print("   fragile ", json.dumps(d))
        sys.exit(1 if res["mismatch"] or not res["cells"] else 0)
    run = Path(a.run) if Path(a.run).is_dir() else HERE / "runs" / a.run
    card = a.card or json.loads((run / "trainer_args.json").read_text())["args"]["card"]
    if a.cmd == "run":
        rules = Rules.from_card(card); reads = fold_reads(run, card, rules, blank=a.blank)
        (run / "app_reads.json").write_text(json.dumps(reads))
    else:
        import common as C
        rows = C.read_labels(run / "merged_labels.csv"); rules = Rules.from_card(card)
        pk = Rules.from_pack(a.pack)
        if set(pk.spec) != set(rules.spec):          # a pack whose fields carry the app's names: read each row under the pack's rule for that field
            back = {v: k for k, v in rules.names.items()}
            pk.spec = {back.get(k, k): v for k, v in pk.spec.items()}; pk.names = rules.names
        reads = pack_reads(a.pack, rows, pk); rules = pk
    t = table(reads, rules)
    print(json.dumps(t, indent=1)) if a.json else _print(t)
