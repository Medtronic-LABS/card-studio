"""Stage A4 of the retraining plan: do changes to the synthetic pretraining data read number, date and BP cells better? Local only; needs torch.

Each condition pretrains the same network (big-crnn, the shipped reader) on the same number of synthetic cells for the same number of epochs,
with one thing changed, then fine-tunes it by 5-fold cross-validation on the same card's person-checked labels (trainer.py --cv-only, the
same folds and settings for every condition). Conditions:
    base        the generator as it is (synthgen.DEFAULT_MIX, no look-alike swaps)
    lookalike   40% of digits swapped for a look-alike (synthgen.LOOKALIKE: 1/2, 7/9, 5/6, 3/7, 4/9)
    layouts     three times as many stacked dates and diagonal blood pressures (the weakest cells)
    applines    base's weights, but fine-tuned and read on what the app feeds the reader (ruled lines erased: CARDSTUDIO_TRAIN_INPUT=app)
                instead of stored crops with the lines left in. base is read on stored crops, so this understates the gain the app
                would see (the app reads a crops-trained reader on lines-erased input today).
    applines90  as applines, but only strokes spanning 90% of the cell are erased (CARDSTUDIO_LINE_SPAN=0.9), so a date's separator bar
                and digits near a line keep their ink. Using it on the phone needs the same change in anc_reader.dart.
Each condition is compared with `base` cell by cell (promote.decide_cells: one-sided exact McNemar on number, date and BP cells, at least 10
cells that differ, no field significantly worse). The plan's rule: a change is kept only when it passes.

What this cannot say. The labels come from few writers and folds are by page, so a gain may be fitting those writers. Only the gate's
verdict, not the exact-match difference alone, is a result.

    python a4exp.py run [--card anc_brac] [--images 30000] [--epochs 4] [--max-epochs 200] [--only base,lookalike]
    python a4exp.py report
    python a4exp.py phone          every finished condition read again with its own fold weights on what the phone feeds the reader
                                   (lines erased at the app's span), compared with base read the same way: phone.json
Results: studio/experiments/a4/<condition>/ (weights record, the CV run) and studio/experiments/a4/summary.json.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "work_phaseA")); sys.path.insert(0, str(HERE.parent / "cardpack")); sys.path.insert(0, str(HERE))
OUT = HERE / "experiments" / "a4"
ARCH = "big-crnn"
LOOKALIKE_RATE = 0.4
CONDITIONS = {
    "base": {},
    "lookalike": {"lookalike_rate": LOOKALIKE_RATE},
    "layouts": {"mix": {("number", "single"): 4, ("date", "single"): 2, ("bp", "single"): 1.5, ("date", "stacked"): 4.5, ("bp", "diagonal"): 4.5}},
    "applines": {"same_weights_as": "base", "env": {"CARDSTUDIO_TRAIN_INPUT": "app"}},
    "applines90": {"same_weights_as": "base", "env": {"CARDSTUDIO_TRAIN_INPUT": "app", "CARDSTUDIO_LINE_SPAN": "0.9"}},
    # pretrained on synthetic cells the phone's way too (lines erased), then fine-tuned on the app's input: compare with applines
    "applines_synth": {"app_input": True, "env": {"CARDSTUDIO_TRAIN_INPUT": "app"}},
}
HP = {"patience": 40}          # every condition the same; shorter than the shipped 80 so the experiment fits in hours, not days


def _status(cond, stage, detail=""):
    d = OUT / cond; d.mkdir(parents=True, exist_ok=True)
    (d / "status.json").write_text(json.dumps({"stage": stage, "detail": detail, "when": time.strftime("%Y-%m-%d %H:%M")}))


def weights_name(cond, images, epochs):
    return f"a4-{cond}-{images // 1000}k{epochs}e"


def pretrain(cond, images, epochs):
    """Pretrain the condition's weights once (kept in studio/pretrained under a4-<cond>-...). -> the weights' name."""
    import pretrained, synthexp
    if CONDITIONS[cond].get("same_weights_as"): return pretrain(CONDITIONS[cond]["same_weights_as"], images, epochs)
    name = weights_name(cond, images, epochs)
    if (pretrained.DIR / f"{name}.pt").exists(): return name
    import tempfile
    kw = CONDITIONS[cond]
    with tempfile.TemporaryDirectory() as d:
        w = Path(d) / "w.pt"
        synthexp.pretrain(str(w), images, epochs, log=lambda m: _status(cond, "pretrain", m.strip()), arch=ARCH, **{k: v for k, v in kw.items() if k in ("mix", "lookalike_rate", "app_input")})
        pretrained.adopt(name, w, note=f"A4 experiment, condition {cond}", arch=ARCH,
                         extra={"images": images, "epochs": epochs, "a4_condition": cond, "lookalike_rate": kw.get("lookalike_rate", 0.0), "app_input": bool(kw.get("app_input")),
                                "mix": {f"{k}/{l}": v for (k, l), v in (kw.get("mix") or {}).items()} or "default"})
    return name


def cv_run(cond, card, name, max_epochs):
    """Fine-tune by cross-validation from the condition's weights (trainer.py --cv-only). -> the run folder."""
    run = OUT / cond / "cv"
    if (run / "status.json").exists() and json.loads((run / "status.json").read_text()).get("stage") == "done": return run
    run.mkdir(parents=True, exist_ok=True)
    (run / "settings.json").write_text(json.dumps({"preset": "light_lr3e-4", "hp": HP, "arch": ARCH}))
    cmd = [sys.executable, str(HERE / "trainer.py"), str(run), "--card", card, "--cv-only", "--pretrained", name, "--max-epochs", str(max_epochs),
           "--settings", str(run / "settings.json")]
    _status(cond, "cv", f"trainer.py from {name}")
    import os
    env = {**os.environ, **CONDITIONS[cond].get("env", {})}
    with open(OUT / cond / "cv.log", "w") as log: rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE), env=env).returncode
    st = json.loads((run / "status.json").read_text()) if (run / "status.json").exists() else {}
    if rc != 0 or st.get("stage") != "done": raise RuntimeError(f"{cond}: the CV run did not finish: {st.get('detail') or rc}")
    return run


def compare(card, runs):
    """Each condition against base on the cells both read. -> {cond: decision}."""
    import cards, promote
    kinds = {f["key"]: f["kind"] for f in cards.fields(card)}
    reads = {c: json.loads((r / "cv_predictions.json").read_text()) for c, r in runs.items()}
    exact = {c: round(sum(x["pred"] == x["label"] for x in v) / max(1, len(v)), 4) for c, v in reads.items()}
    out = {"exact_all_cells": exact, "vs_base": {}}
    for c in runs:
        if c == "base" or "base" not in runs: continue
        d = promote.decide_cells(reads[c], reads["base"], kinds)
        out["vs_base"][c] = {k: d[k] for k in ("promoted", "reasons", "watch", "paired_cells", "hard")}
        out["vs_base"][c]["fields"] = [{k: f[k] for k in ("name", "cells", "gain", "loss", "diff", "worse")} for f in d["fields"] if f["gain"] + f["loss"]]
    return out


def _done_runs():
    """{condition: cv folder} of every condition whose CV run has finished (an earlier invocation's included)."""
    out = {}
    for c in CONDITIONS:
        st = OUT / c / "cv" / "status.json"
        try:
            if json.loads(st.read_text()).get("stage") == "done": out[c] = OUT / c / "cv"
        except (OSError, ValueError): pass
    return out


def read_folds(cond, card, mode, span=None):
    """A condition's held-out cells read again with its own saved fold weights. mode "crops": the stored crop (reproduces the CV reads);
    "app": what the phone feeds the reader (common.app_input; span: the line span, default the app's). -> [{page,row,col,label,pred,conf}]."""
    import os, torch
    os.environ["CARDSTUDIO_TRAIN_INPUT"] = mode
    if span is not None: os.environ["CARDSTUDIO_LINE_SPAN"] = str(span)
    else: os.environ.pop("CARDSTUDIO_LINE_SPAN", None)
    import cards, common as C, train as T, trainsettings
    run = OUT / cond / "cv"; C._cache.clear()
    sett = trainsettings.load(json.loads((run / "settings.json").read_text()))
    C.use_fields(cards.masks(card)); rows = C.read_labels(run / "merged_labels.csv"); folds = json.loads((run / "folds.json").read_text())["folds"]
    out = []
    for k, test in enumerate(folds):
        m = T.new_model(sett["arch"]); m.load_state_dict(torch.load(run / "checkpoints" / f"fold-{k}-best.pt", map_location="cpu")); m.eval()
        te = [r for r in rows if r["page"] in set(test)]
        with torch.no_grad():
            for i in range(0, len(te), 64):
                b = te[i:i + 64]
                out += [dict(page=r["page"], row=r["row"], col=r["col"], label=r["label"], pred=p, conf=c) for (p, c), r in zip(T.predict_torch(m, b), b)]
    return out


def phone(card):
    """Every finished condition on what the phone would feed it, against base read the same way (today's reader on the phone).
    A condition trained on the app's input is read on its own span; the others on the app's span. -> the record, also phone.json."""
    import cards, promote
    kinds = {f["key"]: f["kind"] for f in cards.fields(card)}
    done = _done_runs(); reads = {}
    reads["base"] = read_folds("base", card, "app")
    for c in done:
        if c == "base": continue
        env = CONDITIONS[c].get("env", {})
        reads[c] = (json.loads((OUT / c / "cv" / "cv_predictions.json").read_text()) if env.get("CARDSTUDIO_TRAIN_INPUT") == "app"
                    else read_folds(c, card, "app"))
    acc = lambda r, g=None: round(sum(x["pred"] == x["label"] for x in r if g is None or kinds.get(x["row"]) == g) / max(1, sum(1 for x in r if g is None or kinds.get(x["row"]) == g)), 4)
    doc = {"made": time.strftime("%Y-%m-%d %H:%M"), "card": card, "accuracy_on_the_phone": {c: {"all": acc(r), **{g: acc(r, g) for g in ("number", "date", "bp", "mark")}} for c, r in reads.items()},
           "vs_base_on_the_phone": {}}
    for c, r in reads.items():
        if c == "base": continue
        d = promote.decide_cells(r, reads["base"], kinds)
        doc["vs_base_on_the_phone"][c] = {k: d[k] for k in ("promoted", "reasons", "watch", "hard")}
    (OUT / "phone.json").write_text(json.dumps(doc, indent=1))
    return doc


def run(card, images, epochs, max_epochs, only):
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time(); runs = _done_runs()
    for cond in only:
        name = pretrain(cond, images, epochs)
        runs[cond] = cv_run(cond, card, name, max_epochs)
        _status(cond, "done", str(runs[cond]))
        doc = {"made": time.strftime("%Y-%m-%d %H:%M"), "card": card, "arch": ARCH, "images": images, "epochs": epochs, "max_epochs": max_epochs, "hp": HP,
               "conditions": {c: {k: (v if k != "mix" else {f"{a}/{b}": w for (a, b), w in v.items()}) for k, v in CONDITIONS[c].items()} for c in runs},
               "hours": round((time.time() - t0) / 3600, 2), **compare(card, runs)}
        (OUT / "summary.json").write_text(json.dumps(doc, indent=1))
    return doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("run", "report", "phone")); ap.add_argument("--card", default="anc_brac")
    ap.add_argument("--images", type=int, default=30000); ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--only", default=",".join(CONDITIONS))
    a = ap.parse_args()
    if a.cmd == "report": print((OUT / "summary.json").read_text()); sys.exit()
    if a.cmd == "phone": print(json.dumps(phone(a.card), indent=1)); sys.exit()
    only = [c.strip() for c in a.only.split(",") if c.strip()]
    if bad := [c for c in only if c not in CONDITIONS]: sys.exit(f"unknown condition(s): {', '.join(bad)}")
    print(json.dumps(run(a.card, a.images, a.epochs, a.max_epochs, ["base"] + [c for c in only if c != "base"] if "base" in only else only), indent=1))
