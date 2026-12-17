"""MLflow tracking for Card Studio: every training run, experiment record and outside experiment in one local MLflow UI.

    python studio/mlflow_sync.py sync                 # log new or changed runs (studio/runs), experiment records (studio/experiments)
    python studio/mlflow_sync.py sync --run NAME      # one run
    python studio/mlflow_sync.py import DIR           # every DIR/**/mlflow_record.json (experiments run outside the trainer)
    python studio/mlflow_sync.py ui [--port 8790]     # the MLflow UI on 127.0.0.1
    python studio/mlflow_sync.py status

Everything stays on this machine. The tracking store is studio/mlflow.db and the artifact store studio/mlruns/ (both gitignored): they hold
trained weights and per-field scores of patient-derived data, so they are never committed and the UI only listens on 127.0.0.1.

What a training run logs:
  params     card, config, seed, architecture name and size, pretrained weights, split unit, cells and pages, the recipe (optimizer, learning rate,
             batch, schedule, patience, augmentation) flattened as hp.*, aug.*
  metrics    held-out exact match with its 95% interval and character error rate, fields that meet the ship gate, minutes, per-field exact/cer/n,
             and the learning curve of every fold (fold<k>.loss, fold<k>.val_exact, fold<k>.val_cer, fold<k>.lr by epoch)
  artifacts  train_config.yaml (the run's arguments, recipe and architecture in one readable file), results.json, trainer_args.json, the best
             checkpoint of every fold (checkpoints/fold-<k>-best.pt), and the exported reader (reader.onnx, reader.tflite) when the run made one.
             Not logged: cv_predictions.json, merged_labels.csv and anything with labels or crops.
  tags       state, pack id and version, source folder

MLflow is imported only by the functions that log; the rest is plain Python so Studio and its tests run without it. When `mlflow` cannot be
imported, the command line re-runs itself with studio/.venv-mlflow/bin/python if that exists
(python3 -m venv studio/.venv-mlflow && studio/.venv-mlflow/bin/pip install mlflow).
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(os.environ.get("CARDSTUDIO_STUDIO_DIR") or Path(__file__).resolve().parent)     # the studio folder whose runs/ and experiments/ are logged
RUNS = HERE / "runs"
EXPERIMENTS = HERE / "experiments"
DB = HERE / "mlflow.db"
ARTIFACTS = HERE / "mlruns"
VENV_PY = HERE / ".venv-mlflow" / "bin" / "python"
HOST = "127.0.0.1"
PREFIX = "/mlflow"                                                                  # served under this path so Studio can proxy it on its own origin (and embed it)
PORT = 8790                                                                         # 5000 is taken by AirPlay on macOS; Studio is 8770, Label Studio 8780
EXP_RUNS = "card-studio training runs"
EXP_RECORDS = "card-studio experiment records"
SKIP_ARTIFACTS = {"cv_predictions.json", "merged_labels.csv", "folds.json"}       # labels and page lists: never logged
CKPT_BEST = re.compile(r"^fold-\d+-best\.pt$")
MAX_PARAM = 500                                                                    # MLflow's limit on a parameter value


# ---------------------------------------------------------------- plain python (no mlflow)
def tracking_uri():
    return f"sqlite:///{DB}"


def url(port=PORT):
    return f"http://{HOST}:{port}{PREFIX}/"


def _load(p):
    try: return json.loads(Path(p).read_text())
    except (OSError, ValueError): return None


def flatten(d, prefix="", out=None):
    """{"hp": {"lr": 3e-4, "aug": {"rot": 5}}} -> {"hp.lr": 3e-4, "hp.aug.rot": 5}. Lists become JSON text."""
    out = {} if out is None else out
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict): flatten(v, key + ".", out)
        elif isinstance(v, (list, tuple)): out[key] = json.dumps(v)
        else: out[key] = v
    return out


def _clip(v):
    s = "" if v is None else str(v)
    return s if len(s) <= MAX_PARAM else s[: MAX_PARAM - 3] + "..."


def _yaml_scalar(v):
    if v is None: return "null"
    if isinstance(v, bool): return "true" if v else "false"
    if isinstance(v, (int, float)): return repr(v)
    s = str(v)
    return s if re.fullmatch(r"[A-Za-z0-9_./+-]+", s) and s.lower() not in {"true", "false", "null", "yes", "no", "on", "off"} else json.dumps(s)


def to_yaml(d, indent=0):
    """A small YAML writer (mappings, lists, scalars) so train_config.yaml needs no PyYAML in Studio."""
    pad = "  " * indent; lines = []
    for k, v in d.items():
        if isinstance(v, dict):
            lines.append(f"{pad}{k}:" + ("" if v else " {}")); lines += to_yaml(v, indent + 1).splitlines() if v else []
        elif isinstance(v, (list, tuple)):
            if not v: lines.append(f"{pad}{k}: []"); continue
            lines.append(f"{pad}{k}:")
            for it in v:
                if isinstance(it, dict):
                    sub = to_yaml(it, indent + 2).splitlines(); lines.append(f"{pad}  - " + sub[0].strip()); lines += sub[1:]
                else: lines.append(f"{pad}  - {_yaml_scalar(it)}")
        else: lines.append(f"{pad}{k}: {_yaml_scalar(v)}")
    return "\n".join(lines) + "\n"


def train_config(run_dir):
    """The run's configuration as one mapping: what was asked for (args), the recipe and the architecture, and what it ran on."""
    a = _load(run_dir / "trainer_args.json") or {}; r = _load(run_dir / "results.json") or {}
    args = dict(a.get("args") or {}); args.pop("settings", None); args.pop("run_dir", None)      # a temp path and the folder itself say nothing
    s = a.get("settings") or r.get("settings") or {}
    return {"run": run_dir.name, "card": r.get("card", args.get("card")), "args": args,
            "data": {k: r.get(k) for k in ("n_cells", "n_pages", "split_unit") if r.get(k) is not None},
            "model": {"name": s.get("arch_name"), "params": s.get("arch_params"), "hash": s.get("arch_hash"), "architecture": s.get("arch")},
            "recipe": {"preset": s.get("preset"), **(s.get("hp") or {})},
            "checkpoints": r.get("checkpoints") or (s.get("run") or {}), "early_stopping": r.get("early_stopping")}


def run_record(run_dir):
    """Everything to log for one Studio run, without touching MLflow. None when the folder is not a run."""
    st = _load(run_dir / "status.json")
    if st is None: return None
    r = _load(run_dir / "results.json") or {}; cfg = train_config(run_dir); a = cfg["args"]
    params = {"card": cfg["card"], "config": a.get("config"), "seed": a.get("seed"), "pretrained": a.get("pretrained"), "cv_only": a.get("cv_only"),
              "target": a.get("target"), "min_n": a.get("min_n"), "max_epochs": a.get("max_epochs"), "val_frac": a.get("val_frac"), "test_frac": a.get("test_frac"),
              "arch_name": cfg["model"]["name"], "arch_params": cfg["model"]["params"], "split_unit": r.get("split_unit"), "n_cells": r.get("n_cells"), "n_pages": r.get("n_pages")}
    hp = dict(cfg["recipe"]); aug = hp.pop("aug", {}) or {}
    params.update({f"hp.{k}": v for k, v in flatten(hp).items()}); params.update({f"aug.{k}": v for k, v in flatten(aug).items()})
    params = {k: v for k, v in params.items() if v is not None}
    cv = r.get("cv_all") or {}; fields = r.get("fields") or []; m = {}
    for k in ("exact", "lo", "hi", "cer", "n"):
        if cv.get(k) is not None: m[f"cv.{k}"] = cv[k]
    if fields: m["fields.shipped"] = sum(f.get("status") == "ship" for f in fields); m["fields.total"] = len(fields)
    if r.get("minutes") is not None: m["minutes"] = r["minutes"]
    for f in fields:
        for k in ("exact", "lo", "cer", "n"):
            if f.get(k) is not None: m[f"field.{f['field']}.{k}"] = f[k]
    curves = {}
    for p in sorted((run_dir / "curves").glob("fold-*.json")) if (run_dir / "curves").exists() else []:
        fold = p.stem.split("-")[1]; pts = _load(p) or []
        for e in pts:
            for k in ("loss", "val_exact", "val_cer", "val_loss", "lr"):
                if isinstance(e.get(k), (int, float)): curves.setdefault(f"fold{fold}.{k}", []).append((int(e["epoch"]), float(e[k])))
    files = [run_dir / n for n in ("results.json", "trainer_args.json", "status.json") if (run_dir / n).exists()]
    ckpts = sorted(p for p in (run_dir / "checkpoints").glob("*.pt") if CKPT_BEST.match(p.name)) if (run_dir / "checkpoints").exists() else []
    readers = [run_dir / n for n in ("reader.onnx", "reader.tflite") if (run_dir / n).exists()]
    tags = {"source": "studio/runs", "state": st.get("stage", "?"), "detail": _clip(st.get("detail", ""))}
    if r.get("pack"): tags.update({"pack.id": r["pack"].get("id"), "pack.version": str(r["pack"].get("version"))})
    return {"name": run_dir.name, "params": params, "metrics": m, "curves": curves, "files": files, "checkpoints": ckpts, "readers": readers,
            "config": cfg, "tags": tags, "fingerprint": fingerprint(run_dir), "description": run_description(run_dir.name, cfg, r, st),
            "system": _system_rows(run_dir, "system.json"), "traces": None, "model": (run_dir / "reader.onnx") if (run_dir / "reader.onnx").exists() else None, "register_as": None,
            "experiment_description": RUNS_GUIDE}


RUNS_GUIDE = """Every **Train & ship** run of Card Studio (`studio/runs/<run>`), logged by `studio/mlflow_sync.py`.

**How a run is scored.** Each labelled cell is read once by a model that never saw its page (pooled 5-fold cross-validation split by page, or a fixed
train/validation/test split when chosen). These are held-out numbers. Cells on one page are correlated, so intervals are optimistic, and the labels
are team-reviewed machine suggestions, not verified readings.

**Metrics**
- `cv.exact`: share of held-out cells read exactly right; `cv.lo` / `cv.hi`: its 95% Wilson interval; `cv.cer`: character error rate.
- `fields.shipped` / `fields.total`: fields whose 95% lower bound meets the ship target (default 85% on at least 20 cells).
- `field.<row>.exact|lo|cer|n`: the same per field (row_01 visit date, row_02 gestational month, row_03 weight, row_05 temperature, row_06 pulse,
  row_07 blood pressure, row_11 glucose, row_12 hemoglobin, row_10 and row_13-18 marks).
- `fold<k>.loss|val_exact|val_cer|lr`: the learning curve of each fold by epoch (open a run, Model metrics).

**Artifacts**: `train_config.yaml` (arguments, recipe, architecture), `run_files/` (results, arguments, status), `checkpoints/` (best weights of every fold),
`reader/` (the exported reader when the run made one). Predictions, labels and crops are never logged."""


def run_description(name, cfg, r, st):
    """A short Markdown summary for a Studio run's Description box."""
    cv = r.get("cv_all") or {}; fields = r.get("fields") or []; a = cfg.get("args") or {}; mdl = cfg.get("model") or {}
    pct = lambda v: "-" if v is None else f"{100 * v:.1f}%"
    L = [f"**{name}**: card `{cfg.get('card')}`, {mdl.get('name') or 'crnn'}" + (f" ({mdl['params'] / 1e6:.2f}M parameters)" if mdl.get("params") else "") +
         f", starting weights `{a.get('pretrained', 'auto')}`, preset `{a.get('config')}`, seed {a.get('seed')}.", "",
         f"State: {st.get('stage', '?')}. {st.get('detail', '')}", ""]
    if cv: L += [f"Held-out exact match **{pct(cv.get('exact'))}** (95% {pct(cv.get('lo'))} to {pct(cv.get('hi'))}), CER {pct(cv.get('cer'))}, on {r.get('n_cells')} cells from {r.get('n_pages')} pages, split by {r.get('split_unit', 'page')}.", ""]
    if fields:
        L += [f"Fields that meet the ship gate: {sum(f.get('status') == 'ship' for f in fields)} of {len(fields)}.", "", "| field | cells | exact | 95% low | CER |", "|---|---:|---:|---:|---:|"]
        L += [f"| {f['field']} | {f.get('n')} | {pct(f.get('exact'))} | {pct(f.get('lo'))} | {pct(f.get('cer'))} |" for f in fields]
    return "\n".join(L)


def fingerprint(run_dir):
    """Changes when the run's results or status change, so an unchanged run is not logged twice."""
    parts = []
    for n in ("status.json", "results.json"):
        p = run_dir / n
        if p.exists(): st = p.stat(); parts.append(f"{n}:{int(st.st_mtime)}:{st.st_size}")
    return "|".join([f"v{RECORD_VERSION}"] + parts)


RECORD_VERSION = 3          # bump when what a run logs changes, so every run is logged again once


def outside_record(path):
    """An mlflow_record.json written by an experiment script: {name, run_name?, description?, experiment?, experiment_description?, params,
    metrics, curves?, tags?, config?, artifacts?, checkpoints?, readers?}. description and experiment_description are Markdown shown on the run's
    and the experiment's page; config becomes train_config.yaml; file paths are relative to the record's folder."""
    d = _load(path)
    if not isinstance(d, dict) or not d.get("name"): return None
    base = Path(path).parent
    return {"name": str(d["name"]), "experiment": d.get("experiment") or "outside experiments", "params": flatten(d.get("params") or {}),
            "metrics": {k: v for k, v in flatten(d.get("metrics") or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
            "curves": {k: [(int(s), float(v)) for s, v in pts] for k, pts in (d.get("curves") or {}).items()},
            "tags": {**{k: _clip(v) for k, v in (d.get("tags") or {}).items()}, "source": str(base)},
            "files": [base / a for a in d.get("artifacts") or [] if (base / a).exists()],
            "checkpoints": [base / a for a in d.get("checkpoints") or [] if (base / a).exists()], "readers": [base / a for a in d.get("readers") or [] if (base / a).exists()],
            "config": d.get("config"), "fingerprint": f"{int(Path(path).stat().st_mtime)}:{Path(path).stat().st_size}",
            "run_name": d.get("run_name"), "description": d.get("description"), "experiment_description": d.get("experiment_description"),
            "system": _system_rows(base, d.get("system")), "traces": (base / d["traces"]) if d.get("traces") and (base / d["traces"]).exists() else None,
            "model": (base / d["model"]) if d.get("model") and (base / d["model"]).exists() else None, "register_as": d.get("register_as")}


def _system_rows(base, spec):
    """System samples: a list of {t, <metric>: value}, or a file name holding such a list (or {"rows": [...]})."""
    if isinstance(spec, list): return spec
    if isinstance(spec, str) and (base / spec).exists():
        d = _load(base / spec); return d.get("rows", []) if isinstance(d, dict) else (d or [])
    return []


def is_running(port=PORT):
    """True when an MLflow server answers on the port (its /health says OK), not merely when something listens there."""
    import urllib.request
    try:
        with urllib.request.urlopen(f"{url(port)}health", timeout=0.8) as r: return r.status == 200 and r.read(8).strip().upper().startswith(b"OK")
    except Exception: return False


def available():
    """Whether MLflow can be used: importable here, or its own virtualenv exists."""
    try:
        import importlib.util
        if importlib.util.find_spec("mlflow") is not None: return True
    except Exception: pass
    return VENV_PY.exists()


def status(port=PORT):
    return {"available": available(), "running": is_running(port), "url": url(port), "store": str(DB.relative_to(HERE.parent)),
            "install": "python3 -m venv studio/.venv-mlflow && studio/.venv-mlflow/bin/pip install mlflow"}


def _python():
    try:
        import mlflow  # noqa: F401
        return sys.executable
    except Exception:
        return str(VENV_PY) if VENV_PY.exists() else None


def start_ui(port=PORT):
    """Start the MLflow UI in the background (127.0.0.1 only) if it is not already up. -> status."""
    if is_running(port): return status(port)
    py = _python()
    if py is None: raise RuntimeError("MLflow is not installed: " + status(port)["install"])
    ARTIFACTS.mkdir(exist_ok=True); env = {**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1"}
    subprocess.Popen([py, "-m", "mlflow", "server", "--host", HOST, "--port", str(port), "--static-prefix", PREFIX, "--backend-store-uri", tracking_uri(), "--default-artifact-root", ARTIFACTS.as_uri()],
                     stdout=open(HERE / "mlflow.log", "ab"), stderr=subprocess.STDOUT, env=env, cwd=str(HERE), start_new_session=True)
    for _ in range(60):
        if is_running(port): break
        time.sleep(0.5)
    return status(port)


def sync_background(run=None):
    """Run `sync` in its own process (the right Python, never blocking Studio). -> True when started."""
    py = _python() or sys.executable
    cmd = [py, str(Path(__file__).resolve()), "sync"] + (["--run", run] if run else [])
    subprocess.Popen(cmd, stdout=open(HERE / "mlflow.log", "ab"), stderr=subprocess.STDOUT, env={**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1"}, cwd=str(HERE), start_new_session=True)
    return True


# ---------------------------------------------------------------- logging (needs mlflow)
def _mlflow():
    import mlflow
    mlflow.set_tracking_uri(tracking_uri()); return mlflow


def _experiment(mlflow, name):
    e = mlflow.get_experiment_by_name(name)
    if e is not None: return e.experiment_id
    ARTIFACTS.mkdir(exist_ok=True)
    return mlflow.create_experiment(name, artifact_location=(ARTIFACTS / re.sub(r"[^A-Za-z0-9_-]+", "-", name)).as_uri())


def log_record(rec, experiment, checkpoints=True, log=print):
    """Log one record, replacing an earlier log of the same name whose fingerprint differs. -> 'logged' | 'unchanged'."""
    mlflow = _mlflow(); from mlflow.tracking import MlflowClient
    client = MlflowClient(); eid = _experiment(mlflow, experiment)
    if rec.get("experiment_description"): client.set_experiment_tag(eid, "mlflow.note.content", rec["experiment_description"])        # shown at the top of the experiment
    old = client.search_runs([eid], filter_string=f"tags.`cardstudio.name` = '{rec['name']}'")
    if any(r.data.tags.get("cardstudio.fingerprint") == rec["fingerprint"] for r in old): return "unchanged"
    for r in old: client.delete_run(r.info.run_id)
    with mlflow.start_run(experiment_id=eid, run_name=rec.get("run_name") or rec["name"]) as run:
        rid = run.info.run_id
        mlflow.set_tags({**{k: v for k, v in rec["tags"].items() if v is not None}, "cardstudio.name": rec["name"], "cardstudio.fingerprint": rec["fingerprint"]})
        if rec.get("description"): mlflow.set_tag("mlflow.note.content", rec["description"])                                          # the run's Description box
        if rec["params"]: mlflow.log_params({k: _clip(v) for k, v in rec["params"].items()})
        if rec["metrics"]: mlflow.log_metrics({k: float(v) for k, v in rec["metrics"].items()})
        for key, pts in rec["curves"].items():
            for step, v in pts: client.log_metric(rid, key, v, step=step)
        if rec.get("config"): mlflow.log_text(to_yaml(rec["config"]), "train_config.yaml")
        for f in rec["files"]:
            if f.name not in SKIP_ARTIFACTS: mlflow.log_artifact(str(f), "run_files" if f.suffix == ".json" else "files")
        if checkpoints:
            for c in rec["checkpoints"]: mlflow.log_artifact(str(c), "checkpoints")
            for c in rec["readers"]: mlflow.log_artifact(str(c), "reader")
        _log_system(client, rid, rec.get("system") or [])
        if rec.get("model") and checkpoints: _log_model(mlflow, rec["model"], rec.get("register_as"), log)
    if rec.get("traces"): _log_traces(client, eid, rid, rec["traces"], log)
    log(f"logged {rec['name']} -> {experiment}"); return "logged"


def _log_system(client, rid, rows):
    """Machine samples as system/<name> metrics (the run's System metrics tab), step = sample number, timestamp = when it was taken."""
    from mlflow.entities import Metric
    if not rows: return
    t0 = int(time.time() * 1000) - int(1000 * float(rows[-1].get("t", len(rows))))
    ms = [Metric(f"system/{k}", float(v), t0 + int(1000 * float(r.get("t", i))), i) for i, r in enumerate(rows) for k, v in r.items() if k != "t" and isinstance(v, (int, float))]
    for i in range(0, len(ms), 900): client.log_batch(rid, metrics=ms[i:i + 900])


def _log_model(mlflow, path, register_as, log):
    """The ONNX reader as an MLflow model (the run's Logged models, and the registry when register_as is given). Needs the onnx package."""
    try:
        import onnx, mlflow.onnx
        mlflow.onnx.log_model(onnx.load(str(path)), name="reader", registered_model_name=register_as or None)
    except Exception as e:                                                                    # a model that cannot be logged must not lose the rest of the run
        log(f"  model not logged ({type(e).__name__}: {e}); the file is still under artifacts")


def _log_traces(client, eid, rid, path, log):
    """traces.json -> MLflow traces linked to the run: [{name, start_ns, end_ns, inputs, outputs, tags, spans: [{name, type, start_ns, end_ns,
    inputs, outputs, attributes}]}]."""
    try:
        for t in _load(path) or []:
            root = client.start_trace(t["name"], span_type="CHAIN", inputs=t.get("inputs"), tags={k: str(v) for k, v in (t.get("tags") or {}).items()},
                                      experiment_id=eid, start_time_ns=int(t["start_ns"]), run_id=rid)
            for sp in t.get("spans", []):
                c = client.start_span(sp["name"], trace_id=root.trace_id, parent_id=root.span_id, span_type=sp.get("type", "UNKNOWN"), inputs=sp.get("inputs"),
                                      attributes=sp.get("attributes") or {}, start_time_ns=int(sp["start_ns"]))
                client.end_span(root.trace_id, c.span_id, outputs=sp.get("outputs"), end_time_ns=int(sp["end_ns"]))
            client.end_trace(root.trace_id, outputs=t.get("outputs"), end_time_ns=int(t["end_ns"]))
    except Exception as e:
        log(f"  traces not logged ({type(e).__name__}: {e})")


def experiment_records():
    """Studio experiment records (studio/experiments/<id>.json) in the outside-record shape."""
    out = []
    for p in sorted(EXPERIMENTS.glob("*.json")) if EXPERIMENTS.exists() else []:
        d = _load(p)
        if not isinstance(d, dict): continue
        nums = {k: v for k, v in flatten(d).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        text = {k: v for k, v in flatten(d).items() if isinstance(v, str) and len(v) < 200}
        out.append({"name": p.stem, "params": text, "metrics": nums, "curves": {}, "tags": {"source": "studio/experiments", "question": _clip(d.get("question", ""))},
                    "files": [p], "checkpoints": [], "readers": [], "config": None, "fingerprint": f"{int(p.stat().st_mtime)}:{p.stat().st_size}"})
    return out


def sync(run=None, checkpoints=True, log=print):
    done = {"logged": 0, "unchanged": 0, "skipped": 0}
    dirs = [RUNS / run] if run else (sorted(d for d in RUNS.iterdir() if d.is_dir()) if RUNS.exists() else [])
    for d in dirs:
        rec = run_record(d)
        if rec is None: done["skipped"] += 1; continue
        done[log_record(rec, EXP_RUNS, checkpoints, log)] += 1
    if not run:
        for rec in experiment_records(): done[log_record(rec, EXP_RECORDS, checkpoints, log)] += 1
    log(f"sync: {done}"); return done


def import_dir(root, checkpoints=True, log=print):
    done = {"logged": 0, "unchanged": 0}
    for p in sorted(Path(root).rglob("mlflow_record.json")):
        rec = outside_record(p)
        if rec: done[log_record(rec, rec["experiment"], checkpoints, log)] += 1
    log(f"import {root}: {done}"); return done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0]); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync"); s.add_argument("--run"); s.add_argument("--no-checkpoints", action="store_true")
    i = sub.add_parser("import"); i.add_argument("dir"); i.add_argument("--no-checkpoints", action="store_true")
    u = sub.add_parser("ui"); u.add_argument("--port", type=int, default=PORT)
    sub.add_parser("status")
    a = ap.parse_args(argv)
    if a.cmd == "status": print(json.dumps(status(), indent=1)); return 0
    if a.cmd == "ui": print(json.dumps(start_ui(a.port), indent=1)); return 0
    try:
        import mlflow  # noqa: F401
    except Exception:
        if VENV_PY.exists() and Path(sys.prefix).resolve() != VENV_PY.parent.parent.resolve():          # the venv python is often a symlink to the base one: compare prefixes
            os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"; os.execv(str(VENV_PY), [str(VENV_PY), str(Path(__file__).resolve())] + (argv or sys.argv[1:]))
        print("MLflow is not installed: " + status()["install"], file=sys.stderr); return 2
    if a.cmd == "sync": sync(a.run, not a.no_checkpoints)
    else: import_dir(a.dir, not a.no_checkpoints)
    return 0


if __name__ == "__main__":
    sys.exit(main())
