"""Card Studio: layout/template workflow. Binds 127.0.0.1 only. Stdlib + OpenCV; no network calls.
Run: python server.py [--port 8770]"""
import argparse, json, re, shutil, subprocess, sys, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import csv
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cardpack"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the card-studio root, for `import htr`
import cardpack as cp
from detect import detect_layout, load_normalized, match_score
import gridconv, corrections, history, deskew, cleanup, mlstats, analysis, experiments, provenance, cards, scans, labeling, labelstudio, tflite_export, suggest, datasize, labruns, pretrained, external, extreader, testset, seedexp, datachecks, datasets, mlflow_sync, settings as train_settings
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
TEMPLATES, UPLOADS = HERE / "templates", HERE / "uploads"
NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
VENDOR = {"/vendor/tabler.min.css", "/vendor/TABLER-LICENSE.txt", "/vendor/pico.min.css", "/vendor/PICO-LICENSE.md",
          "/vendor/swagger-ui.css", "/vendor/swagger-ui-bundle.js", "/vendor/SWAGGER-UI-LICENSE.txt"}   # vendored, MIT; no CDN
HIGH, MID = 0.67, 0.25
MAX_BODY = 40 * 1024 * 1024      # a phone photo or PDF; anything bigger is refused before it is read (a streamed route has its own cap: body_limit)
SCANS_ROUTE = "/api/import/scans"
UPLOAD_TTL = 24 * 3600           # uploaded photos are patient data: deleted after a day


def streams_body(path, headers):
    """True for a request whose body is streamed to disk instead of read into memory: a card-scan bundle sent as the zip itself."""
    return path == SCANS_ROUTE and not headers.get("Content-Type", "").lower().startswith("multipart/")


def body_limit(path, headers):
    """The largest body a POST to `path` may send: MAX_BODY, or import_scans.MAX_HTTP_BUNDLE for a streamed card-scan bundle."""
    if not streams_body(path, headers): return MAX_BODY
    import import_scans
    return import_scans.MAX_HTTP_BUNDLE


def request_problem(method, headers, port, limit=MAX_BODY):
    """None if the request may proceed, else (status, message). The server listens on 127.0.0.1 only, but a web page
    open in the user's browser can still reach it (cross-site posts, DNS rebinding), so the origin is checked too.
    limit: the largest body allowed (body_limit)."""
    ok_host = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if headers.get("Host", "") not in ok_host:
        return 421, "bad Host header (DNS rebinding guard)"
    if headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none"):
        return 403, "cross-site request refused"
    if method == "POST":
        origin = headers.get("Origin")
        if origin is not None and origin not in {f"http://{h}" for h in ok_host}:
            return 403, "cross-origin request refused"
        if headers.get("X-Card-Studio") != "1":
            return 403, "missing X-Card-Studio header"
        try:
            n = int(headers.get("Content-Length", "0"))
        except ValueError:
            return 400, "bad Content-Length"
        if n < 0 or n > limit:
            return 413, f"body too large (limit {limit // 2**20} MB)"
    return None


def mlflow_problem(method, headers, port):
    """The guard for /mlflow/ (the proxied MLflow UI): the same Host and same-origin checks as the rest of Studio, without the
    X-Card-Studio header, which MLflow's own pages cannot send. None or (status, message)."""
    ok_host = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if headers.get("Host", "") not in ok_host: return 421, "bad Host header (DNS rebinding guard)"
    if headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none"): return 403, "cross-site request refused"
    origin = headers.get("Origin")
    if method != "GET" and origin is not None and origin not in {f"http://{h}" for h in ok_host}: return 403, "cross-origin request refused"
    try: n = int(headers.get("Content-Length", "0"))
    except ValueError: return 400, "bad Content-Length"
    if n < 0 or n > MAX_BODY: return 413, f"body too large (limit {MAX_BODY // 2**20} MB)"
    return None


HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length"}


def form_file(body, ctype, name):
    """The bytes of form field `name` of a multipart/form-data body. Any other body is the file itself and is returned as it is."""
    if not ctype.lower().startswith("multipart/form-data"): return body
    from email.parser import BytesParser
    from email.policy import HTTP
    msg = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + ctype.encode("latin-1") + b"\r\n\r\n" + body)
    if not msg.is_multipart(): raise ValueError("malformed multipart body")
    for part in msg.iter_parts():
        if part.get_param("name", header="content-disposition") == name: return part.get_payload(decode=True) or b""
    raise ValueError(f"no {name!r} field in the form")


def purge_uploads(ttl=UPLOAD_TTL, now=None):
    """Delete uploaded photos older than ttl seconds. Returns how many were removed."""
    now = time.time() if now is None else now
    n = 0
    for f in UPLOADS.glob("*.png") if UPLOADS.exists() else []:
        if now - f.stat().st_mtime > ttl:
            f.unlink(); n += 1
    return n


def versions(name):
    d = TEMPLATES / name
    return sorted(int(p.name[1:]) for p in d.glob("v*") if p.name[1:].isdigit()) if d.exists() else []


def list_templates():
    out = []
    for d in sorted(TEMPLATES.glob("*")) if TEMPLATES.exists() else []:
        v = versions(d.name)
        if not v:
            continue
        meta = json.load(open(d / f"v{v[-1]}" / "meta.json"))
        gp = d / f"v{v[-1]}" / "grid.json"
        grid = None
        if gp.exists():
            g = json.loads(gp.read_text()); grid = {"rows": len(g["rows"]), "cols": len(g["col_lines_top"]) - 1}
        out.append({"name": d.name, "latest": v[-1], "versions": v, **meta, "grid": grid, "grid_opts": meta.get("grid") if gp.exists() else None})
    return out


PHASEA = HERE.parent / "work_phaseA"
RUNS = HERE / "runs"
_proc = None  # the one training run this server started
_curve = None  # the one learning-curve job this server started


def start_curve(card, target=85.0, start="auto"):
    """Start `datasize.py curve` for a card in the background. One heavy job at a time: not while a training run or another curve is going."""
    global _curve
    if (_proc is not None and _proc.poll() is None) or (_curve is not None and _curve.poll() is None):
        raise ValueError("a training run or a learning curve is already in progress")
    c = cards.describe(card)
    if not c["trainable"]: raise ValueError(f"{card} cannot be trained yet: {c['blocker']}")
    if not (50 <= float(target) <= 100): raise ValueError("target must be 50-100")
    pretrained.resolve(start)
    d = datasize.CURVES / card; d.mkdir(parents=True, exist_ok=True)
    (d / "status.json").write_text(json.dumps({"stage": "labels", "detail": "starting", "elapsed": 0, "card": card}))
    _curve = subprocess.Popen([sys.executable, str(HERE / "datasize.py"), "curve", card, "--target", str(float(target)), "--pretrained", start], stdout=open(d / "log.txt", "w"), stderr=subprocess.STDOUT, cwd=str(HERE))
    return {"card": card, "started": True}


def list_packs():
    out = []
    for p in sorted((HERE.parent / "cardpack" / "out").glob("*.cardpack")):
        try:
            m = cp.read(p); man = json.loads(m["manifest.json"]); fl = json.loads(m["fields.json"])["fields"]
            errs = cp.validate(p, check_reader=False)
            out.append({"file": p.name, "id": man["id"], "version": man["version"], "name": man["name"], "created": man["created"], "fields": len(fl),
                        "ship": sum(f["status"] == "ship" for f in fl), "review": sum(f["status"] != "ship" for f in fl),
                        "heldout": man["metrics"].get("heldout") is not None, "valid": not errs})
        except Exception as e:
            out.append({"file": p.name, "id": p.stem, "version": 0, "valid": False, "error": str(e)})
    return out


def labels_summary():
    work = HERE.parent / "work"; cells, new = {}, 0
    for f in ("labels.csv", "labels_new.csv"):
        fp = work / f
        if fp.exists():
            for r in csv.DictReader(open(fp, newline="")):
                if r["label"].strip():
                    cells[(r["page"], r["row"], r["col"])] = 1
                    if f == "labels_new.csv": new += 1
    return {"cells": len(cells), "pages": len({k[0] for k in cells}), "new": new}


def _grid_opts(get):
    """label_cols, data_cols, label_rows, data_rows, axis from a query or a JSON body (`get(key)` -> value or None)."""
    num = lambda k: int(get(k)) if get(k) not in (None, "") else None
    return {"label_cols": num("label_cols") or 0, "data_cols": num("data_cols"), "label_rows": num("label_rows") or 0, "data_rows": num("data_rows"), "axis": get("axis") or "rows"}


def template_grid(name, ver, label_cols=0, data_cols=None, label_rows=0, data_rows=None, axis="rows"):
    """Convert a saved Studio layout into a cardpack grid (see gridconv.py). Returns grid + warnings + errors."""
    f = TEMPLATES / name / f"v{int(ver)}" / "layout.json"
    if not NAME.match(name) or not f.exists():
        raise KeyError("no such template version")
    if not (0 <= label_cols <= 20) or (data_cols is not None and not (1 <= data_cols <= 60)):
        raise ValueError("label_cols 0-20, data_cols 1-60")
    if not (0 <= label_rows <= 20) or (data_rows is not None and not (1 <= data_rows <= 99)):
        raise ValueError("label_rows 0-20, data_rows 1-99")
    layout = json.loads(f.read_text())
    grid, warnings = gridconv.layout_to_grid(layout, label_cols=label_cols, data_cols=data_cols, label_rows=label_rows, data_rows=data_rows, axis=axis)
    return {"grid": grid, "warnings": warnings, "errors": gridconv.check_grid(grid), "image": layout["image"]}


PACKFILE = re.compile(r"^[A-Za-z0-9_.-]+\.cardpack$")


def pack_detail(name):
    p = HERE.parent / "cardpack" / "out" / name
    if not PACKFILE.match(name) or not p.exists():
        return None
    m = cp.read(p); man = json.loads(m["manifest.json"]); fl = json.loads(m["fields.json"])
    held = (man["metrics"].get("heldout") or {})
    return {"file": name, "manifest": {k: man[k] for k in ("id", "version", "name", "created", "template", "match", "reader", "metrics", "files", "preprocess")},
            "fields": fl["fields"], "grid": json.loads(m["grid.json"]), "heldout": held.get("per_field", {}),
            "errors": cp.validate(p)}


def latest_run():
    runs = [d for d in RUNS.glob("*") if (d / "status.json").exists()] if RUNS.exists() else []
    return max(runs, key=lambda d: (d / "status.json").stat().st_mtime) if runs else None


def train_status():
    d = latest_run()
    if d is None:
        return {"state": "none"}
    st = json.loads((d / "status.json").read_text())
    alive = _proc is not None and _proc.poll() is None
    paused = alive and (d / "PAUSE").exists() and st["stage"] not in ("done", "error", "stopped")          # waiting at an epoch end, process alive, status.json not rewritten
    stale = time.time() - (d / "status.json").stat().st_mtime > 900 and not paused
    state = "paused" if paused else st["stage"] if st["stage"] in ("done", "error", "stopped") else ("running" if alive or not stale else "stalled")
    out = {"state": state, "run": d.name, **st}
    out["resumable"] = bool(st.get("resumable")) and not alive and (d / "trainer_args.json").exists()
    out["running"] = alive
    if (d / "results.json").exists():
        out["results"] = json.loads((d / "results.json").read_text())
    return out


def check_settings(req):
    """Validate training settings (and the starting weights) without starting anything, so the Train card can mark the field that is wrong
    before Train is pressed. -> {ok, errors: [{key, message}]}; `key` is the value the message names (None when it names none)."""
    sett, start = req.get("settings") or {}, str(req.get("pretrained", "auto"))
    try:
        parsed = train_settings.load(sett); pretrained.resolve(start, parsed["arch"])
    except ValueError as e:
        msg = str(e); d = train_settings.describe_all()
        keys = [*d["hp"], *d["aug"], *d["run"], "preset", "arch"]
        return {"ok": False, "errors": [{"key": "arch" if "architecture" in msg.lower() else next((k for k in keys if re.search(rf"\b{re.escape(k)}\b", msg)), None), "message": msg}]}
    return {"ok": True, "errors": []}


def start_training(req):
    global _proc
    if _proc is not None and _proc.poll() is None:
        raise ValueError("a training run is already in progress")
    if _seed["proc"] is not None and _seed["proc"].poll() is None:
        raise ValueError("a seed experiment is running: one heavy job at a time")
    import trainlock
    held = trainlock.holder()
    if held is not None: raise ValueError(f"the {held.get('owner', 'another job')} is training (since {held.get('started', '?')}): one heavy job at a time")
    target, min_n, card = float(req.get("target", 85)), int(req.get("min_n", 20)), str(req.get("card", cards.LEGACY))
    if not (50 <= target <= 100) or not (1 <= min_n <= 1000):
        raise ValueError("target must be 50-100 and min_n 1-1000")
    if not cards.exists(card):
        raise ValueError("no such card")
    c = cards.describe(card)
    if not c["trainable"]:
        raise ValueError(f"{card} cannot be trained yet: {c['blocker']}")
    start = str(req.get("pretrained", "auto"))
    max_epochs = int(req.get("max_epochs", 300))
    if not 5 <= max_epochs <= 1000: raise ValueError("max_epochs must be 5-1000")
    split = req.get("split") or None          # {val_frac, test_frac}: one fixed split instead of 5-fold cross-validation
    if split:
        vf, tf = float(split.get("val_frac", 0)), float(split.get("test_frac", 0))
        if not (0.05 <= vf <= 0.5 and 0.05 <= tf <= 0.5 and vf + tf <= 0.6): raise ValueError("validation and test must each be 5% to 50%, and together at most 60%")
    sett = req.get("settings") or {}
    parsed = train_settings.load(sett)        # raises, saying what is wrong, for a bad value or architecture
    pretrained.resolve(start, parsed["arch"])        # raises, saying why, when these starting weights cannot be used (or were made for another network)
    d = RUNS / time.strftime("run-%Y%m%d-%H%M%S"); d.mkdir(parents=True)
    json.dump({"stage": "labels", "detail": "starting", "elapsed": 0, "target": target, "min_n": min_n, "card": card}, open(d / "status.json", "w"))
    cmd = [sys.executable, str(HERE / "trainer.py"), str(d), "--card", card, "--target", str(target), "--min-n", str(min_n), "--pretrained", start, "--max-epochs", str(max_epochs)]
    if split: cmd += ["--val-frac", str(vf), "--test-frac", str(tf)]
    if sett:
        (d / "settings.json").write_text(json.dumps(sett, indent=1)); cmd += ["--settings", str(d / "settings.json")]
    _proc = subprocess.Popen(cmd, stdout=open(d / "log.txt", "w"), stderr=subprocess.STDOUT, cwd=str(HERE)); _cur["dir"] = d
    trainlock.acquire("training started in Studio", _proc.pid)          # held while the trainer lives, so the retraining loop waits its turn
    return {"run": d.name, "card": card}


_loop = {"proc": None}


def start_loop(req):
    """Start one pass of the retraining loop (retrain_loop.py) in the background. It stops before any approval."""
    import trainlock
    card = str(req.get("card", cards.LEGACY))
    if not cards.exists(card): raise ValueError("no such card")
    if _loop["proc"] is not None and _loop["proc"].poll() is None: raise ValueError("a pass of the retraining loop is already running")
    held = trainlock.holder()
    if held is not None: raise ValueError(f"the {held.get('owner', 'another job')} is training: one heavy job at a time")
    cmd = [sys.executable, str(HERE / "retrain_loop.py"), "--card", card] + (["--manual"] if req.get("manual") is True else []) + (["--dry-run"] if req.get("dry_run") is True else [])
    (HERE / "datasets").mkdir(exist_ok=True)
    _loop["proc"] = subprocess.Popen(cmd, stdout=open(HERE / "datasets" / "loop_log.txt", "w"), stderr=subprocess.STDOUT, cwd=str(HERE))
    return {"started": True, "card": card}


_cur = {"dir": None}                       # the run directory of the process in _proc
RUN_NAME = re.compile(r"^run-[0-9-]+$")    # a run made by start_training
CURVE_RUN = re.compile(r"^[\w-]{1,60}$")   # any run directory name (older runs are called run1 ...)


def _busy():
    return ((_proc is not None and _proc.poll() is None) or (_seed["proc"] is not None and _seed["proc"].poll() is None)
            or (_pre["proc"] is not None and _pre["proc"].poll() is None))


def stop_training():
    """Ask the running training to stop after the current epoch (it keeps its checkpoints): write STOP in its run directory."""
    d = _cur["dir"]
    if _proc is None or _proc.poll() is not None or d is None:
        raise ValueError("no training run is running, so there is nothing to stop")
    (d / "STOP").write_text("stop\n")
    return {"run": d.name, "stopping": True}


def pause_training():
    """Ask the running training to wait at the end of its current epoch without exiting (it saves a checkpoint first): write PAUSE in its run directory."""
    d = _cur["dir"]
    if _proc is None or _proc.poll() is not None or d is None:
        raise ValueError("no training run is running, so there is nothing to pause")
    (d / "PAUSE").write_text("pause\n")
    return {"run": d.name, "pausing": True}


def unpause_training():
    d = _cur["dir"]
    if _proc is None or _proc.poll() is not None or d is None:
        raise ValueError("no training run is running")
    (d / "PAUSE").unlink(missing_ok=True)
    return {"run": d.name, "pausing": False}


def resume_training(req):
    """Continue a stopped (or failed) run from its checkpoints: python trainer.py RUN_DIR --resume. Same one-heavy-job rule as a new run."""
    global _proc
    name = str(req.get("run", ""))
    if not RUN_NAME.match(name): raise ValueError("bad run name")
    d = RUNS / name
    if not d.is_dir(): raise KeyError("no such run")
    if _busy(): raise ValueError("a training, pretraining or seed run is already in progress: one heavy job at a time")
    if not (d / "trainer_args.json").exists(): raise ValueError("this run has no trainer_args.json, so it cannot be resumed")
    try: st = json.loads((d / "status.json").read_text())
    except (OSError, ValueError): raise ValueError("this run has no readable status")
    if st.get("stage") == "done": raise ValueError("this run already finished: nothing to resume")
    for f in ("STOP", "PAUSE"):
        try: (d / f).unlink()
        except OSError: pass
    st.update(stage="labels", detail="resuming", resumable=False)
    (d / "status.json").write_text(json.dumps(st))
    _proc = subprocess.Popen([sys.executable, str(HERE / "trainer.py"), str(d), "--resume"], stdout=open(d / "log.txt", "a"), stderr=subprocess.STDOUT, cwd=str(HERE)); _cur["dir"] = d
    return {"run": d.name, "resumed": True}


def run_curves(run):
    """{"folds": {"0": [...]}, "final": [...]} from the trainer's curves directory ({} lists when it has none)."""
    if not CURVE_RUN.match(run): raise ValueError("bad run name")
    c = RUNS / run / "curves"; out = {"folds": {}, "final": []}
    def read(f):
        try: v = json.loads(f.read_text())
        except (OSError, ValueError): return None          # being rewritten right now: the next poll gets it
        return v if isinstance(v, list) else None
    if c.is_dir():
        for f in sorted(c.glob("fold-*.json"), key=lambda f: f.name):
            k = f.stem[5:]
            if k.isdigit() and (v := read(f)) is not None: out["folds"][k] = v
        if (c / "final.json").exists(): out["final"] = read(c / "final.json") or []
    return out


_seed = {"proc": None}


def start_seedexp(card, req):
    """Run a seed experiment (cross-validation only, N seeds) in the background with the settings of the panel. One heavy job at a time."""
    if (_proc is not None and _proc.poll() is None) or (_pre["proc"] is not None and _pre["proc"].poll() is None) or (_seed["proc"] is not None and _seed["proc"].poll() is None):
        raise ValueError("a training, pretraining or seed run is already in progress")
    if not cards.exists(card): raise ValueError("no such card")
    name, seeds = str(req.get("name", "")), int(req.get("seeds", 3))
    sett = req.get("settings") or {}
    train_settings.load(sett)                                    # raises, saying what is wrong
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", name): raise ValueError("an experiment name is letters, digits, _ and -, at most 32")
    if not 2 <= seeds <= seedexp.MAX_SEEDS: raise ValueError(f"seeds is 2 to {seedexp.MAX_SEEDS}")
    if seedexp.exp_dir(card, name).exists(): raise ValueError(f"an experiment called {name} already exists for {card}")
    max_epochs = int(req.get("max_epochs", 300))
    if not 5 <= max_epochs <= 1000: raise ValueError("max_epochs must be 5-1000")
    RUNS.mkdir(exist_ok=True); f = RUNS / f"seedexp-{card}-{name}.settings.json"; f.write_text(json.dumps(sett))
    cmd = [sys.executable, str(HERE / "seedexp.py"), "run", card, name, "--seeds", str(seeds), "--pretrained", str(req.get("pretrained", "auto")), "--max-epochs", str(max_epochs)]
    if sett: cmd += ["--settings", str(f)]
    _seed["proc"] = subprocess.Popen(cmd, stdout=open(RUNS / f"seedexp-{card}-{name}.log", "w"), stderr=subprocess.STDOUT, cwd=str(HERE))
    return {"name": name, "seeds": seeds}


_pre = {"proc": None, "name": None, "log": None}


def start_pretrain(req):
    """Pretrain a network on synthetic cells in the background (python pretrained.py make ...): about 10 minutes for the shipped size, longer for a wider one."""
    if _pre["proc"] is not None and _pre["proc"].poll() is None: raise ValueError("a pretraining run is already in progress")
    name = str(req.get("name", ""))
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", name) or name == "legacy": raise ValueError("a name is letters, digits, _ and -, at most 32, and not legacy")
    if any(r["name"] == name for r in pretrained.list_all()): raise ValueError(f"{name} already exists")
    images, epochs = int(req.get("images", 30000)), int(req.get("epochs", 4))
    if not (1000 <= images <= 200000 and 1 <= epochs <= 40): raise ValueError("images 1,000-200,000 and epochs 1-40")
    import htr
    arch = req.get("arch"); cmd = [sys.executable, str(HERE / "pretrained.py"), "make", name, "--images", str(images), "--epochs", str(epochs)]
    if arch is not None and not htr.is_default(arch):
        norm = htr.normalize(arch); f = RUNS / f"pretrain-{name}.arch.json"; f.parent.mkdir(exist_ok=True); f.write_text(json.dumps(norm)); cmd += ["--arch", str(f)]
    log = RUNS / f"pretrain-{name}.log"; log.parent.mkdir(exist_ok=True)
    _pre.update(proc=subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, cwd=str(HERE)), name=name, log=log)
    return {"name": name}


def pretrain_status():
    p = _pre["proc"]
    if p is None: return {"state": "none"}
    tail = ""
    try: tail = _pre["log"].read_text()[-400:]
    except OSError: pass
    state = "running" if p.poll() is None else ("done" if p.returncode == 0 else "failed")
    return {"state": state, "name": _pre["name"], "tail": tail}


MAX_EPOCHS = 300


def training_status():
    """Read-only view of the Phase A run: parses final.log, results.json. No patient data in these files."""
    log = PHASEA / "final.log"
    out = {"state": "none"}
    if not log.exists():
        return out
    last, pts = None, []
    for line in log.read_text(errors="replace").splitlines():
        m = re.match(r"\s*ep (\d+) loss ([\d.]+) val_exact ([\d.]+) val_cer ([\d.]+) ([\d.]+)s/epoch", line)
        if m:
            last = m; pts.append({"epoch": int(m[1]), "loss": float(m[2]), "val_exact": float(m[3]), "val_cer": float(m[4])})
    out["history"] = pts; out["history_full"] = False
    if (PHASEA / "final_history.json").exists():
        out["history"] = [{"epoch": h["epoch"], "loss": h["loss"], "val_exact": h["val_exact"], "val_cer": h["val_cer"]}
                          for h in json.load(open(PHASEA / "final_history.json"))]
        out["history_full"] = True
    done = (PHASEA / "results.json").exists()
    age = time.time() - log.stat().st_mtime
    out["state"] = "done" if done else "running" if age < 600 else "stalled"
    if last:
        ep, sec = int(last[1]), float(last[5])
        out.update(epoch=ep, max_epochs=MAX_EPOCHS, loss=float(last[2]), val_exact=float(last[3]), val_cer=float(last[4]),
                   sec_per_epoch=sec, eta_sec_max=0 if done else round((MAX_EPOCHS - ep) * sec))
    if "Traceback" in log.read_text(errors="replace"):
        out["state"] = "error"
    if done:
        r = json.load(open(PHASEA / "results.json"))
        T = r["tables"]
        out["results"] = {"config": r["config"], "n_test": r["n_test"], "fields": [
            {"field": f, "n": d["n"], "exact": d["exact"], "lo": d["lo"], "hi": d["hi"], "cer": d["cer"],
             "cv_n": T["cv"].get(f, {}).get("n"), "cv_exact": T["cv"].get(f, {}).get("exact"),
             "cv_lo": T["cv"].get(f, {}).get("lo"), "cv_hi": T["cv"].get(f, {}).get("hi"),
             "cur_exact": T["cur_test"].get(f, {}).get("exact")} for f, d in T["new_test"].items()],
            "cv_all": T["cv"]["ALL"], "best_epoch": r["final"]["best_epoch"], "flags": r["flags"],
            "cv_info": r["cv_info"], "cutoffs": {"numbers": 0.7, "marks": 0.5}}
        pj = PHASEA / "predictions.json"
        if pj.exists():
            bins = [{"lo": i / 10, "correct": 0, "wrong": 0} for i in range(10)]
            for x in json.load(open(pj))["cv"]:
                if x["pred"] == "":
                    continue
                bins[min(9, int(x["conf"] * 10))]["correct" if x["pred"] == x["label"] else "wrong"] += 1
            out["results"]["conf_bins"] = bins
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, code, body, ctype="application/json", headers=None):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items(): self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)

    def _attach(self, body, ctype, filename):
        """A download. Names come from validated ids (letters, digits, _ - .), never from the request."""
        self._send(200, body, ctype, {"Content-Disposition": f'attachment; filename="{filename}"', "X-Content-Type-Options": "nosniff"})

    def _err(self, code, msg):
        print(f"{time.strftime('%H:%M:%S')} {self.command} {self.path.split('?')[0]} -> {code} {msg}", flush=True)   # no bodies, no query: nothing patient-related
        self._send(code, {"error": msg})

    def _guard(self, method):
        bad = request_problem(method, self.headers, self.server.server_address[1], body_limit(self.path, self.headers))
        if bad:
            self._err(*bad); return True
        return False

    def _mlflow(self, method):
        """Forward /mlflow/... to the local MLflow server (studio/mlflow_sync.py, 127.0.0.1 only), so its UI is on Studio's own origin
        and can be shown inside Studio. Bodies are streamed back as they arrive."""
        import http.client
        bad = mlflow_problem(method, self.headers, self.server.server_address[1])
        if bad: return self._err(*bad)
        n = int(self.headers.get("Content-Length", 0) or 0); body = self.rfile.read(n) if n else None
        hdr = {k: v for k, v in self.headers.items() if k.lower() not in HOP}; hdr["Host"] = f"{mlflow_sync.HOST}:{mlflow_sync.PORT}"
        hdr.pop("Origin", None); hdr.pop("Referer", None)                       # checked above; MLflow sees a same-origin request
        try:
            c = http.client.HTTPConnection(mlflow_sync.HOST, mlflow_sync.PORT, timeout=300); c.request(method, self.path, body=body, headers=hdr); r = c.getresponse()
        except OSError:
            return self._send(503, b"<!doctype html><meta charset=utf-8><body style='font:14px system-ui;padding:24px'>MLflow is not running. Open the Experiment tracking tab in Studio to start it, or run <code>python studio/mlflow_sync.py ui</code>.</body>", "text/html; charset=utf-8")
        data = None if r.getheader("Content-Length") else r.read()
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() in HOP or any(ch in k + v for ch in "\r\n"): continue    # never pass a CR/LF through: no response splitting
            self.send_header(k, v)
        self.send_header("Content-Length", r.getheader("Content-Length") or str(len(data))); self.end_headers()
        if data is not None: self.wfile.write(data)
        else:
            while True:
                chunk = r.read(65536)
                if not chunk: break
                self.wfile.write(chunk)
        c.close()

    def do_PUT(self):
        if self.path.startswith("/mlflow/"): return self._mlflow("PUT")
        return self._err(405, "method not allowed")

    def do_PATCH(self):
        if self.path.startswith("/mlflow/"): return self._mlflow("PATCH")
        return self._err(405, "method not allowed")

    def do_DELETE(self):
        if self.path.startswith("/mlflow/"): return self._mlflow("DELETE")
        return self._err(405, "method not allowed")

    def do_GET(self):
        if self.path == "/mlflow" or self.path.startswith("/mlflow/"): return self._mlflow("GET")
        if self._guard("GET"): return
        p = self.path.split("?")[0]
        if p == "/": return self._send(200, (HERE / "static" / "index.html").read_bytes(), "text/html; charset=utf-8")
        if p in VENDOR:
            return self._send(200, (HERE / "static" / p[1:]).read_bytes(), "text/css" if p.endswith(".css") else "text/javascript" if p.endswith(".js") else "text/plain")
        if p == "/openapi.json": return self._send(200, (HERE / "static" / "openapi.json").read_bytes())
        if p == "/api/docs": return self._send(200, (HERE / "static" / "docs.html").read_bytes(), "text/html; charset=utf-8")
        if p.startswith("/js/") and p.endswith(".js") and NAME.match(p[4:-3]):
            f = HERE / "static" / "js" / p[4:]
            if f.exists(): return self._send(200, f.read_bytes(), "text/javascript")
        if p == "/idtest":
            f = RUNS / "idtest" / "report.html"
            if not f.exists(): return self._err(404, "no identification report yet: run python idtest.py build/score/report")
            return self._send(200, f.read_bytes().replace(b"../../static/vendor/pico.min.css", b"/vendor/pico.min.css"), "text/html; charset=utf-8")
        if p == "/api/idtest":
            f = RUNS / "idtest" / "summary.json"
            return self._send(200, json.loads(f.read_text()) if f.exists() else {"headline": []})
        if p == "/api/playground/options":
            return self._send(200, {"cards": cleanup._cards_with_template(), "models": cleanup.model_options()})
        if p == "/api/cleanup/packs":
            return self._send(200, [{"file": pk.path.name, "name": pk.name, "default": pk.default, "has_reference": pk.reference is not None} for pk in cleanup.installed()])
        m = re.fullmatch(r"/api/cleanup/([0-9a-f]{32})/([a-z_]+)\.png", p)
        if m:
            f = UPLOADS / f"{m[1]}_{m[2]}.png"
            return self._send(200, f.read_bytes(), "image/png") if f.exists() else self._err(404, "no such preview")
        if p == "/api/ml/overview":
            groups = mlstats.overview(); packs = {}
            for x in list_packs():
                if not x.get("error"): packs.setdefault(x["id"], []).append(x)
            def pack_name(v):
                newest = sorted(v, key=lambda x: -x["version"])[0]
                return json.loads(cp.read(HERE.parent / "cardpack" / "out" / newest["file"])["manifest.json"])["name"]
            card_types = [{"id": k, "name": pack_name(v), "versions": sorted(v, key=lambda x: -x["version"]), "runs": groups.get(k, [])} for k, v in sorted(packs.items())]
            templates = []
            for t in list_templates():
                linked = t["name"] if t["name"] in packs else None
                templates.append({"name": t["name"], "latest": t["latest"], "fields": t["fields"], "grid": t.get("grid"), "linked_pack": linked,
                                  "stages": {"layout": True, "grid": bool(t.get("grid")), "labels": 0, "run": bool(linked and groups.get(linked)), "pack": bool(linked)}})
            return self._send(200, {"card_types": card_types, "templates": templates})
        if p == "/api/ml":
            try: return self._send(200, mlstats.run_report((parse_qs(urlparse(self.path).query).get("run") or [None])[0]))
            except KeyError as e: return self._err(404, str(e).strip("'\""))
        if p.startswith("/api/crop/"):
            m = re.fullmatch(r"/api/crop/([A-Za-z0-9-]{1,30})/([A-Za-z0-9_]{1,40})/(c\d{1,2})\.png", p)
            f = analysis.crop_path(m[1], m[2], m[3]) if m else None
            return self._send(200, f.read_bytes(), "image/png", {"X-Content-Type-Options": "nosniff"}) if f else self._err(404, "no such crop")
        if p in ("/api/errors", "/api/compare/paired", "/api/ml/calibration", "/api/ml/policy", "/api/ml/provenance", "/api/ml/curves", "/api/experiments") or p.startswith("/api/experiments/"):
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            try:
                if p == "/api/errors": return self._send(200, analysis.errors(q.get("run", ""), q.get("field") or None, q.get("kind", "wrong"), min(int(q.get("limit", 200)), 500)))
                if p == "/api/compare/paired": return self._send(200, analysis.paired(q.get("a", ""), q.get("b", "")))
                if p == "/api/ml/calibration": return self._send(200, analysis.recalibrate(q.get("run", "")))
                if p == "/api/ml/policy": return self._send(200, analysis.policy_cells(q.get("run", "")))
                if p == "/api/ml/provenance":
                    analysis.load(q.get("run", "")); return self._send(200, provenance.describe(RUNS / q["run"]))
                if p == "/api/ml/curves":
                    analysis.load(q.get("run", "")); f = RUNS / q["run"] / "history.json"
                    return self._send(200, json.loads(f.read_text()) if f.exists() else {"folds": [], "note": "this run did not record learning curves (it predates them); new runs do"})
                if p == "/api/experiments": return self._send(200, experiments.list_all())
                return self._send(200, experiments.load(p.rsplit("/", 1)[1]))
            except KeyError as e: return self._err(404, str(e).strip("'\""))
            except ValueError as e: return self._err(400, str(e))
        if p == "/api/mlflow": return self._send(200, mlflow_sync.status())
        if p == "/api/cards": return self._send(200, cards.list_cards())
        if p == "/api/jobs": return self._send(200, labruns.jobs())
        if p == "/api/pretrained": return self._send(200, pretrained.list_all())
        if p == "/api/train/settings": return self._send(200, train_settings.describe_all())
        if p == "/api/arch/custom":
            import htr.nn.custom as custom
            n = len(cards.meta()["classes"])
            out = []
            for name in custom.available():
                try:
                    net = custom.load(name, n)
                    out.append({"name": name, "ok": True, "params": sum(p.numel() for p in net.parameters())})
                except ValueError as e:
                    out.append({"name": name, "ok": False, "error": str(e)})
            return self._send(200, {"architectures": out})
        if p == "/api/runs/table":
            import htr.train.runs as runs
            return self._send(200, {"rows": runs.scan()})
        if p == "/api/pretrain/status": return self._send(200, pretrain_status())
        if p == "/api/external": return self._send(200, {"models": external.list_all(), "profiles": {k: v["label"] for k, v in extreader.PROFILES.items()}})
        if p == "/api/external/hf":
            repo = parse_qs(urlparse(self.path).query).get("repo", [""])[0]
            try: return self._send(200, external.hf_info(repo))
            except ValueError as e: return self._err(400, str(e))
        if p == "/api/scans": return self._send(200, scans.summaries())
        if p == "/api/labelstudio": return self._send(200, labelstudio.status(parse_qs(urlparse(self.path).query).get("card", [None])[0]))
        m = re.fullmatch(r"/api/card/([\w-]{1,40})/writers", p)
        if m:
            if not cards.exists(m[1]): return self._err(404, "no such card")
            w = cards.writers(m[1]); return self._send(200, {**cards.writer_status(m[1]), "by_page": w})
        m = re.fullmatch(r"/api/card/([\w-]{1,40})/(testset|seedexp|seedexp/compare)", p)
        if m:
            if not cards.exists(m[1]): return self._err(404, "no such card")
            q = parse_qs(urlparse(self.path).query)
            try:
                if m[2] == "testset": return self._send(200, testset.status(m[1]))
                if m[2] == "seedexp": return self._send(200, {"experiments": seedexp.listing(m[1]), **seedexp.tried(m[1])})
                return self._send(200, seedexp.compare(m[1], q.get("a", [""])[0], q.get("b", [""])[0]))
            except ValueError as e: return self._err(400, str(e))
        m = re.fullmatch(r"/api/card/([\w-]{1,40})/datasize", p)
        if m:
            try: return self._send(200, datasize.summary(m[1], parse_qs(urlparse(self.path).query).get("target", [None])[0]))
            except KeyError as e: return self._err(404, str(e).strip("'\""))
            except ValueError as e: return self._err(400, str(e))
        m = re.fullmatch(r"/api/card/([\w-]{1,40})/(labeling|labeling/queue)", p)
        if m:
            try:
                if m[2] == "labeling": return self._send(200, labeling.overview(m[1]))
                q = parse_qs(urlparse(self.path).query); g = lambda k, d=None: q.get(k, [d])[0]
                return self._send(200, labeling.queue(m[1], g("field") or None, g("show", "todo"), int(g("limit", "60")), g("after"), g("order", "reading")))
            except KeyError as e: return self._err(404, str(e).strip("'\""))
            except ValueError as e: return self._err(400, str(e))
        m = re.fullmatch(r"/api/card/([\w-]{1,40})/review", p)
        if m:
            import review
            q = parse_qs(urlparse(self.path).query)
            try: return self._send(200, {"cells": review.queue(m[1], q.get("show", ["needs_attention"])[0], q.get("source", [None])[0], q.get("order", ["field"])[0]), "scan_cells": len(cards.unreviewed_scan_cells(m[1]))})
            except KeyError as e: return self._err(404, str(e).strip("'\""))
            except ValueError as e: return self._err(400, str(e))
        m = re.fullmatch(r"/api/card/([\w-]{1,40})/gold(/next)?", p)
        if m:          # the gold set (gold.py): where the blind reading stands, or the next cell for one reader (its place and kind, nothing else)
            import gold
            q = parse_qs(urlparse(self.path).query)
            try:
                if m[2]: return self._send(200, gold.next_cells(m[1], q.get("reader", [""])[0], int(q.get("limit", ["1"])[0]), q.get("disputed", ["0"])[0] == "1"))
                return self._send(200, {**gold.status(m[1]), "report": gold.report(m[1])})
            except KeyError as e: return self._err(404, str(e).strip("'\""))
            except ValueError as e: return self._err(400, str(e))
        m = re.fullmatch(r"/api/card/([\w-]{1,40})/crop/(\w{1,40})/(c\d{1,2})/([\w-]{1,40})\.png", p)
        if m:
            try: return self._send(200, labeling.crop_path(m[1], m[2], m[3], m[4]).read_bytes(), "image/png")
            except KeyError as e:
                crop = cards.imported_crop(m[1], m[4], m[2], m[3]) if cards.exists(m[1]) else None          # the first card (anc) has no labeling folder: its imported cells are still shown
                return self._send(200, crop.read_bytes(), "image/png") if crop else self._err(404, str(e).strip("'\""))
        m = re.fullmatch(r"/api/card/([\w-]{1,40})/scan/([\w-]{1,40})\.png", p)
        if m:
            try: return self._send(200, scans.overlay(m[1], m[2]), "image/png")
            except (KeyError, ValueError) as e: return self._err(404, str(e).strip("'\""))
        if p == "/api/loop/status":          # the retraining loop: its last pass, the dataset sync and who is training
            import retrain_loop
            st = retrain_loop.status(parse_qs(urlparse(self.path).query).get("card", [cards.LEGACY])[0])
            return self._send(200, {**st, "running": _loop["proc"] is not None and _loop["proc"].poll() is None})
        if p == "/api/runs": return self._send(200, history.list_runs())
        if p == "/api/runs/compare":
            q = parse_qs(urlparse(self.path).query)
            try: return self._send(200, history.compare(q.get("a", [""])[0], q.get("b", [""])[0]))
            except KeyError as e: return self._err(404, str(e).strip("'\""))
            except ValueError as e: return self._err(400, str(e))
        m = re.fullmatch(r"/api/run/([\w-]+)/(log|download/([\w.]+))", p)
        if m:
            try:
                if m[2] == "log": return self._send(200, history.run_log(m[1]))
                body, ctype, fn = history.run_file(m[1], m[3]); return self._attach(body, ctype, fn)
            except KeyError as e: return self._err(404, str(e).strip("'\""))
            except ValueError as e: return self._err(400, str(e))
        m = re.fullmatch(r"/api/pack/([\w.-]+)/reader\.tflite", p)
        if m:
            f = HERE.parent / "cardpack" / "out" / m[1]
            if not PACKFILE.match(m[1]) or not f.exists(): return self._err(404, "no such pack")
            blob = cp.read(f).get("reader.tflite")
            return self._attach(blob, "application/octet-stream", f"{f.stem}_reader.tflite") if blob else self._err(404, "this pack has no TFLite reader")
        m = re.fullmatch(r"/api/pack/([\w.-]+)/download", p)
        if m:
            f = HERE.parent / "cardpack" / "out" / m[1]
            if not PACKFILE.match(m[1]) or not f.exists(): return self._err(404, "no such pack")
            return self._attach(f.read_bytes(), "application/zip", m[1])
        m = re.fullmatch(r"/api/template/([\w-]+)/(\d+)/download", p)
        if m:
            try: body, fn = history.template_zip(TEMPLATES, m[1], m[2]); return self._attach(body, "application/zip", fn)
            except KeyError as e: return self._err(404, str(e).strip("'\""))
        if p == "/api/templates": return self._send(200, list_templates())
        if p == "/api/packs": return self._send(200, list_packs())
        m = re.fullmatch(r"/api/pack/([\w.-]+)/(template|detail)", p)
        if m:
            if m[2] == "detail":
                d = pack_detail(m[1])
                return self._send(200, d) if d else self._err(404, "no such pack")
            if not PACKFILE.match(m[1]) or not (HERE.parent / "cardpack" / "out" / m[1]).exists(): return self._err(404, "no such pack")
            return self._send(200, cp.read(HERE.parent / "cardpack" / "out" / m[1])["template.png"], "image/png")
        if p == "/api/labels/summary": return self._send(200, {**labels_summary(), "imported": corrections.summary()})
        if p == "/api/import/summary": return self._send(200, corrections.summary())
        if p == "/api/training": return self._send(200, training_status())
        if p == "/api/train/status": return self._send(200, train_status())
        m = re.fullmatch(r"/api/run/([^/]+)/curves", p)
        if m:
            try: return self._send(200, run_curves(m[1]))
            except ValueError as e: return self._err(400, str(e))
        if p == "/api/datasets": return self._send(200, datasets.overview())
        m = re.fullmatch(r"/api/card/([\w-]{1,40})/split/preview", p)
        if m:
            if not cards.exists(m[1]): return self._err(404, "no such card")
            q = parse_qs(urlparse(self.path).query)
            try:
                import trainer
                return self._send(200, trainer.split_preview(m[1], float(q.get("val", ["0.15"])[0]), float(q.get("test", ["0.15"])[0]), int(q.get("min_n", ["20"])[0])))
            except ValueError as e: return self._err(400, str(e))
        m = re.fullmatch(r"/api/card/([\w-]{1,40})/checklist", p)
        if m:
            if not cards.exists(m[1]): return self._err(404, "no such card")
            return self._send(200, datachecks.checklist(m[1]))
        m = re.fullmatch(r"/api/template/([\w-]+)/(\d+)/grid", p)
        if m:
            q = parse_qs(urlparse(self.path).query)
            try:
                return self._send(200, template_grid(m[1], m[2], **_grid_opts(lambda k: q.get(k, [None])[0])))
            except KeyError as e: return self._err(404, str(e).strip("'\""))
            except ValueError as e: return self._err(400, str(e))
        m = re.fullmatch(r"/api/template/([\w-]+)/(\d+)/(image|layout)", p)
        if m:
            f = TEMPLATES / m[1] / f"v{m[2]}"
            if not NAME.match(m[1]) or not f.exists(): return self._err(404, "no such template version")
            return self._send(200, (f / "template.png").read_bytes(), "image/png") if m[3] == "image" else self._send(200, (f / "layout.json").read_bytes())
        m = re.fullmatch(r"/api/upload/([0-9a-f]{32})/image", p)
        if m and (UPLOADS / f"{m[1]}.png").exists(): return self._send(200, (UPLOADS / f"{m[1]}.png").read_bytes(), "image/png")
        self._err(404, "not found")

    def do_POST(self):
        if self.path.startswith("/mlflow/"): return self._mlflow("POST")
        if self._guard("POST"): return
        n = int(self.headers.get("Content-Length", 0)); stream = streams_body(self.path, self.headers); body = b"" if stream else self.rfile.read(n)
        try:
            if self.path.split("?")[0] == "/api/analyze": return self._analyze(body, parse_qs(urlparse(self.path).query))
            if self.path == "/api/save": return self._save(json.loads(body))
            if self.path == "/api/train/start": return self._send(200, start_training(json.loads(body or b"{}")))
            if self.path == "/api/train/settings/check": return self._send(200, check_settings(json.loads(body or b"{}")))
            if self.path == "/api/train/stop": return self._send(200, stop_training())
            if self.path == "/api/loop/run": return self._send(200, start_loop(json.loads(body or b"{}")))
            if self.path == "/api/mlflow/open":                     # log new runs in the background, start the UI (127.0.0.1) if it is down, -> its address
                try: mlflow_sync.sync_background(); return self._send(200, mlflow_sync.start_ui())
                except RuntimeError as e: return self._err(503, str(e))
            if self.path == "/api/mlflow/sync": mlflow_sync.sync_background(); return self._send(200, {"started": True})
            if self.path == "/api/train/pause": return self._send(200, pause_training())
            if self.path == "/api/train/unpause": return self._send(200, unpause_training())
            if self.path == "/api/train/resume": return self._send(200, resume_training(json.loads(body or b"{}")))
            if self.path.split("?")[0] == "/api/cleanup": return self._cleanup(body, parse_qs(urlparse(self.path).query))
            if self.path == "/api/pack/import": return self._import_pack(body)
            if self.path == "/api/template/grid": return self._save_grid(json.loads(body))
            if self.path == "/api/arch/check":
                import htr
                return self._send(200, htr.check(json.loads(body or b"{}").get("arch", htr.DEFAULT), len(cards.meta()["classes"]), runs=10))
            if self.path == "/api/arch/describe":
                import htr
                return self._send(200, htr.summary(json.loads(body or b"{}").get("arch", htr.DEFAULT), len(cards.meta()["classes"])))
            if self.path == "/api/arch/catalog":
                import htr.catalog as K
                return self._send(200, {"layer_types": {k: {"stage": v["stage"], "required": list(v["required"]), "backends": list(v["backends"])}
                                                         for k, v in K.LAYER_TYPES.items()}, "limits": K.LIMITS, "stages": list(K.STAGES)})
            if self.path == "/api/arch/compat":
                import htr
                import htr.export.compat as compat
                return self._send(200, compat.check(json.loads(body or b"{}").get("arch", htr.DEFAULT)))
            if self.path == "/api/export/bench":
                import htr
                import htr.export.bench as B
                r = json.loads(body or b"{}")
                try:
                    report = B.bench_arch(r.get("arch", htr.DEFAULT), len(cards.meta()["classes"]), int(r.get("width", 192)),
                                           runs=int(r.get("runs", 20)))
                    return self._send(200, report)
                except ValueError as e: return self._err(400, str(e))
            if self.path == "/api/pretrain": return self._send(200, start_pretrain(json.loads(body or b"{}")))
            if self.path == "/api/external/import":
                b = json.loads(body or b"{}")
                if not b.get("accept_licence"): raise ValueError("accept the licence first")
                keep = {k: b[k] for k in ("height", "channels", "max_width", "blank", "digit_map") if k in b}
                return self._send(200, external.hf_import(str(b.get("repo", "")), str(b.get("name", "")), str(b.get("onnx_file", "")), str(b.get("charset_file", "")), str(b.get("profile", "")),
                                                          True, {"yes": True, "no": False}.get(b.get("commercial")), str(b.get("note", ""))[:300], **keep))
            m = re.fullmatch(r"/api/external/([\w-]{1,40})/(benchmark|suggest|remove)", self.path.split("?")[0])
            if m:
                card = parse_qs(urlparse(self.path).query).get("card", [""])[0]
                if m[2] == "remove": external.remove(m[1]); return self._send(200, {"removed": m[1]})
                if not cards.exists(card): raise KeyError("no such card")
                return self._send(200, external.benchmark(card, m[1]) if m[2] == "benchmark" else external.suggest(card, m[1]))
            if self.path.split("?")[0] == "/api/scans":
                q = parse_qs(urlparse(self.path).query); card = q.get("card", [scans.AUTO])[0]
                if card != scans.AUTO and not cards.NAME.match(card): raise ValueError("bad card name")
                return self._send(200, {"results": scans.add(card, body, Path(q.get("name", ["scan"])[0]).name[:120], q.get("writer", [""])[0] or None)})
            m = re.fullmatch(r"/api/card/([\w-]{1,40})/(testset/reserve|testset/score|seedexp/run)", self.path)
            if m:
                if not cards.exists(m[1]): raise KeyError("no such card")
                b = json.loads(body or b"{}")
                if m[2] == "testset/reserve": return self._send(200, cards.make_holdout(m[1], float(b.get("fraction", cards.HOLDOUT_FRACTION))))
                if m[2] == "testset/score": return self._send(200, testset.score(m[1], b.get("run") or None))
                return self._send(200, start_seedexp(m[1], b))
            m = re.fullmatch(r"/api/card/([\w-]{1,40})/datasize/curve", self.path)
            if m:
                if not cards.exists(m[1]): raise KeyError("no such card")
                b = json.loads(body or b"{}"); return self._send(200, start_curve(m[1], b.get("target", 85.0), str(b.get("pretrained", "auto"))))
            m = re.fullmatch(r"/api/card/([\w-]{1,40})/suggest", self.path)
            if m: return self._send(200, suggest.make(m[1]))
            m = re.fullmatch(r"/api/card/([\w-]{1,40})/writers", self.path)
            if m:
                if not cards.exists(m[1]): raise KeyError("no such card")
                r = json.loads(body or b"{}"); pages = list(r.get("pages") or [])
                if r.get("first") and r.get("last"): pages += cards.pages_between(m[1], str(r["first"]), str(r["last"]))
                n = cards.set_writers(m[1], str(r.get("writer", "")).strip(), sorted(set(pages)))
                return self._send(200, {"changed": n, **cards.writer_status(m[1])})
            m = re.fullmatch(r"/api/card/([\w-]{1,40})/(label|label/clear|field)", self.path)
            if m:
                r = json.loads(body or b"{}"); cell = (str(r.get("page", "")), str(r.get("field", "")), str(r.get("visit", "")))
                if m[2] == "label": return self._send(200, labeling.save(m[1], *cell, str(r.get("label", "")), str(r.get("note", "")), bool(r.get("confirm"))))
                if m[2] == "label/clear": return self._send(200, labeling.clear(m[1], *cell))
                return self._send(200, labeling.set_field(m[1], str(r.get("key", "")), str(r.get("kind", "")), r.get("range"), r.get("layout")))
            m = re.fullmatch(r"/api/card/([\w-]{1,40})/review/(set|migrate|relabel)", self.path)
            if m:
                import review
                if m[2] == "migrate": return self._send(200, review.migrate(m[1]) or {"skipped": "review.csv already exists"})
                r = json.loads(body or b"{}")
                if m[2] == "relabel":          # the reviewer types what a card-scan cell really says: the label is replaced and approved
                    import scan_review
                    try: return self._send(200, scan_review.relabel(m[1], str(r.get("page", "")), str(r.get("field", "")), str(r.get("col", "")), str(r.get("label", "")), str(r.get("reviewer", ""))))
                    except (KeyError, LookupError) as e: return self._err(404, str(e).strip("'\""))
                    except ValueError as e: return self._err(400, str(e))
                try:
                    return self._send(200, review.set_status(m[1], str(r.get("page", "")), str(r.get("field", "")), str(r.get("col", "")),
                                                              str(r.get("status", "")), str(r.get("reviewer", "")), str(r.get("reason", ""))))
                except KeyError as e: return self._err(404, str(e).strip("'\""))
                except ValueError as e: return self._err(400, str(e))
            m = re.fullmatch(r"/api/card/([\w-]{1,40})/gold/read", self.path)
            if m:          # one reader's blind answer for one gold cell (gold.py)
                import gold
                r = json.loads(body or b"{}")
                try: return self._send(200, gold.save_read(m[1], str(r.get("reader", "")), str(r.get("page", "")), str(r.get("field", "")), str(r.get("col", "")), str(r.get("text", "")), str(r.get("note", ""))))
                except (KeyError, StopIteration) as e: return self._err(404, "no such cell")
                except ValueError as e: return self._err(400, str(e))
            m = re.fullmatch(r"/api/pack/([\w.-]+)/tflite", self.path)
            if m:
                f = HERE.parent / "cardpack" / "out" / m[1]
                if not PACKFILE.match(m[1]) or not f.exists(): raise KeyError("no such pack")
                try: r = tflite_export.add_to_pack(f)
                except tflite_export.Unavailable as e: return self._err(503, str(e))
                return self._send(200, {"file": Path(r["pack"]).name, "version": r["version"], "errors": r["errors"], "tflite": r["tflite"]})
            m = re.fullmatch(r"/api/card/([\w-]{1,40})/labelstudio/(push|pull)", self.path)
            if m:
                try: return self._send(200, labelstudio.push(m[1]) if m[2] == "push" else labelstudio.pull(m[1]))
                except labelstudio.Unavailable as e: return self._err(503, str(e))
            m = re.fullmatch(r"/api/card/([\w-]{1,40})/(recut|scan/delete)", self.path)
            if m: return self._send(200, scans.recut(m[1]) if m[2] == "recut" else scans.remove(m[1], str(json.loads(body or b"{}").get("page", ""))))
            if self.path == "/api/import/corrections": return self._send(200, corrections.import_phone_zip(body))
            if self.path == "/api/import/label-studio": return self._send(200, corrections.import_label_studio(body))
            if self.path == SCANS_ROUTE:                   # a card-scan bundle (import_scans.py): the zip as the body (streamed), or multipart field `bundle`
                import import_scans
                if stream: return self._send(200, import_scans.import_stream(self.rfile, n))
                return self._send(200, import_scans.import_bundle(form_file(body, self.headers.get("Content-Type", ""), "bundle")))
        except KeyError as e:
            return self._err(404 if "no such" in str(e) else 400, str(e).strip("'\""))
        except (ValueError, OSError) as e:
            return self._err(400, str(e))
        except Exception as e:  # keep the server alive, tell the page
            return self._err(500, f"{type(e).__name__}: {e}")
        self._err(404, "not found")

    def _analyze(self, data, q=None):
        q = q or {}
        quarter = int(q.get("rotate", ["0"])[0])
        if quarter not in (0, 90, 180, 270): raise ValueError("rotate must be 0, 90, 180 or 270")
        bgr, orient = deskew.straighten(load_normalized(data), quarter, q.get("straighten", ["1"])[0] != "0")
        s = 2400 / max(bgr.shape[:2])
        if s < 1: bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        uid = uuid.uuid4().hex; UPLOADS.mkdir(exist_ok=True); purge_uploads()
        cv2.imwrite(str(UPLOADS / f"{uid}.png"), bgr)
        matches = []
        for t in list_templates():
            tb = cv2.imread(str(TEMPLATES / t["name"] / f"v{t['latest']}" / "template.png"))
            matches.append({"name": t["name"], "version": t["latest"], "score": round(match_score(bgr, tb), 3)})
        matches.sort(key=lambda m: -m["score"])
        best = matches[0]["score"] if matches else 0.0
        verdict = "known" if best >= HIGH else "similar" if best >= MID else "new"
        return self._send(200, {"upload_id": uid, "size": [bgr.shape[1], bgr.shape[0]], "matches": matches, "verdict": verdict,
                                "thresholds": {"high": HIGH, "mid": MID}, "layout": detect_layout(bgr), "orientation": orient})

    def _import_pack(self, data):
        """Install a .cardpack made elsewhere into cardpack/out. It must validate (schemas, hashes, the reader runs); an id and version already installed is refused, never overwritten."""
        import tempfile
        if not data or len(data) > 120 * 1024 * 1024: raise ValueError("send one .cardpack file (up to 120 MB)")
        with tempfile.NamedTemporaryFile(suffix=".cardpack", delete=False) as fh: fh.write(data); tmp = Path(fh.name)
        try:
            try: man = json.loads(cp.read(tmp)["manifest.json"])
            except Exception: raise ValueError("not a card pack (a zip with manifest.json, template.png, grid.json, fields.json and reader.onnx)")
            pid, ver = str(man.get("id", "")), man.get("version")
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,31}", pid) or not isinstance(ver, int) or ver < 0: raise ValueError("the pack has no usable id and version")
            errs = cp.validate(tmp)
            if errs: raise ValueError("the pack is not valid: " + "; ".join(errs[:4]))
            dest = HERE.parent / "cardpack" / "out" / f"{pid}_v{ver}.cardpack"
            if dest.exists(): raise ValueError(f"{dest.name} is already installed: change its version, or use the one that is there")
            shutil.move(str(tmp), str(dest))
        finally:
            tmp.unlink(missing_ok=True)
        self._send(200, {"file": dest.name, "id": pid, "version": ver})

    def _cleanup(self, data, q):
        """Clean-up lab: align one photo to a pack and read it with every photo clean-up option."""
        want = q.get("pack", ["auto"])[0]
        packs = cleanup.installed(); pack = None
        if q.get("card"):                                    # the playground: this card's template with the chosen model
            card = q["card"][0]
            UPLOADS.mkdir(exist_ok=True); purge_uploads()
            return self._send(200, cleanup.analyze(load_normalized(data), UPLOADS, pack=cleanup.build_pack(card, q.get("model", ["card"])[0]), packs=packs))
        if want != "auto":
            if not PACKFILE.match(want): raise ValueError("bad pack name")
            pack = next((pk for pk in packs if pk.path.name == want), None)
            if pack is None: raise KeyError("no such pack")
        UPLOADS.mkdir(exist_ok=True); purge_uploads()
        self._send(200, cleanup.analyze(load_normalized(data), UPLOADS, pack=pack, packs=packs))

    def _save_grid(self, req):
        opts = _grid_opts(req.get); r = template_grid(req["name"], req["version"], **opts)
        if r["errors"]:
            raise ValueError("grid is not valid: " + "; ".join(r["errors"]))
        d = TEMPLATES / req["name"] / f"v{int(req['version'])}"
        (d / "grid.json").write_text(json.dumps(r["grid"], indent=1))
        meta = json.loads((d / "meta.json").read_text()); meta["grid"] = {"rows": len(r["grid"]["rows"]), "cols": len(r["grid"]["col_lines_top"]) - 1, **opts}
        (d / "meta.json").write_text(json.dumps(meta))
        self._send(200, {"saved": True, "rows": len(r["grid"]["rows"]), "cols": len(r["grid"]["col_lines_top"]) - 1, "warnings": r["warnings"]})

    def _save(self, req):
        name = req.get("name", "")
        if not NAME.match(name): raise ValueError("template name: letters, digits, _ or - (max 40)")
        fields = req.get("fields")
        if not isinstance(fields, list) or not fields: raise ValueError("no fields to save")
        for f in fields:
            if not all(isinstance(f.get(k), (int, float)) for k in "xywh") or f["w"] <= 0 or f["h"] <= 0: raise ValueError("bad field box")
            if not str(f.get("name", "")).strip(): raise ValueError("every field needs a name")
        if len({f["name"] for f in fields}) != len(fields): raise ValueError("field names must be unique")
        if req.get("upload_id"):
            if not re.fullmatch(r"[0-9a-f]{32}", req["upload_id"]): raise ValueError("bad upload id")
            img = (UPLOADS / f"{req['upload_id']}.png").read_bytes()
        elif req.get("base"):
            b = req["base"]; img = (TEMPLATES / b["name"] / f"v{int(b['version'])}" / "template.png").read_bytes()
        else: raise ValueError("need upload_id or base")
        v = (versions(name) or [0])[-1] + 1
        d = TEMPLATES / name / f"v{v}"; d.mkdir(parents=True)
        (d / "template.png").write_bytes(img)
        h, w = cv2.imdecode(__import__("numpy").frombuffer(img, "uint8"), 1).shape[:2]
        layout = {"image": [w, h], "fields": fields}
        (d / "layout.json").write_text(json.dumps(layout, indent=1))
        (d / "meta.json").write_text(json.dumps({"created": time.strftime("%Y-%m-%d %H:%M"), "fields": len(fields), "image": [w, h],
                                                 "base": req.get("base")}))
        self._send(200, {"name": name, "version": v})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8770); a = ap.parse_args()
    TEMPLATES.mkdir(exist_ok=True); UPLOADS.mkdir(exist_ok=True)
    print(f"Card Studio on http://127.0.0.1:{a.port} (local only); removed {purge_uploads()} old upload(s)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
