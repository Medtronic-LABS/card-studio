"""Fetch card-scan training datasets from the object store they are exported to (spice_next_ai, leapwell#36). Read-only.

This is the one place Studio talks to a network. It is off unless CARDSTUDIO_DATASET_URL is set, it only lists and downloads (the
module makes no write call), and what it downloads are bundles of patient card photos: they go to work/datasets/ (gitignored, refused by
tools/leakcheck.py), are imported by import_scans.py, and the zip is deleted afterwards. Do not point it at a bucket before the data
owner has approved the use.

Settings (environment only, never a file in the repo):
    CARDSTUDIO_DATASET_URL        s3://<bucket>/<prefix>    the prefix the exporter writes under (its `card_scan_storage_prefix`)
    CARDSTUDIO_DATASET_ENDPOINT   the S3 endpoint: https://storage.googleapis.com for GCS (S3-compatible API), a MinIO address for local
                                  tests, unset for AWS. https is required unless the host is this machine.
    CARDSTUDIO_DATASET_REGION     default us-east-1
    CARDSTUDIO_DATASET_ACCESS_KEY / CARDSTUDIO_DATASET_SECRET_KEY
                                  optional: without them boto3's own chain is used (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY, a profile,
                                  an attached identity). Use a read-only key scoped to the datasets/ prefix.
    CARDSTUDIO_DATASET_REQUIRE_MANIFEST=1   refuse a month that has no manifest (see below)
Needs boto3, which is not in requirements.txt: install it only on the machine that runs the loop.

Layout read, under <prefix>/datasets/<pack id>/ :
    <yyyy-mm>-part-<nnn>.zip   a bundle (import_scans.py's format)
    <yyyy-mm>.json             optional manifest, written after the month's parts: {"parts": [{"name", "bytes", "sha256"}]}.
                               When a month has one, only the parts it lists are taken and each must match its size and sha256;
                               a part it does not list is stale (a rerun produced fewer parts) and is ignored.
    purged.json                optional: {"scan_ids": [...]}, scans removed upstream (retention, a request). retrain_loop.py deletes
                               their cells here.

The ledger (studio/datasets/bucket_ledger.json, gitignored) records each imported part by name with its size, ETag and sha256, so a
part is fetched again only when it changes (the monthly export overwrites the same key on a rerun). It holds no bucket name and no key.
"""
import hashlib, json, os, re, shutil, time
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
DOWNLOADS = HERE.parent / "work" / "datasets"
LEDGER = HERE / "datasets" / "bucket_ledger.json"
PART = re.compile(r"^(\d{4}-\d{2})-part-(\d{3})\.zip$")
MANIFEST = re.compile(r"^(\d{4}-\d{2})\.json$")
PURGED = "purged.json"
PACK = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
SCAN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,63}$")
LOOPBACK = ("127.0.0.1", "localhost", "::1")
MAX_SMALL = 4 * 1024 ** 2          # bytes of a manifest or purged.json
CHUNK = 1024 ** 2


class NotConfigured(ValueError):
    """CARDSTUDIO_DATASET_URL is not set: the sync is off."""


class SyncError(ValueError):
    """The store answered something this module will not act on. Messages never carry the bucket name, a key or a credential."""


def config(env=None):
    """The settings above as {bucket, prefix, endpoint, region, access_key, secret_key, require_manifest}. Raises NotConfigured / SyncError."""
    env = os.environ if env is None else env
    url = (env.get("CARDSTUDIO_DATASET_URL") or "").strip()
    if not url: raise NotConfigured("CARDSTUDIO_DATASET_URL is not set: the dataset sync is off")
    u = urlparse(url)
    if u.scheme != "s3" or not u.netloc: raise SyncError("CARDSTUDIO_DATASET_URL must be s3://<bucket>/<prefix>")
    endpoint = (env.get("CARDSTUDIO_DATASET_ENDPOINT") or "").strip() or None
    if endpoint:
        e = urlparse(endpoint)
        if e.scheme not in ("http", "https") or not e.hostname: raise SyncError("CARDSTUDIO_DATASET_ENDPOINT must be an http(s) address")
        if e.scheme != "https" and e.hostname not in LOOPBACK: raise SyncError("CARDSTUDIO_DATASET_ENDPOINT must be https unless it is on this machine")
    a, s = (env.get("CARDSTUDIO_DATASET_ACCESS_KEY") or "").strip(), (env.get("CARDSTUDIO_DATASET_SECRET_KEY") or "").strip()
    if bool(a) != bool(s): raise SyncError("set CARDSTUDIO_DATASET_ACCESS_KEY and CARDSTUDIO_DATASET_SECRET_KEY together, or neither")
    return {"bucket": u.netloc, "prefix": u.path.strip("/"), "endpoint": endpoint, "region": (env.get("CARDSTUDIO_DATASET_REGION") or "us-east-1").strip(),
            "access_key": a or None, "secret_key": s or None, "require_manifest": (env.get("CARDSTUDIO_DATASET_REQUIRE_MANIFEST") or "") == "1"}


def client(cfg):
    """A boto3 S3 client for the settings. Raises SyncError when boto3 is not installed."""
    try:
        import boto3
        from botocore.config import Config
    except ImportError:
        raise SyncError("boto3 is not installed: pip install boto3 on the machine that runs the dataset sync")
    kw = {"region_name": cfg["region"], "config": Config(signature_version="s3v4", connect_timeout=10, read_timeout=60, retries={"max_attempts": 3})}
    if cfg["endpoint"]: kw["endpoint_url"] = cfg["endpoint"]
    if cfg["access_key"]: kw.update(aws_access_key_id=cfg["access_key"], aws_secret_access_key=cfg["secret_key"])
    return boto3.client("s3", **kw)


def _base(cfg, pack):
    if not PACK.match(pack): raise SyncError("bad pack id")
    return "/".join(x for x in (cfg["prefix"], "datasets", pack) if x) + "/"


def _small(cl, cfg, key):
    """A small JSON object's parsed content. Raises SyncError when it is too large or not JSON."""
    r = cl.get_object(Bucket=cfg["bucket"], Key=key)
    if int(r.get("ContentLength") or 0) > MAX_SMALL: raise SyncError("a manifest or purge list in the store is too large")
    try: return json.loads(r["Body"].read(MAX_SMALL + 1).decode("utf-8"))
    except (ValueError, UnicodeDecodeError): raise SyncError("a manifest or purge list in the store is not JSON")


def listing(cl, cfg, pack):
    """What the store holds for a pack: {"parts": [{name, key, month, bytes, etag, manifest: None | {bytes, sha256}}], "stale": [names],
    "no_manifest": [months], "purged": [scan ids]}. Parts are sorted by name. A month with a manifest lists only the manifest's parts."""
    base = _base(cfg, pack); objs = {}; token = None
    while True:
        kw = {"Bucket": cfg["bucket"], "Prefix": base, **({"ContinuationToken": token} if token else {})}
        r = cl.list_objects_v2(**kw)
        for o in r.get("Contents") or []:
            name = o["Key"][len(base):]
            if "/" not in name: objs[name] = o
        if not r.get("IsTruncated"): break
        token = r.get("NextContinuationToken")
    manifests = {}
    for name in objs:
        m = MANIFEST.match(name)
        if not m: continue
        doc = _small(cl, cfg, base + name); parts = doc.get("parts") if isinstance(doc, dict) else None
        if not isinstance(parts, list) or not all(isinstance(p, dict) and PART.match(str(p.get("name", ""))) and isinstance(p.get("bytes"), int)
                                                  and re.fullmatch(r"[0-9a-f]{64}", str(p.get("sha256", ""))) for p in parts):
            raise SyncError(f"the manifest of {m[1]} is not in the expected shape")
        manifests[m[1]] = {p["name"]: {"bytes": p["bytes"], "sha256": p["sha256"]} for p in parts}
    out, stale, bare = [], [], set()
    for name in sorted(objs):
        m = PART.match(name)
        if not m: continue
        month = m[1]; man = manifests.get(month)
        if man is not None and name not in man: stale.append(name); continue
        if man is None: bare.add(month)
        out.append({"name": name, "key": base + name, "month": month, "bytes": int(objs[name]["Size"]), "etag": str(objs[name].get("ETag", "")).strip('"'),
                    "manifest": man[name] if man is not None else None})
    purged = []
    if PURGED in objs:
        doc = _small(cl, cfg, base + PURGED); ids = doc.get("scan_ids") if isinstance(doc, dict) else doc
        if not isinstance(ids, list) or not all(isinstance(i, str) and SCAN_ID.match(i) for i in ids): raise SyncError("purged.json is not a list of scan ids")
        purged = sorted(set(ids))
    return {"parts": out, "stale": stale, "no_manifest": sorted(bare), "purged": purged}


def read_ledger():
    try: return json.loads(LEDGER.read_text())
    except (OSError, ValueError): return {"parts": {}, "purged": {}}


def write_ledger(led):
    LEDGER.parent.mkdir(parents=True, exist_ok=True); tmp = LEDGER.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(led, indent=1)); tmp.replace(LEDGER)


def pending(parts, pack, ledger=None):
    """The listed parts not imported yet in this state: new, or changed in size or ETag since they were."""
    done = (read_ledger() if ledger is None else ledger)["parts"]
    return [p for p in parts if (done.get(f"{pack}/{p['name']}") or {}).get("etag") != p["etag"] or done[f"{pack}/{p['name']}"].get("bytes") != p["bytes"]]


def fetch(cl, cfg, part, dest=None, max_bytes=None):
    """Download one part to dest/<name> through a .part file. Checks its size against max_bytes (import_scans.MAX_BUNDLE), free disk space
    and, when the month has a manifest, the manifest's size and sha256. -> (path, sha256). Raises SyncError; nothing is left behind then."""
    if max_bytes is None:
        import import_scans
        max_bytes = import_scans.MAX_BUNDLE
    dest = DOWNLOADS if dest is None else Path(dest); dest.mkdir(parents=True, exist_ok=True)
    if part["bytes"] > max_bytes: raise SyncError(f"{part['name']} is larger than the importer takes ({max_bytes} bytes)")
    if part["manifest"] and part["manifest"]["bytes"] != part["bytes"]: raise SyncError(f"{part['name']} does not have the size its manifest says")
    if shutil.disk_usage(dest).free < 2 * part["bytes"] + 512 * 1024 ** 2: raise SyncError(f"not enough free disk space for {part['name']}")
    tmp = dest / (part["name"] + ".part"); out = dest / part["name"]; h = hashlib.sha256(); n = 0
    try:
        body = cl.get_object(Bucket=cfg["bucket"], Key=part["key"])["Body"]
        with open(tmp, "wb") as fh:
            while True:
                chunk = body.read(CHUNK)
                if not chunk: break
                n += len(chunk)
                if n > part["bytes"]: raise SyncError(f"{part['name']} is larger than the store listed")
                h.update(chunk); fh.write(chunk)
        if n != part["bytes"]: raise SyncError(f"{part['name']} ended early")
        if part["manifest"] and part["manifest"]["sha256"] != h.hexdigest(): raise SyncError(f"{part['name']} does not match its manifest's sha256")
        tmp.replace(out)
    except BaseException:
        tmp.unlink(missing_ok=True); raise
    return out, h.hexdigest()


def mark_imported(pack, part, sha256, report):
    """Record an imported part in the ledger (name, size, ETag, sha256, when, the import's counts)."""
    led = read_ledger()
    led["parts"][f"{pack}/{part['name']}"] = {"bytes": part["bytes"], "etag": part["etag"], "sha256": sha256, "manifest": part["manifest"] is not None,
                                              "imported": time.strftime("%Y-%m-%d %H:%M"),
                                              "report": {k: report.get(k) for k in ("scans", "matched", "cells_written", "queued_first", "kept_reviewed", "skipped")}}
    write_ledger(led)


def status(pack=None):
    """For the loop's status: whether the sync is configured (never the bucket or a key) and what the ledger holds."""
    try: cfg = config(); state = {"configured": True, "endpoint_host": urlparse(cfg["endpoint"]).hostname if cfg["endpoint"] else "aws", "require_manifest": cfg["require_manifest"]}
    except NotConfigured: state = {"configured": False}
    except SyncError as e: state = {"configured": False, "problem": str(e)}
    led = read_ledger(); parts = {k: v for k, v in led["parts"].items() if pack is None or k.startswith(pack + "/")}
    return {**state, "imported_parts": len(parts), "last_import": max((v["imported"] for v in parts.values()), default=None),
            "purged_scans": sum(len(v) for k, v in led.get("purged", {}).items() if pack is None or k == pack)}
