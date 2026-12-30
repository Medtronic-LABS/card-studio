"""Make the pack the phone app takes from the pack a training run wrote, and refuse to write one the app would mishandle.

    python app_pack.py SRC.cardpack DST.cardpack --version N --name "..." [--manual FIELD,FIELD...] [--manual-kinds number,date,bp]

Three steps, in this order:
  1. the fields get the names the app's reader asks for (rekey_anc_brac_to_anc.py);
  2. the fields named with --manual (by their app name), and every field of a kind named with --manual-kinds, are set to manual entry:
     the app does not read a field of kind "text", so the cell stays empty for the health worker to fill in. This is how a field whose
     reads are not yet shown to be safe is kept off the form without changing the app. Their held-out numbers leave the manifest, since
     they no longer say anything about what the pack does;
  3. the held-out numbers in the manifest become the app-exact ones when --reads is given (a run's app_reads.json, written by
     studio/appscore.py: each held-out cell read the way the app reads it). Held-out numbers of fields the app does not read are
     dropped either way;
  4. the result is checked against the app contract (app_contract.py). A pack with findings is not written.

A manual field keeps its place in the grid and its key, so the same reader can read it again in a later pack: make that pack without
naming the field. Nothing about the reader's weights changes.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app_contract
import rekey_anc_brac_to_anc as rk

MANUAL_REASON = "manual entry: this pack leaves the field for the health worker (not read)"
DROP = ("decode", "grammar_confidence", "date", "bp", "valid_values")


def set_manual(members, keys):
    """members with the fields `keys` turned into fields the app does not read. ValueError for a key the pack does not have."""
    man = json.loads(members["manifest.json"]); fld = json.loads(members["fields.json"]); have = {f["key"] for f in fld["fields"]}
    if missing := sorted(set(keys) - have): raise ValueError(f"no such field(s): {', '.join(missing)}")
    for f in fld["fields"]:
        if f["key"] not in keys or f["kind"] == "text": continue
        for k in DROP: f.pop(k, None)
        f.update(kind="text", range=None, allowed_idx=list(range(len(fld["classes"]))), status="needs-review", status_reason=MANUAL_REASON)
    pf = ((man.get("metrics") or {}).get("heldout") or {}).get("per_field")
    if pf:
        for k in keys: pf.pop(k, None)
    out = dict(members); out["fields.json"] = json.dumps(fld, indent=1, ensure_ascii=False).encode()
    man["files"]["fields.json"] = hashlib.sha256(out["fields.json"]).hexdigest()
    out["manifest.json"] = json.dumps(man, indent=1, ensure_ascii=False).encode()
    return out


def wilson(k, n, z=1.96):
    if n == 0: return [0.0, 1.0]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def set_evidence(members, reads=None):
    """members whose held-out numbers cover only the fields the app reads; with `reads` (appscore.py rows, fields named as the app or as
    the training run names them) they are replaced by the app-exact counts: labeled cells, and how many the app would read exactly right."""
    man = json.loads(members["manifest.json"]); fld = json.loads(members["fields.json"])
    ho = (man.get("metrics") or {}).get("heldout")
    if not ho: return members
    readable = {f["key"] for f in fld["fields"] if f["kind"] != "text"}
    if reads is not None:
        tally = {}
        for r in reads:
            if r["label"] == "": continue
            k = rk.REN.get(r["row"], r["row"]); t = tally.setdefault(k, [0, 0]); t[0] += 1; t[1] += bool(r["exact"])
        ho["per_field"] = {k: {"n": n, "correct": c, "ci95": wilson(c, n)} for k, (n, c) in sorted(tally.items())}
        ho["method"] = ("pooled 5-fold CV by page; every labeled cell read once, by a model that never saw its page, the way the phone app reads it "
                        "(line erasure, ink gate, the app's decoding: studio/appscore.py). Labels are team-reviewed or model-made, not verified by a reader of the script")
    ho["per_field"] = {k: v for k, v in ho["per_field"].items() if k in readable}
    out = dict(members); out["manifest.json"] = json.dumps(man, indent=1, ensure_ascii=False).encode()
    return out


def build(src, dst, version, name, manual=(), manual_kinds=(), reads=None):
    """-> (findings, manual field names). The pack is written to dst only when there are no findings."""
    with zipfile.ZipFile(src) as z: members = {n: z.read(n) for n in z.namelist()}
    members = rk.rekey_members(members, version, name)
    fld = json.loads(members["fields.json"])
    keys = sorted(set(manual) | {f["key"] for f in fld["fields"] if f["kind"] in manual_kinds})
    if keys: members = set_manual(members, keys)
    members = set_evidence(members, reads)
    dst = Path(dst); fd, tmp = tempfile.mkstemp(suffix=".cardpack", dir=dst.parent); os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as out:
            for n in rk.MEMBERS: out.writestr(n, members[n])
        import cardpack as cp
        found = cp.validate(tmp, app_compat=True)
        if not found: os.replace(tmp, dst)
        return found, keys
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--version", type=int, required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--manual", default="", help="app field names to leave for manual entry, comma-separated")
    ap.add_argument("--manual-kinds", default="", help="field kinds to leave for manual entry, comma-separated (number, date, bp, mark)")
    ap.add_argument("--reads", default=None, help="a run's app_reads.json (studio/appscore.py): the manifest's held-out numbers become the app-exact ones")
    a = ap.parse_args()
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()]
    try:
        reads = json.loads(Path(a.reads).read_text()) if a.reads else None
        found, keys = build(a.src, a.dst, a.version, a.name, split(a.manual), split(a.manual_kinds), reads)
    except (ValueError, OSError, zipfile.BadZipFile) as e: sys.exit(str(e))
    if found:
        print(f"{a.dst}: NOT WRITTEN, the app would mishandle it:")
        for x in found: print("  -", x)
        sys.exit(1)
    print(f"wrote {a.dst}: id anc v{a.version}, fits the app" + (f"; manual entry: {', '.join(keys)}" if keys else ""))
