"""Should a candidate run replace the shipped one? The gate the plan calls for: a paired bootstrap CI of the improvement that
excludes zero (or a CER improvement of at least 15% relative, for a candidate too different from the shipped one to pair cleanly),
no document type the shipped model handles regressing, and - when a device benchmark exists - the mobile targets (pack size,
peak memory, P50 latency) actually met. Never auto-promotes on accuracy alone when a device record says the pack will not fit; a
reviewer can still force it (`override`) with their name on the decision.

Pure Python; works on `htr.eval.compare`'s output, not on any particular run-storage format.

Card readers (Studio runs) have their own gate, `decide_cells`, because their rows are card cells, not lines:

    python promote.py compare CANDIDATE_RUN BASELINE_RUN     compare two runs' cross-validation reads cell by cell; writes
                                                             runs/CANDIDATE_RUN/promotion.json and promotion.md
    python promote.py approve CANDIDATE_RUN --by INITIALS [--override "why"]
                                                             a person signs the decision. Refused when the gate did not pass,
                                                             unless --override gives the reason. Nothing is published or uploaded.

How to make the two runs comparable: both are cross-validation runs of the same card that start from the SAME base weights
(the pretrained reader, not the shipped pack: the shipped reader has already seen the older labels), the baseline on the labels
before the new data and the candidate on old plus new. `compare` refuses runs whose starting weights differ."""
MOBILE_TARGETS = {"size_bytes": (5_000_000, 15_000_000), "peak_rss_mb": (0, 100), "p50_ms": (0, 300)}
REGRESSION_P = 0.05                 # a document type's shipped-only-right count beating the candidate's at p < this is a regression, not noise
MIN_RELATIVE_CER_IMPROVEMENT_PCT = 15.0


def _regressions(by_document_type):
    return [d["document_type"] for d in by_document_type if d["only_a"] > d["only_b"] and d["p"] < REGRESSION_P]


def _mobile_problems(device_bench):
    problems = []
    for key, (lo, hi) in MOBILE_TARGETS.items():
        v = device_bench.get(key)
        if v is None: continue
        if not (lo <= v <= hi): problems.append(f"{key} {v:g} is outside the target {lo:g}-{hi:g}")
    return problems


def decide(comparison, candidate_agg, shipped_agg, device_bench=None, min_relative_improvement_pct=MIN_RELATIVE_CER_IMPROVEMENT_PCT):
    """comparison: `htr.eval.compare.paired(candidate_rows, shipped_rows)` (so `diff`/`ci_bootstrap` are candidate minus shipped).
    candidate_agg/shipped_agg: `htr.eval.compare.aggregate(...)` of each run's own rows (for the CER-improvement fallback and the
    record). device_bench: {size_bytes, peak_rss_mb, p50_ms} from a real device benchmark, or None when there isn't one yet (mobile
    targets are then skipped, not assumed met). -> {promoted, promoted_by, reasons, accuracy_ok, no_regression, mobile_ok,
    relative_cer_improvement_pct}."""
    reasons = []
    ci_lo, ci_hi = comparison["ci_bootstrap"]
    excludes_zero_improving = ci_lo > 0
    shipped_cer = shipped_agg["cer_grapheme"]
    relative_improvement = ((shipped_cer - candidate_agg["cer_grapheme"]) / shipped_cer * 100) if shipped_cer else 0.0
    accuracy_ok = excludes_zero_improving or relative_improvement >= min_relative_improvement_pct
    if not accuracy_ok:
        reasons.append(f"improvement not significant: 95% CI on the exact-match difference is [{ci_lo:.4f}, {ci_hi:.4f}] (does not exclude 0) "
                        f"and grapheme CER only improved {relative_improvement:.1f}% (need {min_relative_improvement_pct:.0f}%)")
    regressed = _regressions(comparison["by_document_type"])
    if regressed: reasons.append(f"regresses (at p < {REGRESSION_P}) on: {', '.join(regressed)}")
    mobile_ok = True
    if device_bench is not None:
        problems = _mobile_problems(device_bench)
        mobile_ok = not problems
        reasons.extend(problems)
    promoted = accuracy_ok and not regressed and mobile_ok
    return {"promoted": promoted, "promoted_by": "auto" if promoted else None, "reasons": reasons, "accuracy_ok": accuracy_ok,
            "no_regression": not regressed, "mobile_ok": mobile_ok, "relative_cer_improvement_pct": relative_improvement,
            "device_bench_checked": device_bench is not None}


def override(decision, reviewer):
    """A reviewer promotes (or keeps un-promoted) a candidate despite what `decide` found, with their name on the record. ->
    decision with `promoted` forced True, `promoted_by: "human"`, `overridden_by: reviewer`, and the original reasons kept."""
    if not reviewer: raise ValueError("a manual override needs the reviewer's name")
    return {**decision, "promoted": True, "promoted_by": "human", "overridden_by": reviewer}


# ---------------------------------------------------------------- card cells: candidate run against a baseline run
HARD_KINDS = ("number", "date", "bp")      # the fields a better reader must improve; tick fields are near 100% and would drown the signal
MIN_DISCORDANT = 10                         # fewer cells than this read differently by the two runs: too little evidence either way
ALPHA = 0.05
WATCH_MARGIN = 0.02                         # a field or slice down by more than 2 points, but not significantly, is listed for the approver to look at


def _key(r):
    return (r["page"], r["row"], r["col"])


def mcnemar_greater(gain, loss):
    """One-sided exact test: the chance of at least `gain` wins out of gain + loss discordant cells if the two readers were equally good."""
    import math
    n = gain + loss
    if n == 0: return 1.0
    return min(1.0, sum(math.comb(n, i) for i in range(gain, n + 1)) / 2 ** n)


def _cluster_ci(pairs, clusters, boot, seed):
    """95% bootstrap interval of mean(candidate right - baseline right) over `pairs` [(key, cand_ok, base_ok)], resampling whole clusters
    (a writer's or a page's cells together). -> (difference, low, high)."""
    import random
    if not pairs: return 0.0, 0.0, 0.0
    by = {}
    for key, c, b in pairs: by.setdefault(clusters.get(key[0], key[0]), []).append(int(c) - int(b))
    groups = list(by.values()); diff = sum(sum(g) for g in groups) / len(pairs)
    rng = random.Random(seed); vals = []
    for _ in range(boot):
        pick = [groups[rng.randrange(len(groups))] for _ in groups]
        n = sum(len(g) for g in pick)
        vals.append(sum(sum(g) for g in pick) / n if n else 0.0)
    vals.sort()
    return diff, vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]


SIGNFLIPS = 20000


def page_signflip(pairs, clusters=None, flips=SIGNFLIPS, seed=0):
    """One-sided test that the candidate is better, with the page (or the writer, when `clusters` maps pages to writers) as the unit.
    A card's cells are not independent: one page's handwriting makes many of its cells easy or hard together, so counting cells as if each
    were a separate trial overstates the evidence. Here each page contributes one number, its candidate-right count minus its baseline-
    right count. If the two readers were equally good, each page's number would be as likely negative as positive, so the pages' signs are
    flipped at random and the share of flips whose total is at least the observed total is the p-value. -> p in (0, 1]."""
    import random
    by = {}
    for key, c, b in pairs: by[(clusters or {}).get(key[0], key[0])] = by.get((clusters or {}).get(key[0], key[0]), 0) + int(c) - int(b)
    d = [v for v in by.values() if v]; obs = sum(d)
    if not d: return 1.0
    if len(d) <= 14:          # few pages differ: every sign pattern, exactly
        n = 1 << len(d); hits = sum(sum(v if (m >> i) & 1 else -v for i, v in enumerate(d)) >= obs for m in range(n))
        return hits / n
    rng = random.Random(seed); hits = sum(sum(v if rng.random() < 0.5 else -v for v in d) >= obs for _ in range(flips))
    return (hits + 1) / (flips + 1)


def gate_version():
    """Which rule decides: 1 (default) the cell-level exact test, 2 (CARDSTUDIO_GATE=2) the page-level test."""
    import os
    return 2 if os.environ.get("CARDSTUDIO_GATE") == "2" else 1


def decide_cells(candidate, baseline, kinds, clusters=None, slices=None, boot=2000, seed=0,
                 min_discordant=MIN_DISCORDANT, alpha=ALPHA, margin=WATCH_MARGIN, gate=None):
    """Should the candidate reader replace the baseline? Both are lists of cross-validation reads {page, row, col, label, pred}; only cells
    both runs read, with the same label, are compared. kinds: {field: kind}. clusters: {page: writer} (a page is its own cluster when
    missing). slices: {name: set of pages} to check for a regression on their own (a test set, a forgetting slice).
    Passes when (1) on the HARD_KINDS fields the candidate wins significantly: a one-sided exact McNemar test at `alpha` on at least
    `min_discordant` discordant cells; and (2) nothing got significantly worse: no field and no slice where the baseline wins by the
    same one-sided test at `alpha`. A field or slice that is down by more than `margin` without that being significant does not block (at a
    few dozen cells per field one lost cell would): it is listed under `watch`, for the person who approves.
    -> {promoted, promoted_by, reasons, accuracy_ok, no_regression, watch, paired_cells, hard: {cells, gain, loss, p, diff, ci}, fields: [...], slices: [...]}.
    Each field / slice: {name, cells, gain, loss, diff, ci (bootstrap over whole clusters), p_worse, worse, watch}.
    gate 2 (CARDSTUDIO_GATE=2, or gate=2) decides both questions with the page-level test instead (page_signflip): cells on one page are
    read well or badly together, and the cell-level test counts them as separate evidence. Both p-values are always in the record
    (`p` and `p_page`, `p_worse` and `p_page_worse`); `gate` says which one decided."""
    gate = gate_version() if gate is None else gate
    clusters = clusters or {}; base = {_key(r): r for r in baseline}
    pairs = [(_key(r), r["pred"] == r["label"], base[_key(r)]["pred"] == base[_key(r)]["label"]) for r in candidate
             if _key(r) in base and base[_key(r)]["label"] == r["label"]]
    reasons = []
    hard = [p for p in pairs if kinds.get(p[0][1]) in HARD_KINDS]
    gain = sum(c and not b for _, c, b in hard); loss = sum(b and not c for _, c, b in hard); pval = mcnemar_greater(gain, loss)
    ppage = page_signflip(hard, clusters, seed=seed); used = ppage if gate == 2 else pval
    diff, lo, hi = _cluster_ci(hard, clusters, boot, seed)
    accuracy_ok = gain + loss >= min_discordant and used < alpha
    if gain + loss < min_discordant:
        reasons.append(f"too little evidence: the two runs read only {gain + loss} number, date or BP cell(s) differently (need {min_discordant})")
    elif not accuracy_ok:
        reasons.append(f"improvement not significant: {gain} cell(s) only the candidate reads right against {loss} only the baseline does (one-sided p = {used:.3f}"
                       f"{' by page' if gate == 2 else ''}, need < {alpha})")

    def part(name, sub):
        d, l, h = _cluster_ci(sub, clusters, boot, seed)
        g = sum(c and not b for _, c, b in sub); ls = sum(b and not c for _, c, b in sub)
        pw = mcnemar_greater(ls, g) if ls > g else 1.0
        ppw = page_signflip([(k, b, c) for k, c, b in sub], clusters, seed=seed) if ls > g else 1.0          # the same test with the readers swapped
        worse = (ppw if gate == 2 else pw) < alpha
        return {"name": name, "cells": len(sub), "gain": g, "loss": ls, "diff": round(d, 4), "ci": [round(l, 4), round(h, 4)], "p_worse": round(pw, 5),
                "p_page_worse": round(ppw, 5), "worse": worse, "watch": not worse and ls > g and d < -margin}

    fields = [part(f, [p for p in pairs if p[0][1] == f]) for f in sorted({p[0][1] for p in pairs})]
    sl = [part(n, [p for p in pairs if p[0][0] in pages]) for n, pages in sorted((slices or {}).items())]
    worse = [x["name"] for x in fields if x["worse"]] + [f"slice {x['name']}" for x in sl if x["worse"]]
    if worse: reasons.append(f"significantly worse (one-sided p < {alpha}) on: {', '.join(worse)}")
    watch = [x["name"] for x in fields if x["watch"]] + [f"slice {x['name']}" for x in sl if x["watch"]]
    promoted = accuracy_ok and not worse
    return {"promoted": promoted, "promoted_by": "auto" if promoted else None, "reasons": reasons, "accuracy_ok": accuracy_ok, "no_regression": not worse, "watch": watch,
            "gate": gate, "paired_cells": len(pairs),
            "hard": {"cells": len(hard), "gain": gain, "loss": loss, "p": round(pval, 5), "p_page": round(ppage, 5), "diff": round(diff, 4), "ci": [round(lo, 4), round(hi, 4)]},
            "fields": fields, "slices": sl}


def decide_app(candidate, baseline, kinds, clusters=None, form=None):
    """Two readers as the phone runs them: appscore.py rows of the same cells (each carries exact, wrong_fill, silent_wrong). The page-level
    gate on number, date and BP cells, the same test on number cells alone, and the rule that the candidate must not put more wrong
    values into the form unannounced than the baseline does. form: the field keys the visit form takes (None: all).
    -> decide_cells' record plus numbers: {cells, gain, loss, p_page} and silent: {cells, candidate, baseline, ok}; `promoted` needs all three."""
    rec = decide_cells(candidate, baseline, kinds, clusters=clusters, gate=2)
    base = {_key(r): r for r in baseline}
    both = [(r, base[_key(r)]) for r in candidate if _key(r) in base and base[_key(r)]["label"] == r["label"] and r["label"] != ""]
    nums = [(_key(c), c["pred"] == c["label"], b["pred"] == b["label"]) for c, b in both if kinds.get(c["row"]) == "number"]
    g = sum(c and not b for _, c, b in nums); ls = sum(b and not c for _, c, b in nums); pn = page_signflip(nums, clusters)
    taken = [(c, b) for c, b in both if form is None or c["row"] in form]
    sc, sb = sum(bool(c["silent_wrong"]) for c, _ in taken), sum(bool(b["silent_wrong"]) for _, b in taken)
    rec["numbers"] = {"cells": len(nums), "gain": g, "loss": ls, "p_page": round(pn, 5), "ok": g + ls >= MIN_DISCORDANT and pn < ALPHA}
    rec["silent"] = {"cells": len(taken), "candidate": sc, "baseline": sb, "ok": sc <= sb}
    if not rec["numbers"]["ok"]: rec["reasons"].append(f"number cells: {g} only the candidate reads right against {ls} only the baseline does (one-sided p = {pn:.3f} by page, need < {ALPHA})")
    if not rec["silent"]["ok"]: rec["reasons"].append(f"more wrong values reach the form unannounced: {sc} against the baseline's {sb} on the same {len(taken)} cells")
    rec["promoted"] = bool(rec["promoted"] and rec["numbers"]["ok"] and rec["silent"]["ok"]); rec["promoted_by"] = "auto" if rec["promoted"] else None
    return rec


def _run(name):
    """(run dir, results.json, cv_predictions.json) of a finished Studio run. ValueError when it is not one."""
    import json
    from pathlib import Path
    d = Path(__file__).resolve().parent / "runs" / name
    try: return d, json.loads((d / "results.json").read_text()), json.loads((d / "cv_predictions.json").read_text())
    except (OSError, ValueError): raise ValueError(f"{name} is not a finished run with cross-validation reads")


def start_weights(run_dir, results):
    """What a run started from, as something two runs can be compared on: the starting weights' hash from results.json, else (for a
    cross-validation-only run written before the hash was recorded there) the weights' name and the network's hash from trainer_args.json.
    None when neither is known."""
    import json
    sha = (results.get("pretrained") or {}).get("sha256")
    if sha: return f"sha256:{sha}"
    try: a = json.loads((run_dir / "trainer_args.json").read_text())
    except (OSError, ValueError): return None
    name = (a.get("args") or {}).get("pretrained"); arch = (a.get("settings") or {}).get("arch_hash")
    return f"name:{name}|arch:{arch}" if name and arch else None


def compare(candidate_run, baseline_run):
    """Run the cell gate on two Studio runs and write runs/<candidate>/promotion.json and promotion.md. -> the decision record."""
    import json, time
    import cards
    cd, cres, cpred = _run(candidate_run); bd, bres, bpred = _run(baseline_run)
    card = cres.get("card")
    if not card or card != bres.get("card"): raise ValueError("the two runs are not of the same card")
    cw, bw = start_weights(cd, cres), start_weights(bd, bres)
    if cw is None or bw is None: raise ValueError("cannot tell which weights one of the runs started from (no hash in results.json and no trainer_args.json): it cannot be compared")
    if cw != bw: raise ValueError("the two runs start from different weights or networks, so their reads cannot be paired: train both from the same base weights")
    kinds = {f["key"]: f["kind"] for f in json.loads(cards.base_members(card)["fields.json"])["fields"]}
    pages = sorted({r["page"] for r in cpred} | {r["page"] for r in bpred})
    units, unit, _ = cards.split_units(card, pages)
    slices = {s["name"]: set(s["pages"]) for s in cards.holdout_sets(card)}
    dec = decide_cells(cpred, bpred, kinds, clusters=units if unit == "writer" else None, slices=slices)
    rec = {**dec, "card": card, "candidate": candidate_run, "baseline": baseline_run, "cluster": unit, "compared": time.strftime("%Y-%m-%d %H:%M"),
           "candidate_cells": len(cpred), "baseline_cells": len(bpred), "approved_by": None}
    (cd / "promotion.json").write_text(json.dumps(rec, indent=1)); (cd / "promotion.md").write_text(report(rec))
    return rec


def report(rec):
    """The decision as a short Markdown report (no labels, no cell contents)."""
    h = rec["hard"]; pc = lambda v: f"{100 * v:+.1f}"
    out = [f"# Promotion check: {rec['candidate']} against {rec['baseline']}", "",
           f"**{'PASS' if rec['promoted'] else 'NOT PASSED'}** · card `{rec['card']}` · {rec['paired_cells']} cells read by both runs · resampled by {rec['cluster']}", ""]
    out += [f"- {r}" for r in rec["reasons"]] or ["- The candidate is significantly better on number, date and BP cells, and no field or slice is significantly worse."]
    if rec.get("watch"): out.append(f"- Look at before approving (down by more than {WATCH_MARGIN * 100:.0f} points, not significant): {', '.join(rec['watch'])}")
    out += ["", f"Number, date and BP cells: {h['cells']} compared, {h['gain']} only the candidate reads right, {h['loss']} only the baseline does "
                f"(one-sided p = {h['p']}); difference {pc(h['diff'])} points (95% {pc(h['ci'][0])} to {pc(h['ci'][1])}).", "",
            "| field or slice | cells | candidate only | baseline only | difference (points) | 95% low | verdict |", "|---|---:|---:|---:|---:|---:|---|"]
    for x in rec["fields"] + [dict(s, name=f"slice: {s['name']}") for s in rec["slices"]]:
        out.append(f"| {x['name']} | {x['cells']} | {x['gain']} | {x['loss']} | {pc(x['diff'])} | {pc(x['ci'][0])} | {'worse' if x['worse'] else 'watch' if x['watch'] else ''} |")
    if rec.get("approved_by"): out += ["", f"Approved by {rec['approved_by']} on {rec['approved']}" + (f" (override: {rec['override_reason']})" if rec.get("override_reason") else "") + "."]
    return "\n".join(out) + "\n"


def approve(candidate_run, by, override_reason=None):
    """A person signs the decision `compare` wrote. Refused when the gate did not pass, unless override_reason says why it ships anyway.
    Records who and when in promotion.json; publishes nothing. -> the record, with `pack` (the run's pack, if it built one) and `next`."""
    import json, re, time
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", by or ""): raise ValueError("--by takes the reviewer's initials or code (letters, digits, _ or -), never a name with spaces")
    d, res, _ = _run(candidate_run); f = d / "promotion.json"
    try: rec = json.loads(f.read_text())
    except (OSError, ValueError): raise ValueError(f"{candidate_run} has no promotion check yet: run `promote.py compare` first")
    if not rec["promoted"]:
        if not (override_reason or "").strip(): raise ValueError("the gate did not pass: " + "; ".join(rec["reasons"]) + ". Give --override with the reason to approve anyway")
        rec = {**override(rec, by), "override_reason": override_reason.strip()[:300]}
    rec.update(approved_by=by, approved=time.strftime("%Y-%m-%d %H:%M"))
    pack = (res.get("pack") or {}).get("path")
    rec["pack"] = pack
    rec["next"] = (f"install {pack} on a test phone (Settings > Card packs)" if pack else
                   f"this run was cross-validation only: train the final reader and build the pack with `python trainer.py NEW_RUN --card {rec['card']}` on the same labels")
    f.write_text(json.dumps(rec, indent=1)); (d / "promotion.md").write_text(report(rec))
    return rec


if __name__ == "__main__":
    import json, sys
    from pathlib import Path
    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE.parent / "work_phaseA")); sys.path.insert(0, str(HERE.parent / "cardpack")); sys.path.insert(0, str(HERE))
    a = sys.argv[1:]; opt = lambda flag: a[a.index(flag) + 1] if flag in a and a.index(flag) + 1 < len(a) else None
    try:
        if a[:1] == ["compare"] and len(a) == 3:
            r = compare(a[1], a[2]); print(report(r))
        elif a[:1] == ["approve"] and len(a) >= 2 and opt("--by"):
            r = approve(a[1], opt("--by"), opt("--override")); print(json.dumps({k: r[k] for k in ("promoted", "promoted_by", "approved_by", "approved", "pack", "next")}, indent=1))
        else: sys.exit('usage: python promote.py compare CANDIDATE_RUN BASELINE_RUN | approve CANDIDATE_RUN --by INITIALS [--override "why"]')
    except ValueError as e:
        sys.exit(str(e))
