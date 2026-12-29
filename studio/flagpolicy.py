"""Stage D of the retraining plan: when should the app flag a read for the health worker to check? Learned from outcomes, per field.

The app flags a cell when its confidence is under the field's `min_confidence` (fields.json; today a fixed 0.7, or 0.5 for tick boxes).
Each read then lands in one of four cells of a table, and each has a cost:

    flagged, wrong      a caught error             reward  +1
    flagged, right      a needless check           cost    check_cost   (default 0.2: a few seconds of the worker's time)
    not flagged, wrong  a silent error             cost    silent_cost  (default 5: a wrong value in the record nobody looked at)
    not flagged, right  nothing to do              0

For each field this picks the threshold with the highest mean reward over the outcomes it is given, and says how sure that is: the
reward difference against the current threshold is resampled over whole pages, and a new threshold is proposed only when the lower 95%
bound of that difference is above zero. It never touches the reader's weights; it only moves the line between "trust" and "ask".

Outcomes, where they come from:
    run       a finished training run's cross-validation reads (cv_predictions.json): confidence and whether the read matched the label
    outcomes  any JSON list of {field, page, conf, correct}, for example from app scans once their corrections come back
Learning from outcomes in the field is why this is "reward-based": the same rule, run each month on new outcomes, follows the reader.
There is nothing to explore (every threshold's reward is known from each logged read, because correctness is known whatever the
threshold was), so no bandit is needed; the uncertainty comes from the resampling.

    python flagpolicy.py propose --run RUN [--silent-cost 5] [--check-cost 0.2]      or --outcomes FILE.json --card CARD
    python flagpolicy.py adopt CARD --run RUN --by INITIALS                            write studio/cards/<card>/flag_policy.json
A pack uses an adopted policy only when CARDSTUDIO_FLAG_POLICY=1 (default off: packs keep the fixed thresholds). The trainer then sets
each field's min_confidence from the file and records it in the pack's manifest.
"""
import argparse, json, os, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "work_phaseA")); sys.path.insert(0, str(HERE.parent / "cardpack")); sys.path.insert(0, str(HERE))

SILENT_COST, CHECK_COST, CATCH_REWARD = 5.0, 0.2, 1.0
GRID = tuple(round(x / 100, 2) for x in range(0, 100, 5)) + (0.99,)          # thresholds tried; 0 flags nothing
MIN_CELLS = 20                                                              # fewer outcomes than this for a field: no proposal
BOOT, ALPHA = 1000, 0.05
DEFAULT = {"mark": 0.5}                                                     # cards.pack_field's fixed thresholds
DEFAULT_OTHER = 0.7


def reward(flagged, correct, silent_cost=SILENT_COST, check_cost=CHECK_COST):
    if flagged: return CATCH_REWARD if not correct else -check_cost
    return -silent_cost if not correct else 0.0


def mean_reward(cells, threshold, silent_cost=SILENT_COST, check_cost=CHECK_COST):
    """Mean reward per cell of flagging below `threshold`. cells: [(conf, correct)]."""
    return sum(reward(c < threshold, ok, silent_cost, check_cost) for c, ok in cells) / max(1, len(cells))


def table(cells, threshold):
    """{caught, needless, silent, quiet} counts at a threshold."""
    t = {"caught": 0, "needless": 0, "silent": 0, "quiet": 0}
    for c, ok in cells:
        t[("needless" if ok else "caught") if c < threshold else ("quiet" if ok else "silent")] += 1
    return t


def best(cells, silent_cost=SILENT_COST, check_cost=CHECK_COST):
    """The grid threshold with the highest mean reward (the lowest one on a tie: fewer checks)."""
    return max(GRID, key=lambda t: (round(mean_reward(cells, t, silent_cost, check_cost), 9), -t))


def propose_field(rows, current, silent_cost=SILENT_COST, check_cost=CHECK_COST, boot=BOOT, seed=0):
    """rows: [{page, conf, correct}] of one field. -> {cells, current, proposed, change, reward_current, reward_proposed, diff_ci, at_current,
    at_proposed, why}. `change` is True only when the reward gain has a lower 95% bound above zero (pages resampled)."""
    cells = [(r["conf"], bool(r["correct"])) for r in rows]
    out = {"cells": len(cells), "current": current, "proposed": current, "change": False, "at_current": table(cells, current)}
    if len(cells) < MIN_CELLS:
        return {**out, "why": f"only {len(cells)} outcomes (need {MIN_CELLS})"}
    cand = best(cells, silent_cost, check_cost)
    rc, rp = mean_reward(cells, current, silent_cost, check_cost), mean_reward(cells, cand, silent_cost, check_cost)
    by_page = {}
    for r in rows: by_page.setdefault(r["page"], []).append((r["conf"], bool(r["correct"])))
    pages = list(by_page); rng = random.Random(seed); diffs = []
    for _ in range(boot):
        s = [c for p in (rng.choice(pages) for _ in pages) for c in by_page[p]]
        diffs.append(mean_reward(s, cand, silent_cost, check_cost) - mean_reward(s, current, silent_cost, check_cost))
    diffs.sort(); lo, hi = diffs[int(ALPHA / 2 * boot)], diffs[int((1 - ALPHA / 2) * boot) - 1]
    change = cand != current and lo > 0
    why = (f"flagging under {cand:.2f} instead of {current:.2f} gains {rp - rc:+.3f} reward per cell (95% {lo:+.3f} to {hi:+.3f})" if change else
           "the current threshold is already the best" if cand == current else
           f"{cand:.2f} looks better by {rp - rc:+.3f} per cell, but the 95% lower bound ({lo:+.3f}) is not above zero")
    return {**out, "proposed": cand if change else current, "best_seen": cand, "change": change, "reward_current": round(rc, 4), "reward_best": round(rp, 4),
            "diff_ci": [round(lo, 4), round(hi, 4)], "at_best": table(cells, cand), "why": why}


def outcomes_from_run(run):
    """[{field, page, conf, correct}] from a run's cross-validation reads (blank reads, which are never flagged, left out), and its card."""
    d = HERE / "runs" / run
    rows = json.loads((d / "cv_predictions.json").read_text()); card = json.loads((d / "results.json").read_text()).get("card")
    return [{"field": r["row"], "page": r["page"], "conf": float(r.get("conf") or 0.0), "correct": r["pred"] == r["label"]} for r in rows if r.get("pred")], card


def current_thresholds(card):
    """{field: min_confidence} the card's packs use today: an adopted policy when CARDSTUDIO_FLAG_POLICY=1, else the fixed defaults."""
    import cards
    kinds = {f["key"]: f["kind"] for f in cards.fields(card)}
    base = {k: DEFAULT.get(kind, DEFAULT_OTHER) for k, kind in kinds.items()}
    pol = adopted(card) if os.environ.get("CARDSTUDIO_FLAG_POLICY") == "1" else None
    return {**base, **(pol or {}).get("thresholds", {})}


def propose(outcomes, card, silent_cost=SILENT_COST, check_cost=CHECK_COST):
    """-> {card, costs, fields: {field: propose_field(...)}, changes, totals_per_100: {current, proposed: {checks, silent}}}."""
    cur = current_thresholds(card); by = {}
    for r in outcomes: by.setdefault(r["field"], []).append(r)
    fields = {f: propose_field(rows, cur.get(f, DEFAULT_OTHER), silent_cost, check_cost) for f, rows in sorted(by.items())}
    n = sum(v["cells"] for v in fields.values()) or 1
    tot = lambda key: {"checks": round(100 * sum(v[key]["caught"] + v[key]["needless"] for v in fields.values()) / n, 1),
                       "silent_errors": round(100 * sum(v[key]["silent"] for v in fields.values()) / n, 1)}
    for v in fields.values(): v["at_proposed"] = v["at_best"] if v["change"] else v["at_current"]
    return {"card": card, "costs": {"silent_error": silent_cost, "needless_check": check_cost, "caught_error": CATCH_REWARD}, "made": time.strftime("%Y-%m-%d %H:%M"),
            "fields": fields, "changes": {f: v["proposed"] for f, v in fields.items() if v["change"]},
            "per_100_reads": {"current": tot("at_current"), "proposed": tot("at_proposed")}}


def _path(card):
    import cards
    return cards.CARDS / card / "flag_policy.json"


def adopted(card):
    p = _path(card)
    return json.loads(p.read_text()) if p.exists() else None


def adopt(card, proposal, by):
    """A person adopts a proposal's changes for a card. -> the record written. ValueError for missing initials or nothing to adopt."""
    import re
    if not re.fullmatch(r"[A-Za-z]{1,8}", by or ""): raise ValueError("--by takes a reviewer's initials (letters only, at most 8)")
    if not proposal["changes"]: raise ValueError("nothing to adopt: no field's threshold has a reliable gain")
    prev = (adopted(card) or {}).get("thresholds", {})
    rec = {"card": card, "thresholds": {**prev, **proposal["changes"]}, "adopted_by": by, "adopted": time.strftime("%Y-%m-%d %H:%M"),
           "costs": proposal["costs"], "per_100_reads": proposal["per_100_reads"], "source": proposal.get("source")}
    p = _path(card); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(rec, indent=1))
    return rec


def apply_to_pack(card, fields):
    """Set each pack field's min_confidence from the adopted policy, when CARDSTUDIO_FLAG_POLICY=1. -> what was applied, or None."""
    if os.environ.get("CARDSTUDIO_FLAG_POLICY") != "1": return None
    pol = adopted(card)
    if not pol: return None
    done = {}
    for f in fields:
        if f["key"] in pol["thresholds"]: f["min_confidence"] = pol["thresholds"][f["key"]]; done[f["key"]] = f["min_confidence"]
    return {"adopted_by": pol["adopted_by"], "adopted": pol["adopted"], "thresholds": done} if done else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("propose", "adopt")); ap.add_argument("card", nargs="?")
    ap.add_argument("--run"); ap.add_argument("--outcomes"); ap.add_argument("--by")
    ap.add_argument("--silent-cost", type=float, default=SILENT_COST); ap.add_argument("--check-cost", type=float, default=CHECK_COST)
    a = ap.parse_args()
    try:
        if a.run: outs, card = outcomes_from_run(a.run); card = a.card or card; src = f"run {a.run}"
        elif a.outcomes: outs, card, src = json.loads(Path(a.outcomes).read_text()), a.card, f"outcomes {Path(a.outcomes).name}"
        else: sys.exit("give --run RUN or --outcomes FILE.json")
        if not card: sys.exit("name the card")
        prop = {**propose(outs, card, a.silent_cost, a.check_cost), "source": src}
        print(json.dumps(prop if a.cmd == "propose" else adopt(card, prop, a.by), indent=1))
    except (OSError, ValueError, KeyError) as e:
        sys.exit(str(e))
