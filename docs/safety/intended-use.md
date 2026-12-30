# Offline card reader: intended use and hazards

One page. It says what the reader is for, what it must not be relied on for, what can go wrong and what stands in the way. A pack is
released for use on health workers' phones only after the owner has signed this page for that pack. It is a working document for the
project, not a regulatory filing.

## Intended use

- **What it is.** A transcription aid. A health worker photographs a handwritten antenatal (ANC) card and the app copies some of what is
  written into the visit form, so the worker types less.
- **Who uses it.** Community health workers recording a visit, with the card in front of them.
- **Who decides.** The health worker. They record the visit; the reader proposes values. A value on the form is theirs once they save it.
- **What it does not do.** It does not assess, triage, alert or advise. Nothing the reader outputs decides care by itself.
- **Where it runs.** On the phone, with no network. The photo does not leave the phone on this path.
- **What it must not be used for.** Filling a form without the card at hand; any field this pack leaves for manual entry.

## What a released pack reads

A released ("safe") pack reads only the fields that have passed the rule below. Every other field is left empty for the health worker
(the pack marks it as a field the app does not read). The pack's name says which fields it reads.

**The rule for a field to be read:** on gold cells (read blind by two readers of the script, on pages the reader never trained on), at
least 140 cells on 30 pages, and the wrong values the app would put in the form without asking the worker to check stay at or under 5
per 100 (3 per 100 for haemoglobin and glucose), as a 95% upper bound with whole pages resampled, with at most 30 check requests per
100 cells. Blood pressure and the visit date are always flagged by the app; for them the test is at most 15 wrong prefilled values per
100. `python studio/gold.py score` applies it.

Until gold labels exist, a released pack reads tick boxes only, and only those whose marks have one meaning on the card.

## Hazards

| # | Hazard | How it happens | What stands in the way | What remains |
|---|---|---|---|---|
| 1 | A wrong number is saved and nobody looked | Look-alike digits (5/6, 1/2, 7/9) give a plausible value; the app's range check passes it and its confidence is over the app's fixed 0.4 | Numbers are left for manual entry until the field passes the rule above | None for fields left manual |
| 2 | A value is invented on an empty cell | The ink gate passes a stray mark or a printed line, and the number grammar always returns a value | Ruled lines are erased before the gate (a pack that leaves them in is refused); empty cells are part of the gold test | Stray marks on poorly aligned photos |
| 3 | A wrong prefilled value is accepted because it is there | The worker trusts a filled field, flagged or not (automation bias) | Fields with frequent wrong reads are not prefilled at all | Not measured: needs a study with planted errors |
| 4 | A tick is read as its opposite | The card's `x` and `-` are both taken as "no" by the form; a mark that means something else on the card is misfiled | Tick fields whose marks are ambiguous on the card are left manual until their meaning is confirmed | Depends on that confirmation |
| 5 | The reader is unsure and the phone and the lab disagree | A read that changes with one grey level of image difference differs between devices | The parity check reports such reads as fragile; fragile fields do not pass the rule | Reads near the confidence cutoff |
| 6 | A scan seems to do nothing | The app drops a finished read when the scan screen closes during its animation | None in a pack. Reported to the app's owners | Open |
| 7 | The wrong visit's values are filled | Seen on the online reader, which returned another visit's column | The offline reader cuts only the visit it is asked for | Online path: reported to its owners |
| 8 | A pack stops all card reading | The newest pack wins with no fallback; one that fails the app's probe disables reading | The contract check runs the app's probe before a pack is written | A pack installed by hand without the check |
| 9 | The numbers behind a decision are wrong | Labels made by a model, cells counted as independent, settings tuned on the cells that score them | Gold labels decide; page-level tests; one logged look per pack | Gold pages come from few sites |
| 10 | Patient data leaves the machine | A scan, label or weight is committed or sent | Code-only repositories, an allowlist leak check on every commit, a local-only Studio | The online path's photo logging: its owners' decision |

## After release

- Check a sample of saved visits against their cards each month, by field and by pack version. A field whose wrong values exceed its
  limit goes back to manual entry in the next pack; that needs no app release.
- Any report of a wrong saved value that came from a scan is added to the table above with what was done about it.

## Sign-off

| Pack (id, version, file hash) | Fields it reads | Signed by | Date |
|---|---|---|---|
| `anc` v24, sha256 `b42a7e4cd7c9b4627b8b318e3afd11f1024663cb3682fba6847649a49db3ae0d` | Tick fields only: USG, TT vaccine, urine bilirubin, iron tablet, calcium tablet. Manual: visit date, gestational month, weight, temperature, pulse, BP, glucose, haemoglobin, edema, urine albumin | Aditya N Bhatt (owner) | 2026-12-30 |
