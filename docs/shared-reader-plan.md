# Plan: one generic handwriting reader, a small layout pack per card

Status: proposed, 10 Dec 2026. Owner: card-reader work (card-studio + uhis_lf_mobile). Related: `cardpack/CARDPACK.md`, `work/khulna-labelling/`, PR 784 and `feat/card-reader-pack-guards`.

## 1. The idea in one paragraph

Today every card pack carries its own copy of a small CRNN reader, fine-tuned on that card's few labelled cells. We split the system in two:

- **Layout layer, unique per card.** Template image, grid, field list (kind, range, layout), decoding rules, per-field ship status. Built in card-studio. A new card means a new template, grid and field list, and no retraining.
- **Reader layer, generic.** One handwriting model for digit strings, separators (`/ . - :`) and tick marks. Trained on everything we can pool: NumtaDB, BanglaDigit, MNIST, synthetic card cells, and every card's labelled cells. Shipped once, referenced by hash from each pack.

Bengali words (referral place, notes) are out of scope here: they need a separate text reader later.

## 2. What stays the same

Photo to template alignment (SIFT + RANSAC), cell cutting from the grid, line removal and the ink gate, per-field masks and grammar decoding, the person-check for BP and dates, and the import/verification gates already on `feat/card-reader-pack-guards` (held-out gate, untrained-reader probe).

## 3. What changes

| Piece | Today | After |
|---|---|---|
| Reader weights | embedded in each `.cardpack` (`reader.onnx`) | `reader.shared` reference (id, version, sha256) to a `.cardreader` file |
| Pack size | 3 to 6 MB | a few hundred KB (template, grid, fields) |
| Training | one run per card | one pooled run for the reader; per-card runs only evaluate (and optionally adapt) |
| App | one ONNX session per pack | one session per reader hash, shared by packs |
| Ship gate | per field, pack's own held-out | per field, measured with the shared reader, recording `reader_sha256` |

Backward compatible: a pack with an embedded reader keeps working (`cardpack/1`).

## 4. Phases (days are working days from the start of the shared-reader work)

### Phase 0: data and labels (running now, days 0 to 2)
- Digit data in `data/` (done): NumtaDB 72k, BanglaDigit 20k/60k, MNIST 60k; `digits.csv`.
- Layout fixes (done): ANC BP is one line (`layout: single`, grammar decode); NCD BP keeps the printed diagonal (two pieces).
- Labels in progress: BP (ANC 240, NCD 139), then dates and decimals (glucose, hemoglobin, temperature, weight) by two-reader agreement. The independent digit classifier resolves the `১`/`২` first-digit ambiguity. All pseudo-labels are tagged `llm-consensus` and are never used for scoring.
- Exit: agreed BP, date and decimal labels in `labels.csv`, with the human-labelled cells untouched.

### Phase 1: shared reader v1 (days 2 to 4)
1. Pretrain on the mixed pool (done: `mixed_v1`); repeat once NumtaDB is included at full size if it helps.
2. Fine-tune on the pooled real cells from ANC and NCD, with stronger augmentation (shear, scale, shift, cutout for neighbour spill, already added to the trainer).
3. Evaluate per card on human-verified cells only (page-disjoint folds; pseudo-labelled pages are in training, never in scoring).
- Exit: shared reader at least matches the per-card baseline (`anc_brac` v4: 94% on the 416 labelled cells, mostly marks) on the same verified cells, and is better on numeric fields. If it is not, stop and keep per-card readers.

### Phase 2: pack format v2 (days 4 to 6)
- `manifest.reader`: `{ "shared": { "id": "digits", "version": 1, "sha256": "..." } }` in place of an embedded file. `kPackMembers` makes `reader.onnx` optional when `shared` is present.
- `.cardreader` container: reader.onnx (+ optional reader.tflite), the class list, the input/output spec, a manifest with hashes and the training/evaluation metadata.
- `cardpack.py`: validate and build packs that reference a reader; record `reader_sha256` next to every per-field held-out score.
- Dart: parse the reference; `SharedReaderStore` (import, verify hash, list, newest version wins, never overwrite) next to `PackStore`; the untrained-reader probe moves to reader load; a pack whose referenced reader is missing is "reader not ready" (existing message).
- App: cache one ONNX session per reader hash.
- Exit: a pack with `reader.shared` loads and scans on the emulator; hash mismatch and missing reader are refused with typed errors and localized messages.

### Phase 3: packs and tests (days 6 to 8)
- Build `anc` (semantic field names, one-line BP) and `ncd_brac` (diagonal BP) packs against the shared reader.
- Unit tests: manifest parse, reader resolution, hash mismatch, missing reader, session sharing; the existing import and probe tests keep running.
- Rerun the 200 Khulna photos and an ANC and an NCD scan in the app; record time per card and memory.
- Exit: scans work end to end; timing no worse than today (about 1.5 s per card).

### Phase 4: measure and decide what ships (days 8 to 10)
- Per field, on verified cells: ship only if the 95% lower bound is at least 85% on at least 20 held-out cells. Other fields stay flagged for a person.
- Target set: gestational month, pulse, weight, glucose, hemoglobin, temperature, dates. BP stays person-checked even if it passes.
- Exit: a per-field table with intervals; the shipped packs list only fields that passed.

### Phase 5: onboarding a new card (days 10 to 11)
- Checklist and script: template photo, grid, field list, layouts (`single`, `stacked`, `diagonal`), ranges, build pack, evaluate on a handful of verified cells. No retraining unless a field fails.
- Try it on one more card (immunisation or child) to prove the claim.

## 5. What we need from people

- **Verification of labels.** About 150 to 400 numeric cells checked by someone who reads Bengali digits (BP, dates, decimals). Without this there is no honest accuracy number. The pre-reads and the digit classifier cut this to the disagreements.
- Decide where the reader ships: bundled in the app, or downloaded with packs.

## 6. Risks and how we handle them

| Risk | Handling |
|---|---|
| Shared reader worse than per-card fine-tune | Phase 1 exit test; keep per-card readers if it fails |
| Pseudo-label noise (shared mistakes of both readers) | digit-classifier tie-break, plausibility rules, human check on a sample, never scored on pseudo-labels |
| One reader serving two card styles (inline vs diagonal BP) | training mix covers both; the layout layer decides how a cell is cut |
| A reader update silently changes many packs | packs record `reader_sha256`; a new reader version re-runs every pack's evaluation before it replaces the old one |
| Size and speed | one session per hash; keep the 0.54M-parameter CRNN; measure in Phase 3 |
| Bengali words | out of scope; separate reader later |

## 7. Decisions (10 Dec 2026)

1. **Class list:** keep the full 129 classes for the shared reader. Revisit a digits-and-marks-only head if Phase 1 shows the extra classes hurt. (Avoids migrating every pack's `classes_sha256`, the trainer and the generator.)
2. **Distribution:** bundle a default reader in the app, and also allow importing a newer reader under the same gates (hash, untrained-reader probe, held-out evidence). Newest version wins; a version is never overwritten.
3. **Engine:** ONNX only for v1. Add TFLite later only if an on-device benchmark shows a gain (the model read is about 24 to 60 ms per card against about 1.4 s to find the card, so the engine is not the bottleneck).

## 8. Update, 15 Dec 2026: revised order after the digit-data fix and the referee

What changed since section 4 was written:

- **Digit data bug:** 18% of the NumtaDB rows had labels attached to the wrong images, so `mixed_v1` (the pretraining behind the ANC fine-tune) learned from noisy digits. Fixed in `data/digits.csv`; pretraining has to be redone (`mixed_v2`).
- **A referee exists:** a small ResNet digit classifier scores 98.9% mean (98.0% worst) on NumtaDB sources it never saw (see `docs/digit-reader-plan.md`). It is the independent reader for Bengali digits that nobody on the team has. Claude readers were not good enough (70% on isolated digits).
- **No Bengali reader on the team,** so verification goes through the referee, range rules, a shape-matching review tool, and outside help (Bangladesh programme team, worker correction logs).
- **NCD has no human-verified labels** (only 74 agreed pseudo-labels), so scoring stays on ANC until NCD cells are verified.

Revised order (working days; tickets in Medtronic-LABS/leapwell, epic #23 and Jira LEAP-267):

| Step | Work | Days | Gate | Ticket |
|---|---|---|---|---|
| 1 | Pretrain again on the fixed digit data (`mixed_v2`), same recipe as `mixed_v1` | 1 | trains and beats chance on held-out synthetic cells | #25 |
| 2 | Fine-tune ANC from `mixed_v2`, same 13-page folds and the same human-labelled cells as `phase1-anc-mixed-v1` (96% overall; month 39/40) | 1 | not worse overall; number fields not worse | #25 |
| 2b | **App smoke test:** build an ANC pack from step 2 (existing pack format), import it on the emulator, scan an ANC card, compare with the earlier scan | 0.5 | scan completes; reads plausible | #31 |
| 3 | Referee on real cells: split cells into glyphs, classify, compare with the reader; first on the human-labelled month cells; then settle the pulse and month disagreements and clean the 31 ANC and 74 NCD pseudo-labels | 2 | referee at least 90% on real glyphs, else rely on person checks | #34 |
| 4 | Range and decimal grammar, cross-visit consistency; rescan the 37 held-out ANC pages and compare plausibility and stability with the baseline scan | 2 | fewer implausible reads (for example no `62` for `6.2`) | #35 |
| 5 | Reviewer shape-matching tool and quiz (reviewer accuracy measured on known NumtaDB glyphs); ask the Bangladesh team; check the worker correction logs | 2, in parallel | at least 97% reviewer accuracy on the quiz | #35, #32 |
| 6 | Shared reader v1: pooled fine-tune on ANC and NCD cells; Phase 1 exit test from section 4 (not worse than per-card on the same verified cells) | 2 | else keep per-card readers | #25 |
| 7 | Pack format v2, shared-reader store, `anc` and `ncd_brac` packs, unit tests, emulator run | 4 | sections 4, phases 2 and 3 | #25, #31 |
| 8 | Per-field ship decision (95% lower bound at least 85% on at least 20 held-out cells), real-phone test, release | 3 | section 4, phase 4 | #29, #31 |

Decision points: after step 2 (did the fixed pretraining help?), after step 3 (does the referee work on real cells?), after step 6 (shared reader or per-card). About 3 weeks in total, as estimated earlier; the main dependency is still verified number labels (steps 3 and 5).

Not changing: the architecture in sections 1 to 3, the 129 classes, ONNX only for v1, bundling a default reader.
