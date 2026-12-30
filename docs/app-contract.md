# The app contract

What the phone app requires of a card pack, and what it does with one. The app is fixed: Card Studio's output has to work with the
app's parser, reader and visit form as they are. This page is the reference for that; `cardpack/app_contract.py` checks a finished
pack against it and `studio/appscore.py` scores a reader under it.

The app is `uhis_lf_mobile`; everything below was read from `lib/features/visit/local_reader/` on the branch that adds the on-device
reader (pack import, pack guards, pack details). File names in brackets say where each behaviour lives. When the app changes, this
page, `app_contract.py` and `appscore.py` change with it, in that order.

## 1. What the app does with a card

1. **Finds the card.** SIFT + RANSAC against the pack's template; it needs `match.min_inliers` inliers. With several packs installed,
   a pack that can read beats one that cannot, then the stronger match wins. [`card_pipeline.dart`]
2. **Cuts the cells** of the visit it was asked for from `grid.json`. [`anc_reader.dart`, `cells`]
3. **Skips text fields.** A field of kind `text` is never read: its cell stays empty for the health worker. [`card_pipeline.dart`]
4. **Erases ruled lines** when `preprocess.remove_lines` is true, at a fixed span of 0.6 of the cell. It does not read
   `preprocess.line_span`. [`anc_reader.dart`, `_removeLines`]
5. **Applies the ink gate** to the cell's interior (`preprocess.ink_gate`). A cell under the gate is not read. [`_prepare`]
6. **Runs the reader** on a 48 x 192 grey cell, through an input tensor named `image`. [`_scores`]
7. **Decodes.** A ranged one-line number is decoded by its grammar whatever the pack says; so is any field the pack marks
   `decode: grammar`. When no value fits, it falls back to greedy decoding. [`read`, `numberGrammar`]
8. **Reports a confidence.** The posterior only when the pack says both `decode: grammar` and `grammar_confidence: posterior`.
   Otherwise `min(1, exp(margin))`, which is 1 for nearly every read. Greedy reads report the lowest character probability.
9. **Fills the form** with every value that parses: a number, `sys/dia`, or a tick (`y` is yes; `x` and `-` are both no). The visit
   date is parsed (`D/M/YY`) and named in the check message, but the visit form has no field for it, so it is not written anywhere.
   A field the worker has already typed in is not overwritten. [`local_anc_visit_extraction_repository.dart`,
   `forms/unified_form_notifier.dart` `_ancScanFieldMap`]
10. **Tells the worker to check** a field when it is `bp` or `visit_date`, when the value is not one the field can hold, or when
    confidence is under 0.4. One message lists the fields. [same file: `alwaysCheck`, `lowConfidence`]

## 2. What a pack controls, and what it does not

| A pack can | How |
|---|---|
| Leave a field for manual entry | Make it kind `text`. The app does not read it and shows nothing for it |
| Choose grammar or greedy decoding for a date or BP field | `decode` |
| Choose which confidence a grammar read reports | `grammar_confidence: posterior` |
| Set what values a field can hold | `range`, `bp`, `valid_values` |
| Set the ink gate, the cell padding and the match settings (working size, ratio, RANSAC tolerance, minimum inliers) | `preprocess.ink_gate`, `grid.cell_margin`, `match` |

| A pack cannot | Why |
|---|---|
| Change when the worker is told to check a value | The cutoff (0.4) and the always-check fields are constants in the app. `min_confidence` is parsed and not used for this |
| Hold a field back by its `status` | `status` is shown on the pack details screen only |
| Use `fallback.json` | It is parsed and not used |
| Change the line-erasure span | The app does not read `preprocess.line_span` |
| Make a ranged number flag itself by its range | The grammar only produces values inside the range, so a stray mark becomes a plausible value |
| Leave a grid row out | The fields must be exactly the grid's rows |

## 3. The rules `app_contract.py` checks

| Rule | What happens otherwise |
|---|---|
| Only `manifest.json`, `template.png`, `grid.json`, `fields.json`, `reader.onnx`, `fallback.json` (and `reader.tflite`) | The app refuses a pack with any other member |
| Pack id `anc`, with the 22 field names the app's ANC reader asks for, in order | The reader is not found, or the form reads the wrong field |
| Reader input named `image`, 1 x 1 x 48 x 192 | The app feeds exactly that |
| ONNX IR at most 8 and opset at most 19 | The app's bundled runtime cannot open a newer file |
| The reader passes the blank-cell probe (mean best-class probability on a white cell at least 0.25) | The app drops the reader. The newest version of a pack id wins and there is no falling back, so card reading stops until the pack is deleted |
| Pooled held-out exact match at least 5%, counts as whole numbers | The app treats the pack as unable to read, or refuses it |
| `preprocess.remove_lines` is true | With lines left in, the ink gate passes empty cells and the grammar gives each one a value |
| No `preprocess.line_span` other than 0.6 | The app erases at 0.6 regardless: a reader trained at another span is misread |
| Every ranged one-line number says `decode: grammar` and `grammar_confidence: posterior` | The app decodes it by grammar anyway and reports a confidence that stays at 1: the field is never flagged |
| `decode: grammar` only on a one-line date, BP or ranged number; never on a text field | The app refuses the whole pack |
| One-line layouts only | Two-line fields are not covered by the app-exact score |
| Tick fields take `y`, `x` and `-` | The form maps exactly those |
| Held-out evidence only for fields the app reads | Otherwise the pack's own numbers do not describe what it does on a phone |

## 4. Making and checking a pack

```sh
python studio/appscore.py run RUN --blank 60                  # the run's held-out cells, read the way the app reads
python cardpack/app_pack.py cardpack/out/SOURCE.cardpack cardpack/out/anc_vN.cardpack \
    --version N --name "..." --reads studio/runs/RUN/app_reads.json [--manual-kinds number,date,bp] [--manual FIELD,...]
python cardpack/app_contract.py cardpack/out/anc_vN.cardpack  # app_pack.py has already refused a pack with findings
```

## 5. Proving it on the app itself

The scorer is a description of the app; it is checked against the app, not trusted.

1. Build the app from a checkout with no local changes, with its debug reader as the entry point
   (`lib/local_reader_debug_main.dart`) in debug mode, so a pack can be copied into the app's own pack folder.
2. Copy the pack in, push one card photo at a time to the app's external files folder, and start the app. It logs one `LOCALREAD` line
   per cell it reads and writes the aligned card to `dump/card.png`.
3. `python studio/appscore.py parity PACK card.png logcat.txt --photo NAME` reads the same aligned card in Studio and compares cell by
   cell: the same cells must be read, with the same text, the same plausible flag and a confidence within 0.015.

A difference is a mismatch only when the read is stable. The phone's image library and a desktop's round a resized cell differently by
about one grey level in 255, and a reader that is unsure of a cell changes its answer under that much change. `parity` shakes each
differing cell by up to two grey levels sixteen times: when Studio's own read moves, the difference is reported as fragile, not as a
mismatch. Fragile cells are a measure of the reader, not of the scorer; a reader with many of them is not stable enough to trust on
those fields.

`docs/diagrams/scan-steps.png` is a drawing of section 1, from finding the card to turning characters into a value.

## 6. What the app would have to change

These are outside Card Studio. They are listed so the app's owners can decide; none of them is needed for a pack to load.

| Change | What it would allow |
|---|---|
| Use each field's `min_confidence` for the check message | Per-field flag thresholds from the pack (`studio/flagpolicy.py`) |
| An "always check" list in the pack | Critical fields (haemoglobin, glucose) always checked without an app release |
| Let the grammar return "nothing fits" on a weak read | A reader that can leave a number empty instead of forcing a value |
| Read `preprocess.line_span` | A reader trained at another span |
| Hand a finished read to the form as soon as it exists | Today a read is dropped without a message when the scan screen closes during its animation |
| Confirm each flagged value, not one message for the visit | Evidence that a flagged value was looked at |
| Signed packs | Proof of who made a pack, not only that it is intact |
