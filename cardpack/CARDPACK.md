# Card pack format (`cardpack/1`)

A card pack is everything the phone needs to recognise one type of card and read it, in one file. Packs are independent: adding a card type means adding a pack, not changing app code.

A pack is a zip file named `<id>_v<version>.cardpack` containing exactly these six files, plus optionally `reader.tflite`, and nothing else:

| File | What it is |
|---|---|
| `manifest.json` | identity, version, match settings, preprocessing settings, reader I/O contract, metrics, sha256 of every other file |
| `template.png` | the blank card the phone matches photos against (grayscale) |
| `grid.json` | row and column line positions in template space (`ruled-columns-v1`, or `ruled-rows-v1`: see Grid types) |
| `fields.json` | class list and, per field: kind, allowed classes, range, minimum confidence, ship / needs-review |
| `reader.onnx` | the recogniser (CRNN, input `1x1xHxW`, output `T x B x classes`, CTC) |
| `fallback.json` | when and how the slow second reader (Qwen) is used |
| `reader.tflite` (optional) | the same recogniser for TensorFlow Lite: input `1xHxWx1`, output `T x 1 x classes`. See "TensorFlow Lite reader" |

Schemas are in `schema/`. The validator is `cardpack.py`.

## Rules

- **Integrity.** `manifest.files` holds the sha256 of every file except the manifest. A pack with any mismatch, missing file, extra file, or an unsafe member name (for example `../x`) is rejected before use.
- **Cross-file consistency.** Field keys must equal the grid's field names (row names, or column names for `ruled-rows-v1`). `grid.image_size` must equal the template size times `template.grid_scale`. Grid lines must increase and stay inside the image. Allowed classes must exist in the class list and include the blank class. The reader must load and its output class count must equal the class list.
- **Ship needs evidence.** A field may be `ship` only if `manifest.metrics.heldout.per_field` has an entry for it (held-out count, correct count, 95% interval, from a page-disjoint split). With no held-out evidence every field is `needs-review`.
- **Unknown card.** `match.min_inliers` is the floor. Below it the app reports an unknown card type and must not read with this pack.
- **Determinism.** `cardpack.build` writes members sorted, with fixed timestamps, so unpacking and re-packing gives a byte-identical archive.
- **Privacy.** A template can contain handwriting. Packs stay on local machines and are gitignored (`cardpack/out/`).

## TensorFlow Lite reader

`reader.tflite` holds the same weights as `reader.onnx`, converted by `studio/tflite_export.py`: float32, built-in TFLite operations only, nothing retrained or quantized. `manifest.reader.tflite` describes it and records how closely it reproduced the ONNX model when it was made (`parity`: largest logit difference, and that the best class at every step was the same, on real cells from the training run and on random input).

| | `reader.onnx` | `reader.tflite` |
|---|---|---|
| input | `image`, float32 `[N, 1, H, W]` | float32 `[1, H, W, 1]` (one cell at a time) |
| scaling | `(pixel / 255 - mean) / std` | the same |
| output | `logits` `[T, N, classes]` | `[T, 1, classes]` |
| decoding | masked greedy CTC, confidence = lowest character probability | the same |

A pack either has both the file and the manifest block or neither. Held-out metrics apply to both readers, since the weights are the same. `cardpack.py validate` runs `reader.tflite` only where a TFLite interpreter is installed; elsewhere the recorded parity is the evidence.

## Grid types

A grid is a ruled table: column lines at the top and bottom of the table, and row lines for each column. What differs is which way the fields run.

| `manifest.grid.type` | `grid.json` | a field is | a visit is | example |
|---|---|---|---|---|
| `ruled-columns-v1` | `rows` = field keys | a row | a column | ANC, EPI |
| `ruled-rows-v1` | `axis: "columns"`, `cols` = field keys, `rows` = `r1`, `r2`, ... | a column | a row | NCD (one line per visit) |

Field keys must equal the grid's field names (`rows`, or `cols` for `ruled-rows-v1`). The cell geometry is the same in both. The phone app reads both.

## Field kinds

`number` (optional inclusive `range`), `date` (D/M/YY or D.M.YY with a real day and month), `bp` (`sys`/`dia` ranges, optional systolic above diastolic), `mark` (`valid_values`, the only reads that are not flagged), `text` (no checks).

A cell is flagged for a person when its confidence is below the field's `min_confidence`, or when the read breaks the field's rules. Blank cells are never flagged.

## Decoding: greedy or grammar

`decode` on a field says how the reader's output becomes text. Absent or `greedy`: best allowed class at every step, then CTC collapse (`ctc-greedy-masked`), confidence the lowest character probability. `grammar`: the reader's masked per-step log-probabilities are scored against every string the field can hold, by the CTC log-likelihood of that exact string (the sum over all alignments, the quantity training maximizes), and the best string is the read.

| kind | strings tried |
|---|---|
| `date` | day 1-31 and month 1-12, each with or without a leading zero, a two-digit year from `date.years[0]` to `date.years[1]` (default 20 to 27), `/` or `.` between the parts |
| `bp` | systolic `bp.sys` low to high over diastolic `bp.dia` low to high, `/` between |
| `number` | every whole number from `range[0]` to `range[1]`, and every one-decimal value in that range |

The confidence of a grammar read depends on the field's `grammar_confidence`. Absent or `margin` (packs made before the posterior existed): `min(1, exp(margin))`, where margin is the log-likelihood of the winning string minus the log-probability of the single best unconstrained path. A string's likelihood sums over every way the steps can spell it, so the margin can exceed 0 and the confidence is then exactly 1: measured on held-out cells it ranks right reads above wrong ones no better than chance (AUROC 0.51 on EPI dates, 0.54 on ANC numbers), because almost every read hits the cap. `posterior`: the winning string's share of the probability of every string the field can hold, `exp(L_winner) / sum over candidates of exp(L_c)`, a number in (0, 1] that falls when other strings are nearly as likely (AUROC 0.68 and 0.80 on the same cells; the most confident 40% of ANC numbers were 96% right against 76% by the margin). New packs say `posterior` for every field they read with `decode: grammar`; a port that does not know the key falls back to the margin. The exact computation is `cardpack/grammar.py` (`decode_full` returns text, margin and posterior; numpy only), with a Dart port in `cardpack/reference/grammar_decode.dart` (`decodeFull`); a port is correct when it reproduces `cardpack/reference/grammar_vectors.json` (same text, margin and posterior within 1e-6). `min_confidence` is compared with whichever confidence the field reports, so a pack that switches a field to `posterior` should have its `min_confidence` chosen for it (the default 0.7 flags a read whenever the winner has under 70% of the probability).

One more kind exists in the Python reference only: `daymonth`, the top line of a date written on two lines (day, `/` or `.`, month, only days that month has). Studio's Clean-up lab uses it for the top piece of a `stacked` date field whose pack says `decode: grammar`; the year piece is read greedily and the two lines together must name a real calendar day (`grammar.date_ok`). It has no vectors and no Dart port yet, so a phone reads such a field greedily as before.

## Ruled-line span (`preprocess.line_span`, optional)

With `remove_lines`, the app erases a cell's printed ruled lines before reading it: a horizontal (vertical) stroke longer than `line_span` of the cell's width (height) is erased. Absent: `0.6`, the value every app build so far uses. `0.9` erases only lines that span nearly the whole cell, so a date's tall separator bar and digits close to a line keep their ink; on the ANC card's held-out cells a reader trained this way read BP 27.7% right against 19.1% at 0.6 (card-studio `a4exp.py`). A pack trained on lines erased at one span should be read at the same span: an app that does not know the field reads at 0.6.

## Photo normalization (`preprocess.normalize`, optional)

The reader takes raw gray levels, so a washed-out, shadowed or colour-cast phone photo can throw it off. A pack may say how the app should clean a photo up before cutting cells:

```json
"normalize": {"default": "contrast_match", "reference": {"mean": 227.01, "std": 59.53, "source": "gray mean/std over 50 scans the reader was trained on"}}
```

| method | what it does |
|---|---|
| `flatten` | divide by the blurred page background (`flatten_kernel`). The behaviour before this block existed, so **a pack without it means `flatten`**. |
| `contrast_match` | move the page's gray mean and std to `reference` (only over the part of the card the photo covered). Needs `reference`. |
| `cell_stretch` | stretch each cell between its own 2nd and 98th percentile (a cell with almost no range is left alone). |
| `flatten_cell_stretch` | flatten, then `cell_stretch`. |
| `none` | raw gray, exactly as trained. |

The app lets a person override the pack's default; an option the pack cannot honour (`contrast_match` without a reference) falls back to `flatten`.
CLAHE and a min-channel gray were tested and are not options: both were worse than doing nothing.

**Evidence and its limits.** Fixed `anc_v4` reader, colour aligned scans with simulated bad photos (warm cast, shadow, low contrast, all combined), cells cut with the recorded boxes. Choices made on 7 validation pages (57 cells), then confirmed once on the 7 test pages (62 cells, exact match, Wilson 95%):

| | clean scan | cast | shadow | low contrast | combined |
|---|---|---|---|---|---|
| raw gray | 58% | 58% | 39% | 55% | 21% |
| Reinhard to gray | 58% | 58% | 61% | 58% | 59% |
| gray + cell stretch | 57% | 55% | 60% | 59% | 49% |

`contrast_match` is the gray-level version of that Reinhard step; on validation it was within 2 points of full Reinhard in every condition. The shadow gain is likely but its intervals touch; the combined gain is clear. The degradations are simulated, not real phone photos; the intervals are 20+ points wide; the reader was not retrained with the preprocessing; held-out numbers in `metrics` describe the reader on gray input, not on any normalization. Reproduce with `work_phaseA/preproc_test.py`.

`python cardpack.py normalize PACK --version N --default METHOD --scans IMG...` writes a new pack version with this block (reader, grid, fields and metrics copied unchanged). Studio's trainer adds it automatically to packs it builds (`contrast_match`, reference from the aligned scans it trained on; `flatten` when fewer than 10 scans are available).

## Use

```sh
python export_anc.py                          # writes out/anc_v3.cardpack from the app's current model assets
python cardpack.py validate out/anc_v3.cardpack
python test_cardpack.py                       # round trip, parity with the app asset, and 10 rejection cases
```

`anc_v3` is the reader the app ships today. It has no held-out evaluation, so every field in it is `needs-review`.
