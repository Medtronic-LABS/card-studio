# Card Studio

A local tool for building OCR models that read handwritten health cards: register a card layout, label its cells, train readers on different architectures, measure per-field accuracy on unseen pages, and export the model to the phone app (`uhis_lf_mobile`) as an offline **card pack**. It is card-agnostic, so other programmes can add their own cards and data.

One process on one machine: a web UI, a JSON API and the Python training and export pipeline. Everything binds to `127.0.0.1`. There are no cloud OCR or LLM calls, and no image leaves the machine.

> **Privacy.** This repository holds **code and documentation only**. The system was built on real patient records, which are never committed: no scans, crops, labels, trained weights, packs, notebooks or PDFs. `tools/leakcheck.py` enforces this with an allowlist, and `.gitignore` keeps local data out.

## Status

_Aggregate numbers from the author's own labeled data, updated 2026-11-13. Held-out = pooled 5-fold cross-validation split by page._

| | |
|---|---|
| Card types / pack versions | 3 / 8 |
| Saved templates | 6 |
| Labeled cells | 369 on 49 pages |
| Training runs / experiment records | 5 / 4 |
| Fields that meet the ship gate | 4 of 22 (anc v8) |
| Held-out exact match, latest run | 31% (95% 27% to 35%), 546 cells |
| Held-out character error rate | 15.0% |
| Calibration error (ECE) | 38.5 points |
| Under the app's flag rule | 52% auto-accepted at 39% accuracy; silent errors 31.7% of cells |


## Components

| Component | Path | Stack | Role |
|---|---|---|---|
| Web UI | `studio/static/` | vanilla JS (one file per tab), [Tabler](https://tabler.io) CSS vendored, no build step | cards, layouts, scans, labelling, review, training, model quality, playground, experiment tracking |
| API server | `studio/server.py` | stdlib `http.server` (threaded), JSON, 101 routes, OpenAPI at `/openapi.json` | every UI action; usable by other tools |
| Card and scan pipeline | `studio/detect.py`, `scans.py`, `gridconv.py`, `deskew.py`, `cleanup.py`, `subcells.py` | OpenCV, NumPy | layout detection, template matching (SIFT + RANSAC), deskew, grid cutting, line removal, ink gate, two-line cell splitting |
| Trainer | `studio/trainer.py`, `work_phaseA/` | PyTorch (CPU or Apple `mps`) | synthetic pretraining, fine-tuning, cross-validation or fixed split, per-field ship gate, pack export |
| HTR engine | `htr/` | PyTorch, pure-Python spec layer | architecture catalog and presets, Bengali text and vocabulary, dataset pipeline, training loop, mobile export (ONNX, INT8 PTQ/QAT, TFLite backends) |
| Card pack | `cardpack/` | zip + JSON Schema | build, read and validate `.cardpack` files ([`CARDPACK.md`](cardpack/CARDPACK.md)) |
| Experiment tracking | `studio/mlflow_sync.py`, `studio/sysmon.py` | MLflow 3 in its own venv | runs, metrics, curves, system metrics, traces, checkpoints, ONNX models, registry |
| Tools | `tools/` | Python | leak check, OpenAPI generator, README generator, publish, on-device benchmark |

## Pipelines

Reading a card (same steps in Studio and in the phone app):

```
photo ─► normalize ─► match template (SIFT + RANSAC, inlier floor) ─► warp to template space ─► cut cells from grid.json
      ─► line removal + ink gate (empty cells skipped) ─► [two-line layouts: split into 2 pieces]
      ─► reader (CRNN, ONNX) ─► field-masked CTC decode ─► grammar / range decode ─► value + confidence ─► flagged if below threshold
```

Building a reader:

```
blank card + grid ─► synthetic cells (public digit sets drawn on real empty cells, grammars, layouts, photo damage) ─► pretrain
labelled cells ─► fine-tune per fold ─► held-out reads ─► per-field Wilson interval ─► ship / needs-review ─► final reader on all pages ─► .cardpack
```

## Reader

- **Input:** grey cell resized to height 48, padded to width 192, scaled to [-1, 1]. **Output:** CTC logits `[T=48, B, 129]` over a fixed class list (`model_meta.json`, hash-checked by packs).
- **Decoding:** greedy CTC with a per-field character mask (`number`, `date`, `bp`, `mark`, `text`). Confidence is the minimum masked softmax over emitted characters. Optional grammar decoding (`studio/constrained.py`, `cardpack/grammar.py`) scores every valid string of the field (date formats, `sys/dia` with systolic above diastolic, ranged integers and one-decimal values) by CTC likelihood.
- **Two-line cells** (`subcells.py`): a date stacked over its year or a BP either side of a printed diagonal is split into two pieces, each read as one line, then joined.
- **Architectures** (`htr/presets.py`, editable as JSON or a custom module in `htr/custom/`):

| Preset | Body |
|---|---|
| `crnn` | shipped default: 4 conv + BN blocks, 1-layer BiLSTM 128, about 0.54M parameters |
| `crnn-tiny`, `crnn-base`, `crnn-large` | depthwise-separable CRNNs, small to large |
| `big-crnn` | 64-128-256-256 conv, 2-layer BiLSTM 288, about 4.3M parameters |
| `attn` | same convs, 4-layer Transformer encoder, about 5.1M |
| `cnn-transformer`, `svtr-tiny`, `mobilenetv3-small`, `vgg7-bigru` | alternative backbones and sequence models |

The Architecture tab shows the tensor shapes per layer, export compatibility per backend, and a measured on-machine speed and size before training.

## Training and evaluation

- **Starting weights** (`studio/pretrained.py`): `legacy` (4,000 stitched digit strings) or weights from `pretrained.py make NAME`, pretrained on synthetic cells from `studio/synthgen.py`. Digit sources come from `data/digits.csv` (`CARDSTUDIO_DIGIT_SOURCES`). Weights for a different class list or a changed file are refused. Measured on ANC (369 cells, page split): `legacy` 72% vs generator v2 77% (sign test p = 0.006).
- **Fine-tuning:** Adam, field-masked CTC loss, class-balanced sampling, augmentation (rotation, shift, shear, scale, brightness, blur, noise, erasing), early stopping on exact match, checkpoints every N epochs. All values in a `settings.json` (`trainer.py --settings`), validated live by `POST /api/train/settings/check`.
- **Evaluation:** pooled 5-fold cross-validation split by page, or by writer when at least 5 writer codes exist (`studio/cards/<card>/writers.csv`). Alternatively a fixed train/validation/test split (`--val-frac`, `--test-frac`) where only the test part counts.
- **Ship gate:** a field ships when the lower bound of its 95% Wilson interval reaches the target (default 85%) on at least `min_n` (default 20) held-out cells. Otherwise it stays needs-review and the app asks a person.
- **Run control:** Stop (save and exit), Resume (new process from checkpoints), Pause (`PAUSE` file: folds hold at the end of an epoch with the process alive).
- **Quality analysis** (Model quality tab): failure browser, calibration (ECE, recalibration), risk-coverage, confusions, flag-policy tuner, provenance, paired comparison between runs (`analysis.py`, `mlstats.py`).

### Test sets

A card can hold several named test sets (`studio/testset.py`, `cards.make_holdout`). Each is drawn once, by whole writers when writer codes exist, and no training, tuning or comparison reads its pages.

- `--role forgetting-slice`: a set drawn from cells an earlier reader trained on. Its score is indicative only: it shows whether a new reader got worse on old cards.
- `--source scan`: a set drawn only from card-scan pages. A scan label counts only once a reviewer approved it, so this set holds reviewer-verified cells. It is the gate for a new reader once 20 or more writers have scans.
- `extend`: puts a share of the writers who are new since the set was drawn into it. No page and no writer already placed is moved, so an earlier reader stays clean of the pages it is scored on. It needs at least 5 new writers.

### Promoting a new reader

`studio/promote.py compare CANDIDATE_RUN BASELINE_RUN` pairs the two runs' cross-validation reads cell by cell and writes `promotion.json` and `promotion.md` into the candidate's run folder.

- **Comparable runs.** Both are runs of the same card that start from the same base weights (the pretrained reader, not the shipped pack, which has already seen the older labels): the baseline on the labels before the new data, the candidate on old plus new. Runs that start from different weights or networks are refused.
- **Pass.** On number, date and BP cells the candidate wins by a one-sided exact McNemar test at 0.05, with at least 10 cells the two runs read differently. Tick fields are left out of this test: they are near 100% and would hide the result.
- **Block.** Any field, or any named test set, where the baseline wins by the same test.
- **Watch.** A field or set that is down by more than 2 points without that being significant is listed for the approver; it does not block.
- **Approve.** `approve CANDIDATE_RUN --by INITIALS` records who signed. A gate that did not pass needs `--override "why"`. Nothing is published or uploaded: installing the pack on a phone stays a manual step.
- **Page-level test.** `CARDSTUDIO_GATE=2` decides both questions by page instead of by cell (`promote.page_signflip`): a page's cells are read well or badly together, so the cell-level test overstates the evidence. Each page contributes one number, its candidate-right count minus its baseline-right count, and the pages' signs are flipped at random to see how often the total is at least what was observed. Both p-values are in every record; the default gate is unchanged.

### Retraining loop

`python studio/retrain_loop.py --card CARD [--dry-run] [--manual] [--no-sync]` runs one pass and stops before any approval.

1. **Sync.** Lists the object store the card-scan datasets are exported to and downloads the parts not imported yet (`studio/bucket_sync.py`). Off unless `CARDSTUDIO_DATASET_URL` is set. Read-only: the module lists and downloads, nothing else.
2. **Purge.** Scans the store lists in `purged.json` lose their labels, crops, review rows and reader reads here.
3. **Import.** Each part goes through the card-scan importer; the zip is deleted afterwards.
4. **Trigger.** A run starts only when enough newly approved labels exist. Imported scan labels are pending until a reviewer approves them, so new data alone never starts a run.
5. **Train and compare.** Two cross-validation runs from the same base weights (candidate: today's labels; baseline: the previous snapshot's pages), then the promotion check above.

The pass never approves, builds a pack or uploads. `--dry-run` lists what steps 1 to 4 would do and changes nothing. One heavy job runs at a time: the loop and Studio's Train button share a lock file. `GET /api/loop/status` returns the last pass; `POST /api/loop/run` starts one.

A month may carry a manifest (`<yyyy-mm>.json`: each part's name, bytes and sha256). When it does, only listed parts are taken and each must match; `CARDSTUDIO_DATASET_REQUIRE_MANIFEST=1` refuses a month without one. The sync needs `boto3`, installed only on the machine that runs the loop. Do not point it at a bucket before the data owner has approved the use.

### Reading what the app reads

The app erases a cell's printed ruled lines before its reader sees it (`anc_reader.dart`; `cleanup.remove_lines` is the same step). Readers so far were trained on stored crops with the lines left in. On the card's labelled cells the shipped reader gets 90% of number, date and BP cells right on stored crops and 48% on the app's input (pages it trained on, so both are high; the gap is the point).

- `CARDSTUDIO_TRAIN_INPUT=app` trains and cross-validates on the app's input instead (lines erased, width rounded as the app does). Default `crops`.
- The review screen's own reads (card-scan evidence) always read cells the app's way.
- `studio/tests/test_app_input.py` writes the app's steps out again from the Dart source and checks the Python paths against them.

### Scoring a reader the way the app runs it

The phone app is fixed; a reader has to work with it as it is. `studio/appscore.py` follows the app step by step, and its docstring names the Dart file each step comes from: a field of kind `text` is never read; lines are erased at the app's own span (0.6, whatever the pack says); the ink gate decides which cells reach the reader; a ranged one-line number is decoded by its grammar whatever the pack says, with a greedy fallback; a value reaches the visit form when it parses; and the health worker is told to check a field only when it is `bp` or `visit_date`, when the value is outside what the field can hold, or when confidence is under 0.4. The pack's `min_confidence`, `status` and `fallback.json` play no part in what the worker sees.

- `python studio/appscore.py run RUN [--blank N]` reads a run's held-out cells that way, each by the fold that never saw its page, and counts per field: exact reads, values that reach the form, wrong values, and wrong values nobody is told to check (silent). `--blank` adds cells the scanner found no ink in, to count values invented on empty cells.
- `python studio/appscore.py compare CANDIDATE_RUN BASELINE_RUN` compares two readers as the phone runs them: a page-level test on number, date and BP cells, the same on numbers alone, and no more silent wrong values than the baseline.
- `python studio/appscore.py parity PACK CARD.png LOG` checks the scorer against the app itself: the app's debug reader (`lib/local_reader_debug_main.dart`) logs every cell it reads and dumps the aligned card; Studio reads the same card and the two are compared cell by cell. A difference counts as a mismatch only when the read is stable; a read that changes when the cell's pixels move by a grey level or two cannot be the same on two image libraries and is reported as fragile.

### A pack for the app as it is

`docs/app-contract.md` lists what the app's parser and reader require of a pack. `python cardpack/app_contract.py PACK` checks a finished pack against it, and `cardpack.validate(path, app_compat=True)` includes it. Run it on the final file, after re-keying.

`python cardpack/app_pack.py SRC.cardpack DST.cardpack --version N --name "..." [--manual FIELD,...] [--manual-kinds number,date,bp] [--reads RUN/app_reads.json]` makes the pack the app takes from the pack a training run wrote: the fields get the names the app asks for, the named fields (or kinds) are set to manual entry, the manifest's held-out numbers become the app-exact ones, and a pack with contract findings is not written. A manual field is a field of kind `text`: the app does not read it and leaves the cell for the health worker. That is how a field whose reads are not yet shown to be safe is kept off the form without changing the app; a later pack reads it again by not naming it.

### Gold labels

Almost every number, date and BP label a card has was written by a model. `studio/gold.py` builds the set that says what the cards really say:

- `python studio/gold.py freeze CARD` reserves every scanned page with at most 3 labeled cells as the test set `gold`. No training run can read a gold page.
- Review tab, "Gold set (blind reading)": one crop at a time and nothing else (no label, no model read, no other reader's answer). A reader types what the cell says, or marks it empty or unreadable. A cell's gold label is the answer two readers gave independently; a third settles the cells the first two differ on.
- `python studio/gold.py report CARD` shows how often two readers agree (and Cohen's kappa) and what is left for a third reader.
- `python studio/gold.py score CARD PACK.cardpack --by INITIALS` reads the gold cells with a pack's reader the way the app does and says, field by field, whether the app may read it: at least 140 gold cells on 30 pages, and a 95% upper bound (pages resampled) of at most 5 silent wrong values per 100 (3 for haemoglobin and glucose) with at most 30 checks per 100. Every look is logged.
- Model-made labels never score: gold decides.

### Accuracy experiments (stage A4)

`python studio/a4exp.py run [--only base,applines,lookalike,layouts]` pretrains the same network on the same number of synthetic cells with one thing changed, fine-tunes each by cross-validation on the same folds, and compares each with `base` cell by cell (the promotion gate's test). Conditions: look-alike digit swaps (1/2, 7/9, 5/6, 3/7, 4/9), three times as many stacked dates and diagonal pressures, training on the app's input, and training on the app's input with only full-length lines erased (`CARDSTUDIO_LINE_SPAN=0.9`). Results: `studio/experiments/a4/summary.json`. `python studio/a4exp.py phone` reads every finished condition again with its own fold weights on what the phone feeds the reader and compares each with base read the same way (`phone.json`): that is the comparison that predicts the phone.

`python studio/crosscheck.py measure --run RUN` scores the cross-visit checks (a date earlier than an earlier visit's, a date that does not exist, a ranged number that jumps by more than half its range between visits) on held-out reads. They are flags only.

### Flag thresholds from outcomes

A pack's fields carry a `min_confidence` (a fixed 0.7, or 0.5 for tick boxes). The app's ANC and NCD readers do not use it today: they flag at a fixed 0.4 (see "Scoring a reader the way the app runs it"), so an adopted policy changes nothing a health worker sees until the app honours the pack's value. `python studio/flagpolicy.py propose --run RUN` picks, per field, the threshold with the best reward over that run's held-out reads: a caught error +1, a needless check -0.2, a silent error -5 (`--silent-cost`, `--check-cost`). A change is proposed only when its gain, resampled over pages, has a 95% lower bound above zero. `--outcomes FILE.json` takes outcomes from elsewhere, such as app scans once their corrections come back, so the same rule follows the reader month by month. Nothing changes the reader's weights.

`python studio/flagpolicy.py adopt CARD --run RUN --by INITIALS` records a person's decision in `studio/cards/<card>/flag_policy.json`. A new pack uses it only when `CARDSTUDIO_FLAG_POLICY=1`, and its manifest then says which thresholds came from it and who adopted them.

### Card-scan labels

A card-scan bundle (`studio/import_scans.py`) carries, per cell, the value the health worker left unchanged or typed in the app. Nobody has checked that value against the card, so:

- Every imported scan label arrives **pending**, with its origin (`unchanged` or `corrected`) kept beside it. Only a reviewer approves it (`studio/review.py`).
- `cards.labels` returns a scan label only once it is approved, so training, cross-validation scores, the ship gate and comparisons leave unreviewed scan labels out.
- `trainer.py --scan-labels agreed` also trains on unreviewed scan labels the evidence agrees on: the model's votes agree, and this Studio's reader or the digit referee reads the same, and neither reads something else. `--scan-labels all` trains on every unreviewed one. Either way their reads go to `cv_predictions_unscored.json` and count in no score. Keep the default until the audit says agreed labels are right often enough.
- **Digit referee** (`studio/referee.py`): an independent classifier of single Bengali digits (a small ResNet trained on NumtaDB and BanglaDigit, never on card cells). It splits a number, date or BP cell into glyphs and reads them; its verdict on a label is match, differ, or unsure (when the glyph count does not match the label's digits). Its weights are not in the repository: set `CARDSTUDIO_REFEREE` to the `model.pt`, or place it at `studio/referee/model.pt`. Without them there is simply no referee column.
- **Audit** (`studio/audit.py`): `python studio/audit.py draw CARD [--n 250]` samples labels the health worker left unchanged, by field and by agreed or not; they appear on the Review tab as "Audit sample". `python studio/audit.py report CARD` shows how often reviewers kept them. Agreed labels may train unreviewed once the 95% lower bound of the share kept is at least 0.90 (about 37 decided agreed cells with none changed).
- **Review** tab, "Card scans from the app": each waiting cell with its crop, what the app reported, the online model's reads, and this Studio's own reader's read (`studio/scan_review.py`). Cells whose reads disagree come first. The reviewer types what the card says and presses **Save and approve**; that label is kept if the same bundle is imported again.

## Card pack

A `.cardpack` is a zip with `manifest.json`, `template.png`, `grid.json`, `fields.json`, `reader.onnx`, `fallback.json` and optionally `reader.tflite`. Every file is sha256-hashed in the manifest. The app refuses a pack whose hashes, class list or held-out evidence do not check out. Packs are versioned per card; a new card is a new pack, not new app code. Format and rules: [`cardpack/CARDPACK.md`](cardpack/CARDPACK.md).

## API

- Base `http://127.0.0.1:8770`. JSON in and out. Swagger UI at `/api/docs` (vendored, offline), spec at `/openapi.json`, generated from `server.py` by `tools/gen_openapi.py` (a test fails when it is stale). The spec lists routes and path parameters, not bodies.
- **Request guard** (`request_problem`): `Host` must be `127.0.0.1:<port>` or `localhost:<port>` (DNS rebinding), `Sec-Fetch-Site` must be same-origin or none, and `POST` must carry `X-Card-Studio: 1`, a same-origin `Origin` and a body under the size limit.
- `/mlflow/*` is a streaming reverse proxy to the local MLflow server, with the same Host and origin checks but without the custom header, which MLflow's own pages cannot send.

## Experiment tracking (MLflow)

MLflow runs in its own virtualenv; Studio and the trainer never import it.

```sh
python3 -m venv studio/.venv-mlflow && studio/.venv-mlflow/bin/pip install mlflow psutil onnx onnxruntime
python studio/mlflow_sync.py sync          # log new or changed runs (studio/runs) and experiment records
python studio/mlflow_sync.py import DIR    # every DIR/**/mlflow_record.json (experiments outside the trainer)
python studio/mlflow_sync.py ui            # MLflow on http://127.0.0.1:8790/mlflow/ (port 5000 is AirPlay on macOS)
```

The **Experiment tracking** tab starts MLflow, logs new runs in the background and embeds the UI through the `/mlflow/` proxy. A training run is logged when it ends (`CARDSTUDIO_MLFLOW=0` disables it). Store: `studio/mlflow.db` (SQLite) and `studio/mlruns/`, both gitignored.

| MLflow view | Content per run |
|---|---|
| Overview | description (model, starting weights, held-out score with interval, ship status, per-field table), parameters (card, preset, seed, architecture, recipe `hp.*`, augmentation `aug.*`) |
| Model metrics | `cv.exact`, `cv.lo`, `cv.hi`, `cv.cer`, `fields.shipped`, `field.<row>.*`, and per-fold curves `fold<k>.loss / val_exact / val_cer / lr` by epoch |
| System metrics | `system/cpu_utilization_percentage`, memory, process memory, threads and Apple GPU memory, sampled every 5 s during training by `studio/sysmon.py` (needs psutil) |
| Traces | spans written from `traces.json` records (for example per-cell preprocess, model forward, CTC decode, grammar decode) |
| Artifacts | `train_config.yaml`, run files, best checkpoint per fold, exported reader. Predictions, labels and crops are never logged |
| Models / registry | the ONNX reader as a logged model; records may set `register_as` for the model registry |

Outside records (`mlflow_record.json`) take `name`, `run_name`, `description`, `experiment`, `experiment_description`, `params`, `metrics`, `curves`, `config`, `artifacts`, `checkpoints`, `system`, `traces`, `model`, `register_as`.

## Setup

Studio runs on macOS, Linux or Windows with Python 3.12 (CI uses 3.12 on Ubuntu). Everything binds to `127.0.0.1`; nothing needs a cloud account.

### 1. Clone and create a virtualenv

```sh
git clone https://github.com/Medtronic-LABS/card-studio && cd card-studio
python3.12 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # Studio and card-pack tools
```

### 2. Optional extras (install only what you use)

| For | Install |
|---|---|
| Training, pretraining, export bench, the `htr` tests | `pip install torch` (Apple GPU: set `CARDSTUDIO_DEVICE=mps`) |
| Experiment tracking tab | `python3 -m venv studio/.venv-mlflow && studio/.venv-mlflow/bin/pip install mlflow psutil onnx onnxruntime` |
| TFLite reader in packs | `python3 -m venv studio/.venv-tflite && studio/.venv-tflite/bin/pip install tensorflow onnx onnxruntime numpy` |
| Shared labelling | `python3 -m venv studio/.venv-labelstudio && studio/.venv-labelstudio/bin/pip install label-studio`, then `python studio/labelstudio.py start` |
| Phone benchmark | Android platform tools (`adb`) on `PATH` and a phone with USB debugging |

MLflow, TFLite and Label Studio each live in their own virtualenv so Studio and the trainer never import them.

### 3. Start Studio

```sh
python studio/server.py              # http://127.0.0.1:8770  (--port to change)
```

| Address | What |
|---|---|
| `http://127.0.0.1:8770` | Studio |
| `http://127.0.0.1:8770/api/docs` | Swagger UI for the API |
| `http://127.0.0.1:8770/mlflow/` | MLflow through Studio's proxy (MLflow itself on port 8790) |
| `http://127.0.0.1:8780` | Label Studio, when started |

Studio starts empty on a fresh clone. Work through **Cards** in order: template, grid, scans; then label, train and export a pack (see [Adding a new card](#adding-a-new-card)). A synthetic pack for tests is in `cardpack/synthetic.py`.

### 4. Your data stays local

Everything Studio creates lives in gitignored folders: `data/`, `work/`, `studio/{runs,uploads,templates,cards,datasets,pretrained,experiments,...}`, `cardpack/out/`, and every image, PDF, CSV, notebook, weight and pack file. Never force-add them. Training digit data goes in `data/digits.csv` (columns `path,label,source,split`, paths relative to `data/`).

### 5. Settings (environment variables)

| Variable | Default | Effect |
|---|---|---|
| `CARDSTUDIO_DEVICE` | `cpu` | torch device for training; `mps` trains on the Apple GPU (other devices are passed to torch untested) |
| `CARDSTUDIO_FOLD_WORKERS` | `5` | parallel cross-validation folds; use `1` for a large network on the GPU |
| `CARDSTUDIO_NUMERAL_POOL` | `bangla` | synthetic digit pool: `bangla`, `latin` (MNIST) or `digits` (`data/digits.csv`) |
| `CARDSTUDIO_DIGIT_SOURCES` | `mnist,bangladigit-20k,numtadb` | sources read from `data/digits.csv` by the `digits` pool |
| `CARDSTUDIO_TRAIN_INPUT` | `crops` | `app`: train and cross-validate on what the app feeds its reader (printed lines erased) |
| `CARDSTUDIO_FLAG_POLICY` | off | `1`: a new pack takes each field's `min_confidence` from the card's adopted flag policy (`flagpolicy.py adopt`) |
| `CARDSTUDIO_GATE` | `1` | `2`: the promotion check decides by page (sign-flip test) instead of by cell |
| `CARDSTUDIO_REFEREE` | `studio/referee/model.pt` | the digit referee's weights (review evidence only; without them no referee reads) |
| `CARDSTUDIO_DATASET_URL` | unset (sync off) | `s3://<bucket>/<prefix>` the card-scan datasets are exported under; with `CARDSTUDIO_DATASET_ENDPOINT` (https, or this machine), `_REGION`, `_ACCESS_KEY`, `_SECRET_KEY`, `_REQUIRE_MANIFEST` |
| `CARDSTUDIO_MLFLOW` | on | `0` stops logging training runs to MLflow |
| `CARDSTUDIO_STUDIO_DIR` | `studio/` | studio folder whose runs and experiments MLflow logs |
| `CARDPACK_SYNTHETIC` | unset | `1` makes the pack tests use the synthetic pack |

Secrets go in a local `.env` (gitignored; the leak check refuses any `.env*` file).

### 6. Tests (the same steps as CI)

```sh
python tools/leakcheck.py .                             # nothing patient-like or secret in the tree
CARDPACK_SYNTHETIC=1 python cardpack/test_cardpack.py   # pack format
python cardpack/test_grammar.py                         # field grammar decoding
python cardpack/test_app_contract.py                    # the app contract and the app-pack builder
python -m unittest discover -s studio/tests             # backend
python -m unittest discover -s tools -p "test_*.py"     # tools, leak check
```

Run `python tools/leakcheck.py .` before every commit; it checks the whole tree, including untracked files, so run it on a clean clone or a worktree. Tests that need `torch`, `adb` or `htr/data` fail where those are missing (CI has none of them, see [Limits](#limits)).

### 7. Troubleshooting

- **Port 5000 busy on macOS:** AirPlay uses it, which is why MLflow runs on 8790.
- **"MLflow is not running" on `/mlflow/`:** open the Experiment tracking tab or run `python studio/mlflow_sync.py ui`.
- **`No module named 'htr.data'` on a fresh clone:** `.gitignore` has `data/`, which also matches `htr/data/`; copy that package from a working checkout.
- **Leak check flags an absolute home path:** use paths relative to the file (`Path(__file__).resolve().parent`) or a command-line argument.

## Command line

| Command | Does |
|---|---|
| `python studio/scans.py add auto FOLDER` | match, straighten and cut a batch of scans or PDFs |
| `python studio/trainer.py RUN --card CARD [--settings S] [--val-frac F --test-frac F] [--scan-labels approved\|all] [--resume]` | train, gate and export outside the UI |
| `python studio/testset.py reserve CARD [--name N] [--role gate\|forgetting-slice] [--source scan]` / `extend CARD` / `score CARD [RUN] [--set N]` / `status CARD` | reserve, grow and score held-out test sets |
| `python studio/flagpolicy.py propose --run RUN` / `adopt CARD --run RUN --by INITIALS` | per-field flag thresholds chosen by reward from held-out reads; a person adopts them |
| `python studio/audit.py draw CARD [--n 250]` / `report CARD` | sample unchanged card-scan labels for a reviewer, then measure how often they were right |
| `python studio/retrain_loop.py --card CARD [--dry-run] [--manual] [--no-sync]` | one pass of the retraining loop: sync, purge, import, train when triggered, compare; stops before approval |
| `python studio/promote.py compare CANDIDATE_RUN BASELINE_RUN` / `approve CANDIDATE_RUN --by INITIALS [--override WHY]` | check whether a candidate reader beats a baseline cell by cell; a person signs the decision |
| `python studio/appscore.py run RUN [--blank N]` / `compare CANDIDATE BASELINE` / `parity PACK CARD.png LOG` | score a reader the way the phone app reads, fills and flags; compare two readers that way; check the scorer against the app's own debug reader |
| `python cardpack/app_contract.py PACK` | will the app as it is load this pack and read it as scored? |
| `python cardpack/app_pack.py SRC DST --version N --name NAME [--manual F,...] [--manual-kinds K,...] [--reads FILE]` | the pack the app takes: re-keyed, chosen fields left for manual entry, app-exact evidence, contract-checked |
| `python studio/gold.py freeze CARD` / `status CARD` / `report CARD` / `score CARD PACK --by INITIALS` | the gold set: reserve its pages, follow the blind reading, score a pack on it field by field |
| `python -m studio.import_scans BUNDLE.zip` | import a card-scan training bundle: align each photo, cut the visit's cells, queue the labels for review |
| `python studio/pretrained.py make NAME` / `list` | build or list synthetic starting weights |
| `python studio/tflite_export.py add PACK.cardpack` | add a TFLite reader to a pack |
| `python studio/labelstudio.py start` | optional local Label Studio for shared labelling |
| `python studio/mlflow_sync.py sync / import DIR / ui / status` | experiment tracking |
| `python tools/gen_openapi.py` | regenerate the OpenAPI spec after adding a route |
| `python tools/benchmark_device.py` | push a `.tflite` reader to a phone over adb and time it |
| `python tools/publish.py` | refresh README numbers, run leak check and tests, commit and push |

## Adding a new card

1. Template: one flat image of the blank card, same capture type as the scans it will match. Fix detected cells, name the label cell of each field.
2. Grid: `ruled-columns-v1` (a field per row, a column per visit) or `ruled-rows-v1` (a visit per row).
3. Field kinds (`number` with range, `date`, `bp`, `mark`, `text`) and layouts (`single`, `stacked`, `diagonal`) before labelling: they decide the character mask and decoding.
4. Add filled scans with writer codes, label at least 10 pages, train, and export the pack. Fields below the gate stay needs-review in the app.

## Repository layout

```
studio/        server.py (API + UI), trainer.py, synthgen.py, pretrained.py, detect.py, scans.py, subcells.py, constrained.py,
               analysis.py, mlstats.py, history.py, experiments.py, review.py, autotrain.py, mlflow_sync.py, sysmon.py, ...,
               static/ (index.html, js/ per tab, vendor/), tests/
htr/           HTR engine: catalog.py, spec.py, presets.py, text.py, vocab.py, custom/, data/, eval/, export/, nn/, train/
cardpack/      CARDPACK.md, schema/, cardpack.py (build, read, validate), grammar.py, synthetic.py
work_phaseA/   reader definition, training recipe, evaluation scripts (code only)
tools/         leakcheck.py, gen_openapi.py, update_readme.py, publish.py, benchmark_device.py
docs/          architecture.md, shared-reader-plan.md, digit-reader-plan.md, status.json
```

## Limits

- Evidence comes from a small labelled set; most fields have under 40 held-out cells, so differences of a few points are noise. ANC pages have no writer codes, so figures are split by page and likely overstate accuracy on a new writer.
- Labels are team-reviewed machine suggestions, not verified readings; no field is verified yet.
- The phone app is not in this repository; phone-photo accuracy has not been measured on labelled phone photos. The app reads `ruled-columns-v1` grids only so far.
- A new card copies the ANC card's matching and clean-up settings; they are not tuned for other cards.
- A colour phone photo used as the template did not match photocopied scans of the same card: use the same capture type.
- `.gitignore` has `data/`, which also matches `htr/data/`, so that package is missing from fresh clones and its tests fail there.
- License: not chosen yet. Until a `LICENSE` file is added, all rights are reserved.
