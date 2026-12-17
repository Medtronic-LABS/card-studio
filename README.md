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

## Setup and tests

```sh
pip install numpy opencv-python onnxruntime pillow pypdfium2 jsonschema    # Studio
pip install torch                                                          # training
python -m venv studio/.venv-tflite && studio/.venv-tflite/bin/pip install tensorflow onnx onnxruntime numpy   # TFLite reader only
python studio/server.py [--port 8770]
```

```sh
CARDPACK_SYNTHETIC=1 python cardpack/test_cardpack.py   # pack format
python -m unittest discover -s studio/tests             # backend
python -m unittest discover -s tools                    # leak check
python tools/leakcheck.py .                             # nothing patient-like in the tree
```

Studio starts empty on a fresh clone. A synthetic pack for tests is in `cardpack/synthetic.py`.

## Command line

| Command | Does |
|---|---|
| `python studio/scans.py add auto FOLDER` | match, straighten and cut a batch of scans or PDFs |
| `python studio/trainer.py RUN --card CARD [--settings S] [--val-frac F --test-frac F] [--resume]` | train, gate and export outside the UI |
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
