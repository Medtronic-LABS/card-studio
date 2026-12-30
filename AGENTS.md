# Agent instructions: Card Studio

Card Studio is a local-first tool for reading handwritten health cards: define a card, label cells, train a reader, measure it on held-out pages and export a `.cardpack` for the phone app. Human setup guide: the **Setup** section of `README.md`.

## Hard rules (privacy)

The data behind this project is real patient handwriting. This repository holds code and documentation only.

- Never commit scans, crops, labels, CSVs, notebooks, PDFs, images (except `docs/screenshots/*.png` listed in the manifest), weights (`.onnx`, `.tflite`, `.pt`), packs (`.cardpack`), databases (`studio/mlflow.db`) or anything under `data/`, `work/`, `studio/runs/` and the other gitignored data folders. Never `git add -f` them.
- Never write absolute paths into a user's home folder (macOS, Linux or Windows), email addresses or secrets into tracked files. Use paths relative to the file (`Path(__file__).resolve().parent`) or command-line arguments.
- Run `python tools/leakcheck.py .` before every commit. It is an allowlist over the whole tree (untracked files included), so run it in a clean worktree; a finding fails CI.
- Never send card images, labels or patient data to any outside service. Everything binds to `127.0.0.1`.
- One exception to "no network", and it only reads: `studio/bucket_sync.py` downloads card-scan datasets from the project's own object store when `CARDSTUDIO_DATASET_URL` is set. Add no write call to it, keep its settings in the environment (never in a tracked file), and never put a bucket name, key or credential in a message, log or record.

## Setup

```sh
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # Studio and card-pack tools
pip install torch                        # only for training and the htr tests
python studio/server.py                  # http://127.0.0.1:8770
```

MLflow (`studio/.venv-mlflow`), TFLite (`studio/.venv-tflite`) and Label Studio (`studio/.venv-labelstudio`) each live in their own virtualenv; do not import them from Studio or the trainer. Ports: Studio 8770, Label Studio 8780, MLflow 8790 (5000 is AirPlay on macOS).

## Checks (same as CI, `.github/workflows/ci.yml`)

```sh
python tools/leakcheck.py .
CARDPACK_SYNTHETIC=1 python cardpack/test_cardpack.py
python cardpack/test_grammar.py
python cardpack/test_app_contract.py
python -m unittest discover -s studio/tests
python -m unittest discover -s tools -p "test_*.py"
```

CI installs no `torch` and no `adb`, and fresh clones lack `htr/data/` (the `data/` ignore rule matches it), so those tests fail in CI and on `main` already. Do not count them as regressions; do report any new failure.

## Where things go

- `studio/`: server (`server.py`, API + UI), trainer, synthetic data, MLflow sync; UI in `studio/static/` (one JS file per tab); tests in `studio/tests/`.
- `htr/`: handwriting recognition engine. `work_phaseA/`: reader definition, training recipe (`train.py`, `hpspec.py`).
- `cardpack/`: pack format (`CARDPACK.md`, `schema/`), `cardpack.py` (build, read, validate), `grammar.py`, pack-building scripts.
- `tools/`: leak check, OpenAPI generator, README generator, publish, device benchmark. `docs/`: architecture and plans.

## Conventions

- `README.md` is generated. Edit `tools/README.template.md`, then run `python tools/update_readme.py` (uses a running Studio for numbers, else `docs/status.json`) and copy `README.generated.md` over `README.md`, or render with `update_readme.render`.
- After adding or changing an API route, run `python tools/gen_openapi.py` to regenerate `studio/static/openapi.json`.
- Labels from card scans (`import_scans.py`) are never approved by code: they arrive pending, and only a reviewer's approval lets them train or score (`cards.labels`, `scan_labels`).
- New behaviour that changes existing results goes behind a setting that defaults to the old behaviour (see `CARDSTUDIO_*` variables in the README).
- Commit messages: Conventional Commits (`feat(scope): ...`, `fix`, `docs`, `chore`), with `Refs Medtronic-LABS/leapwell#<issue>` when there is an issue.
- Changes to card-studio features are also ported to the `frappe_card_studio` app (separate repository).
- Work on a branch and open a pull request; never push to `main` and never merge a pull request yourself.
