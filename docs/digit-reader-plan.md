# A stronger Bengali digit reader, and how to measure card accuracy without a Bengali reader on the team

Status: plan. Part of the offline card reader epic (Medtronic-LABS/leapwell#23, Jira LEAP-267). Builds on `docs/shared-reader-plan.md`.

## Why

The offline reader's number fields (pulse, weight, date, glucose, BP) have no verified labels, and nobody on the team reads Bengali. We tried a Claude reader as a stand-in and measured it on isolated NumtaDB digits with known labels: **70% blind, 66% with a reference chart** on the 167 glyphs whose labels are trustworthy (it confuses 1 with 2, 6 with 5, 9 with 1/2/3; digit 1 was right 6 of 18 times and digit 9 once in 16). It cannot referee. The small digit CNN we had scored 85% on its own random hold-out; it is two conv layers trained for 5 epochs, and it was trained on mislabeled data (below). Published NumtaDB results are well above that, so there is room.

**Data bug found on the way (fixed locally in `data/`, which is not tracked):** the digit list builder looked images up by filename only. NumtaDB training CSVs name files (`a00000.png` ...) that also exist in the testing folders, so 12,857 of the 72,045 NumtaDB rows (18%) paired a label with the wrong (test) image. The correct training images exist; the builder now takes the image from the CSV's own folder. Anything trained on the old list (the old digit CNN, the mixed-digit pretraining behind the ANC fine-tune) had about 18% label noise in its NumtaDB part and should be retrained. The package has no labelled NumtaDB test set (only training CSVs), so evaluation below is leave-one-source-out, not the official test set.

A reliable digit classifier is useful three ways: a referee for ambiguous cells (is the first BP digit 1 or 2), a way to filter pseudo-labels, and a pretrained backbone for the string reader.

## What the literature says (checked via search, not all verified against full texts)

- Pretrained ImageNet CNN ensembles (ResNet-50, Inception-v3, EfficientNet-B0) report about 97% on NumtaDB ([Islam et al., arXiv 2209.13005](https://arxiv.org/abs/2209.13005)). Heavy for a phone and not needed for 28 to 40 pixel glyphs.
- Ensembles of CNNs are the strongest reported: about 99.3% ([cited in BDNet, arXiv 1906.03786](https://arxiv.org/abs/1906.03786), second-hand) and a 2025 claim of 99.97% for an InceptionV3, ResNet50, DenseNet121 ensemble (single source, protocol not checked). Treat both as claims to reproduce.
- Plain small CNNs reach about 96 to 97% ([Explainable-AI CNN paper, arXiv 2212.12146](https://arxiv.org/abs/2212.12146); a 2022 study at 96.7%).
- For digit strings, CTC segmentation-free models (CRNN, residual CNN plus RNN-CTC, [arXiv 1710.03112](https://arxiv.org/abs/1710.03112)) are the usual choice; a YOLO-style detector was reported to compare well against them and gives a shorter pipeline ([Hochuli et al., 2021](https://www.inf.ufpr.br/lesoliveira/download/eswa2021.pdf)). Transformers (SVTR-style) help on text lines but there are no on-device digit benchmarks I could find.

## Options considered

| Method | Role | Verdict |
|---|---|---|
| Current tiny CNN (2 conv, 5 epochs) | referee today | too weak (85%) |
| Small ResNet (about 0.3 to 1M params), strong augmentation, label smoothing, EMA | glyph classifier | **choose**: reported range 97 to 99%, runs on CPU in minutes, exports to ONNX |
| Ensemble of 3 to 5 such nets, test-time augmentation | referee | **choose** for the offline referee (not shipped in the app) |
| Pretrained ImageNet nets | glyph classifier | skip: heavy, no clear gain on small glyphs |
| Knowledge distillation (ensemble teacher, small student) | on-device glyph model | later, only if a glyph model ships in the app |
| CRNN plus CTC (current; htr presets `crnn-*`, `big-crnn`) | string reader on the phone | **keep**; initialise its conv backbone from the glyph net if it helps |
| Attention or SVTR-tiny presets (already in `htr/presets.py`) | string reader | try as one experiment after the glyph net, not first |
| Segmentation plus glyph classifier | cell-level referee | **choose** as a checker, not the shipped reader: split a cell into components, classify each, compare with the CRNN read |
| YOLO-style digit detector | string reader | out of scope for v1 (new export path, no labels for boxes) |

## Plan

### Phase 1: a trustworthy glyph classifier (about 2 days)
- Data: `data/digits.csv`. Train on NumtaDB `training-a..e` and BanglaDigit (80,000, labelled, Bengali only). The 200 calibration glyphs are excluded from training.
- Evaluation, reported with 95% Wilson intervals (no labelled official test set is available here):
  1. Leave-one-source-out on `training-a`, `c`, `d`, `e`: train without one NumtaDB source and test on it, a held-out-domain score closer to real card photos than a random split.
  2. The 167 calibration glyphs with trustworthy labels (Claude scored 70% blind).
  3. A random 3% hold-out for the final model, reported as optimistic (same writers).
- Model: small ResNet at 32x32, shear, rotation, scale, elastic jitter, blur, noise, random erasing, label smoothing, EMA, cosine schedule. Ablate depth and augmentation. Then a 5-seed ensemble and test-time augmentation.
- Report per-digit accuracy, the confusion matrix and calibration (expected calibration error), because the referee is used for triage and needs honest confidence.
- Ship rule for use as referee: at least 95% on the mean of the held-out sources and at least 90% on the worst one.

### Phase 2: use it on real card cells (about 2 days)
- Segmentation referee: split a cell into connected components, classify each glyph, compare with the CRNN read. Keep only agreements as extra pseudo-labels.
- Re-check the 31 ANC and 74 NCD BP pseudo-labels; drop those the referee disagrees with.
- Settle the 56 pulse cells and the month confusions (3 vs 7, 7 vs 9, 5 vs 6).
- Optional: pretrain the CRNN conv backbone from the glyph net and compare on the human-labelled cells.

### Phase 3: measure real card accuracy without a Bengali reader (about 2 days)
- Reviewer shape-matching tool (South Indian reviewers match single glyphs against a ০ to ৯ chart), with a calibration quiz on known NumtaDB glyphs first so reviewer accuracy is measured. Two reviewers per glyph; disagreements dropped.
- Range and decimal grammar decoding (pulse 50 to 150, weight 30 to 120, glucose one decimal, month 1 to 9, systolic above diastolic) and cross-visit consistency on one card.
- Ask the Bangladesh programme team for a few hours on `review.html`, and check whether the cloud scan path stores field workers' corrections (Jira LEAP-164) as verified labels.

## Risks
- NumtaDB is isolated, cleaner digits; real cells have ruled lines and touching digits. The referee can look better on public data than on cards, which is what Phase 3 measures.
- A second model that shares the same training data shares its bias; the referee is independent of the LLMs but not of NumtaDB.
- Published 99% figures may use looser splits than ours; we use held-out sources.

## Out of scope
Changing the 129-class CRNN charset, YOLO digit detection, shipping the glyph model in the app.
