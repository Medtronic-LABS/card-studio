"""Writes notebooks/shared_reader_training.ipynb: the generic digit reader, built from data/digits.csv with card-studio's own training code.

    python3 tools/build_training_notebook.py

The notebook itself is not committed: this repo never tracks notebooks (their saved outputs contain card images; see tools/leakcheck.py and
.gitignore). Generate it locally, run it, and keep it local.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'notebooks' / 'shared_reader_training.ipynb'
OUT.parent.mkdir(exist_ok=True)

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md('''# Shared handwriting reader: build it from `data/digits.csv`

One generic reader for digit strings (digits, `/ . -`, tick marks) that every card pack can point to; the card layout (template, grid, field rules) stays per card.
See `docs/shared-reader-plan.md`. This notebook only calls card-studio's own code (generator, trainer, evaluation), so nothing is duplicated here.

**Steps:** 1 look at the labelled digits, 2 build the digit pool, 3 preview synthetic card cells, 4 pretrain the reader, 5 fine-tune on real cells, 6 score on human-verified cells only.

Training cells are switched off by default (`RUN_*` flags below). A pretraining run of 100,000 cells takes about 35 minutes on CPU.'''),
    code('''import os, sys, json, csv, random, subprocess, time
from pathlib import Path

ROOT = Path.cwd()
while not (ROOT / 'studio').is_dir() and ROOT != ROOT.parent:
    ROOT = ROOT.parent            # find the card-studio root whichever folder the notebook is started from
for p in (ROOT, ROOT / 'work_phaseA', ROOT / 'studio'):
    sys.path.insert(0, str(p))
os.chdir(ROOT / 'studio')

import numpy as np, pandas as pd, cv2
import matplotlib.pyplot as plt

# --- what to run (all off by default) ---
SOURCES = 'mnist,bangladigit-20k,numtadb'   # data/digits.csv sources to pretrain on (bangladigit-60k is the 20k augmented: do not add it)
N_IMAGES, EPOCHS = 100_000, 4               # synthetic cells and pretraining epochs
NAME = 'shared_v1'                          # name of the pretrained weights
CARD = 'anc_brac'                           # card to fine-tune on (anc_brac or ncd_brac)
RUN_PRETRAIN = False
RUN_FINETUNE = False
print('card-studio root:', ROOT)'''),
    md('## 1. The labelled digits'),
    code('''df = pd.read_csv(ROOT / 'data' / 'digits.csv')
print(len(df), 'rows')
display(df.groupby(['source', 'script', 'split']).size().rename('images').reset_index())

fig, ax = plt.subplots(4, 12, figsize=(14, 5))
for r, src in enumerate(['mnist', 'bangladigit-20k', 'numtadb', 'numtadb']):
    sub = df[(df.source == src) & (df.split == 'train')].sample(12, random_state=r)
    for c, (_, row) in enumerate(sub.iterrows()):
        a = ax[r, c]; a.imshow(cv2.imread(str(ROOT / 'data' / row.path), 0), cmap='gray'); a.set_title(f'{row.label}', fontsize=8); a.axis('off')
    ax[r, 0].set_ylabel(src)
plt.suptitle('rows: MNIST, BanglaDigit, NumtaDB, NumtaDB (title = label)'); plt.show()'''),
    md('''## 2. The digit pool

`synthgen.load_pool('digits')` reads `digits.csv`, flips white-on-black images and stretches grey paper to white, at most 5,000 images per digit per source.'''),
    code('''os.environ['CARDSTUDIO_NUMERAL_POOL'] = 'digits'
os.environ['CARDSTUDIO_DIGIT_SOURCES'] = SOURCES
import synthgen as G
pool = G.load_pool('digits')
print({d: len(v) for d, v in pool.by_digit.items()})

fig, ax = plt.subplots(10, 14, figsize=(14, 9))
rng = random.Random(0)
for d in range(10):
    for c, im in enumerate(rng.sample(pool.by_digit[d], 14)):
        ax[d, c].imshow(im, cmap='gray'); ax[d, c].axis('off')
plt.suptitle('pool, one row per digit 0-9'); plt.show()'''),
    md('''## 3. Synthetic card cells

Digit strings (numbers with decimals, dates, one-line and two-line blood pressure) drawn onto the empty cells of the real cards, then damaged (blur, noise, JPEG, a slight turn).'''),
    code('''bgs = []
for card in ('anc_brac', 'ncd_brac'):
    b = G.backgrounds(card); print(card, len(b), 'empty cells'); bgs += b
rng = random.Random(3)
fig, ax = plt.subplots(6, 2, figsize=(10, 7))
for i, a in enumerate(ax.ravel()):
    s = G.sample(rng, pool, bgs)
    img, lab, _ = G.pieces(s)[0]
    a.imshow(img, cmap='gray'); a.set_title(f"{s['kind']} / {s['layout']}: {lab}", fontsize=8); a.axis('off')
plt.tight_layout(); plt.show()'''),
    md('''## 4. Pretrain the reader

Uses `pretrained.make`, the same code behind `python studio/pretrained.py make`. Set `RUN_PRETRAIN = True` above to run it (about 35 minutes for 100,000 cells on CPU).'''),
    code('''import pretrained
if RUN_PRETRAIN:
    t = time.time()
    rec = pretrained.make(NAME, images=N_IMAGES, epochs=EPOCHS)
    print('done in %.1f min' % ((time.time() - t) / 60)); print(json.dumps(rec, indent=1)[:600])
else:
    print('RUN_PRETRAIN is False. Existing weights:', [r['name'] for r in pretrained.list_all()])'''),
    md('''## 5. Fine-tune on real cells

Page-level 5-fold cross-validation with the trainer (`--cv-only`: no pack written). The augmentation adds slant (`shear`) and zoom (`scale`) to the usual shift, rotation, blur and noise. Labels tagged `llm-consensus` in `labels.csv` are training data only; they are never used for scoring (step 6).'''),
    code('''SETTINGS = {'preset': 'light_lr3e-4', 'hp': {'aug': {'rot': 5, 'tx': 6, 'ty': 3, 'shear': 10, 'scale': 0.15, 'bright': 0.15, 'shift': 15, 'blur': 0.3, 'noise': 6, 'erase': 0.15}}}
RUN_DIR = ROOT / 'studio' / 'runs' / f'cv-{NAME}-{CARD}'
if RUN_FINETUNE:
    RUN_DIR.parent.mkdir(exist_ok=True)
    sp = RUN_DIR.parent / f'{NAME}-{CARD}-settings.json'; sp.write_text(json.dumps(SETTINGS))
    r = subprocess.run([sys.executable, str(ROOT / 'studio' / 'trainer.py'), str(RUN_DIR), '--card', CARD, '--pretrained', NAME,
                        '--settings', str(sp), '--cv-only'], capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-800:])
else:
    print('RUN_FINETUNE is False; run directory would be', RUN_DIR)'''),
    md('''## 6. Score on human-verified cells only

Reads the cross-validation predictions and keeps only cells labelled by a person (`how` is `accepted` or `corrected`), never the model-agreement pseudo-labels. Reports exact match per field with a 95% interval (Wilson).'''),
    code('''from common import wilson
preds_path = RUN_DIR / 'cv_predictions.json'
if not preds_path.exists():
    print('no cross-validation run yet:', preds_path)
else:
    preds = json.load(open(preds_path))
    human = {(r['page'], r['row'], r['col']) for r in csv.DictReader(open(ROOT / 'studio' / 'cards' / CARD / 'labels.csv', newline='', encoding='utf-8'))
             if r['how'] in ('accepted', 'corrected')}
    rows = [p for p in preds if (p.get('page'), p.get('field') or p.get('row'), p.get('col')) in human]
    by = {}
    for p in rows:
        f = p.get('field') or p.get('row'); k, n = by.get(f, (0, 0)); by[f] = (k + (p['pred'] == p['label']), n + 1)
    table = pd.DataFrame([{'field': f, 'n': n, 'correct': k, 'exact': k / n, 'ci95_low': wilson(k, n)[0], 'ci95_high': wilson(k, n)[1]} for f, (k, n) in sorted(by.items())])
    display(table)
    print('ship rule: 95% lower bound >= 0.85 on at least 20 cells ->', list(table[(table.ci95_low >= 0.85) & (table.n >= 20)].field))'''),
    md('''## Next

* If the fine-tuned reader is at least as good as the per-card pack on the same verified cells, build it as the shared reader and point packs at it (`docs/shared-reader-plan.md`, phase 2).
* More verified cells (BP, dates, decimals) are what make this score meaningful: with a few cells per field the intervals are wide.'''),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
nbf.write(nb, OUT)
print('wrote', OUT)
