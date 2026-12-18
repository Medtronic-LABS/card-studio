# Architecture

How the offline card reader is built, trained, shipped and run. Status as of 15 Dec 2026. Plans: [`shared-reader-plan.md`](shared-reader-plan.md), [`digit-reader-plan.md`](digit-reader-plan.md). Pack format: [`../cardpack/CARDPACK.md`](../cardpack/CARDPACK.md). Tracking: Medtronic-LABS/leapwell#23 (Jira LEAP-267).

Diagrams are Mermaid; GitHub renders them.

## 1. The system

Three repositories and one phone. Everything that touches patient data stays on the training machine or the phone; repositories hold code and documentation only.

```mermaid
flowchart LR
    subgraph local["Training machine (local only, 127.0.0.1)"]
        data[("data/<br/>public digit sets<br/>(NumtaDB, BanglaDigit, MNIST)")]
        cards[("studio/cards/<br/>card scans, crops, labels<br/>(never committed)")]
        cs["<b>card-studio</b><br/>label, train, measure,<br/>build card packs"]
        data --> cs
        cards --> cs
    end
    fcs["<b>frappe_card_studio</b><br/>Card Studio inside Frappe<br/>(synced copy of the engine)"]
    pack[/".cardpack<br/>template + grid + field rules<br/>+ reader.onnx"/]
    subgraph phone["Phone (offline)"]
        app["<b>uhis_lf_mobile</b><br/>Flutter app<br/>card scan in the visit form"]
    end
    cs -->|builds| pack
    cs -. "engine files kept byte-identical<br/>(engine/SYNC.json, tools/sync_engine.py)" .-> fcs
    pack -->|"imported (hash and quality gates)"| app
```

| Repo | Role | Language |
|---|---|---|
| card-studio | Label cells, train and evaluate readers, enforce the ship gate, build `.cardpack` files | Python |
| frappe_card_studio | The same studio as a Frappe app; its `engine/` is a synced copy of card-studio files | Python (Frappe) |
| uhis_lf_mobile | Imports packs, scans a card offline, fills the ANC or NCD visit form with flagged values | Dart (Flutter) |

## 2. Inside card-studio

```mermaid
flowchart TB
    subgraph setup["Card setup"]
        tpl["templates/<br/>blank card image"] --> grid["gridconv.py<br/>grid: rows x columns"]
        grid --> fields["cards/&lt;card&gt;/fields.json<br/>kind (mark, number, date, bp, text),<br/>range, layout (single, stacked, diagonal)"]
    end
    subgraph cells["Cells"]
        scans["scans.py / detect.py / deskew.py<br/>align each page to the template"] --> crops["crops/&lt;row&gt;/&lt;col&gt;/&lt;page&gt;.png<br/>cells.csv (ink gate)"]
    end
    subgraph labels["Labels"]
        crops --> lab["labeling.py / review.py / server.py<br/>human labels (accepted, corrected)"]
        crops --> pseudo["work/khulna-labelling/<br/>pseudo-labels (llm-consensus),<br/>training only, never scored"]
    end
    subgraph train["Training"]
        synth["synthgen.py<br/>synthetic cells from digit pools<br/>+ empty-cell backgrounds"] --> pre["pretrained.py<br/>pretrained reader (mixed_v1, mixed_v2)"]
        pre --> tr["trainer.py + work_phaseA/train.py + htr/<br/>page-level 5-fold CV, then final reader"]
        lab --> tr
        pseudo --> tr
        fields --> tr
    end
    subgraph gate["Measure and ship"]
        tr --> eval["testset.py / analysis.py / mlstats.py<br/>per-field exact match, 95% Wilson interval"]
        eval --> ship{"ship gate per field<br/>lower bound >= 85%<br/>on >= 20 held-out cells"}
        ship --> build["cardpack/cardpack.py<br/>build, hash, validate"]
    end
    setup --> cells
```

Key modules: `cards.py` (card definitions, labels, masks, `pack_field`), `trainer.py` (CV and final training), `constrained.py` (grammar decoding in Python, mirrors the app), `synthgen.py` and `pretrained.py` (pretraining), `cardpack/` (pack format), `htr/` (architecture catalogue: CRNN presets, attention, SVTR-tiny).

## 3. The reader model

```mermaid
flowchart LR
    cell["cell crop<br/>1 x 48 x 192, grey"] --> cnn["4 conv layers"] --> lstm["BiLSTM"] --> ctc["129 classes per time step<br/>(blank, Latin, Bengali)"]
    ctc --> mask["field mask<br/>(a tick field may only say y, x or -)"]
    mask --> dec{"decode"}
    dec -->|greedy| g["best class per step"]
    dec -->|grammar| gr["likeliest value the field can hold<br/>(ranged number, date, sys/dia)"]
```

CRNN with CTC, 0.54M parameters, exported to ONNX. One cell at a time. Grammar decoding (`grammar_decode.dart`, `constrained.py`) restricts a ranged number, a date or a blood pressure to values the field can hold, which removes reads such as `62` for a glucose of `6.2`.

### Training stages

```mermaid
flowchart LR
    d[("digits.csv<br/>152k Bengali + 60k Western digits")] --> s["synthgen: paste digits into<br/>fake cells on real empty-cell backgrounds"]
    s --> p["pretrain<br/>(100k synthetic cells, 4 epochs)"]
    p --> f["fine-tune on real labelled cells<br/>(shear, scale, blur, noise, erasing)"]
    f --> cv["5-fold CV by page<br/>human-labelled cells only"]
    cv --> fin["final reader on all pages"] --> pk[".cardpack"]
```

## 4. The digit referee (training machine only)

A separate small ResNet (677k parameters) that classifies one isolated Bengali digit. It does not ship in the app. It is the independent reader nobody on the team is: it checks the card reader's digits on real cells and filters pseudo-labels. Held-out NumtaDB sources: 98.9% mean, 98.0% worst (leapwell#33). Code: `work/khulna-labelling/digit_v2.py` (to move into the repo).

```mermaid
flowchart LR
    rc["number cell"] --> seg["split into glyphs<br/>(connected components)"] --> clf["digit referee<br/>ResNet, 28 x 28"]
    rc --> rdr["card reader"]
    clf --> cmp{"agree?"}
    rdr --> cmp
    cmp -->|yes| ok["keep as training label"]
    cmp -->|no| person["flag for a person<br/>(shape-matching review)"]
```

## 5. The card pack

| Member | What it is |
|---|---|
| `manifest.json` | format `cardpack/1`, card id, version, hashes of every member, held-out evidence per field |
| template image | the blank card the photo is aligned to |
| `grid.json` | where every cell is on the template |
| `fields.json` | per field: kind, allowed classes, range, layout, decode (`greedy` or `grammar`), confidence threshold, ship status |
| `reader.onnx` | the reader weights (planned: a reference to a shared reader instead, see section 8) |
| fallback | what the app does when a field cannot be read |

The app checks every hash on import. With uhis_lf_mobile PR 805 (in review) it also refuses a pack whose own held-out results show it cannot read (`PackTooWeakException`) and drops a reader that fails a built-in probe on a blank cell (`PackUntrainedException`).

## 6. The scan in the app

```mermaid
sequenceDiagram
    participant W as Health worker
    participant UI as Visit form
    participant P as CardPipeline (background isolate)
    participant R as AncReader (ONNX)
    participant X as Visit extraction repository
    W->>UI: photograph the card
    UI->>P: image + installed pack
    P->>P: find the card: SIFT + RANSAC (>= 40 inliers), homography sanity check
    P->>P: warp to the template, cut cells from the grid (cell_box)
    P->>P: normalise contrast, ink gate (empty cell = no read)
    loop every inked cell
        P->>R: cell crop + field spec
        R-->>P: text + confidence (greedy or grammar decode)
    end
    P->>P: plausibility rules, two-line cells, per-field flags
    P-->>X: CardResult
    X-->>UI: values with confidence; BP and dates always flagged for a check
    W->>UI: confirm or correct, save the visit
```

Failure paths: no usable pack or an untrained reader, then "reader isn't ready" and manual entry (`CardScanFailure.readerNotReady`, PR 805, in review); a photo that cannot be aligned, then a retake prompt.

Files: `lib/features/visit/local_reader/` (`card_pipeline.dart`, `card_processor.dart`, `anc_reader.dart`, `grammar_decode.dart`, `plausibility.dart`, `two_line.dart`, `card_pack.dart`, `pack_store.dart`, `reader_probe.dart`, `local_anc_visit_extraction_repository.dart`, `local_ncd_visit_extraction_repository.dart`).

## 7. Labels and verification

Nobody on the team reads Bengali, so accuracy rests on what can be verified.

```mermaid
flowchart TB
    h["human labels<br/>(accepted, corrected)"] --> score["scoring and the ship gate"]
    h --> trn["training"]
    llm["LLM readers (Claude, Gemini)<br/>70% on isolated Bengali digits"] --> agree{"both agree<br/>and referee agrees?"}
    ref["digit referee"] --> agree
    agree -->|yes| pl["pseudo-label (llm-consensus)"] --> trn
    agree -->|no| rev["shape-matching review tool<br/>or a Bengali-reading colleague"] --> h
    logs["worker corrections from the cloud scan<br/>(if stored; leapwell#32)"] --> h
```

Rule: pseudo-labels train, never score. Only human-verified cells decide whether a field ships.

## 8. Next: one shared reader, small packs per card

```mermaid
flowchart TB
    subgraph packs["Layout packs (small, one per card)"]
        anc["ANC<br/>template, grid, fields"]
        ncd["NCD<br/>template, grid, fields"]
        epi["EPI<br/>template, grid, fields<br/>(stacked dates)"]
        more["more cards"]
    end
    rdr[".cardreader<br/>one shared reader<br/>(id, version, sha256)"]
    anc --> rdr
    ncd --> rdr
    epi --> rdr
    more --> rdr
    rdr --> sess["app: one ONNX session per reader hash"]
```

A new card then needs a template, a grid, field rules and some verified cells, not a training run. Details and order of work: [`shared-reader-plan.md`](shared-reader-plan.md) section 8.

## 9. Privacy boundaries

- Repositories: code and documentation only. `tools/leakcheck.py` is an allowlist; scans, crops, labels, weights, packs, notebooks and `.env` files are never committed.
- LLM readers (when used for pseudo-labels) see single cell crops only: no card header, names or phone numbers.
- The app reads the card on the phone; no photo leaves the device for the offline path.
