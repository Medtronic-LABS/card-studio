# Training pipeline

Source of `training.png` (rendered with Mermaid). Contains no patient data.

```mermaid
flowchart TB
    d[("digits.csv<br/>152k Bengali + 60k Western digits")] --> s["synthgen: digits pasted into fake cells<br/>on real empty-cell backgrounds<br/>+ look-alike pairs, layouts, photo damage"]
    s --> p["Pretrain on synthetic cells"]
    lab[("Labelled real cells<br/>team-reviewed + reviewer-approved scan labels")] --> f
    p --> f["Fine-tune<br/>input = what the app feeds the reader<br/>(ruled lines erased, span 0.9)"]
    f --> cv["5-fold cross-validation split by page<br/>scored on approved cells only"]
    cv --> gate1{"Ship gate per field<br/>95% lower bound >= 85%<br/>on >= 20 cells"}
    cv --> gate2{"Promotion gate vs champion<br/>exact McNemar on number/date/BP"}
    gate1 --> fin["Final fit on all pages"]
    gate2 -->|"pass + person signs (CLI)"| fin
    fin --> pk[".cardpack: build, hash, validate"]
    pk --> app["App import"]
```
