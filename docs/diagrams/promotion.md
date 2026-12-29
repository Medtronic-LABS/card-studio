# Promotion gate

Source of `promotion.png` (rendered with Mermaid). Contains no patient data.

```mermaid
flowchart TB
    c["Candidate CV run<br/>old + new labels"] --> pair["Pair reads cell by cell<br/>number, date, BP cells only"]
    b["Baseline CV run<br/>labels before new data"] --> pair
    pair --> disc{">= 10 discordant cells?"}
    disc -->|no| fail1["Not enough evidence"]
    disc -->|yes| mc{"One-sided exact McNemar<br/>p < 0.05 for candidate?"}
    mc -->|no| fail2["Fail"]
    mc -->|yes| blk{"Any field or test set<br/>significantly worse?"}
    blk -->|yes| fail3["Blocked"]
    blk -->|no| watch["Pass<br/>(fields down > 2 pts listed as watch)"]
    watch --> appr["promote.py approve --by INITIALS"]
    fail2 -.-> ovr["approve --override WHY"]
```
