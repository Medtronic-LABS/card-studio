# Label trust

Source of `label-trust.png` (rendered with Mermaid). Contains no patient data.

```mermaid
flowchart TB
    S["Scan label from the app<br/>unchanged or corrected by worker"] --> P["PENDING"]
    P --> sig["Agreement signals per cell"]
    v["Model votes agree?"] --> sig
    r["Our reader reads the same?"] --> sig
    ref["Digit referee reads the same?"] --> sig
    sig --> q["Review queue order<br/>votes disagree > reader differs ><br/>referee differs > no second opinion > agreed"]
    q --> rev{"Reviewer"}
    rev -->|approve or correct| A["APPROVED<br/>trains and scores"]
    rev -->|reject| X["Rejected"]
    sig -->|"agreed (opt-in --scan-labels agreed)"| T["Trains only, never scores"]
    aud["Audit: sample of unchanged labels"] --> dec{"Share kept >= 0.90<br/>(95% lower bound)?"}
    dec -->|yes| T
    H["Team-labelled cells"] --> A
```
