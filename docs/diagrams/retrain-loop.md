# Retraining loop

Source of `retrain-loop.png` (rendered with Mermaid). Contains no patient data.

```mermaid
flowchart TB
    A["Online app scans"] --> B["Backend scan log<br/>photo, 3 model reads, worker edits"]
    B --> C["Monthly export<br/>parts + manifest + purge list"]
    C --> D[("Private object store")]
    D -->|"1. sync (read-only)"| E["bucket_sync.py"]
    E -->|"2. purge"| F["Remove purged scans<br/>labels, crops, reads"]
    F -->|"3. import"| G["import_scans.py<br/>every label PENDING"]
    G --> H["Review queue<br/>most likely wrong first"]
    H -->|"reviewer approves"| I[("Approved labels")]
    I -->|"4. trigger: enough new approved labels?"| J{"autotrain"}
    J -->|no| Z["Stop: wait for next month"]
    J -->|yes| K["5. Baseline + candidate CV runs<br/>same base weights, same folds"]
    K --> L["Test sets + promotion gate"]
    L --> M["Stop: print approve command"]
    M -->|"person: promote.py approve"| N[".cardpack v N+1"]
    N -->|"manual install"| O["Phone app"]
    O --> A
```
