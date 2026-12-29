# Reading a card on the phone

Source of `phone-scan.png` (rendered with Mermaid). Contains no patient data.

```mermaid
sequenceDiagram
    participant W as Health worker
    participant UI as Visit form
    participant P as CardPipeline (background isolate)
    participant R as AncReader (ONNX Runtime)
    W->>UI: photograph the card
    UI->>P: image + installed pack + visit number
    P->>P: find card: SIFT + RANSAC vs template (needs 40+ inliers)
    P->>P: warp to template, cut this visit's cells (grid.json)
    P->>P: normalise, erase ruled lines (pack line_span), ink gate
    loop every inked cell
        P->>R: cell crop + field spec
        R-->>P: text + confidence (greedy or grammar decode)
    end
    P->>P: plausibility rules, two-line cells, flag below min_confidence
    P-->>UI: values with confidence
    UI-->>W: fields filled, uncertain ones flagged (BP and dates always)
    W->>UI: confirm or correct, save visit
```
