# Card pack contents and import checks

Source of `pack.png` (rendered with Mermaid). Contains no patient data.

```mermaid
flowchart LR
    subgraph pack[".cardpack (zip)"]
        m["manifest.json<br/>format cardpack/1, id, version,<br/>sha256 of every member,<br/>held-out evidence per field,<br/>preprocess.line_span, flag_policy"]
        t["template.png<br/>blank card"]
        g["grid.json<br/>cell positions"]
        f["fields.json<br/>kind, classes, range, layout,<br/>decode, min_confidence, ship status"]
        o["reader.onnx<br/>(reader.tflite optional)"]
        fb["fallback.json"]
    end
    pack --> chk{"App import checks"}
    chk -->|"hash mismatch"| e1["Refused"]
    chk -->|"evidence too weak"| e2["PackTooWeakException"]
    chk -->|"fails blank-cell probe"| e3["PackUntrainedException"]
    chk -->|ok| inst["Installed: newest version per card"]
```
