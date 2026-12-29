# System architecture

Source of `system.png` (rendered with Mermaid). Contains no patient data.

```mermaid
flowchart LR
    subgraph local["Training machine - local only, 127.0.0.1"]
        data[("Public digit sets<br/>NumtaDB, BanglaDigit, MNIST")]
        cards[("Card scans, crops, labels<br/>never committed")]
        cs["<b>card-studio</b><br/>label, train, measure,<br/>gate, build packs"]
        ml[("Local MLflow<br/>runs and metrics")]
        data --> cs
        cards --> cs
        cs --> ml
    end
    fcs["<b>frappe_card_studio</b><br/>Card Studio inside Frappe<br/>synced engine copy"]
    pack[/"<b>.cardpack</b><br/>template, grid, fields,<br/>reader.onnx, hashes, evidence"/]
    subgraph phone["Health worker phone - offline"]
        app["<b>uhis_lf_mobile</b><br/>Flutter app<br/>card scan in visit form"]
    end
    subgraph backend["Backend - online scans only"]
        log["Card scan log<br/>photo, 3 model reads,<br/>worker edits"]
        exp["Monthly dataset export"]
        bucket[("Private object store")]
        log --> exp --> bucket
    end
    cs -->|builds| pack
    cs -. "engine files kept identical" .-> fcs
    pack -->|"import: hash and quality checks"| app
    app -->|"online scan"| log
    bucket -->|"read-only sync,<br/>labels arrive pending"| cs
```
