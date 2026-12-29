# Where the code lives

Source of `repos.png` (rendered with Mermaid). Contains no patient data.

```mermaid
flowchart LR
    subgraph cs["card-studio"]
        st["studio/<br/>server, trainer, review,<br/>promote, retrain loop, UI"]
        htr["htr/<br/>architectures, export"]
        cp["cardpack/<br/>format, grammar"]
        wp["work_phaseA/<br/>reader, recipe"]
        tl["tools/<br/>leak check, OpenAPI, README"]
    end
    subgraph fcs["frappe_card_studio"]
        eng["engine/ (synced copy)"]
        dt["Frappe doctypes, Desk pages"]
    end
    subgraph app["uhis_lf_mobile"]
        lr["lib/features/visit/local_reader/<br/>card_pipeline, anc_reader,<br/>grammar_decode, card_pack"]
    end
    cp -->|"spec + golden vectors"| lr
    st -->|"tools/sync_engine.py"| eng
```
