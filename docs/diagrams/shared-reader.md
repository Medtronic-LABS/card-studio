# Planned shared reader

Source of `shared-reader.png` (rendered with Mermaid). Contains no patient data.

```mermaid
flowchart TB
    subgraph packs["Layout packs - small, one per card"]
        anc["ANC<br/>template, grid, fields"]
        ncd["NCD<br/>template, grid, fields"]
        epi["EPI<br/>template, grid, fields"]
        more["More cards"]
    end
    rdr[".cardreader<br/>one shared reader<br/>id, version, sha256"]
    anc --> rdr
    ncd --> rdr
    epi --> rdr
    more --> rdr
    rdr --> sess["App: one ONNX session per reader hash"]
```
