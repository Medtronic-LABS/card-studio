# The reader model

Source of `reader.png` (rendered with Mermaid). Contains no patient data.

```mermaid
flowchart LR
    cell["Cell crop<br/>grey, height 48"] --> cnn["4 conv blocks<br/>64-128-256-256"] --> lstm["2-layer BiLSTM<br/>288"] --> ctc["CTC: 129 classes per step<br/>blank, Latin, Bengali"]
    ctc --> mask["Field mask<br/>tick: y, x or -<br/>number: digits and ."]
    mask --> dec{"Decode"}
    dec -->|greedy| g["Best class per step"]
    dec -->|grammar| gr["Likeliest value the field can hold<br/>ranged number, date, sys/dia"]
    g --> conf["Value + confidence"]
    gr --> conf
    conf --> flag{"confidence below<br/>min_confidence?"}
    flag -->|yes| f["Flag for the worker"]
    flag -->|no| ok["Fill the form"]
```
