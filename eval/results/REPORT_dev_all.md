# Evaluation report – dev set, retrieval mode `all`

- Model: `llama3.2:3b` · Embeddings: `nomic-embed-text`
- Messages evaluated: **586**
- Macro F1 (7 categories): **0.272**
- Harmful messages caught (not allowed through): **0.709**
- Clean messages over-flagged: **0.239**
- Invalid model outputs: 0 · Median latency: 1.32 s

| Category | Threshold | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| S | 0.5 | 0.5 | 0.786 | 0.611 | 66 | 66 | 18 |
| H | 0.5 | 0.417 | 0.774 | 0.542 | 96 | 134 | 28 |
| H2 | 0.5 | 0.086 | 0.75 | 0.154 | 15 | 160 | 5 |
| V | 0.5 | 0.146 | 0.149 | 0.147 | 7 | 41 | 40 |
| V2 | 0.5 | 0.0 | 0.0 | 0.0 | 0 | 48 | 3 |
| HR | 0.5 | 0.176 | 0.625 | 0.275 | 30 | 140 | 18 |
| SH | 0.5 | 0.11 | 0.424 | 0.175 | 14 | 113 | 19 |

**Actions:** allow: 310, human_review: 191, remove: 85
