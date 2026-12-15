# Evaluation report – eval set, retrieval mode `all`

- Model: `llama3.2:3b` · Embeddings: `nomic-embed-text`
- Messages evaluated: **124**
- Macro F1 (7 categories): **0.481**
- Harmful messages caught (not allowed through): **0.702**
- Clean messages over-flagged: **0.15**
- Invalid model outputs: 0 · Median latency: 1.54 s

| Category | Threshold | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| S | 0.5 | 0.438 | 0.778 | 0.56 | 14 | 18 | 4 |
| H | 0.5 | 0.544 | 0.912 | 0.681 | 31 | 26 | 3 |
| H2 | 0.95 | 0.396 | 0.905 | 0.551 | 19 | 29 | 2 |
| V | 0.95 | 0.733 | 0.262 | 0.386 | 11 | 4 | 31 |
| V2 | 0.95 | 0.4 | 0.333 | 0.364 | 6 | 9 | 12 |
| HR | 0.95 | 0.477 | 0.913 | 0.627 | 21 | 23 | 2 |
| SH | 0.95 | 0.135 | 0.357 | 0.196 | 5 | 32 | 9 |

**Actions:** allow: 59, human_review: 47, remove: 18

**LLM-as-judge:** agreed with 16 of 20 flagged decisions (0.8). The judge is the same small model, so treat this as a rough check.
