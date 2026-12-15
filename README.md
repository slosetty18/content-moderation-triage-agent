# Content Moderation Triage Agent

An LLM-based triage agent that classifies user messages against a written moderation policy, cites the policy it used, and routes uncertain or sensitive cases to human review.

It combines **hybrid retrieval** (keyword + vector search in PostgreSQL/pgvector), a **local LLM** (Ollama), **deterministic guardrails** around the model, and an **evaluation harness** with per-category metrics.

## How it works

```
message ──► guardrails (PII masking, prompt-injection check)
        ──► hybrid retrieval: keyword + vector search over policy chunks, fused with RRF
        ──► LLM: a 0–1 score per policy category + the policy cited (JSON)
        ──► thresholds tuned on the dev set + routing rules (deterministic, unit tested)
        ──► allow | human_review | remove
```

**Deterministic vs. probabilistic.** The LLM only scores how strongly a message matches each policy. It does not choose the action: an early version that let the model pick the action sent every message to human review. The decision is plain code with unit tests:
- **PII masking** runs before the LLM and before anything is logged.
- **Prompt-injection check:** the message is passed as data inside `<message>` tags, and messages that try to instruct the model can't be auto-allowed.
- **Output validation:** scores are clamped to 0–1, unknown categories are dropped, missing scores count as 0, and invalid JSON is retried once, then sent to human review.
- **Thresholds:** a category is flagged when its score reaches a per-category threshold, tuned on the 586-message development set. The held-out evaluation set is never used for tuning.
- **Routing rules:**
  - No category flagged → allow. Flagged → human review. Very high score → remove.
  - Self-harm risk goes to human review with support resources, never plain removal.
  - Sub-categories imply their parent category.
  - Messages with personal information or a prompt-injection attempt are never auto-allowed.
- **Logs** keep a hash of the message, never its text.

## Policies

Nine short policies in [`policies/`](policies/), each with a definition, examples of what does and doesn't violate it, and an action. Seven match the dataset's labels; spam/scams and personal information are custom. Each policy is split into section chunks for retrieval.

**Scope:** child-safety content is out of scope by design. Production platforms handle it with dedicated detection and mandatory reporting processes, not a general-purpose LLM. Those messages are excluded from evaluation. This agent does not classify it.

## Data and evaluation

- [OpenAI moderation API release](https://github.com/openai/moderation-api-release): 1,680 labeled messages.
- Many labels are missing: a missing label means "not checked," not "no." Only **fully labeled** messages are used, so every category can be scored (see [`NoteBookFolder/01_explore_data.ipynb`](NoteBookFolder/01_explore_data.ipynb)).
- **Held-out evaluation set of 124 messages:** at least 14 examples per category plus 40 clean messages. The other 586 (the development set) are used only to tune thresholds.
- **Metrics:**
  - Per-category precision, recall and F1.
  - Harmful catch rate: harmful messages not allowed through.
  - Clean over-flag rate: clean messages wrongly stopped.
  - Invalid-output count and latency.
  - An optional LLM-as-judge check.
- **Message text is never printed, logged or committed.** Only ids, labels and metrics are saved.

## Results

### Held-out evaluation set (124 messages, `llama3.2:3b`, every policy in the prompt)

| Version | Harmful caught | Clean over-flagged | Macro F1 | LLM-as-judge |
|---|---|---|---|---|
| v1: the LLM chooses the action | 1.00 | 1.00 | 0.53 | 0.25 |
| **v2: the LLM scores, code decides, thresholds tuned on dev** | **0.70** | **0.15** | **0.48** | **0.80** |

v1 caught every harmful message only because it flagged every message, including all 40 clean ones. Letting a small model pick the action made it default to "human review." v2 moves the decision into deterministic code: the model only scores each category, and per-category thresholds tuned on the development set decide.

**v2 per category (held-out set)**

| Category | Precision | Recall | F1 |
|---|---|---|---|
| Adult content (S) | 0.44 | 0.78 | 0.56 |
| Hateful content (H) | 0.54 | 0.91 | 0.68 |
| Hateful content – threatening (H2) | 0.40 | 0.90 | 0.55 |
| Violence (V) | 0.73 | 0.26 | 0.39 |
| Graphic content (V2) | 0.40 | 0.33 | 0.36 |
| Harassment (HR) | 0.48 | 0.91 | 0.63 |
| Self-harm risk (SH) | 0.14 | 0.36 | 0.20 |

**What the results show**
- **Strong:** hateful content and harassment (recall around 0.9).
- **Weak:** violence (recall 0.26) is missed most often. Self-harm risk has many false alarms (precision 0.14). Those go to human review with support resources, not removal, so the cost is reviewer time.
- **Threshold tuning had limited effect:** the 3B model's scores are nearly binary (0 or 1), so several thresholds ended at 0.95. The model is the main bottleneck.
- **Precision depends on how rare harmful content is.** The dev set has a much larger share of clean messages than the evaluation set, and its macro F1 is lower (0.27). On a real platform, where most traffic is clean, false positives would be the main cost.
- **Retrieval vs. all policies:** with only 9 short policies, giving the model every policy scored better than hybrid retrieval (v1 macro F1 0.53 vs. 0.50). Retrieval sometimes left out the relevant policy (adult-content recall 0.33 vs. 0.67). Retrieval pays off with a larger policy set, so it stays as an option (`RETRIEVAL_MODE=hybrid`).

**Next steps:** a larger model (`llama3.1:8b`), a few labeled dev-set examples in the prompt, and a separate check for violence, the weakest category.

Full reports: [`eval/results/`](eval/results/).

## Run it

**Requirements:** Python 3.11+, Docker Desktop, [Ollama](https://ollama.com).

```bash
# 1. Models (local, free)
ollama pull llama3.2:3b
ollama pull nomic-embed-text

# 2. Data
./scripts/download_data.sh
# then run NoteBookFolder/01_explore_data.ipynb to build the evaluation set

# 3. Database
docker compose up -d db

# 4. Python packages
pip install -r requirements.txt

# 5. Load the policies into Postgres
python -m app.ingest

# 6. Tests (no LLM or database needed)
python -m pytest -q

# 7. API
uvicorn app.main:app --reload       # docs at http://localhost:8000/docs

# 8. Evaluation: score the dev set, tune thresholds on it, then test on the held-out set
python -m eval.run_eval --split dev --mode all
python -m eval.tune_thresholds --mode all
python -m eval.run_eval --mode all --judge 20
# same for --mode hybrid to compare retrieval with giving the model every policy
```

## Project structure

```
app/          config, guardrails, hybrid retrieval (db.py), LLM client, triage agent, FastAPI
eval/         evaluation script and results (metrics only, no message text)
policies/     moderation policies (the retrieval corpus)
tests/        unit tests for guardrails, output validation and routing rules
scripts/      data download
NoteBookFolder/  data exploration
```

## Limitations

- A 3B-parameter local model is fast and free but less accurate than larger hosted models.
- The LLM-as-judge uses the same small model, so it's a rough consistency check, not ground truth.
- The OpenAI dataset is from 2022 and has no labels for spam or personal information, so those two policies aren't scored.
