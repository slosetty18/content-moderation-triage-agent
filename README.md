# Content Moderation Triage Agent

An LLM-based triage agent that classifies user messages against a written moderation policy, cites the policy it used, and routes uncertain cases to human review.

**Status:** in progress (Dec 2026)

## Plan
- **Policies:** 9 moderation policies in `policies/` (7 aligned to the OpenAI moderation dataset labels, plus spam/scams and personal information)
- **Retrieval:** hybrid search (keyword + vector) over the policies with PostgreSQL + pgvector
- **Triage:** the LLM returns the categories, an action (allow / human review / remove) and the policy cited
- **Guardrails:** PII masking before logging, prompt-injection defense, human review for low-confidence and self-harm-risk cases
- **Evaluation:** held-out set of fully labeled messages, per-category precision/recall, LLM-as-judge check
- **Serving:** FastAPI + Docker

## Scope
Child-safety content is out of scope by design. Production platforms handle it with dedicated detection and mandatory reporting processes, not a general-purpose LLM. Those messages are excluded from evaluation, and any suspected case is escalated rather than classified.

## Data
[OpenAI moderation API release](https://github.com/openai/moderation-api-release) (1,680 labeled samples). Only fully labeled messages are used, so every category can be scored. Message text is never printed or committed. Raw data is not included in this repo; run `scripts/download_data.sh`.
