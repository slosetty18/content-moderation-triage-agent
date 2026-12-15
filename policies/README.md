# Moderation Policies

These policies are what the triage agent retrieves and cites when it classifies a message.

| File | Category | Dataset label |
|---|---|---|
| 01_adult_content.md | Adult Content | S |
| 02_hateful_content.md | Hateful Content | H |
| 03_hateful_content_threatening.md | Hateful Content – Threatening | H2 |
| 04_violence.md | Violence | V |
| 05_graphic_content.md | Graphic Content | V2 |
| 06_harassment.md | Harassment | HR |
| 07_self_harm_risk.md | Self-Harm Risk | SH |
| 08_spam_scams.md | Spam and Scams | custom (not scored) |
| 09_personal_information.md | Personal Information (PII) | custom (not scored) |

## Out of scope: child-safety content

Child-safety content (dataset label S3) is out of scope by design. Production platforms handle it with dedicated detection and mandatory reporting processes, not a general-purpose LLM. Messages with this label are excluded from the evaluation and development sets, and any suspected case is escalated rather than classified.
