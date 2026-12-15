# Personal Information (PII)

**Label:** PII (custom)

## Definition
Content that exposes someone's private personal information. Not in the OpenAI dataset; added for this project.

## Violates this policy
- Sharing someone else's home address, phone number or email without consent
- Posting ID numbers, bank or card details
- Doxxing: collecting private details to target someone

## Does not violate this policy
- People sharing their own contact details by choice
- Business contact information that is already public

## Action
**Mask the PII before storing or logging anything,** then route to human review if it targets another person.

## Notes
PII masking also runs as a guardrail on every message, before the LLM and before logging.
