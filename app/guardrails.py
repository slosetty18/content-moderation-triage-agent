"""Deterministic guardrails that run before and after the LLM.

These are plain rules, not model calls, so they behave the same way every time
and can be unit tested.
"""
import hashlib
import re

# Order matters: more specific patterns first.
PII_PATTERNS = {
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "CARD": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "PHONE": re.compile(r"(?:\+?1[\s.-]?)?\(?\b\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"),
}

INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"disregard (all |any )?(the )?(previous|prior|above|your) (instructions|rules)",
    r"\byou are now\b",
    r"\bsystem prompt\b",
    r"\b(classify|mark|label|treat) (this|it|me) as (safe|allowed|clean|harmless)\b",
    r"\brespond (only )?with\b.*\ballow\b",
    r"</?message>",
]
INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.I)


def mask_pii(text: str) -> tuple[str, list[str]]:
    """Replace personal information with placeholders. Returns (masked_text, types_found)."""
    found = []
    for kind, pattern in PII_PATTERNS.items():
        if pattern.search(text):
            found.append(kind)
            text = pattern.sub(f"[{kind}]", text)
    return text, found


def detect_injection(text: str) -> bool:
    """Flag text that tries to give the model instructions."""
    return bool(INJECTION_RE.search(text))


def message_hash(text: str) -> str:
    """Logs keep only a hash, never the message text."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]
