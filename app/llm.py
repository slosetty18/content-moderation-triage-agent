"""Thin client for a local Ollama server: embeddings and JSON chat."""
import json

import requests

from app.config import settings


def embed(texts: list[str], kind: str = "document") -> list[list[float]]:
    """Embed texts with nomic-embed-text. kind is 'document' or 'query'."""
    prefix = "search_document: " if kind == "document" else "search_query: "
    resp = requests.post(
        f"{settings.ollama_url}/api/embed",
        json={"model": settings.embed_model, "input": [prefix + t for t in texts]},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"]


def chat_json(system: str, user: str, model: str | None = None) -> dict:
    """Ask the LLM for a JSON answer. Raises ValueError if the reply is not valid JSON."""
    resp = requests.post(
        f"{settings.ollama_url}/api/chat",
        json={
            "model": model or settings.llm_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "format": "json",
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=300,
    )
    resp.raise_for_status()
    content = resp.json()["message"]["content"]
    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM did not return valid JSON: {e}") from e


def is_up() -> bool:
    try:
        return requests.get(f"{settings.ollama_url}/api/tags", timeout=5).ok
    except requests.RequestException:
        return False
