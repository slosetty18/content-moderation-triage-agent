"""Settings, read from environment variables or a .env file."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    database_url: str = "postgresql://triage:triage@localhost:5432/triage"
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "llama3.2:3b"
    embed_model: str = "nomic-embed-text"
    embed_dim: int = 768

    # "hybrid" = retrieve the most relevant policies; "all" = give the LLM every policy
    retrieval_mode: str = "hybrid"
    top_k_chunks: int = 8
    max_policies: int = 4

    # A category is flagged when its score reaches its threshold. Default for every
    # category; tuned per category on the dev set (eval/results/thresholds_<mode>.json).
    flag_threshold: float = 0.5
    # Flagged messages whose top score reaches this are removed; others go to human review
    remove_threshold: float = 0.9

    policies_dir: Path = ROOT / "policies"
    log_path: Path = ROOT / "logs" / "triage_log.jsonl"


settings = Settings()
