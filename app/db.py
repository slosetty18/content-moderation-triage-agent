"""PostgreSQL + pgvector: schema and hybrid (keyword + vector) search."""
import re

import psycopg

from app.config import settings

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS policy_chunks (
    id          SERIAL PRIMARY KEY,
    policy_file TEXT NOT NULL,
    title       TEXT NOT NULL,
    label       TEXT NOT NULL,
    section     TEXT NOT NULL,
    content     TEXT NOT NULL,
    embedding   vector({settings.embed_dim}) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS
                (to_tsvector('english', title || ' ' || section || ' ' || content)) STORED
);
CREATE INDEX IF NOT EXISTS policy_chunks_tsv_idx ON policy_chunks USING GIN (tsv);
"""

RRF_K = 60  # standard constant for reciprocal rank fusion


def connect():
    return psycopg.connect(settings.database_url, autocommit=True)


def init_schema(conn) -> None:
    conn.execute(SCHEMA)


def to_vector(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def keyword_query(text: str) -> str:
    """Turn free text into an OR query for to_tsquery (plain queries AND every word)."""
    words = list(dict.fromkeys(re.findall(r"[a-z]{3,}", text.lower())))[:40]
    return " | ".join(words)


def vector_search(conn, query_vec: list[float], k: int) -> list[tuple]:
    sql = """
        SELECT id, policy_file, title, label, section, content
        FROM policy_chunks
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """
    return conn.execute(sql, (to_vector(query_vec), k)).fetchall()


def keyword_search(conn, text: str, k: int) -> list[tuple]:
    q = keyword_query(text)
    if not q:
        return []
    sql = """
        SELECT id, policy_file, title, label, section, content
        FROM policy_chunks, to_tsquery('english', %s) q
        WHERE tsv @@ q
        ORDER BY ts_rank(tsv, q) DESC
        LIMIT %s
    """
    return conn.execute(sql, (q, k)).fetchall()


def hybrid_search(conn, text: str, query_vec: list[float], k: int) -> list[dict]:
    """Combine keyword and vector results with reciprocal rank fusion (RRF)."""
    scores: dict[int, float] = {}
    rows: dict[int, tuple] = {}
    for results in (vector_search(conn, query_vec, k), keyword_search(conn, text, k)):
        for rank, row in enumerate(results):
            scores[row[0]] = scores.get(row[0], 0.0) + 1.0 / (RRF_K + rank + 1)
            rows[row[0]] = row
    ranked = sorted(scores, key=scores.get, reverse=True)[:k]
    keys = ("id", "policy_file", "title", "label", "section", "content")
    return [dict(zip(keys, rows[i]), score=round(scores[i], 4)) for i in ranked]
