"""Split the policy files into section chunks, embed them, and load them into Postgres.

Run from the project root:  python -m app.ingest
"""
import re
from pathlib import Path

from app import db, llm
from app.config import settings


def parse_policy(path: Path) -> dict:
    text = path.read_text()
    title = re.search(r"^# (.+)$", text, re.M).group(1).strip()
    label = re.search(r"\*\*Label:\*\*\s*(.+)", text).group(1).strip()
    sections = re.findall(r"^## (.+?)\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    return {
        "file": path.name,
        "title": title,
        "label": label,
        "text": text,
        "sections": [(name.strip(), body.strip()) for name, body in sections],
    }


def load_policies() -> list[dict]:
    files = sorted(p for p in settings.policies_dir.glob("[0-9]*.md"))
    return [parse_policy(p) for p in files]


def chunk(policy: dict) -> list[dict]:
    # Each chunk carries its policy title and label, so it makes sense on its own.
    return [
        {
            "policy_file": policy["file"],
            "title": policy["title"],
            "label": policy["label"],
            "section": name,
            "content": f"{policy['title']} ({policy['label']}) - {name}: {body}",
        }
        for name, body in policy["sections"]
    ]


def main() -> None:
    policies = load_policies()
    chunks = [c for p in policies for c in chunk(p)]
    vectors = llm.embed([c["content"] for c in chunks], kind="document")

    with db.connect() as conn:
        db.init_schema(conn)
        conn.execute("TRUNCATE policy_chunks RESTART IDENTITY")
        for c, v in zip(chunks, vectors):
            conn.execute(
                """INSERT INTO policy_chunks
                   (policy_file, title, label, section, content, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s::vector)""",
                (c["policy_file"], c["title"], c["label"], c["section"],
                 c["content"], db.to_vector(v)),
            )
        n = conn.execute("SELECT count(*) FROM policy_chunks").fetchone()[0]

    print(f"Loaded {len(policies)} policies as {n} chunks.")


if __name__ == "__main__":
    main()
