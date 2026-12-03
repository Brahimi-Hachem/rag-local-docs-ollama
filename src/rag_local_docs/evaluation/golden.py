"""Golden set I/O and gold-chunk resolution.

Each item stores the expected chunk ids for the default chunking AND verbatim evidence quotes.
After the chunk size is changed, gold chunks are re-derived from the quotes, so the labels
survive re-chunking.
"""

import json
import re
from pathlib import Path

from ..chunking import Chunk

TYPES = ("factual", "multi-chunk", "unanswerable")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def resolve_gold(item: dict, chunks: list[Chunk]) -> list[str]:
    """Chunk ids that contain the item's evidence quotes (fallback: stored expected ids)."""
    if item["type"] == "unanswerable":
        return []
    quotes = [norm(q) for q in item.get("evidence", []) if q.strip()]
    found = [c.id for c in chunks if any(q in norm(c.text) for q in quotes)]
    if found:
        return found
    known = {c.id for c in chunks}
    return [i for i in item.get("expected_chunk_ids", []) if i in known]


def validate_item(item: dict, chunks: list[Chunk]) -> list[str]:
    """Return a list of problems (empty = fine)."""
    problems = []
    for key in ("id", "question", "type", "reference_answer", "status"):
        if not item.get(key):
            problems.append(f"missing {key}")
    if item.get("type") not in TYPES:
        problems.append(f"bad type {item.get('type')!r}")
    if item.get("type") != "unanswerable" and not resolve_gold(item, chunks):
        problems.append("no gold chunk found")
    if item.get("type") == "multi-chunk" and len(item.get("expected_chunk_ids", [])) < 2:
        problems.append("multi-chunk needs 2+ expected chunks")
    return problems
