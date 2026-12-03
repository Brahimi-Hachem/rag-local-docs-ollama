from collections import Counter
from pathlib import Path

import pytest

from rag_local_docs.evaluation.golden import load_jsonl

PATH = Path(__file__).resolve().parents[1] / "eval" / "golden_draft.jsonl"


@pytest.mark.skipif(not PATH.exists(), reason="draft not generated")
def test_golden_draft_structure():
    items = load_jsonl(PATH)
    assert len(items) == 60
    assert len({i["id"] for i in items}) == 60
    assert all(i["status"] == "draft — CEO to verify" for i in items)
    types = Counter(i["type"] for i in items)
    assert set(types) == {"factual", "multi-chunk", "unanswerable"}
    assert 5 <= types["unanswerable"] <= 7
    for i in items:
        if i["type"] == "unanswerable":
            assert i["expected_chunk_ids"] == []
        else:
            assert i["expected_chunk_ids"] and i["evidence"]
        if i["type"] == "multi-chunk":
            assert len(i["expected_chunk_ids"]) >= 2
