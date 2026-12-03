import json

import pytest

from rag_local_docs.evaluation.golden import resolve_gold, validate_item
from rag_local_docs.evaluation.run_eval import run_eval
from rag_local_docs.index import VectorIndex
from rag_local_docs.rag import (
    ABSTAIN,
    answer_question,
    build_prompt,
    is_abstention,
    parse_citations,
)


@pytest.fixture
def index(chunks, fake):
    return VectorIndex.build(chunks, fake, "emb", {"corpus_commit": "test"})


def test_index_search_and_roundtrip(index, tmp_path):
    q = index.vectors[2].tolist()
    assert index.search(q, 1)[0][0].id == index.chunks[2].id
    index.save(tmp_path)
    again = VectorIndex.load(tmp_path)
    assert [c.id for c in again.chunks] == [c.id for c in index.chunks]
    assert again.search(q, 1)[0][0].id == index.chunks[2].id


def test_citations_only_keep_retrieved_ids():
    text = "A [pods#001]. B [pods#001][service#002]. C [fake#999]."
    assert parse_citations(text, ["pods#001", "service#002"]) == ["pods#001", "service#002"]
    assert is_abstention(ABSTAIN) and not is_abstention("Pods are units.")


def test_prompt_contains_ids_and_question(index):
    hits = index.search(index.vectors[0].tolist(), 2)
    msgs = build_prompt("What is a Pod?", hits)
    assert f"[{hits[0][0].id}]" in msgs[1]["content"] and "What is a Pod?" in msgs[1]["content"]
    assert "ONLY" in msgs[0]["content"]


def test_answer_cites_and_abstains(index, fake):
    a = answer_question(index, fake, "What is a Pod?", embed_model="e", gen_model="gen", k=3)
    assert a.cited_ids and set(a.cited_ids) <= set(a.retrieved_ids) and not a.abstained
    b = answer_question(index, fake, "Calico peering?", embed_model="e", gen_model="gen", k=3)
    assert b.abstained and b.cited_ids == []


def test_gold_survives_rechunking(docs):
    from rag_local_docs.chunking import chunk_corpus

    item = {
        "id": "q1",
        "type": "factual",
        "question": "q",
        "reference_answer": "a",
        "status": "s",
        "expected_chunk_ids": ["pods#999"],
        "evidence": ["A Pod is ephemeral.  When a node fails"],
    }
    small = chunk_corpus(docs, 200, 50)
    big = chunk_corpus(docs, 5000, 50)
    assert resolve_gold(item, small) and resolve_gold(item, big)
    assert validate_item(item, small) == []
    assert validate_item({**item, "evidence": ["nonexistent text"]}, small)


def test_run_eval_end_to_end_with_mock(index, fake):
    gold_chunk = next(c for c in index.chunks if "ephemeral" in c.text)
    items = [
        {
            "id": "q1",
            "type": "factual",
            "question": "Is a Pod ephemeral when a node fails?",
            "evidence": ["A Pod is ephemeral."],
            "expected_chunk_ids": [gold_chunk.id],
        },
        {
            "id": "q2",
            "type": "unanswerable",
            "question": "Calico peering?",
            "evidence": [],
            "expected_chunk_ids": [],
        },
    ]
    res = run_eval(index, fake, items, embed_model="e", gen_model="gen", judge_model="judge", k=3)
    s = res["summary"]
    assert s["retrieval"]["n"] == 1 and s["retrieval"]["hit@3"]["mean"] == 1.0
    assert s["answers"]["correct_abstention_rate"]["mean"] == 1.0
    assert s["answers"]["grounded_rate"]["n"] == 1
    assert res["items"][1]["judge"] is None
    json.dumps(res)  # serialisable
    judge_models = {m for m, _ in fake.chat_calls if m == "judge"}
    assert judge_models == {"judge"}


def test_retrieval_only_never_calls_chat(index, fake):
    items = [
        {
            "id": "q1",
            "type": "factual",
            "question": "Pod?",
            "evidence": ["A Pod is ephemeral."],
            "expected_chunk_ids": [],
        }
    ]
    res = run_eval(
        index,
        fake,
        items,
        embed_model="e",
        gen_model="gen",
        judge_model="judge",
        retrieval_only=True,
    )
    assert fake.chat_calls == [] and "answers" not in res["summary"]


def test_labelsheet_hides_judge_verdict(index):
    from rag_local_docs.evaluation.labelsheet import labelling_sheet

    c = index.chunks[0]
    results = {
        "items": [
            {
                "id": "q1",
                "type": "factual",
                "answer": "Pods are units [pods#001]",
                "abstained": False,
                "retrieved_ids": [c.id],
                "judge": {"grounded": True, "unsupported_claims": ["SECRET"]},
            },
            {
                "id": "q2",
                "type": "unanswerable",
                "abstained": True,
                "answer": "no",
                "retrieved_ids": [],
            },
        ]
    }
    sheet = labelling_sheet(results, {x.id: x for x in index.chunks}, {"q1": {"question": "Q?"}})
    assert "q1" in sheet and "Q?" in sheet and c.text.splitlines()[0] in sheet
    assert "q2" not in sheet and "SECRET" not in sheet
