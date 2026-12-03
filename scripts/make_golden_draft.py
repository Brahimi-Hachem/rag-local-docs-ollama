"""Draft the golden set with a local LLM (candidates for the CEO to verify, never final).

Factual: one prose chunk per question. Multi-chunk: a chunk plus its most similar chunk from a
different doc. Unanswerable: hand-written, checked against the corpus. Every evidence quote must
appear verbatim in its chunk, otherwise the item is dropped. Deterministic sampling (seed).

Usage: python scripts/make_golden_draft.py [--model gpt-oss:20b] [--seed 7]
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_local_docs.config import EVAL_DIR, INDEX_DIR, RAW_DIR  # noqa: E402
from rag_local_docs.evaluation.golden import norm, write_jsonl  # noqa: E402
from rag_local_docs.index import VectorIndex  # noqa: E402
from rag_local_docs.ollama_client import OllamaClient  # noqa: E402

STATUS = "draft — CEO to verify"
N_FACTUAL, N_MULTI = 38, 16

UNANSWERABLE = [
    ("How do I schedule automatic etcd backups and restore a snapshot?", "etcdctl"),
    ("How do I provision Kubernetes resources with Terraform?", "terraform"),
    ("How do I scrape Pod metrics with Prometheus and build Grafana dashboards?", "prometheus"),
    ("What command do I run to join a new control plane node with kubeadm?", "kubeadm"),
    ("How do I use Argo CD to sync manifests from a Git repository?", "argo"),
    (
        "How do I configure the Vertical Pod Autoscaler to resize Pods automatically?",
        "vertical pod",
    ),
]

SYS = """You write exam questions for a documentation search system. Reply with JSON only."""
SINGLE = """Passage (chunk id {cid}):
\"\"\"
{text}
\"\"\"
Write ONE specific factual question that this passage answers fully. Rules:
- The question must make sense on its own (never say "the passage", "the text", "this document").
- It must have a short, checkable answer (a value, a name, a rule, a condition).
- "evidence" is ONE sentence copied EXACTLY, character for character, from the passage.
JSON: {{"question": "...", "answer": "...", "evidence": "..."}}"""
MULTI = """Passage A (chunk id {ca}):
\"\"\"
{ta}
\"\"\"
Passage B (chunk id {cb}):
\"\"\"
{tb}
\"\"\"
Write ONE question that can only be answered completely by combining a fact from A with a fact
from B. If the passages are unrelated and no natural question exists, reply {{"skip": true}}.
Rules: the question must make sense on its own (never mention passages); the answer is short;
"evidence_a" and "evidence_b" are ONE sentence each, copied EXACTLY from A and from B.
JSON: {{"question": "...", "answer": "...", "evidence_a": "...", "evidence_b": "..."}}"""
BAD = re.compile(r"\b(passage|the text|this document|chunk|above)\b", re.IGNORECASE)


def prose_ratio(text: str) -> float:
    lines, in_code, prose = text.splitlines(), False, 0
    for ln in lines:
        if ln.strip().startswith("```"):
            in_code = not in_code
        elif not in_code and ln.strip() and not ln.startswith("#"):
            prose += 1
    return prose / max(1, len(lines))


def ask(client, model, prompt) -> dict:
    raw = client.chat(
        model,
        [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}],
        json_mode=True,
        temperature=0.2,
    )
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def verbatim(quote: str, text: str) -> bool:
    return len(quote) > 25 and norm(quote) in norm(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-oss:20b")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng, client = random.Random(a.seed), OllamaClient()
    index = VectorIndex.load(INDEX_DIR)
    chunks = index.chunks
    good = [i for i, c in enumerate(chunks) if len(c.text) >= 500 and prose_ratio(c.text) >= 0.6]
    rng.shuffle(good)

    items: list[dict] = []
    # factual: round-robin over docs so the set covers the corpus
    per_doc: dict[str, list[int]] = {}
    for i in good:
        per_doc.setdefault(chunks[i].doc, []).append(i)
    order = [lst.pop() for lst in rng.sample(list(per_doc.values()), len(per_doc))]
    tried_pool = order + [i for lst in per_doc.values() for i in lst]
    used = set()
    for i in tried_pool:
        if sum(x["type"] == "factual" for x in items) >= N_FACTUAL:
            break
        c = chunks[i]
        d = ask(client, a.model, SINGLE.format(cid=c.id, text=c.text))
        q, ans, ev = d.get("question", ""), d.get("answer", ""), d.get("evidence", "")
        if not (q and ans and verbatim(ev, c.text)) or BAD.search(q):
            print("drop factual", c.id)
            continue
        used.add(i)
        items.append(
            {
                "type": "factual",
                "question": q.strip(),
                "reference_answer": str(ans).strip(),
                "expected_chunk_ids": [c.id],
                "source_docs": [c.doc],
                "evidence": [ev],
            }
        )
        print("factual", len(items), c.id)

    # multi-chunk: partner = most similar chunk of a different doc
    sims = index.vectors @ index.vectors.T
    for i in good:
        if sum(x["type"] == "multi-chunk" for x in items) >= N_MULTI:
            break
        c = chunks[i]
        mask = np.array([ch.doc != c.doc and len(ch.text) >= 400 for ch in chunks])
        j = int(np.argmax(np.where(mask, sims[i], -1)))
        b = chunks[j]
        if sims[i][j] < 0.55:
            continue
        d = ask(client, a.model, MULTI.format(ca=c.id, ta=c.text, cb=b.id, tb=b.text))
        q, ans = d.get("question", ""), d.get("answer", "")
        ea, eb = d.get("evidence_a", ""), d.get("evidence_b", "")
        if d.get("skip") or not (q and ans and verbatim(ea, c.text) and verbatim(eb, b.text)):
            print("drop multi", c.id, b.id)
            continue
        if BAD.search(q):
            continue
        items.append(
            {
                "type": "multi-chunk",
                "question": q.strip(),
                "reference_answer": str(ans).strip(),
                "expected_chunk_ids": [c.id, b.id],
                "source_docs": [c.doc, b.doc],
                "evidence": [ea, eb],
            }
        )
        print("multi", len(items), c.id, b.id)

    corpus_text = " ".join(p.read_text(encoding="utf-8").lower() for p in RAW_DIR.glob("*.md"))
    for q, keyword in UNANSWERABLE:
        assert keyword not in corpus_text, (
            f"{keyword!r} appears in the corpus; pick another question"
        )
        items.append(
            {
                "type": "unanswerable",
                "question": q,
                "reference_answer": "Not answerable from the corpus; the system should abstain.",
                "expected_chunk_ids": [],
                "source_docs": [],
                "evidence": [],
            }
        )

    rng.shuffle(items)
    for n, it in enumerate(items, start=1):
        it["id"] = f"q{n:03d}"
        it["status"] = STATUS
        it["ceo_notes"] = ""
    ordered = [
        {
            k: it[k]
            for k in (
                "id",
                "question",
                "type",
                "reference_answer",
                "expected_chunk_ids",
                "source_docs",
                "evidence",
                "status",
                "ceo_notes",
            )
        }
        for it in items
    ]
    write_jsonl(EVAL_DIR / "golden_draft.jsonl", ordered)
    print(
        {
            t: sum(x["type"] == t for x in ordered)
            for t in ("factual", "multi-chunk", "unanswerable")
        }
    )


if __name__ == "__main__":
    main()
