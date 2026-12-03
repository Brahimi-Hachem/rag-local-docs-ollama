"""Retrieval + answer generation with chunk-id citations."""

import re
from dataclasses import dataclass, field
from typing import Protocol

from .index import VectorIndex

ABSTAIN = "I cannot answer this from the provided documents."
_CITE = re.compile(r"\[([A-Za-z0-9_-]+#\d{3})\]")

SYSTEM_PROMPT = f"""You answer questions about Kubernetes using ONLY the numbered context chunks.
Rules:
- Every factual statement must end with the chunk id(s) it came from in square brackets, e.g.
  [pods#003].
- Do not use outside knowledge. If the context does not contain the answer, reply exactly:
  {ABSTAIN}
- Be concise: at most 4 sentences."""


class ChatClient(Protocol):
    def embed(self, model: str, texts: list[str], batch: int = 16) -> list[list[float]]: ...
    def chat(self, model: str, messages: list[dict[str, str]], **kw) -> str: ...


@dataclass
class Answer:
    question: str
    text: str
    retrieved_ids: list[str]
    scores: list[float]
    cited_ids: list[str] = field(default_factory=list)
    abstained: bool = False


def retrieve(index: VectorIndex, client: ChatClient, question: str, embed_model: str, k: int):
    qv = client.embed(embed_model, [question])[0]
    return index.search(qv, k)


def build_prompt(question: str, hits) -> list[dict[str, str]]:
    context = "\n\n".join(f"[{c.id}]\n{c.context_text}" for c, _ in hits)
    user = f"Context chunks:\n\n{context}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_citations(text: str, allowed: list[str]) -> list[str]:
    """Cited ids in order of first appearance, keeping only ids that were really retrieved."""
    seen: list[str] = []
    for cid in _CITE.findall(text):
        if cid in allowed and cid not in seen:
            seen.append(cid)
    return seen


def is_abstention(text: str) -> bool:
    return text.strip().lower().startswith("i cannot answer")


def answer_question(
    index: VectorIndex,
    client: ChatClient,
    question: str,
    *,
    embed_model: str,
    gen_model: str,
    k: int = 5,
) -> Answer:
    hits = retrieve(index, client, question, embed_model, k)
    ids = [c.id for c, _ in hits]
    text = client.chat(gen_model, build_prompt(question, hits)).strip()
    return Answer(
        question, text, ids, [s for _, s in hits], parse_citations(text, ids), is_abstention(text)
    )
