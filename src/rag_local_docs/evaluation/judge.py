"""LLM-judge groundedness. The judge must be a different and larger model than the generator."""

import json
import re
from typing import Protocol

from ..chunking import Chunk

JUDGE_SYSTEM = """You are a strict evaluator of groundedness in retrieval-augmented answers.
An answer is GROUNDED only if every factual claim in it is supported by the context chunks.
Claims that are true in general but not stated in the context count as NOT supported.
Ignore style and citation format. Judge only the factual claims.
Reply with JSON only: {"unsupported_claims": [<short strings>], "grounded": true|false}
"grounded" must be true exactly when unsupported_claims is empty."""


class JudgeClient(Protocol):
    def chat(self, model: str, messages: list[dict[str, str]], **kw) -> str: ...
    def param_billions(self, model: str) -> float | None: ...


def check_judge_stronger(client: JudgeClient, judge: str, generator: str) -> None:
    """Enforce the rule: judge is a different, larger model than the candidate."""
    if judge == generator:
        raise ValueError(f"judge and generator are the same model ({judge})")
    j, g = client.param_billions(judge), client.param_billions(generator)
    if j is None or g is None:
        raise ValueError("cannot compare model sizes; pass --allow-unchecked-judge")
    if j <= g:
        raise ValueError(f"judge {judge} ({j}B) is not larger than generator {generator} ({g}B)")


def build_judge_messages(question: str, answer: str, contexts: list[Chunk]) -> list[dict]:
    ctx = "\n\n".join(f"[{c.id}]\n{c.context_text}" for c in contexts)
    user = f"Context chunks:\n\n{ctx}\n\nQuestion: {question}\n\nAnswer to evaluate:\n{answer}"
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def parse_verdict(raw: str) -> dict:
    """Parse the judge JSON; tolerate prose around it. Unparseable output -> error verdict."""
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        data = json.loads(m.group(0)) if m else {}
        claims = [str(c) for c in data.get("unsupported_claims", [])]
        grounded = data.get("grounded")
        if not isinstance(grounded, bool):
            raise ValueError("grounded missing")
        return {"grounded": grounded and not claims, "unsupported_claims": claims, "error": None}
    except (ValueError, TypeError, AttributeError) as e:
        return {"grounded": None, "unsupported_claims": [], "error": f"unparseable: {e}"}


def judge_groundedness(
    client: JudgeClient, judge_model: str, question: str, answer: str, contexts: list[Chunk]
) -> dict:
    raw = client.chat(judge_model, build_judge_messages(question, answer, contexts), json_mode=True)
    return parse_verdict(raw)
