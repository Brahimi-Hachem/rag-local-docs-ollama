"""One library metric for comparison with our own judge: DeepEval FaithfulnessMetric,
run with the same local judge model through Ollama (no cloud calls, telemetry off)."""

import os

from ..chunking import Chunk


def deepeval_faithfulness(
    client,
    judge_model: str,
    question: str,
    answer: str,
    contexts: list[Chunk],
    threshold: float = 0.5,
) -> dict:
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    from deepeval.metrics import FaithfulnessMetric
    from deepeval.models import DeepEvalBaseLLM
    from deepeval.test_case import LLMTestCase

    class OllamaJudge(DeepEvalBaseLLM):
        def load_model(self):
            return client

        def generate(self, prompt: str, schema=None):
            raw = client.chat(judge_model, [{"role": "user", "content": prompt}], json_mode=True)
            return schema.model_validate_json(raw) if schema else raw

        async def a_generate(self, prompt: str, schema=None):
            return self.generate(prompt, schema)

        def get_model_name(self) -> str:
            return judge_model

    metric = FaithfulnessMetric(
        threshold=threshold, model=OllamaJudge(), async_mode=False, include_reason=False
    )
    case = LLMTestCase(
        input=question, actual_output=answer, retrieval_context=[c.context_text for c in contexts]
    )
    metric.measure(case)
    return {"score": float(metric.score), "grounded": float(metric.score) >= threshold}


def compare_with_own_judge(
    results: dict, chunks: dict, questions: dict, client, judge_model
) -> dict:
    """Run DeepEval faithfulness on every judged answer; report agreement with our own judge."""
    rows = []
    skipped: list[dict] = []
    for r in results["items"]:
        if not r.get("judge") or r["judge"]["grounded"] is None:
            continue
        ctx = [chunks[i] for i in r["retrieved_ids"]]
        try:
            lib = deepeval_faithfulness(
                client, judge_model, questions[r["id"]]["question"], r["answer"], ctx
            )
        except Exception as exc:  # truncated or invalid judge JSON: skip the item, count it
            skipped.append({"id": r["id"], "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
            continue
        rows.append(
            {
                "id": r["id"],
                "own": r["judge"]["grounded"],
                "lib_score": lib["score"],
                "lib_grounded": lib["grounded"],
            }
        )
    n = len(rows)
    agree = sum(x["own"] == x["lib_grounded"] for x in rows)
    return {
        "library": "deepeval FaithfulnessMetric",
        "n": n,
        "skipped": len(skipped),
        "skipped_items": skipped,
        "mean_faithfulness": round(sum(x["lib_score"] for x in rows) / n, 4) if n else None,
        "agreement_with_own_judge": round(agree / n, 4) if n else None,
        "items": rows,
    }
