"""End-to-end evaluation: retrieval metrics, answer behaviour, groundedness by LLM-judge."""

from collections.abc import Callable

from ..index import VectorIndex
from ..rag import answer_question
from .golden import resolve_gold
from .judge import judge_groundedness
from .metrics import retrieval_report
from .stats import bootstrap_ci


def run_eval(
    index: VectorIndex,
    client,
    items: list[dict],
    *,
    embed_model: str,
    gen_model: str,
    judge_model: str,
    k: int = 5,
    retrieval_only: bool = False,
    log: Callable[[str], None] = lambda _: None,
) -> dict:
    by_id = {c.id: c for c in index.chunks}
    rows = []
    for n, item in enumerate(items, start=1):
        gold = resolve_gold(item, index.chunks)
        row: dict = {"id": item["id"], "type": item["type"], "gold_ids": gold}
        if retrieval_only:
            from ..rag import retrieve

            hits = retrieve(index, client, item["question"], embed_model, k)
            row["retrieved_ids"] = [c.id for c, _ in hits]
        else:
            ans = answer_question(
                index, client, item["question"], embed_model=embed_model, gen_model=gen_model, k=k
            )
            row.update(
                retrieved_ids=ans.retrieved_ids,
                answer=ans.text,
                cited_ids=ans.cited_ids,
                abstained=ans.abstained,
                cites_gold=bool(set(ans.cited_ids) & set(gold)),
            )
            if ans.abstained:
                row["judge"] = None
            else:
                ctx = [by_id[i] for i in ans.retrieved_ids]
                row["judge"] = judge_groundedness(
                    client, judge_model, item["question"], ans.text, ctx
                )
        rows.append(row)
        log(f"[{n}/{len(items)}] {item['id']} {item['type']}")
    return {
        "config": {
            "embed_model": embed_model,
            "gen_model": gen_model,
            "judge_model": judge_model,
            "k": k,
            "retrieval_only": retrieval_only,
            **index.meta,
        },
        "summary": summarise(rows),
        "items": rows,
    }


def _rate(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    mean, lo, hi = bootstrap_ci(vals)
    return {"n": len(vals), "mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def summarise(rows: list[dict]) -> dict:
    out = {"retrieval": retrieval_report([(r["retrieved_ids"], r["gold_ids"]) for r in rows])}
    gen = [r for r in rows if "answer" in r]
    if not gen:
        return out
    answerable = [r for r in gen if r["type"] != "unanswerable"]
    unans = [r for r in gen if r["type"] == "unanswerable"]
    judged = [r for r in gen if r.get("judge") and r["judge"]["grounded"] is not None]
    out["answers"] = {
        "false_abstention_rate": _rate([float(r["abstained"]) for r in answerable]),
        "correct_abstention_rate": _rate([float(r["abstained"]) for r in unans]),
        "cites_gold_chunk_rate": _rate([float(r["cites_gold"]) for r in answerable]),
        "grounded_rate": _rate([float(r["judge"]["grounded"]) for r in judged]),
        "judge_errors": sum(1 for r in gen if r.get("judge") and r["judge"]["error"]),
    }
    return out
