"""Command line: rag build | ask | eval | agreement."""

import argparse
import json
from pathlib import Path

from .chunking import chunk_corpus
from .config import EVAL_DIR, INDEX_DIR, RAW_DIR, Settings
from .corpus import COMMIT, load_docs
from .evaluation.golden import load_jsonl
from .evaluation.judge import check_judge_stronger
from .evaluation.labelsheet import labelling_sheet
from .evaluation.run_eval import run_eval
from .evaluation.stats import agreement_report
from .index import VectorIndex
from .ollama_client import OllamaClient
from .rag import answer_question


def cmd_build(a, s: Settings) -> None:
    docs = load_docs(RAW_DIR)
    chunks = chunk_corpus(docs, a.max_chars, a.min_chars)
    meta = {
        "corpus_commit": COMMIT,
        "max_chars": a.max_chars,
        "min_chars": a.min_chars,
        "n_docs": len(docs),
        "n_chunks": len(chunks),
    }
    idx = VectorIndex.build(chunks, OllamaClient(), a.embed_model, meta)
    idx.save(INDEX_DIR)
    print(f"{len(docs)} docs -> {len(chunks)} chunks, index saved to {INDEX_DIR}")


def cmd_ask(a, s: Settings) -> None:
    ans = answer_question(
        VectorIndex.load(INDEX_DIR),
        OllamaClient(),
        a.question,
        embed_model=a.embed_model,
        gen_model=a.gen_model,
        k=a.k,
    )
    print(ans.text)
    print(f"\ncited: {ans.cited_ids}\nretrieved: {ans.retrieved_ids}")


def cmd_eval(a, s: Settings) -> None:
    client = OllamaClient()
    if not a.retrieval_only and not a.allow_unchecked_judge:
        check_judge_stronger(client, a.judge_model, a.gen_model)
    items = load_jsonl(Path(a.golden))
    if a.limit:
        items = (
            items[: a.limit] if not a.spread else items[:: max(1, len(items) // a.limit)][: a.limit]
        )
    result = run_eval(
        VectorIndex.load(INDEX_DIR),
        client,
        items,
        embed_model=a.embed_model,
        gen_model=a.gen_model,
        judge_model=a.judge_model,
        k=a.k,
        retrieval_only=a.retrieval_only,
        log=print,
    )
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


def cmd_agreement(a, s: Settings) -> None:
    results = json.loads(Path(a.results).read_text(encoding="utf-8"))
    judge = {
        r["id"]: r["judge"]["grounded"]
        for r in results["items"]
        if r.get("judge") and r["judge"]["grounded"] is not None
    }
    human = {
        r["id"]: r["human_grounded"]
        for r in load_jsonl(Path(a.labels))
        if isinstance(r.get("human_grounded"), bool)
    }
    print(json.dumps(agreement_report(judge, human), indent=2))


def cmd_labelsheet(a, s: Settings) -> None:
    results = json.loads(Path(a.results).read_text(encoding="utf-8"))
    chunks = {c.id: c for c in VectorIndex.load(INDEX_DIR).chunks}
    questions = {i["id"]: i for i in load_jsonl(Path(a.golden))}
    Path(a.out).write_text(labelling_sheet(results, chunks, questions), encoding="utf-8")
    print(f"wrote {a.out} (judge verdicts are hidden on purpose)")


def cmd_libcompare(a, s: Settings) -> None:
    from .evaluation.lib_metric import compare_with_own_judge

    results = json.loads(Path(a.results).read_text(encoding="utf-8"))
    chunks = {c.id: c for c in VectorIndex.load(INDEX_DIR).chunks}
    questions = {i["id"]: i for i in load_jsonl(Path(a.golden))}
    out = compare_with_own_judge(results, chunks, questions, OllamaClient(), a.judge_model)
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "items"}, indent=2))


def main(argv: list[str] | None = None) -> None:
    s = Settings()
    p = argparse.ArgumentParser(prog="rag", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, gen=True, k=True):
        sp.add_argument("--embed-model", default=s.embed_model)
        if gen:
            sp.add_argument("--gen-model", default=s.gen_model)
        if k:
            sp.add_argument("--k", type=int, default=s.top_k)

    b = sub.add_parser("build", help="chunk the corpus and build the vector index")
    b.add_argument("--embed-model", default=s.embed_model)
    b.add_argument("--max-chars", type=int, default=s.max_chars)
    b.add_argument("--min-chars", type=int, default=s.min_chars)
    b.set_defaults(fn=cmd_build)

    q = sub.add_parser("ask", help="answer one question with citations")
    q.add_argument("question")
    common(q)
    q.set_defaults(fn=cmd_ask)

    e = sub.add_parser("eval", help="retrieval + groundedness evaluation on a golden file")
    e.add_argument("--golden", default=str(EVAL_DIR / "golden_draft.jsonl"))
    e.add_argument("--out", default=str(EVAL_DIR / "results" / "run.json"))
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--spread", action="store_true", help="with --limit: sample evenly, not first N")
    e.add_argument("--judge-model", default=s.judge_model)
    e.add_argument("--retrieval-only", action="store_true")
    e.add_argument("--allow-unchecked-judge", action="store_true")
    common(e)
    e.set_defaults(fn=cmd_eval)

    g = sub.add_parser("agreement", help="judge vs human labels: kappa + bootstrap CIs")
    g.add_argument("--results", required=True)
    g.add_argument("--labels", default=str(EVAL_DIR / "labels.jsonl"))
    g.set_defaults(fn=cmd_agreement)

    ls = sub.add_parser("labelsheet", help="markdown sheet for human groundedness labelling")
    ls.add_argument("--results", required=True)
    ls.add_argument("--golden", default=str(EVAL_DIR / "golden.jsonl"))
    ls.add_argument("--out", default=str(EVAL_DIR / "labelling_sheet.md"))
    ls.set_defaults(fn=cmd_labelsheet)

    lc = sub.add_parser("libcompare", help="DeepEval faithfulness vs our judge on one results file")
    lc.add_argument("--results", required=True)
    lc.add_argument("--golden", default=str(EVAL_DIR / "golden_draft.jsonl"))
    lc.add_argument("--judge-model", default=s.judge_model)
    lc.add_argument("--out", default=str(EVAL_DIR / "results" / "libcompare.json"))
    lc.set_defaults(fn=cmd_libcompare)

    a = p.parse_args(argv)
    a.fn(a, s)


if __name__ == "__main__":
    main()
