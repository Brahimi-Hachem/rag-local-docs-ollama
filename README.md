# rag-local-docs-ollama

[![CI](https://github.com/Brahimi-Hachem/rag-local-docs-ollama/actions/workflows/ci.yml/badge.svg)](https://github.com/Brahimi-Hachem/rag-local-docs-ollama/actions)

Retrieval-augmented question answering over 34 Kubernetes documentation pages with local Ollama models, where **the evaluation is the product**: how often retrieval finds the right source, how often answers stay grounded in it, and how far an LLM judge can be trusted compared with my own labels.

**Status: Phase A (pipeline + eval code + draft golden set). Results are pending CEO labels; no numbers are published yet.**

## Why this project
TODO(CEO): 3-4 sentences in your own words. Why evaluation-first, what question an interviewer should be able to ask ("how do you know the answers are right?").

## Data
- Source: Kubernetes documentation, 34 concept pages (`kubernetes/website`, `content/en/docs/concepts/`), pinned to commit `77717ad9f9e1d4913b428169abb3d8accf725e30`.
- Licence: CC BY 4.0, verified on the repo `LICENSE` and the kubernetes.io page footer on 2026-12-03.
- Attribution: Kubernetes documentation, (c) The Kubernetes Authors, CC BY 4.0, https://github.com/kubernetes/website. Changes: front matter, Hugo shortcodes, HTML comments and link targets removed; text split into chunks. Not endorsed by the Kubernetes project or the Linux Foundation.
- Raw pages are not committed. `python scripts/download_corpus.py` fetches them into `data/raw/` (about 630 KB, `MANIFEST.json` records sha256 and access date).
- Licence log: see `data/README.md`.

## Approach
1. **Chunking** (`chunking.py`): heading-aware, max 1200 characters, code blocks kept whole; stable ids such as `pod-lifecycle#007`. 704 chunks at the default size.
2. **Embeddings + index**: `bge-m3` through Ollama, exact cosine search over a numpy matrix (`index.py`). At 704 vectors an exact flat index is the right tool; it is the same as FAISS `IndexFlatIP`. (FAISS wheels are blocked by Windows App Control on my PC, so I did not use them.)
3. **Answering** (`rag.py`): top-5 chunks go to `qwen3:14b` (the candidate), which must cite chunk ids and abstain if the context lacks the answer. Citations are parsed and checked against the retrieved ids.
4. **Golden set**: 60 questions with a reference answer and verbatim evidence quotes. Gold chunks are re-derived from the quotes, so labels survive a change of chunk size. 38 factual, 16 multi-chunk, 6 unanswerable. **Currently a machine-written draft (`eval/golden_draft.jsonl`), every item marked "draft — CEO to verify".**
5. **Metrics** (`evaluation/`):
   - Retrieval: hit@k and recall@k (k = 1, 3, 5) and MRR, with 95% bootstrap CIs. Unanswerable items are excluded.
   - Answer behaviour: correct abstention on unanswerable items, false abstention on answerable ones, share of answers citing a gold chunk.
   - Groundedness: LLM judge (`gpt-oss:20b`, larger than and different from the generator; the code refuses to run otherwise) judges each answer against the retrieved chunks.
   - Judge vs human: Cohen's kappa and raw agreement with bootstrap CIs, from `eval/labels.jsonl` (`rag agreement`).
   - Library comparison: DeepEval `FaithfulnessMetric` (v4.3.7, run with the same local judge, telemetry off) compared with my own judge (`rag libcompare`).

## Results
Pending CEO labels. Planned table (filled from `eval/results/run.json`, same numbers as the run output):

| Metric | Value (95% CI) |
|---|---|
| Retrieval hit@5 | pending CEO labels |
| Retrieval MRR | pending CEO labels |
| Judge groundedness rate | pending CEO labels |
| Judge vs human kappa | pending CEO labels |
| DeepEval faithfulness vs own judge | pending CEO labels |

A 5-item smoke run (`eval/results/smoke_5.json`) only proves that the pipeline, the judge and the library metric run end to end. Five items on an unverified draft say nothing about quality.

## Failure analysis
TODO(CEO): after labelling, describe the 2 failure types you found (for example retrieval misses on multi-chunk questions, or answers that add true-but-unsupported claims), with 1-2 concrete examples each from `eval/results/run.json` and the fix you tried.

## How to run
```powershell
./tasks.ps1 setup                                # venv, installs package + dev tools
.\.venv\Scripts\pip install -e ".[compare]"      # optional: DeepEval
.\.venv\Scripts\python scripts\download_corpus.py
.\.venv\Scripts\rag build                        # needs Ollama with bge-m3
.\.venv\Scripts\rag ask "What happens to a Pod when its node fails?"
.\.venv\Scripts\rag eval --golden eval\golden.jsonl --out eval\results\run.json
.\.venv\Scripts\rag labelsheet --results eval\results\run.json
.\.venv\Scripts\rag agreement --results eval\results\run.json --labels eval\labels.jsonl
./tasks.ps1 test                                 # ruff + pytest, no Ollama needed
```
Models: `ollama pull bge-m3 qwen3:14b gpt-oss:20b`. Tested on Windows 11, RTX 5060 Ti 16 GB. Tested on a clean clone: TODO(CEO) (yes/no, date).

**CI runs on CPU only and does not call Ollama.** It runs ruff and pytest with a mocked LLM, so it checks the logic (chunking, metrics, kappa, bootstrap, judge rules, citation parsing), not model quality. Model results come from local runs saved in `eval/results/`.
TODO(CEO): add one visibly failing-then-fixed CI run before publishing.

## Project structure
```
src/rag_local_docs/       chunking, index, rag (answering), ollama_client, cli
src/rag_local_docs/evaluation/  golden, metrics, stats (kappa, bootstrap), judge, run_eval, labelsheet, lib_metric
scripts/                  download_corpus.py, make_golden_draft.py
eval/                     golden_draft.jsonl, LABELLING-GUIDE.md, results/
tests/                    pytest, mocked LLM
data/                     raw docs and index (git-ignored)
```

## Limits
- Golden set is a draft until CEO verification (Phase B). The drafting model (`gpt-oss:20b`) is the same one used as judge, a possible bias that the human labels are there to measure.
- Kubernetes is heavily present in LLM training data. A model can answer without the context, so "grounded" is judged against the retrieved chunks, not against truth, and unanswerable questions test whether the model follows the instruction.
- 60 questions give wide confidence intervals; I report them instead of hiding them.
- Single embedding model, single chunk size (tuned once in Phase B), no re-ranking, no query rewriting.
- Exact numpy search; fine for 704 chunks, not a statement about scale.
- Judge and generator both run locally at temperature 0 with a fixed seed; Ollama output is not guaranteed bit-identical across versions or GPUs.
TODO(CEO): add the limits you found while labelling.

## Next steps
Phase B: CEO verifies the golden set, tunes chunk size once, labels groundedness, then final numbers and failure analysis. Possible later: hybrid BM25 + dense retrieval, a re-ranker.

## Licence
Code: MIT (see LICENSE). Data: Kubernetes documentation, CC BY 4.0 (see Data), not redistributed in this repo.

## Built with AI assistance
Built with AI assistance for scaffolding and review; data choices, labelling, analysis and write-up are mine.
