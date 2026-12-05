# rag-local-docs-ollama

[![CI](https://github.com/Brahimi-Hachem/rag-local-docs-ollama/actions/workflows/ci.yml/badge.svg)](https://github.com/Brahimi-Hachem/rag-local-docs-ollama/actions)

Retrieval-augmented question answering over 34 Kubernetes documentation pages with local Ollama models, where **the evaluation is the product**: how often retrieval finds the right source, how often answers stay grounded in it, and how far an LLM judge can be trusted compared with my own labels.

**Status: results from the local run on chunk size 1200 are in the Results section. The groundedness labels used for agreement are reference labels by Claude, not human labels.**

## Why this project
A RAG demo without numbers proves nothing, so I built the evaluation first: a golden set, retrieval metrics, a groundedness judge and a check of that judge against labels. The question I want to be able to answer is "how do you know the answers are right?" Here the answer is measured, with confidence intervals, and the weak spots are written down.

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
4. **Golden set**: 60 questions with a reference answer and verbatim evidence quotes. Gold chunks are re-derived from the quotes, so labels survive a change of chunk size. 38 factual, 16 multi-chunk, 6 unanswerable. LLM-drafted (`eval/golden_draft.jsonl`), then reviewed by me; the reviewed copy is `eval/golden.jsonl`.
5. **Metrics** (`evaluation/`):
   - Retrieval: hit@k and recall@k (k = 1, 3, 5) and MRR, with 95% bootstrap CIs. Unanswerable items are excluded.
   - Answer behaviour: correct abstention on unanswerable items, false abstention on answerable ones, share of answers citing a gold chunk.
   - Groundedness: LLM judge (`gpt-oss:20b`, larger than and different from the generator; the code refuses to run otherwise) judges each answer against the retrieved chunks.
   - Judge vs reference labels: Cohen's kappa and raw agreement with bootstrap CIs, from `eval/labels.jsonl` (`rag agreement`).
   - Library comparison: DeepEval `FaithfulnessMetric` (v4.3.7, run with the same local judge, telemetry off) compared with my own judge (`rag libcompare`).

## Results
Chunk size 1200 characters, `qwen3:14b` generator, `bge-m3` embeddings, `gpt-oss:20b` judge, k = 5. Source: `eval/results/run.json` (60 items; retrieval n = 54 answerable, groundedness n = 55 answered), `eval/results/tune_*.json`, `eval/results/agreement_reference.json`.

| Metric | Value (95% CI) |
|---|---|
| Retrieval hit@5 | 0.944 (0.870 to 1.000) |
| Retrieval hit@1 | 0.704 (0.574 to 0.815) |
| Retrieval MRR | 0.812 (0.724 to 0.890) |
| Judge groundedness rate | 0.964 (0.909 to 1.000) |
| Correct abstention (unanswerable, n = 6) | 0.833 (0.500 to 1.000) |
| Judge vs reference labels, raw agreement (n = 55) | 0.945 (0.891 to 1.000) |
| Judge vs reference labels, Cohen's kappa (n = 55) | 0.37 (-0.05 to 1.00) |
| DeepEval faithfulness vs own judge: agreement (n = 55, 0 skipped) | 0.964 (no CI computed) |
| DeepEval mean faithfulness score | 0.985 |

Chunk size, same golden set (retrieval only):

| Max chunk size | hit@5 | MRR |
|---|---|---|
| 800 | 0.852 | 0.719 |
| 1200 (chosen) | 0.944 | 0.812 |
| 1600 | 0.887 | 0.760 |

**Agreement, read this first.** The reference labels are by Claude (a stronger LLM), not human labels. n = 55. The kappa CI runs from about -0.05 to 1.00, so the agreement is indicative only. Confusion: both grounded 51, both not grounded 1, reference-only not grounded 2 (q026, q047), judge-only not grounded 1 (q043).

**Golden set provenance.** LLM-drafted, reviewed by me; 8 quotes corrected after an automated source-quote check.

A 5-item smoke run (`eval/results/smoke_5.json`) only proves that the pipeline, the judge and the library metric run end to end. It says nothing about quality.

## Failure analysis
The failures I found are answers that add claims the retrieved chunks do not support. Retrieval misses were not the main problem at chunk size 1200.

- **q026** (multi-chunk): the answer says the PersistentVolumes "will also be removed"; `statefulset#031` only says PV deletion depends on the retain policy, so the unconditional claim is unsupported. The reference labels it not grounded, the judge says grounded.
- **q047** (multi-chunk): the answer says Secret names and label keys have "similar restrictions in terms of character usage", which is not in the chunks (`secret#021` only says "valid DNS subdomain name"). Reference: not grounded; judge: grounded.
- **q007** (multi-chunk): the second claim, that DNS records resolve to the IPs of Pods selected by a headless Service, is not supported when the Service has no selector; `service#042` only mentions ready endpoint IPs. Both the reference and the judge mark it not grounded.

I did not try a fix for these in this run.

**Chunk-size label drift (q011).** The gold chunk is re-derived from the evidence quote, so the label depends on chunk size. At 800 the gold chunk is `horizontal-pod-autoscale#033`, but it is not in the top 2 retrieved; at 1200 it is retrieved first; at 1600 the gold list is empty, and retrieval n drops to 53. The 800/1200/1600 comparison therefore does not use exactly the same questions.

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
Models: `ollama pull bge-m3 qwen3:14b gpt-oss:20b`. Tested on Windows 11, RTX 5060 Ti 16 GB. Tested on a clean clone: yes, 05/12/2026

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
- The golden set was LLM-drafted and reviewed by me; the drafting model (`gpt-oss:20b`) is also the judge. Agreement is measured against reference labels by Claude, not human labels, so this bias is not measured independently.
- Kubernetes is heavily present in LLM training data. A model can answer without the context, so "grounded" is judged against the retrieved chunks, not against truth, and unanswerable questions test whether the model follows the instruction.
- 60 questions give wide confidence intervals; I report them instead of hiding them.
- Single embedding model, single chunk size (tuned once in Phase B), no re-ranking, no query rewriting.
- Exact numpy search; fine for 704 chunks, not a statement about scale.
- Judge and generator both run locally at temperature 0 with a fixed seed; Ollama output is not guaranteed bit-identical across versions or GPUs.
- Labelling showed that some answers add plausible claims the chunks do not contain (q007, q026, q047). The judge can miss these, and its agreement with the reference labels is only indicative (see Results).
- The reference labels come from Claude, not from a human reviewer. Human labels would be a stronger check.
- Gold chunks are derived from evidence quotes, so changing chunk size can change which items are scored (q011).

## Next steps
Phase B: CEO verifies the golden set, tunes chunk size once, labels groundedness, then final numbers and failure analysis. Possible later: hybrid BM25 + dense retrieval, a re-ranker.

## Licence
Code: MIT (see LICENSE). Data: Kubernetes documentation, CC BY 4.0 (see Data), not redistributed in this repo.

## Built with AI assistance
Built with AI assistance for scaffolding and review; data choices, labelling, analysis and write-up are mine.
