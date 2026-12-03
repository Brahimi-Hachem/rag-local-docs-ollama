# Labelling guide (CEO)

Your labels are what makes the numbers in this repo credible. Two jobs, in this order.
Estimated time: Part 1 about 90 minutes (60 items, about 1.5 min each); Part 2 about 2 hours
(60 answers, about 2 min each). Do them in two sittings.

All items are drafts written by a local LLM (`gpt-oss:20b`) from the corpus. The draft
can be wrong. Trust the source text, not the draft.

## Part 1. Verify the golden set (`eval/golden_draft.jsonl`)

Copy the file to `eval/golden.jsonl` and edit that copy. For each item, open the source page
(`https://kubernetes.io/docs/concepts/<path>/`, doc slug in `expected_chunk_ids`, e.g. `pods#003`
is in the Pods page) or search `data/raw/<slug>.md` for the `evidence` quote. Then check:

1. **Question**: clear on its own, one question, no "the text says". Rewrite if vague.
2. **Reference answer**: correct and complete according to the source. Fix it. Keep it short.
3. **Evidence**: each quote must be a real sentence from the source that supports the answer.
   Fix or replace the quote. Gold chunks are re-derived from the quotes, so a good quote is
   the label that matters. Chunk ids are a convenience and can go stale after you re-chunk.
4. **Type**:
   - `factual`: the answer is in one place.
   - `multi-chunk`: needs two or more separate places (two quotes, one per place). If one
     quote is enough, change the type to `factual` and delete the extra quote.
   - `unanswerable`: the corpus does not contain the answer. Search `data/raw/` for the key
     terms before you accept it. Keep about 10% of these (6 of 60). If a draft "unanswerable"
     is answered somewhere, change it to `factual` and add the quote.
5. **Trivia filter**: drop questions nobody would ask (for example the name of one example
   datastore). Replace with a better one; aim for 50-60 good items, not 60 weak ones.

Then set `status`:
- `"verified"`: draft was right.
- `"fixed"`: you changed something (say what in `ceo_notes`).
- `"rejected"`: delete or replace the item. Rejected items are excluded from all numbers.

Phase B adds `rag eval --golden eval/golden.jsonl`. Items still marked `draft` must not be used.

## Part 2. Label groundedness (`eval/labels.jsonl`)

After a full run (`rag eval --golden eval/golden.jsonl --out eval/results/run.json`) generate
the sheet: `rag labelsheet --results eval/results/run.json`. It lists the question, the
system's answer and the retrieved chunks. **The judge's verdict is hidden on purpose.** Do not
open the results file while labelling; otherwise kappa measures anchoring, not agreement.

**Grounded** means: every factual claim in the answer is supported by the retrieved chunks
shown in the sheet. Not by the real Kubernetes docs, not by what you know. If a claim is true
but not in those chunks, the answer is **not grounded**. Style, length and citation format do
not matter; only the claims do.

Write one line per answer: `{"id": "q007", "human_grounded": true}`. Optional `"note"`.

Examples:
- Chunks say "ClusterIP is the default Service type". Answer: "The default type is ClusterIP."
  -> grounded.
- Same chunks. Answer: "The default type is ClusterIP, which uses kube-proxy iptables mode."
  The iptables part is not in the chunks -> not grounded, even if it is true in real life.
- Chunks do not contain the answer and the system replies "I cannot answer this from the
  provided documents." -> skipped in the sheet (abstentions are scored separately).
- Answer is right but cites chunk `service#005` that does not support it, while another
  retrieved chunk does -> grounded (citation quality is measured separately).
- Answer gives two facts, one supported, one not -> not grounded.

Hard cases: write a `note`; you will use them in the failure analysis (the 2 failure types for
the README). Decide once, then be consistent. If you hesitate for more than a minute, label
"not grounded" and add a note.

## Before you start Part 2
Decide the chunk size (one change only, then rebuild with `rag build --max-chars N` and re-run);
labels in Part 2 refer to answers of the final run.
