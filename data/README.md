# Data

Raw data and the index are git-ignored. Do not commit them.

- Download: `python scripts/download_corpus.py` writes `data/raw/<slug>.md` and `data/raw/MANIFEST.json`.
- Source: https://github.com/kubernetes/website, commit `77717ad9f9e1d4913b428169abb3d8accf725e30`, `content/en/docs/concepts/` (34 pages).
- Licence: CC BY 4.0 (repo LICENSE and kubernetes.io footer, verified 2026-12-03). Credit: (c) The Kubernetes Authors.
- Index: `rag build` writes `data/index/` (vectors.npy, chunks.jsonl, meta.json).
