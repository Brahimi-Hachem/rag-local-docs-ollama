"""Exact cosine-similarity vector index (numpy). Equivalent to FAISS IndexFlatIP.

At ~1k chunks an exact flat index is the right tool; an ANN library would add a dependency
(FAISS wheels are blocked by Windows App Control on the author's PC) and no measurable speed.
"""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from .chunking import Chunk


class Embedder(Protocol):
    def embed(self, model: str, texts: list[str], batch: int = 16) -> list[list[float]]: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.clip(norms, 1e-12, None)


class VectorIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, meta: dict):
        assert len(chunks) == len(vectors)
        self.chunks = chunks
        self.vectors = _normalise(np.asarray(vectors, dtype=np.float32))
        self.meta = meta

    @classmethod
    def build(cls, chunks: list[Chunk], client: Embedder, embed_model: str, meta: dict):
        vecs = client.embed(embed_model, [c.context_text for c in chunks])
        return cls(chunks, np.array(vecs), {**meta, "embed_model": embed_model})

    def search(self, query_vec: list[float], k: int = 5) -> list[tuple[Chunk, float]]:
        q = _normalise(np.asarray([query_vec], dtype=np.float32))[0]
        scores = self.vectors @ q
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        with (directory / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        (directory / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "VectorIndex":
        with (directory / "chunks.jsonl").open(encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        return cls(chunks, np.load(directory / "vectors.npy"), meta)
