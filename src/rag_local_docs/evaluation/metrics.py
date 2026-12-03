"""Retrieval metrics. Unanswerable items have no gold chunks and are excluded."""

from .stats import bootstrap_ci


def hit_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    """1.0 if any gold chunk is in the top-k."""
    return float(any(r in set(gold) for r in ranked[:k]))


def recall_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    """Fraction of gold chunks found in the top-k (matters for multi-chunk questions)."""
    return len(set(ranked[:k]) & set(gold)) / len(gold)


def reciprocal_rank(ranked: list[str], gold: list[str]) -> float:
    """1/rank of the first gold chunk; 0 if none retrieved."""
    for i, r in enumerate(ranked, start=1):
        if r in gold:
            return 1.0 / i
    return 0.0


def retrieval_report(
    rows: list[tuple[list[str], list[str]]], ks: tuple[int, ...] = (1, 3, 5), seed: int = 0
) -> dict:
    """rows = [(ranked_ids, gold_ids)]. Returns mean + 95% bootstrap CI per metric."""
    rows = [(r, g) for r, g in rows if g]
    out: dict = {"n": len(rows)}
    if not rows:
        return out
    series = {f"hit@{k}": [hit_at_k(r, g, k) for r, g in rows] for k in ks}
    series.update({f"recall@{k}": [recall_at_k(r, g, k) for r, g in rows] for k in ks})
    series["mrr"] = [reciprocal_rank(r, g) for r, g in rows]
    for name, vals in series.items():
        mean, lo, hi = bootstrap_ci(vals, seed=seed)
        out[name] = {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    return out
