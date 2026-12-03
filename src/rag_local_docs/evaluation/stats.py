"""Cohen's kappa, bootstrap confidence intervals, judge-vs-human agreement."""

import random
from collections.abc import Callable, Sequence


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """(mean, lo, hi): percentile bootstrap CI of the mean."""
    vals = list(values)
    if not vals:
        raise ValueError("no values")
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(rng.choices(vals, k=n)) / n for _ in range(n_boot))
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot) - 1]
    return sum(vals) / n, lo, hi


def cohens_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Cohen's kappa for two binary raters. Returns nan if chance agreement is 1."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def bootstrap_paired(
    a: Sequence[bool],
    b: Sequence[bool],
    stat: Callable[[Sequence[bool], Sequence[bool]], float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile CI of a paired statistic (resamples items; nan resamples are dropped)."""
    rng = random.Random(seed)
    n = len(a)
    vals = []
    for _ in range(n_boot):
        idx = rng.choices(range(n), k=n)
        v = stat([a[i] for i in idx], [b[i] for i in idx])
        if v == v:  # not nan
            vals.append(v)
    vals.sort()
    if not vals:
        return float("nan"), float("nan")
    return vals[int((alpha / 2) * len(vals))], vals[int((1 - alpha / 2) * len(vals)) - 1]


def agreement_report(judge: dict[str, bool], human: dict[str, bool], seed: int = 0) -> dict:
    """Judge vs human groundedness labels, joined on item id."""
    ids = sorted(set(judge) & set(human))
    if not ids:
        raise ValueError("no overlapping ids between judge verdicts and human labels")
    j, h = [judge[i] for i in ids], [human[i] for i in ids]
    kappa = cohens_kappa(j, h)
    k_lo, k_hi = bootstrap_paired(j, h, cohens_kappa, seed=seed)
    raw = lambda x, y: sum(p == q for p, q in zip(x, y, strict=True)) / len(x)  # noqa: E731
    r_lo, r_hi = bootstrap_paired(j, h, raw, seed=seed)
    return {
        "n": len(ids),
        "kappa": round(kappa, 4),
        "kappa_ci95": [round(k_lo, 4), round(k_hi, 4)],
        "raw_agreement": round(raw(j, h), 4),
        "raw_agreement_ci95": [round(r_lo, 4), round(r_hi, 4)],
        "confusion": {  # rows = human, cols = judge
            "human_grounded_judge_grounded": sum(x and y for x, y in zip(h, j, strict=True)),
            "human_grounded_judge_not": sum(x and not y for x, y in zip(h, j, strict=True)),
            "human_not_judge_grounded": sum(y and not x for x, y in zip(h, j, strict=True)),
            "human_not_judge_not": sum(not x and not y for x, y in zip(h, j, strict=True)),
        },
        "disagreements": [i for i in ids if judge[i] != human[i]],
    }
