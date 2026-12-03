import math

import pytest

from rag_local_docs.evaluation.judge import (
    check_judge_stronger,
    parse_verdict,
)
from rag_local_docs.evaluation.metrics import (
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
    retrieval_report,
)
from rag_local_docs.evaluation.stats import agreement_report, bootstrap_ci, cohens_kappa


def test_hit_recall_mrr():
    ranked = ["a", "b", "c", "d"]
    assert hit_at_k(ranked, ["c"], 2) == 0.0
    assert hit_at_k(ranked, ["c"], 3) == 1.0
    assert recall_at_k(ranked, ["a", "d"], 3) == 0.5
    assert reciprocal_rank(ranked, ["c", "d"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, ["z"]) == 0.0


def test_retrieval_report_skips_unanswerable_and_has_ci():
    rows = [(["a", "b"], ["a"]), (["x", "a"], ["a"]), (["x", "y"], []), (["q"], ["z"])]
    rep = retrieval_report(rows, ks=(1, 2))
    assert rep["n"] == 3
    assert rep["hit@1"]["mean"] == pytest.approx(1 / 3, abs=1e-4)
    assert rep["hit@2"]["mean"] == pytest.approx(2 / 3, abs=1e-4)
    assert rep["mrr"]["mean"] == pytest.approx((1 + 0.5 + 0) / 3, abs=1e-4)
    lo, hi = rep["hit@1"]["ci95"]
    assert lo <= rep["hit@1"]["mean"] <= hi


def test_kappa_known_values():
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    # po = 0.5, pe = 0.5 -> kappa 0
    assert cohens_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    # textbook example: 20/5/10/15 -> kappa 0.4
    a = [True] * 25 + [False] * 25
    b = [True] * 20 + [False] * 5 + [True] * 10 + [False] * 15
    assert cohens_kappa(a, b) == pytest.approx(0.4)
    assert math.isnan(cohens_kappa([True, True], [True, True]))


def test_bootstrap_ci_is_deterministic_and_brackets_mean():
    vals = [1.0] * 30 + [0.0] * 20
    m, lo, hi = bootstrap_ci(vals, seed=1)
    assert (m, lo, hi) == bootstrap_ci(vals, seed=1)
    assert lo < m < hi and 0.45 < lo and hi < 0.75


def test_agreement_report():
    human = {f"q{i}": i % 3 != 0 for i in range(30)}
    judge = dict(human)
    judge["q1"] = not judge["q1"]
    rep = agreement_report(judge, human)
    assert rep["n"] == 30 and rep["disagreements"] == ["q1"]
    assert rep["raw_agreement"] == pytest.approx(29 / 30, abs=1e-4)
    assert rep["kappa_ci95"][0] <= rep["kappa"] <= rep["kappa_ci95"][1] + 1e-9
    with pytest.raises(ValueError):
        agreement_report({"a": True}, {"b": True})


def test_parse_verdict():
    ok = parse_verdict('Sure: {"unsupported_claims": [], "grounded": true}')
    assert ok["grounded"] is True and ok["error"] is None
    bad = parse_verdict('{"unsupported_claims": ["x"], "grounded": true}')
    assert bad["grounded"] is False  # contradictory verdict resolved strictly
    assert parse_verdict("no json")["grounded"] is None
    assert parse_verdict('{"grounded": "yes"}')["error"]


def test_judge_must_be_different_and_larger(fake):
    check_judge_stronger(fake, "judge", "gen")
    with pytest.raises(ValueError, match="same model"):
        check_judge_stronger(fake, "gen", "gen")
    fake.sizes = {"gen": 20.0, "judge": 8.0}
    with pytest.raises(ValueError, match="not larger"):
        check_judge_stronger(fake, "judge", "gen")
    fake.sizes = {"gen": 20.0}
    with pytest.raises(ValueError, match="cannot compare"):
        check_judge_stronger(fake, "judge", "gen")
