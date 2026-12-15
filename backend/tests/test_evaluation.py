import pytest

from rag_compass.evaluation import mean_metrics, retrieval_metrics


def test_retrieval_metrics_perfect_ranking():
    metrics = retrieval_metrics(["a", "b", "c"], ["a", "b"], k=3)
    assert metrics["recall@3"] == 1.0
    assert metrics["precision@3"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == 1.0
    assert metrics["ndcg@3"] == 1.0


def test_retrieval_metrics_penalize_late_relevant_result():
    metrics = retrieval_metrics(["x", "a", "y"], ["a"], k=3)
    assert metrics["recall@3"] == 1.0
    assert metrics["mrr"] == 0.5
    assert metrics["ndcg@3"] < 1.0


def test_retrieval_metrics_require_gold_evidence():
    with pytest.raises(ValueError):
        retrieval_metrics(["a"], [], k=5)


def test_mean_metrics():
    rows = [
        {"recall@2": 1.0, "mrr": 1.0},
        {"recall@2": 0.0, "mrr": 0.5},
    ]
    assert mean_metrics(rows) == {"recall@2": 0.5, "mrr": 0.75}
