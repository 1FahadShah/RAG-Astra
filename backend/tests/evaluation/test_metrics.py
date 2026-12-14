
import pytest

from app.evaluation.metrics import (
    evaluate_retrieval,
    hit_rate_at_k,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
)


def test_precision_at_k():
    retrieved = ["A", "B", "C", "D", "E"]
    relevant = {"A", "C", "F"}

    assert precision_at_k(retrieved, relevant, k=5) == 0.4


def test_recall_at_k():
    retrieved = ["A", "B", "C", "D", "E"]
    relevant = {"A", "C", "F"}

    assert recall_at_k(retrieved, relevant, k=5) == pytest.approx(2 / 3)


def test_hit_rate_when_relevant_result_exists():
    assert hit_rate_at_k(["A", "B", "C"], {"C"}, k=3) == 1.0


def test_hit_rate_when_no_relevant_result_exists():
    assert hit_rate_at_k(["A", "B", "C"], {"D"}, k=3) == 0.0


def test_mrr_uses_first_relevant_rank():
    assert mean_reciprocal_rank(
        ["A", "B", "C", "D"], {"C", "D"}
    ) == pytest.approx(1 / 3)


def test_mrr_when_no_relevant_result_exists():
    assert mean_reciprocal_rank(
        ["A", "B", "C"], {"D"}
    ) == 0.0


def test_metrics_when_retrieval_is_empty():
    retrieved = []
    relevant = {"A", "B"}

    assert precision_at_k(retrieved, relevant, k=5) == 0.0
    assert recall_at_k(retrieved, relevant, k=5) == 0.0
    assert hit_rate_at_k(retrieved, relevant, k=5) == 0.0
    assert mean_reciprocal_rank(retrieved, relevant) == 0.0


def test_precision_penalizes_fewer_results_than_k():
    assert precision_at_k(["A", "B"], {"A", "B"}, k=5) == 0.4


def test_duplicate_retrieved_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicates"):
        precision_at_k(["A", "A"], {"A"}, k=2)


def test_empty_relevant_set_is_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        recall_at_k(["A", "B"], set(), k=2)


def test_invalid_k_is_rejected():
    with pytest.raises(ValueError, match="positive integer"):
        precision_at_k(["A"], {"A"}, k=0)


def test_boolean_k_is_rejected():
    with pytest.raises(ValueError, match="positive integer"):
        precision_at_k(["A"], {"A"}, k=True)


def test_evaluate_retrieval_returns_all_metrics():
    result = evaluate_retrieval(
        retrieved_ids=["A", "B", "C", "D"],
        relevant_ids={"B", "D"},
        k=4,
    )

    assert result == {
        "precision@4": 0.5,
        "recall@4": 1.0,
        "hit_rate@4": 1.0,
        "mrr": 0.5,
    }
