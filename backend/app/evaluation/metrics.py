
from collections.abc import Collection, Sequence
from typing import Hashable


def _validate_inputs(
    retrieved_ids: Sequence[Hashable],
    relevant_ids: Collection[Hashable],
    k: int,
) -> None:
    """Validate retrieval metric inputs."""

    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")

    if not relevant_ids:
        raise ValueError("relevant_ids must not be empty.")

    if len(retrieved_ids) != len(set(retrieved_ids)):
        raise ValueError("retrieved_ids must not contain duplicates.")


def precision_at_k(
    retrieved_ids: Sequence[Hashable],
    relevant_ids: Collection[Hashable],
    k: int = 5,
) -> float:
    """Calculate the proportion of top-k results that are relevant."""

    _validate_inputs(retrieved_ids, relevant_ids, k)

    top_k = retrieved_ids[:k]
    relevant_retrieved = sum(
        1 for chunk_id in top_k if chunk_id in relevant_ids
    )

    return relevant_retrieved / k


def recall_at_k(
    retrieved_ids: Sequence[Hashable],
    relevant_ids: Collection[Hashable],
    k: int = 5,
) -> float:
    """Calculate the proportion of relevant chunks found in top-k."""

    _validate_inputs(retrieved_ids, relevant_ids, k)

    top_k = retrieved_ids[:k]
    relevant_retrieved = sum(
        1 for chunk_id in top_k if chunk_id in relevant_ids
    )

    return relevant_retrieved / len(relevant_ids)


def hit_rate_at_k(
    retrieved_ids: Sequence[Hashable],
    relevant_ids: Collection[Hashable],
    k: int = 5,
) -> float:
    """Return 1 if at least one relevant chunk appears in top-k."""

    _validate_inputs(retrieved_ids, relevant_ids, k)

    return float(
        any(chunk_id in relevant_ids for chunk_id in retrieved_ids[:k])
    )


def mean_reciprocal_rank(
    retrieved_ids: Sequence[Hashable],
    relevant_ids: Collection[Hashable],
) -> float:
    """Calculate reciprocal rank of the first relevant result."""

    _validate_inputs(retrieved_ids, relevant_ids, k=1)

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def evaluate_retrieval(
    retrieved_ids: Sequence[Hashable],
    relevant_ids: Collection[Hashable],
    k: int = 5,
) -> dict[str, float]:
    """Calculate the standard retrieval evaluation metrics."""

    _validate_inputs(retrieved_ids, relevant_ids, k)

    return {
        f"precision@{k}": precision_at_k(
            retrieved_ids, relevant_ids, k
        ),
        f"recall@{k}": recall_at_k(
            retrieved_ids, relevant_ids, k
        ),
        f"hit_rate@{k}": hit_rate_at_k(
            retrieved_ids, relevant_ids, k
        ),
        "mrr": mean_reciprocal_rank(
            retrieved_ids, relevant_ids
        ),
    }
