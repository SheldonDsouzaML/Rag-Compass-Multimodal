"""Reference metrics for retrieval evaluation on labelled query sets."""

import math
from collections.abc import Sequence


def retrieval_metrics(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int = 5,
) -> dict[str, float]:
    """Compute binary Recall@K, Precision@K, MRR, and nDCG@K for one query."""
    if k < 1:
        raise ValueError("k must be at least one")
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("Each evaluation query must have at least one relevant chunk ID.")

    ranked = list(retrieved_ids[:k])
    hits = [1 if item_id in relevant else 0 for item_id in ranked]
    hit_count = sum(hits)
    reciprocal_rank = next(
        (1.0 / rank for rank, hit in enumerate(hits, start=1) if hit),
        0.0,
    )
    dcg = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(hits, start=1))
    ideal_hits = min(len(relevant), k)
    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))

    return {
        f"recall@{k}": hit_count / len(relevant),
        f"precision@{k}": hit_count / k,
        "mrr": reciprocal_rank,
        f"ndcg@{k}": dcg / ideal_dcg if ideal_dcg else 0.0,
    }


def mean_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    """Macro-average per-query metrics."""
    if not rows:
        raise ValueError("At least one evaluated query is required.")
    keys = rows[0].keys()
    if any(row.keys() != rows[0].keys() for row in rows):
        raise ValueError("All metric rows must contain the same metric keys.")
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}
