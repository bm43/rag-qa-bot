from __future__ import annotations

import math


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of the relevant set that appears in the top-k.

    With a single positive per query this is 0.0 or 1.0, and its mean over queries is
    the "did we retrieve the right chunk at all" number.
    """
    if not relevant_ids:
        return 0.0
    hits = len(set(ranked_ids[:k]) & relevant_ids)
    return hits / len(relevant_ids)


def mrr(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    """Reciprocal rank of the first relevant hit; 0.0 if none is retrieved.

    Rewards putting the right chunk near the top, not merely somewhere in the list —
    which is what matters when only the top few chunks fit in the generator's context.
    """
    for rank, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Normalized DCG at k under binary relevance (gain 1 for relevant, 0 otherwise)."""
    if not relevant_ids:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(ranked_ids[:k], start=1)
        if chunk_id in relevant_ids
    )
    # Ideal ranking puts min(k, |relevant|) relevant items in the top positions.
    ideal_hits = min(k, len(relevant_ids))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    """Per-query average precision; the mean over queries is MAP.

    Precision is sampled at each relevant hit, then averaged over the total number of
    relevant items — so relevant items that were never retrieved still count against it.
    """
    if not relevant_ids:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id in relevant_ids:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant_ids)
