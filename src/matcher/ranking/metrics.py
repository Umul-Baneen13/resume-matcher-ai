from __future__ import annotations

import math
from typing import Sequence


def precision_at_k(ranked_labels: Sequence[int], k: int, relevant_min: int = 2) -> float:
    top = list(ranked_labels)[:k]
    return sum(1 for l in top if l >= relevant_min) / k if k else 0.0


def _gain(rel: float, exponential: bool) -> float:
    return (2 ** rel - 1) if exponential else rel


def _dcg(labels: Sequence[int], k: int, exponential: bool) -> float:
    # rank starts at 1, so the discount is log2(rank + 1) = log2(i + 2)
    return sum(_gain(l, exponential) / math.log2(i + 2) for i, l in enumerate(list(labels)[:k]))


def ndcg_at_k(ranked_labels: Sequence[int], k: int, exponential: bool = False) -> float:
    """NDCG@k. exponential=True uses gain (2**rel - 1); default keeps the linear gain."""
    ideal = _dcg(sorted(ranked_labels, reverse=True), k, exponential)
    return _dcg(ranked_labels, k, exponential) / ideal if ideal > 0 else 0.0
