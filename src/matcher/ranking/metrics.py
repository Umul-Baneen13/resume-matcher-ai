from __future__ import annotations

import math
from typing import Sequence


def precision_at_k(ranked_labels: Sequence[int], k: int, relevant_min: int = 2) -> float:
    top = list(ranked_labels)[:k]
    return sum(1 for l in top if l >= relevant_min) / k if k else 0.0


def _dcg(labels: Sequence[int], k: int) -> float:
    return sum(l / math.log2(i + 2) for i, l in enumerate(list(labels)[:k]))


def ndcg_at_k(ranked_labels: Sequence[int], k: int) -> float:
    ideal = _dcg(sorted(ranked_labels, reverse=True), k)
    return _dcg(ranked_labels, k) / ideal if ideal > 0 else 0.0
