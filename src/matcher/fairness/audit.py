"""Four-fifths (80%) adverse-impact audit. Pure function, no dependencies."""
from __future__ import annotations

from typing import Any, Iterable, Mapping


def evaluate_fairness(records: Iterable[Mapping[str, Any]] | None, threshold: float) -> dict[str, Any]:
    """Selection rate per group and the min/max impact ratio.

    Malformed records (missing keys, non-numeric score) are skipped. An empty cohort, or a
    threshold nobody meets, returns impact_ratio 1.0 instead of dividing by zero.
    """
    threshold = float(threshold)
    totals: dict[str, int] = {}
    passed: dict[str, int] = {}
    for rec in records or []:
        if not isinstance(rec, Mapping) or "group" not in rec or "score" not in rec:
            continue
        try:
            score = float(rec["score"])
        except (TypeError, ValueError):
            continue
        group = str(rec["group"])
        totals[group] = totals.get(group, 0) + 1
        if score >= threshold:
            passed[group] = passed.get(group, 0) + 1

    selection_rates = {g: round(passed.get(g, 0) / n, 3) for g, n in totals.items()}
    max_rate = max(selection_rates.values(), default=0.0)
    min_rate = min(selection_rates.values(), default=0.0)
    impact_ratio = round(min_rate / max_rate, 3) if max_rate > 0 else 1.0
    return {
        "selection_rates": selection_rates,
        "impact_ratio": impact_ratio,
        "passes_four_fifths": impact_ratio >= 0.8,
    }
