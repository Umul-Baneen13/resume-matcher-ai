"""Offline ranking evaluation on the golden set (shared by the pytest gates)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Callable

from matcher.ranking.baseline import keyword_overlap_score
from matcher.ranking.hybrid_matcher import HybridMatcher
from matcher.ranking.metrics import ndcg_at_k, precision_at_k

GOLDEN_PATH = Path(__file__).resolve().parents[3] / "data" / "golden_demo.jsonl"


def load_golden(path: str | Path | None = None, split: str = "dev") -> list[dict]:
    lines = Path(path or GOLDEN_PATH).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(l) for l in lines if l.strip()]
    return rows if split == "all" else [r for r in rows if r["split"] == split]


def hybrid_scorer(matcher: HybridMatcher) -> Callable[[dict], float]:
    return lambda r: matcher.score(r["job"], r["resume"])["score"]


def baseline_scorer(r: dict) -> float:
    return keyword_overlap_score(f"{r['job']['title']} {r['job']['description']}", r["resume"]["text"])


def evaluate(rows: list[dict], scorer: Callable[[dict], float], exponential: bool = True) -> dict[str, dict[str, float]]:
    """Rank each job's resumes by scorer (ties broken by resume id) and average the metrics."""
    by_job: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_job[r["job"]["id"]].append(r)
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for items in by_job.values():
        ranked = sorted(items, key=lambda r: (-scorer(r), r["resume"]["id"]))
        labels = [r["label"] for r in ranked]
        values = {
            "p5": precision_at_k(labels, 5),
            "ndcg10": ndcg_at_k(labels, 10, exponential=exponential),
            "hn5": sum(1 for r in ranked[:5] if r["hard_negative"]) / 5,
        }
        for key in ("ALL", items[0]["family"]):
            for name, v in values.items():
                acc[key][name].append(v)
    return {k: {m: sum(v) / len(v) for m, v in d.items()} for k, d in acc.items()}
