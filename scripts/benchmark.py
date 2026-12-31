"""Baseline (keyword overlap) vs Hybrid matcher on a golden set. Prints markdown tables.

Usage: python scripts/benchmark.py [--data data/golden_demo.jsonl] [--split dev|test|all]
Run --split test only once per release candidate (frozen holdout).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from matcher.ranking.baseline import keyword_overlap_score  # noqa: E402
from matcher.ranking.hybrid_matcher import HybridMatcher  # noqa: E402
from matcher.ranking.metrics import ndcg_at_k, precision_at_k  # noqa: E402


def load(path: Path, split: str) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows if split == "all" else [r for r in rows if r["split"] == split]


def evaluate(rows: list[dict]) -> dict[str, dict]:
    matcher = HybridMatcher().fit([r["resume"]["text"] for r in rows] +
                                  [r["job"]["description"] for r in rows])  # unlabeled corpus only
    by_job: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_job[r["job"]["id"]].append(r)

    scorers = {
        "Baseline (keyword overlap)": lambda r: keyword_overlap_score(
            f"{r['job']['title']} {r['job']['description']}", r["resume"]["text"]),
        "Hybrid matcher": lambda r: matcher.score(r["job"], r["resume"])["score"],
    }
    results: dict[str, dict] = {}
    for name, fn in scorers.items():
        per = defaultdict(lambda: defaultdict(list))
        for jid, items in by_job.items():
            ranked = sorted(items, key=lambda r: (-fn(r), r["resume"]["id"]))
            labels = [r["label"] for r in ranked]
            hn_top5 = sum(1 for r in ranked[:5] if r["hard_negative"]) / 5
            fam = items[0]["family"]
            for key in ("ALL", fam):
                per[key]["p5"].append(precision_at_k(labels, 5))
                per[key]["ndcg10"].append(ndcg_at_k(labels, 10))
                per[key]["hn5"].append(hn_top5)
        results[name] = {k: {m: sum(v) / len(v) for m, v in d.items()} for k, d in per.items()}
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "golden_demo.jsonl"))
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    args = ap.parse_args()
    rows = load(Path(args.data), args.split)
    jobs = len({r["job"]["id"] for r in rows})
    res = evaluate(rows)

    print(f"Split: {args.split} | pairs: {len(rows)} | jobs: {jobs} (relevant = label >= 2)\n")
    print("| Method | Precision@5 | NDCG@10 | Hard-neg in top-5 (lower is better) |")
    print("|---|---|---|---|")
    for name, r in res.items():
        a = r["ALL"]
        print(f"| {name} | {a['p5']:.3f} | {a['ndcg10']:.3f} | {a['hn5']:.3f} |")

    fams = sorted(k for k in next(iter(res.values())) if k != "ALL")
    print("\nPer role family (NDCG@10):\n")
    print("| Method | " + " | ".join(fams) + " |")
    print("|---|" + "---|" * len(fams))
    for name, r in res.items():
        print(f"| {name} | " + " | ".join(f"{r[f]['ndcg10']:.3f}" for f in fams) + " |")


if __name__ == "__main__":
    main()
