"""Offline ranking-metric gate on the golden benchmark (runs in seconds, no network, no keys)."""
import hashlib

import pytest

from helpers import ROOT, golden, matcher
from matcher.ranking.evaluation import baseline_scorer, evaluate, hybrid_scorer
from matcher.ranking.metrics import ndcg_at_k, precision_at_k

NDCG_GATE = 0.80
P5_GATE = 0.75


def dev_results():
    rows = list(golden("all"))
    dev = [r for r in rows if r["split"] == "dev"]
    return evaluate(dev, hybrid_scorer(matcher())), evaluate(dev, baseline_scorer)


# ---------- metric implementation (task formula: gain 2**rel - 1, discount log2(rank + 1)) ----------
def test_ndcg_perfect_ranking_is_one():
    assert abs(ndcg_at_k([3, 2, 0], 3, exponential=True) - 1.0) < 1e-9


def test_ndcg_hand_computed_value():
    # DCG = 3/log2(3) + 7/log2(4); IDCG = 7/log2(2) + 3/log2(3)
    assert abs(ndcg_at_k([0, 2, 3], 3, exponential=True) - 0.606436) < 1e-4


def test_ndcg_worse_ranking_scores_lower():
    assert ndcg_at_k([0, 1, 3], 3, exponential=True) < ndcg_at_k([3, 1, 0], 3, exponential=True)


def test_ndcg_all_zero_labels_is_zero_not_error():
    assert ndcg_at_k([0, 0, 0], 3, exponential=True) == 0.0


def test_precision_at_5_hand_computed():
    assert precision_at_k([3, 0, 2, 1, 2, 3], 5) == 0.6


# ---------- golden set integrity / anti-leakage ----------
def test_golden_set_shape():
    rows = golden("all")
    assert len(rows) == 120
    assert {r["label"] for r in rows} <= {0, 1, 2, 3}
    assert {r["family"] for r in rows} == {"AI/ML", "Backend", "Frontend", "Data"}


def test_golden_set_has_enough_hard_negatives():
    rows = golden("all")
    assert sum(r["hard_negative"] for r in rows) / len(rows) >= 0.20


def test_golden_set_has_fresh_grad_and_seniority_slices():
    kinds = {r["kind"] for r in golden("all")}
    assert {"ideal_fresh_grad", "seniority_gap", "keyword_stuffed", "title_match_wrong_stack"} <= kinds


def test_golden_file_matches_frozen_sha256():
    raw = (ROOT / "data" / "golden_demo.jsonl").read_bytes().replace(b"\r\n", b"\n")  # CRLF-safe
    frozen = (ROOT / "data" / "golden_demo.sha256").read_text().split()[0]
    assert hashlib.sha256(raw).hexdigest() == frozen


def test_no_job_is_in_both_dev_and_test_split():
    rows = golden("all")
    dev = {r["job"]["id"] for r in rows if r["split"] == "dev"}
    test = {r["job"]["id"] for r in rows if r["split"] == "test"}
    assert dev and test and not (dev & test)


# ---------- the gates ----------
def test_gate_ndcg_at_10():
    hybrid, _ = dev_results()
    assert hybrid["ALL"]["ndcg10"] >= NDCG_GATE, hybrid["ALL"]


def test_gate_precision_at_5():
    hybrid, _ = dev_results()
    assert hybrid["ALL"]["p5"] >= P5_GATE, hybrid["ALL"]


def test_gate_hybrid_beats_keyword_baseline():
    hybrid, baseline = dev_results()
    assert hybrid["ALL"]["ndcg10"] >= baseline["ALL"]["ndcg10"] + 0.10


def test_gate_hard_negatives_rarely_reach_top_5():
    hybrid, _ = dev_results()
    assert hybrid["ALL"]["hn5"] <= 0.10


@pytest.mark.parametrize("family", ["AI/ML", "Backend", "Frontend", "Data"])
def test_gate_ndcg_per_role_family(family):
    hybrid, _ = dev_results()
    assert hybrid[family]["ndcg10"] >= NDCG_GATE
