import sys
sys.path.insert(0, "src")

import pytest
from matcher.ranking.hybrid_matcher import HybridMatcher, load_config, coverage

CORPUS = [
    "python sql docker fastapi backend developer rest api",
    "built rest apis in flask and python with sql database",
    "frontend react css html developer",
]


@pytest.fixture
def matcher():
    return HybridMatcher(load_config(), CORPUS)


def make_job():
    return {
        "required": ["python", "sql", "docker", "fastapi"],
        "preferred": ["aws"],
        "text": CORPUS[0],
        "years": 3,
    }


def make_cand(skills, text=CORPUS[1], years=2):
    return {"skills": skills, "text": text, "years": years}


def test_cap_applied_when_mandatory_below_threshold(matcher):
    cand = make_cand(["python", "aws"], text=CORPUS[0], years=10)
    r = matcher.score(make_job(), cand)
    assert r["score"] <= 55.0
    assert r["cap_applied"] is True


def test_no_cap_at_exact_threshold(matcher):
    r = matcher.score(make_job(), make_cand(["python", "sql"]))
    assert r["cap_applied"] is False


def test_score_within_bounds(matcher):
    for skills in ([], ["python"], make_job()["required"] + ["aws"]):
        r = matcher.score(make_job(), make_cand(skills))
        assert 0.0 <= r["score"] <= 100.0


def test_components_within_bounds(matcher):
    r = matcher.score(make_job(), make_cand(["python", "sql", "aws"]))
    for value in r["components"].values():
        assert 0.0 <= value <= 1.0


def test_matched_and_missing(matcher):
    r = matcher.score(make_job(), make_cand(["python", "sql"]))
    assert r["matched_required"] == ["python", "sql"]
    assert r["missing_required"] == ["docker", "fastapi"]


def test_deterministic(matcher):
    a = matcher.score(make_job(), make_cand(["python"]))
    b = matcher.score(make_job(), make_cand(["python"]))
    assert a == b


def test_coverage_empty_required():
    assert coverage([], ["python"]) == pytest.approx(1.0)