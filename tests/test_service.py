"""Framework-free tests of the logic behind the endpoint (no FastAPI needed)."""
from matcher.api.service import load_matcher, run_match

M = load_matcher()
RESUME = "BSCS grad skilled in Python, SQL, FastAPI, Git. Built and deployed a REST API."


def test_example_payload_matches_contract_values():
    r = run_match(M, RESUME, 1.5, "Junior AI Engineer",
                  ["python", "fastapi", "sql", "docker"], ["pytest", "redis"])
    assert r["matched_required"] == ["fastapi", "python", "sql"]
    assert r["missing_required"] == ["docker"]
    assert 0.0 <= r["score"] <= 100.0


def test_low_coverage_capped():
    r = run_match(M, RESUME, 1.5, "Rust Dev", ["rust", "kafka", "terraform"], [])
    assert r["capped"] and r["score"] <= 55.0


def test_empty_skill_lists_do_not_crash():
    r = run_match(M, RESUME, 0, "Anything", [], [])
    assert 0.0 <= r["score"] <= 100.0


def test_alias_in_job_skills_is_normalised():
    r = run_match(M, "I use sklearn and Node.js daily.", 1, "Dev", ["scikit-learn", "NodeJS"], [])
    assert r["missing_required"] == []


def test_matcher_fitted_once_reused():
    a = run_match(M, RESUME, 1, "x", ["python"], [])
    b = run_match(M, RESUME, 1, "x", ["python"], [])
    assert a == b
