"""TestClient tests. `with TestClient(app)` is required so the lifespan (model load) runs."""
import pytest
from fastapi.testclient import TestClient

from matcher.api.main import app
from matcher.api.schemas import MAX_RESUME_BYTES

URL = "/api/v1/match"
VALID = {
    "candidate_resume": "BSCS grad skilled in Python, SQL, FastAPI, Git. Built and deployed a REST API.",
    "candidate_years_exp": 1.5,
    "job_title": "Junior AI Engineer",
    "required_skills": ["python", "fastapi", "sql", "docker"],
    "preferred_skills": ["pytest", "redis"],
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def payload(**overrides):
    return {**VALID, **overrides}


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": "hybrid-v1.0"}


def test_valid_match_contract(client):
    r = client.post(URL, json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"score", "matched_required", "missing_required",
                         "model_version", "latency_ms", "request_id"}
    assert 0.0 <= body["score"] <= 100.0
    assert body["matched_required"] == ["fastapi", "python", "sql"]
    assert body["missing_required"] == ["docker"]
    assert body["model_version"] == "hybrid-v1.0"
    assert body["latency_ms"] >= 0
    assert body["request_id"].startswith("req_")


def test_missing_skill_is_reported(client):
    r = client.post(URL, json=payload(required_skills=["python", "kubernetes"]))
    assert r.status_code == 200
    assert "kubernetes" in r.json()["missing_required"]


def test_low_coverage_is_capped_at_55(client):
    r = client.post(URL, json=payload(required_skills=["rust", "kafka", "terraform"]))
    assert r.status_code == 200
    assert r.json()["score"] <= 55.0


def test_same_input_same_score(client):
    a = client.post(URL, json=VALID).json()["score"]
    b = client.post(URL, json=VALID).json()["score"]
    assert a == b


def test_request_ids_are_unique(client):
    ids = {client.post(URL, json=VALID).json()["request_id"] for _ in range(5)}
    assert len(ids) == 5


def test_model_loaded_once_in_lifespan(client):
    first = client.app.state.matcher
    client.post(URL, json=VALID)
    client.post(URL, json=VALID)
    assert client.app.state.matcher is first


def test_missing_required_field_422(client):
    body = dict(VALID)
    del body["candidate_resume"]
    assert client.post(URL, json=body).status_code == 422


def test_too_many_skills_422(client):
    r = client.post(URL, json=payload(required_skills=[f"skill{i}" for i in range(101)]))
    assert r.status_code == 422


def test_exactly_100_skills_ok(client):
    r = client.post(URL, json=payload(required_skills=["python"] + [f"skill{i}" for i in range(99)]))
    assert r.status_code == 200


def test_oversized_resume_422(client):
    r = client.post(URL, json=payload(candidate_resume="a" * (MAX_RESUME_BYTES + 1)))
    assert r.status_code == 422


def test_resume_at_limit_ok(client):
    text = ("python " * 8000)[:MAX_RESUME_BYTES]
    assert len(text.encode("utf-8")) == MAX_RESUME_BYTES
    assert client.post(URL, json=payload(candidate_resume=text)).status_code == 200


def test_negative_years_422(client):
    assert client.post(URL, json=payload(candidate_years_exp=-1)).status_code == 422


@pytest.mark.parametrize("bad", ["abc", "1.5", None, [1]])
def test_years_wrong_type_422(client, bad):
    assert client.post(URL, json=payload(candidate_years_exp=bad)).status_code == 422


def test_blank_resume_422(client):
    assert client.post(URL, json=payload(candidate_resume="   ")).status_code == 422


def test_empty_skill_string_422(client):
    assert client.post(URL, json=payload(required_skills=["python", "  "])).status_code == 422


def test_skills_not_a_list_422(client):
    assert client.post(URL, json=payload(required_skills="python")).status_code == 422


def test_extra_field_422(client):
    assert client.post(URL, json=payload(hack=True)).status_code == 422


def test_422_body_is_clean_json(client):
    r = client.post(URL, json=payload(candidate_years_exp=-1))
    assert "detail" in r.json() and isinstance(r.json()["detail"], list)


def test_wrong_method_405(client):
    assert client.get(URL).status_code == 405


def test_openapi_documents_match_route(client):
    spec = client.get("/openapi.json").json()
    assert URL in spec["paths"] and "/healthz" in spec["paths"]
