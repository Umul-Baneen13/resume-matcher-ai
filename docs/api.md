# Skill Match API

```bash
pip install -r requirements.txt
export PYTHONPATH=src
uvicorn matcher.api.main:app --reload     # Swagger UI: http://127.0.0.1:8000/docs
pytest -q
```

## Health
```bash
curl -s http://127.0.0.1:8000/healthz
# {"status":"ok","model_version":"hybrid-v1.0"}
```

## Match
```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/match \
  -H "Content-Type: application/json" \
  -d '{
    "candidate_resume": "BSCS grad skilled in Python, SQL, FastAPI, Git...",
    "candidate_years_exp": 1.5,
    "job_title": "Junior AI Engineer",
    "required_skills": ["python", "fastapi", "sql", "docker"],
    "preferred_skills": ["pytest", "redis"]
  }'
```

## Validation (HTTP 422)
Over 100 skills, resume over 50 KB, negative or non-numeric years, blank skills, unknown fields, missing fields.
