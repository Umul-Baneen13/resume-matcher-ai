"""Pydantic v2 request/response contract for POST /api/v1/match."""
from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

MAX_SKILLS = 100
MAX_RESUME_BYTES = 50 * 1024  # 50 KB

Skill = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class MatchRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "candidate_resume": "BSCS grad skilled in Python, SQL, FastAPI, Git...",
                "candidate_years_exp": 1.5,
                "job_title": "Junior AI Engineer",
                "required_skills": ["python", "fastapi", "sql", "docker"],
                "preferred_skills": ["pytest", "redis"],
            }
        },
    )

    candidate_resume: str = Field(min_length=1)
    candidate_years_exp: Annotated[float, Field(strict=True, ge=0, le=60)] = 0.0
    job_title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    required_skills: list[Skill] = Field(default_factory=list, max_length=MAX_SKILLS)
    preferred_skills: list[Skill] = Field(default_factory=list, max_length=MAX_SKILLS)

    @field_validator("candidate_resume")
    @classmethod
    def _resume_size(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("candidate_resume must not be blank")
        if len(v.encode("utf-8")) > MAX_RESUME_BYTES:
            raise ValueError(f"candidate_resume exceeds {MAX_RESUME_BYTES} bytes")
        return v


class MatchResponse(BaseModel):
    score: float = Field(ge=0, le=100)
    matched_required: list[str]
    missing_required: list[str]
    model_version: str
    latency_ms: float
    request_id: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
