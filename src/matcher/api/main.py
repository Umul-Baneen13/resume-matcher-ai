"""FastAPI microservice. Run: uvicorn matcher.api.main:app --reload  (needs PYTHONPATH=src)"""
from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from matcher.api.schemas import HealthResponse, MatchRequest, MatchResponse
from matcher.api.service import load_matcher, run_match


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fit TF-IDF / load config + taxonomy once at startup, not per request.
    app.state.matcher = load_matcher()
    app.state.model_version = app.state.matcher.cfg.get("model_version", "hybrid-v1.0")
    yield


app = FastAPI(
    title="Skill Match API",
    version="1.0.0",
    description="Hybrid (skills + TF-IDF + experience) resume-to-job matcher with explainable output.",
    lifespan=lifespan,
)


@app.get("/healthz", response_model=HealthResponse, tags=["ops"])
def healthz(request: Request) -> HealthResponse:
    return HealthResponse(status="ok", model_version=request.app.state.model_version)


@app.post("/api/v1/match", response_model=MatchResponse, tags=["match"])
def match(payload: MatchRequest, request: Request) -> MatchResponse:
    start = time.perf_counter()
    result = run_match(
        request.app.state.matcher,
        resume=payload.candidate_resume,
        years=payload.candidate_years_exp,
        title=payload.job_title,
        required=payload.required_skills,
        preferred=payload.preferred_skills,
    )
    return MatchResponse(
        score=result["score"],
        matched_required=result["matched_required"],
        missing_required=result["missing_required"],
        model_version=request.app.state.model_version,
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
        request_id=f"req_{uuid.uuid4().hex[:6]}",
    )
