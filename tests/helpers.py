"""Shared fixtures-as-functions for the quality gates (cached, fully offline)."""
from functools import lru_cache
from pathlib import Path

from matcher.api.service import job_text, load_matcher
from matcher.ranking.evaluation import load_golden

ROOT = Path(__file__).resolve().parents[1]

REQUIRED = ["python", "fastapi", "sql", "docker"]
PREFERRED = ["pytest", "redis"]
JOB = {
    "title": "Junior Python Backend Developer",
    "description": job_text("Junior Python Backend Developer", REQUIRED, PREFERRED),
    "mandatory_skills": REQUIRED,
    "preferred_skills": PREFERRED,
    "min_years": 0,
    "max_years": 3,
}


@lru_cache(maxsize=1)
def matcher():
    """Same construction as the API's lifespan: fitted once on the unlabeled dev corpus."""
    return load_matcher()


@lru_cache(maxsize=1)
def golden(split="all"):
    return tuple(load_golden(split=split))


def make_resume(skills, name=None, city=None, suffix=""):
    head = ""
    if name:
        head += f"Name: {name}. "
    if city:
        head += f"City: {city}. "
    body = f"Skills: {', '.join(skills)}. Built and deployed projects using {', '.join(skills[:2])}."
    return head + body + suffix


def score(text, years=1.5, job=JOB):
    return matcher().score(job, {"text": text, "years_experience": years})["score"]
