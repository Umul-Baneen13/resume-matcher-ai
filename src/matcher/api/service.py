"""Framework-free scoring logic used by the API (easy to unit test without FastAPI)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

from matcher.ranking.hybrid_matcher import HybridMatcher
from matcher.safety.guardrails import sanitize_resume
from matcher.taxonomy.normalizer import DEFAULT_TAXONOMY_PATH

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CORPUS_PATH = ROOT / "data" / "golden_demo.jsonl"


def _corpus() -> list[str]:
    """Unlabeled text used only to learn IDF weights. Never uses labels or the frozen test split."""
    path = Path(os.environ.get("MATCHER_CORPUS", DEFAULT_CORPUS_PATH))
    texts: list[str] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("split") == "dev":
                    texts += [row["resume"]["text"], row["job"]["description"]]
    if not texts:  # fallback: one tiny document per taxonomy skill
        tax = json.loads(Path(DEFAULT_TAXONOMY_PATH).read_text(encoding="utf-8"))
        texts = [" ".join([name, *aliases]) for name, aliases in tax.items()]
    return texts


def load_matcher() -> HybridMatcher:
    """Build and fit the matcher ONCE (called from FastAPI lifespan, never per request)."""
    return HybridMatcher().fit(_corpus())


def job_text(title: str, required: Sequence[str], preferred: Sequence[str]) -> str:
    return (f"Requirements: {', '.join(required)}. "
            f"Nice to have: {', '.join(preferred)}.")


def run_match(
    matcher: HybridMatcher,
    resume: str,
    years: float,
    title: str,
    required: Sequence[str],
    preferred: Sequence[str],
) -> dict[str, Any]:
    job = {
        "title": title,
        "description": job_text(title, required, preferred),
        "mandatory_skills": list(required),
        "preferred_skills": list(preferred),
        "min_years": 0,
    }
    # Injection phrases are stripped and PII redacted BEFORE scoring, so neither can change the score.
    clean = sanitize_resume(resume).text
    return matcher.score(job, {"text": clean, "years_experience": years})
