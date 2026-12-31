"""Baseline: plain keyword overlap between job text and resume text (no taxonomy, no weighting)."""
from __future__ import annotations

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_TOKEN = re.compile(r"[a-z0-9+#.]+")


def _tokens(text: str) -> set[str]:
    return {t.strip(".") for t in _TOKEN.findall(text.lower())} - ENGLISH_STOP_WORDS - {""}


def keyword_overlap_score(job_text: str, resume_text: str) -> float:
    """Share of job keywords that also appear in the resume, scaled to 0-100."""
    jt = _tokens(job_text)
    if not jt:
        return 0.0
    return round(100.0 * len(jt & _tokens(resume_text)) / len(jt), 2)
