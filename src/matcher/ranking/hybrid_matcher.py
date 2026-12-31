"""Hybrid job/resume matcher: canonical skill coverage + TF-IDF cosine + experience fit."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer

from matcher.taxonomy.normalizer import DEFAULT_TAXONOMY_PATH, extract_skills

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "hybrid_matcher.json"

_WEIGHT_KEYS = (
    "mandatory_skill_coverage",
    "preferred_skill_coverage",
    "text_similarity",
    "experience_alignment",
)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_CONFIG_PATH, encoding="utf-8") as fh:
        cfg = json.load(fh)
    weights = cfg["weights"]
    missing = [k for k in _WEIGHT_KEYS if k not in weights]
    if missing:
        raise ValueError(f"config missing weights: {missing}")
    if any(weights[k] < 0 for k in _WEIGHT_KEYS):
        raise ValueError("weights must be non-negative")
    if abs(sum(weights[k] for k in _WEIGHT_KEYS) - 1.0) > 1e-6:
        raise ValueError("weights must sum to 1.0")
    return cfg


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


class HybridMatcher:
    def __init__(self, config_path: str | Path | None = None) -> None:
        self.cfg = load_config(config_path)
        with open(DEFAULT_TAXONOMY_PATH, encoding="utf-8") as fh:
            self._canonical_names = set(json.load(fh))
        self._vectorizer: TfidfVectorizer | None = None

    # ---------- TF-IDF ----------
    def _new_vectorizer(self) -> TfidfVectorizer:
        p = dict(self.cfg["tfidf"])
        p["ngram_range"] = tuple(p["ngram_range"])
        return TfidfVectorizer(**p)

    def fit(self, texts: Iterable[str]) -> "HybridMatcher":
        """Learn IDF weights from an unlabeled corpus (jobs + resumes). Uses no labels."""
        vec = self._new_vectorizer()
        vec.fit(list(texts))
        self._vectorizer = vec
        return self

    def _cosine(self, a: str, b: str) -> float:
        try:
            vec = self._vectorizer or self._new_vectorizer().fit([a, b])
            va, vb = vec.transform([a, b])
        except ValueError:  # empty vocabulary (e.g. empty text)
            return 0.0
        # TfidfVectorizer rows are L2-normalised, so the dot product is the cosine.
        return _clamp01(va.multiply(vb).sum())

    # ---------- skills ----------
    def _canonicalise(self, skills: Sequence[str]) -> list[str]:
        out: set[str] = set()
        for s in skills:
            key = s.strip().lower()
            if not key:
                continue
            if key in self._canonical_names:
                out.add(key)
                continue
            found = extract_skills(s)["canonical_skills"]
            out.update(found if found else [key])
        return sorted(out)

    @staticmethod
    def _coverage(required: Sequence[str], have: set[str]) -> tuple[float, list[str], list[str]]:
        matched = [s for s in required if s in have]
        missing = [s for s in required if s not in have]
        cov = 1.0 if not required else len(matched) / len(required)
        return cov, matched, missing

    # ---------- experience ----------
    def _experience_alignment(self, years: float, min_years: float, max_years: float | None) -> float:
        cfg = self.cfg["experience"]
        years = max(float(years), 0.0)
        under = 1.0 if min_years <= 0 else min(years / min_years, 1.0)
        if max_years is not None and years > max_years:
            over = 1.0 - (years - max_years) / cfg["overqualified_decay_years"]
            return _clamp01(max(cfg["overqualified_floor"], over))
        return _clamp01(under)

    # ---------- main API ----------
    def score(self, job: Mapping[str, Any], resume: Mapping[str, Any]) -> dict[str, Any]:
        w = self.cfg["weights"]
        guard = self.cfg["guardrail"]

        mandatory = self._canonicalise(job.get("mandatory_skills", []))
        preferred = self._canonicalise(job.get("preferred_skills", []))
        resume_text = resume.get("text", "") or ""
        have = set(extract_skills(resume_text)["canonical_skills"]) if resume_text.strip() else set()

        m_cov, m_hit, m_miss = self._coverage(mandatory, have)
        p_cov, p_hit, p_miss = self._coverage(preferred, have)

        job_text = f"{job.get('title', '')}. {job.get('description', '')}"
        sim = self._cosine(job_text, resume_text)
        exp = self._experience_alignment(
            resume.get("years_experience", 0),
            float(job.get("min_years", 0) or 0),
            job.get("max_years"),
        )

        values = {
            "mandatory_skill_coverage": _clamp01(m_cov),
            "preferred_skill_coverage": _clamp01(p_cov),
            "text_similarity": sim,
            "experience_alignment": exp,
        }
        components = {
            k: {
                "value": round(v, 4),
                "weight": w[k],
                "contribution": round(100.0 * w[k] * v, 2),
            }
            for k, v in values.items()
        }
        raw = 100.0 * sum(w[k] * values[k] for k in _WEIGHT_KEYS)
        capped = values["mandatory_skill_coverage"] < guard["min_mandatory_coverage"]
        final = min(raw, guard["capped_score"]) if capped else raw

        return {
            "score": round(max(0.0, min(100.0, final)), 2),
            "raw_score": round(raw, 2),
            "capped": capped,
            "matched_required": m_hit,
            "missing_required": m_miss,
            "matched_preferred": p_hit,
            "missing_preferred": p_miss,
            "components": components,
        }

    def rank(self, job: Mapping[str, Any], resumes: Sequence[Mapping[str, Any]]) -> list[tuple[str, float]]:
        """Deterministic ranking: score desc, resume id asc."""
        scored = [(r["id"], self.score(job, r)["score"]) for r in resumes]
        return sorted(scored, key=lambda t: (-t[1], t[0]))
