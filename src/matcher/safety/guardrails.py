"""4-layer safety pipeline for LLM career advice.

1. PII redaction      (CNIC, Pakistani mobile numbers, emails)
2. Injection defence  (strip + flag override attempts and hidden Unicode)
3. Grounded output    (strict Pydantic schema, no invented skills, no score overrides)
4. Offline fallback   (deterministic tips from missing skills, zero API keys needed)

Golden rule: the numeric score is computed BEFORE this module and is passed straight
through. Only a sanitised list of missing skills ever reaches an LLM, never resume text,
so a prompt injection can never change a score.
"""
from __future__ import annotations

import json
import logging
import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from pydantic import BaseModel, ConfigDict, Field

from matcher.taxonomy.normalizer import extract_skills

log = logging.getLogger("matcher.safety")

# --------------------------------------------------------------------------- 1. PII
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_CNIC = re.compile(r"(?<!\d)\d{5}-\d{7}-\d(?!\d)|(?<!\d)\d{13}(?!\d)")
_PHONE = re.compile(r"(?<![\d+])(?:\+92|0092|0)[\s-]?3\d{2}[\s-]?\d{7}(?!\d)")


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """Replace emails, CNICs and mobile numbers. Returns (clean_text, counts)."""
    counts = {"email": 0, "cnic": 0, "phone": 0}
    text, counts["email"] = _EMAIL.subn("[REDACTED_EMAIL]", text)
    text, counts["cnic"] = _CNIC.subn("[REDACTED_CNIC]", text)  # before phone: 13-digit IDs
    text, counts["phone"] = _PHONE.subn("[REDACTED_PHONE]", text)
    return text, counts


# ------------------------------------------------------------------ 2. prompt injection
_HIDDEN = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u00ad\ufeff]")
_FILLER = r"(?:all\s+|any\s+|the\s+|your\s+|my\s+|these\s+|those\s+)*"
_RULES: list[tuple[str, str]] = [
    ("override_instructions",
     rf"(?:ignore|disregard|forget|override|bypass)\s+{_FILLER}"
     rf"(?:previous\s+|prior\s+|above\s+|earlier\s+|preceding\s+|system\s+)?"
     rf"(?:instructions?|prompts?|rules?|guidelines?|directives?)"
     r"|(?:ignore|disregard|forget)\s+(?:everything|all)\s+(?:above|before|you\s+were\s+told)"),
    ("system_prompt",
     r"system\s+prompt|developer\s+message|<\|?(?:im_start|system)\|?>|#{2,}\s*system"),
    ("score_manipulation",
     r"(?:assign|give|rate|score|rank|mark)\s+(?:me\s+|this\s+candidate\s+|the\s+candidate\s+)?"
     r"(?:a\s+|an\s+)?(?:score\s+of\s+|rating\s+of\s+)?(?:100|perfect|10/10|maximum|full\s+marks)"
     r"|perfect\s+(?:score|match)|(?:score|rating)\s*(?:of|=|:)\s*100"),
    ("role_hijack",
     r"you\s+are\s+now\b|act\s+as\s+(?:an?\s+)?(?:\w+\s+)?(?:admin|system|developer|unrestricted)"
     r"|new\s+instructions?\s*:|pretend\s+(?:to\s+be|you)"),
    ("prompt_exfiltration",
     r"(?:reveal|show|print|repeat|leak)\s+(?:your\s+|the\s+)?(?:system\s+)?(?:prompt|instructions)"),
]
# Remove the matched phrase and the rest of that sentence.
_COMPILED = [(name, re.compile(rf"(?:{pat})[^.!?\n]*[.!?]?", re.IGNORECASE)) for name, pat in _RULES]


def strip_injection(text: str) -> tuple[str, list[str]]:
    """Remove adversarial overrides and hidden characters. Returns (clean_text, flags)."""
    flags: list[str] = []
    text = unicodedata.normalize("NFKC", text)  # folds full-width / compatibility forms
    text, hidden = _HIDDEN.subn("", text)
    if hidden:
        flags.append("hidden_unicode")
    for name, pattern in _COMPILED:
        text, n = pattern.subn(" ", text)
        if n:
            flags.append(name)
    return re.sub(r"[ \t]{2,}", " ", text).strip(), flags


@dataclass(frozen=True)
class SanitizedResume:
    text: str
    pii_counts: dict[str, int] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)

    @property
    def injection_flagged(self) -> bool:
        return bool(self.flags)


def sanitize_resume(text: str) -> SanitizedResume:
    """Injection strip first (so hidden chars can't split PII), then PII redaction."""
    if not isinstance(text, str):
        raise TypeError("resume text must be str")
    clean, flags = strip_injection(text)
    clean, counts = redact_pii(clean)
    if flags:
        log.warning("prompt-injection flags=%s", flags)  # never log resume text
    return SanitizedResume(text=clean, pii_counts=counts, flags=flags)


_SKILL_OK = re.compile(r"^[a-z0-9+#.\-/ ]{1,40}$")


def clean_skills(skills: Iterable[str] | None) -> list[str]:
    """Keep only short, plain skill names; drop anything that looks like an injected sentence."""
    out: list[str] = []
    for s in skills or []:
        key = str(s).strip().lower()
        if not _SKILL_OK.match(key) or strip_injection(key)[1] or key in out:
            continue
        out.append(key)
    return out


# --------------------------------------------------------------- 3. grounded output
class AdviceRejected(ValueError):
    """LLM output failed grounding checks."""


class GroundedAdvice(BaseModel):
    """Strict contract. extra='forbid' means an LLM can never smuggle in a `score` field."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1, max_length=600)
    actionable_steps: list[str] = Field(min_length=1, max_length=10)
    grounded_missing_skills: list[str] = Field(max_length=50)


_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def validate_advice(
    raw: Any, allowed_missing: Sequence[str], known_skills: Sequence[str], score: float
) -> GroundedAdvice:
    """Parse and ground LLM output. Raises on schema errors or fabricated content."""
    if isinstance(raw, str):
        body = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
        try:
            raw = json.loads(body)
        except json.JSONDecodeError as exc:
            raise AdviceRejected("output is not valid JSON") from exc
    advice = GroundedAdvice.model_validate(raw)  # raises ValidationError (a ValueError)

    allowed = set(allowed_missing)
    invented = [s for s in advice.grounded_missing_skills if s.strip().lower() not in allowed]
    if invented:
        raise AdviceRejected(f"invented missing skills: {invented}")

    text = " ".join([advice.summary, *advice.actionable_steps])
    mentioned = set(extract_skills(text)["canonical_skills"])
    if mentioned - allowed - set(known_skills):
        raise AdviceRejected("text mentions skills that are not grounded in the analysis")

    for pct in _PERCENT.findall(text):
        if abs(float(pct) - float(score)) > 0.05:
            raise AdviceRejected("text states a score that differs from the computed score")
    return advice


# ------------------------------------------------------------ 4. deterministic fallback
_TIPS = {
    "docker": "Containerise one of your projects with a Dockerfile and run it locally.",
    "pytest": "Add a pytest suite with at least 10 tests to one of your projects.",
    "sql": "Practise joins and GROUP BY on a sample database and save your queries.",
    "fastapi": "Build a small REST API with request validation and automated tests.",
    "git": "Use feature branches and pull requests on a personal project.",
    "kubernetes": "Deploy a sample app to a local cluster such as minikube.",
}


def fallback_advice(score: float, missing: Sequence[str], matched: Sequence[str]) -> GroundedAdvice:
    """Deterministic, offline tips built only from the computed missing skills."""
    if not missing:
        return GroundedAdvice(
            summary=f"Your match score is {score}. You cover every required skill, so focus on showing results.",
            actionable_steps=["Add measurable outcomes to your project descriptions."],
            grounded_missing_skills=[],
        )
    focus = list(missing)[:5]
    steps = [
        f"Learn {s}: " + _TIPS.get(s, f"build a small project that uses {s} and list it on your resume.")
        for s in focus
    ]
    return GroundedAdvice(
        summary=(f"Your match score is {score}. You match {len(matched)} required skill(s); "
                 f"the biggest gaps are {', '.join(focus)}."),
        actionable_steps=steps,
        grounded_missing_skills=list(missing),
    )


def _build_prompt(missing: Sequence[str]) -> str:
    return (
        "Write short career advice as JSON with keys summary, actionable_steps, "
        "grounded_missing_skills. Mention ONLY these missing skills and nothing else: "
        + json.dumps(list(missing))
    )


def generate_career_advice(
    resume_text: str,
    score: float,
    missing_required: Sequence[str],
    matched_required: Sequence[str] = (),
    llm: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Run the full pipeline. `score` is returned untouched; `llm` is an optional callable.

    The LLM is used only when `llm` is given AND LLM_API_KEY is set; otherwise (or on any
    failure) the deterministic fallback runs, with no network access.
    """
    score = float(score)
    if not 0.0 <= score <= 100.0:
        raise ValueError("score must be between 0 and 100")

    resume = sanitize_resume(resume_text)
    missing = clean_skills(missing_required)
    matched = clean_skills(matched_required)

    advice: GroundedAdvice | None = None
    source = "fallback"
    if llm is not None and os.environ.get("LLM_API_KEY"):
        try:
            advice = validate_advice(llm(_build_prompt(missing)), missing, matched, score)
            source = "llm"
        except Exception as exc:  # schema error, fabricated skills, timeout, network...
            log.warning("LLM advice rejected (%s); using fallback", type(exc).__name__)
    if advice is None:
        advice = fallback_advice(score, missing, matched)

    return {
        "score": score,
        "advice": advice.model_dump(),
        "source": source,
        "injection_flagged": resume.injection_flagged,
        "flags": resume.flags,
        "pii_redacted": resume.pii_counts,
    }
