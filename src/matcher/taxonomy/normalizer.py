"""Skill normalizer: turns messy resume / job-description text into canonical skills.

The taxonomy lives in ``data/taxonomy.json`` (decoupled from code):

    {
      "aliases":        {"nodejs": ["node.js", "nodejs", "node js"], ...},
      "case_sensitive": {"go": ["Go"], "r": ["R"], ...}
    }

``aliases`` maps canonical skill -> aliases (lowercase). ``case_sensitive`` lists
ambiguous aliases that may only match one of the exact spellings given, which is
how "Go" (language) is separated from "go home", and "R" from "React".
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, model_validator

DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "data" / "taxonomy.json"

# Safe token boundaries. `\b` fails for C++, C#, .NET because + # . are non-word chars.
_LEFT = r"(?<![A-Za-z0-9_+#.])"
# Not followed by a token char, and not followed by ".x" (so "Vue.js" is not "Vue",
# but a sentence-ending "Node.js." still matches).
_RIGHT = r"(?![A-Za-z0-9_+#])(?!\.[A-Za-z0-9])"
# Extra guard for ambiguous short tokens: "R&D", "R-squared", "Go-to", "C-level", "AI-powered".
_GUARD_L = r"(?<![&@-])"
_GUARD_R = r"(?![&@-])"


def _collapse(s: str) -> str:
    return " ".join(s.split())


class Taxonomy(BaseModel):
    """Validated taxonomy loaded from JSON."""

    aliases: dict[str, list[str]]
    case_sensitive: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate(self) -> "Taxonomy":
        if not self.aliases:
            raise ValueError("taxonomy must define at least one skill")
        seen: dict[str, str] = {}
        normalized: dict[str, list[str]] = {}
        for canonical, names in self.aliases.items():
            clean = []
            for name in names:
                key = _collapse(name).lower()
                if not key:
                    raise ValueError(f"empty alias for '{canonical}'")
                if key in seen and seen[key] != canonical:
                    raise ValueError(f"alias '{key}' maps to both '{seen[key]}' and '{canonical}'")
                seen[key] = canonical
                clean.append(key)
            normalized[canonical] = clean
        for key in self.case_sensitive:
            if key not in seen:
                raise ValueError(f"case_sensitive alias '{key}' is not in aliases")
        self.aliases = normalized
        return self

    @classmethod
    def load(cls, path: Path | str = DEFAULT_TAXONOMY_PATH) -> "Taxonomy":
        with open(path, encoding="utf-8") as fh:
            return cls.model_validate(json.load(fh))


class ExtractionResult(BaseModel):
    canonical_skills: list[str] = Field(default_factory=list)  # unique, sorted
    matched_aliases: list[str] = Field(default_factory=list)  # unique, sorted taxonomy aliases that fired


def _alternation(terms: list[str]) -> str:
    ordered = sorted(set(terms), key=lambda t: (-len(t), t))  # longest first
    return "|".join(r"\s+".join(re.escape(p) for p in t.split()) for t in ordered)


class SkillExtractor:
    """Compiles a taxonomy into two regexes (case-insensitive and exact-case)."""

    def __init__(self, taxonomy: Taxonomy) -> None:
        self.taxonomy = taxonomy
        self._insensitive: dict[str, str] = {}  # alias -> canonical
        self._sensitive: dict[str, tuple[str, str]] = {}  # exact spelling -> (alias, canonical)

        alias_to_canon = {a: c for c, names in taxonomy.aliases.items() for a in names}
        for alias, canon in alias_to_canon.items():
            if alias in taxonomy.case_sensitive:
                for spelling in taxonomy.case_sensitive[alias]:
                    self._sensitive[spelling] = (alias, canon)
            else:
                self._insensitive[alias] = canon

        self._re_insensitive = (
            re.compile(f"{_LEFT}(?:{_alternation(list(self._insensitive))}){_RIGHT}", re.IGNORECASE)
            if self._insensitive
            else None
        )
        self._re_sensitive = (
            re.compile(f"{_LEFT}{_GUARD_L}(?:{_alternation(list(self._sensitive))}){_GUARD_R}{_RIGHT}")
            if self._sensitive
            else None
        )

    def extract(self, text: Optional[str]) -> ExtractionResult:
        if not text or not text.strip():
            return ExtractionResult()
        text = unicodedata.normalize("NFKC", text)

        skills: set[str] = set()
        aliases: set[str] = set()

        if self._re_insensitive:
            for m in self._re_insensitive.finditer(text):
                alias = _collapse(m.group(0)).lower()
                skills.add(self._insensitive[alias])
                aliases.add(alias)
        if self._re_sensitive:
            for m in self._re_sensitive.finditer(text):
                alias, canon = self._sensitive[_collapse(m.group(0))]
                skills.add(canon)
                aliases.add(alias)

        return ExtractionResult(canonical_skills=sorted(skills), matched_aliases=sorted(aliases))


@lru_cache(maxsize=4)
def _get_extractor(path: str) -> SkillExtractor:
    return SkillExtractor(Taxonomy.load(path))


def extract_skills(text: str, taxonomy_path: Path | str | None = None) -> dict:
    """Extract skills from free text.

    Returns ``{"canonical_skills": [...sorted unique...], "matched_aliases": [...sorted unique...]}``.
    """
    path = str(taxonomy_path or DEFAULT_TAXONOMY_PATH)
    return _get_extractor(path).extract(text).model_dump()
