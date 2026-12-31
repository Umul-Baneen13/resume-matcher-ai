"""Resume/job-text skill extraction against a JSON taxonomy."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "data" / "taxonomy.json"

# Token boundaries: \b fails for C++, C#, .NET, so use explicit lookarounds.
# Right side allows a sentence-ending "." ("I know Python.") but not "node.js"-style continuations.
_LEFT = r"(?<![A-Za-z0-9_+#.])"
_RIGHT = r"(?![A-Za-z0-9_+#]|\.[A-Za-z0-9])"

# Short, common-word tokens: match only as "R", "C", "Go"/"GO" (never lowercase "go"),
# and not inside "go-getter" or "R&D".
_AMBIGUOUS = frozenset({"c", "r", "go"})
_AMBIGUOUS_EXTRA_LEFT = r"(?<![A-Za-z0-9]-)(?<!&)"
_AMBIGUOUS_EXTRA_RIGHT = r"(?!-[A-Za-z0-9])(?!&)"


@dataclass(frozen=True)
class ExtractionResult:
    canonical_skills: list[str] = field(default_factory=list)
    matched_aliases: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "canonical_skills": list(self.canonical_skills),
            "matched_aliases": list(self.matched_aliases),
        }


@dataclass(frozen=True)
class _AliasRule:
    canonical: str
    pattern: re.Pattern[str]


def _build_pattern(alias: str) -> re.Pattern[str]:
    if alias in _AMBIGUOUS:
        body = "|".join(sorted({alias.upper(), alias.capitalize()}))
        return re.compile(
            f"{_LEFT}{_AMBIGUOUS_EXTRA_LEFT}(?:{body}){_RIGHT}{_AMBIGUOUS_EXTRA_RIGHT}"
        )
    body = r"\s+".join(re.escape(part) for part in alias.split())
    return re.compile(f"{_LEFT}{body}{_RIGHT}", re.IGNORECASE)


@lru_cache(maxsize=4)
def _load_rules(path: str) -> tuple[_AliasRule, ...]:
    with open(path, encoding="utf-8") as fh:
        taxonomy: dict[str, list[str]] = json.load(fh)
    rules = [
        _AliasRule(canonical, _build_pattern(alias))
        for canonical, aliases in taxonomy.items()
        for alias in aliases
    ]
    return tuple(rules)


def extract_skills(text: str, taxonomy_path: str | Path | None = None) -> dict:
    """Return {"canonical_skills": [...], "matched_aliases": [...]} (both unique, sorted)."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if not text.strip():
        return ExtractionResult().to_dict()

    rules = _load_rules(str(taxonomy_path or DEFAULT_TAXONOMY_PATH))

    hits: list[tuple[int, int, str, str]] = []
    for rule in rules:
        for m in rule.pattern.finditer(text):
            hits.append((m.start(), m.end(), rule.canonical, m.group(0)))

    # Longest match wins, so "react native" beats "react", "asp.net" beats ".net".
    hits.sort(key=lambda h: (-(h[1] - h[0]), h[0]))
    occupied = [False] * len(text)
    canonical: set[str] = set()
    raw: set[str] = set()
    for start, end, canon, matched in hits:
        if any(occupied[start:end]):
            continue
        for i in range(start, end):
            occupied[i] = True
        canonical.add(canon)
        raw.add(matched)

    return ExtractionResult(sorted(canonical), sorted(raw)).to_dict()
