# Week 2: Resume Parser & Skill Cleaner (taxonomy + normalizer)

## Summary
- `data/taxonomy.json`: 85 canonical skills / 141 aliases (languages, ML/AI, data, databases, backend, frontend, DevOps/cloud).
- `src/matcher/taxonomy/normalizer.py`: `extract_skills(text) -> {"canonical_skills", "matched_aliases"}` (both unique + sorted).
- `tests/test_normalizer.py`: 34 test cases (parametrized) covering punctuation skills, duplicates, empty input, false-positive traps.

## Design
- **Boundaries**: `(?<![A-Za-z0-9_+#.])` ... `(?![A-Za-z0-9_+#])(?!\.[A-Za-z0-9])`. The right side allows a sentence-ending period ("Node.js.") but still stops "Vue" from matching inside "Vue.js".
- **Ambiguous tokens** (`Go`, `C`, `R`, `AI`, `ML`, `React`, `Swift`, `REST`) live in a `case_sensitive` section of the JSON with the exact spellings allowed, plus a guard against `& @ -` neighbours (`R&D`, `Go-to`, `C-level`). So `go home`, `Google`, `React` vs `R` never collide.
- **Longest alias first** in the alternation, so `Node.js` beats `js`, `C#` beats `C`.
- **Typing/modularity**: Pydantic `Taxonomy` (validates duplicate aliases across skills) and `ExtractionResult`; `SkillExtractor` compiles regexes once and is cached per taxonomy path. Taxonomy is pure data.

## Known limitations
- Lowercase `go`, `react`, `swift` are intentionally NOT matched alone (`golang`, `reactjs`, `react.js` still are) to avoid false positives.
- `#python` hashtags are not matched (spec-mandated lookbehind on `#`).

## Test results
```
tests/test_normalizer.py::test_substring_traps PASSED                    [ 85%]
tests/test_normalizer.py::test_empty_inputs[] PASSED                     [ 88%]
tests/test_normalizer.py::test_empty_inputs[   \n\t] PASSED              [ 91%]
tests/test_normalizer.py::test_empty_inputs[None] PASSED                 [ 94%]
tests/test_normalizer.py::test_punctuation_only PASSED                   [ 97%]
tests/test_normalizer.py::test_messy_full_resume PASSED                  [100%]

============================== 34 passed in 0.08s ==============================
```
