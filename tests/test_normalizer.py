import json

import pytest

from matcher.taxonomy.normalizer import DEFAULT_TAXONOMY_PATH, Taxonomy, extract_skills


def skills(text: str) -> list[str]:
    return extract_skills(text)["canonical_skills"]


# ---- Taxonomy file ---------------------------------------------------------
def test_taxonomy_size_requirements():
    data = json.loads(DEFAULT_TAXONOMY_PATH.read_text())
    assert len(data["aliases"]) >= 60
    assert sum(len(v) for v in data["aliases"].values()) >= 80


def test_taxonomy_rejects_duplicate_alias():
    with pytest.raises(ValueError):
        Taxonomy.model_validate({"aliases": {"a": ["x"], "b": ["x"]}})


# ---- Normalization / aliases ----------------------------------------------
def test_mission_example_resume_vs_job_description():
    resume = extract_skills("NodeJS, Vue 3, C++, sklearn")
    job = extract_skills("Node.js, Vue.js, C++, scikit-learn")
    assert resume["canonical_skills"] == job["canonical_skills"] == ["cpp", "nodejs", "scikit-learn", "vue"]


def test_output_shape_and_sorted_unique():
    out = extract_skills("Python, python3, PYTHON, Docker, docker")
    assert set(out) == {"canonical_skills", "matched_aliases"}
    assert out["canonical_skills"] == ["docker", "python"]
    assert out["matched_aliases"] == ["docker", "python", "python3"]


def test_duplicates_collapse():
    assert skills("SQL SQL sql Sql") == ["sql"]


def test_case_insensitive_normal_skills():
    assert skills("PYTHON and PyTorch and kubernetes") == ["kubernetes", "python", "pytorch"]


def test_multiword_alias_with_messy_whitespace():
    assert skills("machine   learning\nand  scikit\tlearn") == ["machine-learning", "scikit-learn"]


# ---- Punctuation skills -----------------------------------------------------
@pytest.mark.parametrize(
    "text, expected",
    [
        ("Proficient in C++.", "cpp"),
        ("C#, Java", "csharp"),
        ("Built apps with .NET and SQL", "dotnet"),
        ("ASP.NET Core developer", "dotnet"),
        ("Backend: Node.js.", "nodejs"),
        ("CI/CD pipelines", "ci-cd"),
        ("(React.js)", "react"),
    ],
)
def test_punctuation_skills_match_cleanly(text, expected):
    assert expected in skills(text)


def test_cpp_and_c_listed_together():
    assert skills("C/C++") == ["c", "cpp"]


def test_csharp_does_not_trigger_c():
    assert "c" not in skills("C# only")


def test_vuejs_does_not_trigger_plain_extras():
    assert skills("Vue.js") == ["vue"]


# ---- False-positive traps ---------------------------------------------------
def test_go_not_in_google_sheets_leadership():
    assert skills("Google Sheets & good leadership") == []


@pytest.mark.parametrize("text", ["I will go home", "Go-to person for the team", "Gopher, goal, gogo, Google, Ago"])
def test_go_common_word_traps(text):
    assert "go" not in skills(text)


def test_go_language_matches():
    assert skills("Python, Go, Rust") == ["go", "python", "rust"]
    assert skills("Golang services") == ["go"]


def test_r_not_in_react_or_rd():
    assert skills("React developer in R&D, R-squared") == ["react"]


def test_r_language_matches():
    assert skills("Statistics in R.") == ["r", "statistics"]


def test_c_not_in_random_letters_and_words():
    assert skills("Vitamin-C, cache, CSS, Cloud, ABC") == ["css"]


def test_ai_not_in_words():
    assert skills("said the maid waited in Haiti") == []
    assert skills("AI and ML engineer") == ["artificial-intelligence", "machine-learning"]


def test_java_vs_javascript():
    assert skills("JavaScript") == ["javascript"]
    assert skills("Java") == ["java"]


def test_react_lowercase_verb_not_skill():
    assert skills("must react to incidents quickly") == []
    assert skills("React, Vue") == ["react", "vue"]


def test_substring_traps():
    assert skills("Pythonic gitlab expressive angularity") == []


# ---- Empty / degenerate -----------------------------------------------------
@pytest.mark.parametrize("text", ["", "   \n\t", None])
def test_empty_inputs(text):
    assert extract_skills(text) == {"canonical_skills": [], "matched_aliases": []}


def test_punctuation_only():
    assert skills("!!! ,,, ... ### +++") == []


def test_messy_full_resume():
    text = """SKILLS: Python/SQL; Node js | Vue 3 + C++ ... Google Sheets, good leadership.
    Tools: Docker, k8s, AWS (S3), Git & GitHub Actions. Interests: AI/ML, R&D."""
    assert skills(text) == [
        "artificial-intelligence", "aws", "cpp", "docker", "git", "github-actions",
        "kubernetes", "machine-learning", "nodejs", "python", "sql", "vue",
    ]
