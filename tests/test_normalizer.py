import json

import pytest

from matcher.taxonomy.normalizer import DEFAULT_TAXONOMY_PATH, extract_skills


def skills(text: str) -> list[str]:
    return extract_skills(text)["canonical_skills"]


# --- empty / invalid input ---
@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_text(text):
    assert extract_skills(text) == {"canonical_skills": [], "matched_aliases": []}


def test_non_string_raises():
    with pytest.raises(TypeError):
        extract_skills(None)  # type: ignore[arg-type]


# --- punctuation skills ---
def test_cpp():
    assert skills("Strong C++ developer") == ["cpp"]


def test_csharp():
    assert skills("Built services in C#, deployed on Azure") == ["azure", "csharp"]


def test_dotnet():
    assert skills("Experience with .NET and SQL") == ["dotnet", "sql"]


def test_aspnet_not_split_into_dotnet():
    assert skills("ASP.NET developer") == ["aspnet"]


@pytest.mark.parametrize("text", ["Node.js", "NodeJS", "node js", "nodejs"])
def test_nodejs_variants(text):
    assert skills(text) == ["nodejs"]


@pytest.mark.parametrize("text", ["scikit-learn", "sklearn", "scikit learn"])
def test_sklearn_variants(text):
    assert skills(text) == ["scikit-learn"]


def test_messy_resume_matches_job_description():
    resume = "NodeJS, Vue 3, C++, sklearn"
    job = "Node.js, Vue.js, C++, scikit-learn"
    assert skills(resume) == skills(job) == ["cpp", "nodejs", "scikit-learn", "vue"]


# --- duplicates / ordering ---
def test_duplicates_collapse():
    result = extract_skills("Python, python3, PYTHON and Python.")
    assert result["canonical_skills"] == ["python"]
    assert len(result["matched_aliases"]) == len(set(result["matched_aliases"]))


def test_output_sorted():
    result = skills("Docker, AWS, Python, Git")
    assert result == sorted(result)


def test_matched_aliases_are_raw_text():
    assert extract_skills("I use sklearn daily")["matched_aliases"] == ["sklearn"]


def test_sentence_ending_period():
    assert skills("I know Python.") == ["python"]


# --- false-positive traps ---
def test_google_sheets_is_not_go():
    assert "go" not in skills("Google Sheets & good leadership")


def test_react_is_not_r():
    assert skills("React developer") == ["react"]


def test_lowercase_go_verb_ignored():
    assert skills("ready to go to market") == []


def test_go_language_matches():
    assert skills("Python, Go, SQL") == ["go", "python", "sql"]


def test_golang_alias():
    assert skills("Golang microservices") == ["go"]


def test_go_getter_ignored():
    assert skills("a real go-getter") == []


def test_r_language_alone():
    assert skills("Statistics in R, Python") == ["python", "r"]


def test_r_and_d_ignored():
    assert skills("worked in R&D") == []


def test_c_and_cpp_both_when_listed():
    assert skills("C, C++") == ["c", "cpp"]


def test_cpp_alone_does_not_add_c():
    assert "c" not in skills("C++")


def test_javascript_is_not_java():
    assert skills("JavaScript") == ["javascript"]


def test_longest_match_react_native():
    assert skills("React Native apps") == ["react-native"]


# --- taxonomy file sanity ---
def test_taxonomy_size_and_no_alias_collisions():
    data = json.loads(DEFAULT_TAXONOMY_PATH.read_text(encoding="utf-8"))
    aliases = [a.lower() for v in data.values() for a in v]
    assert len(data) >= 60
    assert len(aliases) >= 80
    assert len(aliases) == len(set(aliases))
