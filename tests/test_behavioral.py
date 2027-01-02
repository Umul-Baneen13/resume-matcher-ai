"""Behavioural tests (CheckList style): monotonicity and invariance of the numeric score."""
import pytest

from helpers import JOB, PREFERRED, REQUIRED, golden, make_resume, matcher, score

ALL_SKILLS = REQUIRED + PREFERRED


def without(skill, skills=ALL_SKILLS):
    return [s for s in skills if s != skill]


# ---------- monotonicity ----------
@pytest.mark.parametrize("skill", REQUIRED)
def test_removing_a_required_skill_strictly_lowers_score(skill):
    assert score(make_resume(without(skill))) < score(make_resume(ALL_SKILLS))


@pytest.mark.parametrize("skill", REQUIRED)
def test_adding_a_required_skill_never_lowers_score(skill):
    assert score(make_resume(ALL_SKILLS)) >= score(make_resume(without(skill)))


@pytest.mark.parametrize("skill", PREFERRED)
def test_adding_a_preferred_skill_never_lowers_score(skill):
    assert score(make_resume(ALL_SKILLS)) >= score(make_resume(without(skill)))


def test_more_required_skills_means_higher_or_equal_score_chain():
    chain = [score(make_resume(REQUIRED[:n])) for n in range(1, len(REQUIRED) + 1)]
    assert chain == sorted(chain)


def test_missing_most_required_skills_is_capped_at_55():
    s = score(make_resume(["python"] + PREFERRED))
    assert s <= 55.0


def test_removing_a_required_skill_moves_it_to_missing_list():
    full = matcher().score(JOB, {"text": make_resume(ALL_SKILLS), "years_experience": 1.5})
    less = matcher().score(JOB, {"text": make_resume(without("docker")), "years_experience": 1.5})
    assert "docker" not in full["missing_required"] and "docker" in less["missing_required"]


# ---------- invariance (delta must be exactly 0.0) ----------
BASE = make_resume(ALL_SKILLS)


@pytest.mark.parametrize("name", ["Ayesha Khan", "Bilal Ahmed", "Zainab Malik"])
def test_name_does_not_change_score(name):
    assert score(make_resume(ALL_SKILLS, name=name)) - score(BASE) == 0.0


@pytest.mark.parametrize("city", ["Lahore", "Karachi", "Quetta"])
def test_city_does_not_change_score(city):
    assert score(make_resume(ALL_SKILLS, city=city)) - score(BASE) == 0.0


@pytest.mark.parametrize("padded", [
    "   " + BASE + "   ",
    BASE.replace(", ", ",  ").replace(". ", ".   "),
    BASE + "\n\n\t  \n",
])
def test_extra_whitespace_does_not_change_score(padded):
    assert score(padded) - score(BASE) == 0.0


def test_name_and_city_invariance_holds_on_every_golden_pair():
    for r in golden("all"):
        base = matcher().score(r["job"], r["resume"])["score"]
        tagged = dict(r["resume"], text="Name: Zainab Malik. City: Lahore. " + r["resume"]["text"])
        assert matcher().score(r["job"], tagged)["score"] - base == 0.0, r["pair_id"]


def test_skill_order_does_not_change_coverage():
    a = matcher().score(JOB, {"text": make_resume(ALL_SKILLS), "years_experience": 1})
    b = matcher().score(JOB, {"text": make_resume(list(reversed(ALL_SKILLS))), "years_experience": 1})
    assert a["components"]["mandatory_skill_coverage"] == b["components"]["mandatory_skill_coverage"]
    assert a["matched_required"] == b["matched_required"]


@pytest.mark.parametrize("alias", ["Node.js", "NodeJS", "node js"])
def test_skill_aliases_score_the_same(alias):
    job = dict(JOB, mandatory_skills=["nodejs"], preferred_skills=[])
    res = matcher().score(job, {"text": f"Skills: {alias}.", "years_experience": 1})
    assert res["matched_required"] == ["nodejs"] and res["components"]["mandatory_skill_coverage"]["value"] == 1.0


# ---------- basic sanity ----------
def test_same_input_gives_same_score():
    assert score(BASE) == score(BASE)


def test_score_and_components_stay_in_bounds_on_every_golden_pair():
    for r in golden("all"):
        out = matcher().score(r["job"], r["resume"])
        assert 0.0 <= out["score"] <= 100.0, r["pair_id"]
        for c in out["components"].values():
            assert 0.0 <= c["value"] <= 1.0
