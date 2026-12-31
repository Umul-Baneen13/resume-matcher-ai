"""Generate a DEMO golden set (12 jobs x 10 resumes = 120 synthetic pairs).

Stand-in so the benchmark runs end to end. Replace data/golden_demo.jsonl with your
real Week 2 golden set (same JSONL fields) before reporting final numbers.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAX = json.loads((ROOT / "data" / "taxonomy.json").read_text(encoding="utf-8"))
AMBIG = {"c", "r", "go"}
BUZZ = ("scalable maintainable production-ready services agile teams clean tested code "
        "ownership collaboration problem solving communication")
PROJECTS = [
    "Built and deployed a service using {a} and {b}.",
    "Delivered a production project with {a}, {b} and {c}.",
    "Developed and tested an application using {a} and {b}.",
]


def surface(skill: str, rng: random.Random, first: bool = False) -> str:
    alias = TAX[skill][0] if first else rng.choice(TAX[skill])
    return alias.capitalize() if alias in AMBIG else alias


def J(jid, family, title, M, P, sub, wrong, adjacent, min_y=0, max_y=3, split="dev"):
    return dict(id=jid, family=family, title=title, mandatory_skills=M, preferred_skills=P,
                sub=sub, wrong=wrong, adjacent=adjacent, min_years=min_y, max_years=max_y, split=split)


JOBS = [
    J("ml1", "AI/ML", "Junior ML Engineer", ["python", "scikit-learn", "pandas", "machine-learning"], ["pytorch", "docker", "mlflow"], ("scikit-learn", "xgboost"), ["java", "mysql", "jenkins"], ["excel", "sql"]),
    J("ml2", "AI/ML", "NLP Engineer", ["python", "nlp", "pytorch", "huggingface"], ["fastapi", "docker", "git"], ("pytorch", "tensorflow"), ["r", "tableau", "excel"], ["pandas", "numpy", "machine-learning"], 1, 4),
    J("ml3", "AI/ML", "Computer Vision Engineer", ["python", "opencv", "pytorch", "computer-vision"], ["docker", "linux"], ("pytorch", "tensorflow"), ["cpp", "android", "kotlin"], ["numpy", "matplotlib"], 1, 4, "test"),
    J("be1", "Backend", "Junior Python Backend Developer", ["python", "fastapi", "sql"], ["pytest", "docker", "postgresql"], ("fastapi", "flask"), ["java", "mysql", "jenkins"], ["pandas", "numpy"]),
    J("be2", "Backend", "Node Backend Developer", ["nodejs", "javascript", "mongodb", "rest-api"], ["docker", "redis", "typescript"], ("nodejs", "express"), ["java", "mysql", "jenkins"], ["html", "css", "react"]),
    J("be3", "Backend", "Go Backend Developer", ["go", "postgresql", "docker", "rest-api"], ["kubernetes", "redis", "kafka"], ("go", "rust"), ["php", "ruby", "mysql"], ["python", "sql"], 1, 4, "test"),
    J("fe1", "Frontend", "Vue Frontend Developer", ["javascript", "vue", "html", "css"], ["typescript", "tailwind", "figma"], ("vue", "react"), ["java", "android", "kotlin"], ["html", "css", "git"]),
    J("fe2", "Frontend", "React Frontend Developer", ["javascript", "react", "html", "css"], ["typescript", "nextjs", "graphql"], ("react", "angular"), ["php", "mysql", "ruby"], ["html", "css", "git"]),
    J("fe3", "Frontend", "Angular Frontend Developer", ["typescript", "angular", "html", "css"], ["rest-api", "git", "jenkins"], ("angular", "react"), ["python", "pandas", "tableau"], ["javascript", "html", "css"], 1, 4, "test"),
    J("da1", "Data", "Data Analyst", ["sql", "python", "pandas", "tableau"], ["power-bi", "excel", "postgresql"], ("tableau", "power-bi"), ["javascript", "react", "css"], ["excel", "numpy"]),
    J("da2", "Data", "Data Engineer", ["python", "sql", "spark", "airflow"], ["kafka", "docker", "aws"], ("airflow", "dbt"), ["java", "jenkins", "php"], ["pandas", "postgresql"]),
    J("da3", "Data", "BI Analyst", ["sql", "power-bi", "excel", "python"], ["snowflake", "dbt"], ("power-bi", "tableau"), ["c", "php", "html"], ["excel", "numpy"], 1, 4, "test"),
]


def resume_text(title, years, skills, rng, evidence):
    shown = [surface(s, rng) for s in skills]
    rng.shuffle(shown)
    ev = [s for s in evidence if s in skills] or skills[:3]
    a, b, c = [surface(ev[i % len(ev)], rng) for i in range(3)]
    proj = rng.choice(PROJECTS).format(a=a, b=b, c=c)
    if years == 0:
        return f"{title}, fresh graduate. Final-year project: {proj} Skills: {', '.join(shown)}."
    return (f"{title} with {years} years of experience. Skills: {', '.join(shown)}. "
            f"{proj} {rng.choice(PROJECTS).format(a=b, b=c, c=a)}")


def make_pairs(job):
    M, P = job["mandatory_skills"], job["preferred_skills"]
    drop, subst = job["sub"]
    rows = []

    def add(label, kind, years, title, skills, hard=False, stuffed=False):
        rng = random.Random(f"{job['id']}-{len(rows)}")
        if stuffed:
            text = (f"{title}. {title}. {BUZZ}. Skills: " +
                    ", ".join(surface(s, rng) for s in job["wrong"]) + f". {BUZZ}.")
        else:
            text = resume_text(title, years, skills, rng, M + P)
        words = len(text.split())
        rows.append(dict(
            pair_id=f"{job['id']}-{len(rows)+1:02d}", split=job["split"], family=job["family"], label=label,
            hard_negative=hard, kind=kind,
            slices=["fresh_grad" if years == 0 else "experienced", "short" if words < 45 else "long", job["family"]],
            job={k: job[k] for k in ("id", "title", "mandatory_skills", "preferred_skills", "min_years", "max_years")}
                | {"description": f"We are hiring a {job['title']}. {BUZZ}. Requirements: "
                                  + ", ".join(surface(s, rng, True) for s in M) + ". Nice to have: "
                                  + ", ".join(surface(s, rng, True) for s in P) + "."},
            resume={"id": f"{job['id']}-r{len(rows)+1:02d}", "text": text, "years_experience": years}))

    t = job["title"]
    keep = [s for s in M if s != drop]
    # label 3: ideal (one sparse fresh grad)
    add(3, "ideal", job["min_years"] + 1, "Software Engineer", M + P[:2])
    add(3, "ideal_fresh_grad", 0 if job["min_years"] == 0 else job["min_years"], "Graduate Developer", M + P[:1])
    # label 2: close substitute for one must-have
    add(2, "strong_substitute", job["min_years"] + 1, "Software Engineer", keep + [subst] + P[:1])
    add(2, "strong_substitute", job["min_years"] + 2, "Developer", keep + [subst])
    add(2, "strong_substitute_fresh_grad", 0 if job["min_years"] == 0 else job["min_years"], "Graduate Developer", keep + [subst])
    # label 1: adjacent skills only, and over-qualified senior
    add(1, "adjacent", job["min_years"] + 1, "Analyst", [M[0]] + job["adjacent"])
    add(1, "seniority_gap", 12, "Principal Engineer", M + P)
    # label 0: hard negatives
    add(0, "title_match_wrong_stack", job["min_years"] + 1, t, job["wrong"], hard=True)
    add(0, "keyword_stuffed", job["min_years"] + 1, t, [], hard=True, stuffed=True)
    other = random.Random(job["id"]).choice([j for j in JOBS if j["family"] != job["family"]])
    add(0, "other_family", job["min_years"] + 1, "Software Engineer", other["mandatory_skills"], hard=True)
    return rows


if __name__ == "__main__":
    out = ROOT / "data" / "golden_demo.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        n = 0
        for job in JOBS:
            for row in make_pairs(job):
                fh.write(json.dumps(row) + "\n")
                n += 1
    print(f"wrote {n} pairs to {out}")
