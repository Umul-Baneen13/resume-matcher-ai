import json
import math
import re
import sys
from collections import defaultdict

sys.path.insert(0, "src")
from matcher.ranking.hybrid_matcher import HybridMatcher, load_config, coverage

DATA_PATH = "data/golden/golden_eval_set.jsonl"
LEVEL_YEARS = {"junior": 1, "mid": 3, "senior": 5}  # job ko kitne saal chahiye (andaza)
RELEVANT_MIN_LABEL = 2   # label 2 ya 3 = "relevant"


def norm(skill):
    # "Node.js" -> "nodejs", "Spring Boot" -> "springboot"
    return re.sub(r"[^a-z0-9+#]", "", skill.lower())


def split_skills(text):
    return [norm(s) for s in text.split(",") if norm(s)]


def parse_job(job_text):
    m = re.search(
        r"Required\s*skills:\s*(.*?)\.\s+(?:Nice to have:\s*(.*?)\.\s+)?Responsibilities",
        job_text, re.I | re.S)
    if not m:
        raise ValueError("Job text parse nahi hua: " + job_text)
    required = split_skills(m.group(1))
    preferred = split_skills(m.group(2)) if m.group(2) else []
    return required, preferred


def parse_resume(resume_text):
    m = re.search(r"^Skills:\s*(.*)$", resume_text, re.M)
    skills = split_skills(m.group(1)) if m else []
    y = re.search(r"Experience:\s*(\d+)", resume_text)
    years = int(y.group(1)) if y else 0
    return skills, years


def precision_at_k(labels, k):
    top = labels[:k]
    if not top:
        return 0.0
    return sum(1 for x in top if x >= RELEVANT_MIN_LABEL) / len(top)


def dcg(labels, k):
    return sum((2 ** rel - 1) / math.log2(i + 2) for i, rel in enumerate(labels[:k]))


def ndcg_at_k(labels, k):
    ideal = dcg(sorted(labels, reverse=True), k)
    if ideal == 0:
        return 0.0
    return dcg(labels, k) / ideal


def evaluate(rows, score_key, split=None):
    by_job = defaultdict(list)
    for r in rows:
        if split is None or r["split"] == split:
            by_job[r["job_id"]].append(r)

    p5, n10 = [], []
    for job_id, items in by_job.items():
        ranked = sorted(items, key=lambda r: (-r[score_key], r["resume_id"]))
        labels = [r["label"] for r in ranked]
        p5.append(precision_at_k(labels, 5))
        n10.append(ndcg_at_k(labels, 10))
    return sum(p5) / len(p5), sum(n10) / len(n10), len(by_job)


def main():
    rows = [json.loads(line) for line in open(DATA_PATH, encoding="utf-8")]

    corpus = list({r["job_text"] for r in rows} | {r["resume_text"] for r in rows})
    matcher = HybridMatcher(load_config(), corpus)

    for r in rows:
        required, preferred = parse_job(r["job_text"])
        skills, years = parse_resume(r["resume_text"])
        job = {
            "required": required,
            "preferred": preferred,
            "text": r["job_text"],
            "years": LEVEL_YEARS[r["job_level"]],
        }
        cand = {"skills": skills, "text": r["resume_text"], "years": years}
        r["baseline"] = coverage(required, skills)
        r["hybrid"] = matcher.score(job, cand)["score"]
        r["_required"], r["_skills"] = required, skills

    first = rows[0]
    print("Rows:", len(rows))
    print("Job required :", first["_required"])
    print("Resume skills:", first["_skills"])
    print()

    print("| Split | Method | Precision@5 | NDCG@10 | Jobs |")
    print("|---|---|---|---|---|")
    for split in [None, "dev", "holdout"]:
        name = split or "all"
        for method in ["baseline", "hybrid"]:
            p, n, jobs = evaluate(rows, method, split)
            print(f"| {name} | {method} | {p:.3f} | {n:.3f} | {jobs} |")


if __name__ == "__main__":
    main()