import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_config(path="config/matcher_weights.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def coverage(required, candidate_skills):
    if len(required) == 0:
        return 1.0
    return len(set(required) & set(candidate_skills)) / len(required)


def experience_alignment(candidate_years, required_years):
    if required_years <= 0:
        return 1.0
    return min(candidate_years / required_years, 1.0)


class HybridMatcher:
    def __init__(self, config, corpus):
        self.config = config
        self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), stop_words="english")
        self.vec.fit(corpus)

    def text_similarity(self, resume_text, job_text):
        a = self.vec.transform([resume_text])
        b = self.vec.transform([job_text])
        return float(cosine_similarity(a, b)[0][0])

    def score(self, job, candidate):
        mand = coverage(job["required"], candidate["skills"])
        pref = coverage(job["preferred"], candidate["skills"])
        text = self.text_similarity(candidate["text"], job["text"])
        exp = experience_alignment(candidate["years"], job["years"])

        w = self.config["weights"]
        score = (w["mandatory"] * mand
                 + w["preferred"] * pref
                 + w["text_similarity"] * text
                 + w["experience"] * exp) * 100

        cap_applied = False
        cap = self.config["cap"]
        if mand < cap["threshold"] and score > cap["max_score"]:
            score = cap["max_score"]
            cap_applied = True

        return {
            "score": round(score, 2),
            "matched_required": sorted(set(job["required"]) & set(candidate["skills"])),
            "missing_required": sorted(set(job["required"]) - set(candidate["skills"])),
            "cap_applied": cap_applied,
            "components": {
                "mandatory": round(mand, 3),
                "preferred": round(pref, 3),
                "text_similarity": round(text, 3),
                "experience": round(exp, 3),
            },
        }