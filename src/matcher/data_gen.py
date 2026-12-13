import random
from datetime import datetime, timedelta, timezone


def generate_dataset(seed=42):
    rng = random.Random(seed)
    start = datetime(2026, 6, 16, tzinfo=timezone.utc)

    skills = ["Python", "python ", "SQL", "JavaScript", "Node.js", "NodeJS",
              "React", "FastAPI", "Docker", "AWS", "Machine Learning", "Git"]
    cities = ["Karachi", "Lahore", "Islamabad", "Peshawar", "Remote"]
    titles = ["Junior Python Developer", "Data Analyst", "ML Engineer",
              "Backend Developer", "Full Stack Developer", "Cloud Engineer"]

    candidates = []
    for i in range(300):
        chosen = rng.sample(skills, rng.randint(1, 5))
        years = rng.choice([0, 0, 0.5, 1, 2, 3, 5, 8])
        candidates.append({
            "candidate_id": f"C{i + 1:04}",
            "city": rng.choice(cities),
            "years_exp": years,
            "raw_skills": chosen,
            "resume_text": f"{years} years experience; skills: {', '.join(chosen)}"
        })

    jobs = []
    for i in range(60):
        required = rng.sample(skills, 2)
        preferred = rng.sample([s for s in skills if s not in required], 2)
        created = start + timedelta(days=rng.randint(0, 180))
        jobs.append({
            "job_id": f"J{i + 1:03}",
            "title": rng.choice(titles),
            "required_skills": required,
            "preferred_skills": preferred,
            "created_at": created.isoformat().replace("+00:00", "Z")
        })

    outcomes = []
    for _ in range(1200):
        applied = start + timedelta(days=rng.randint(0, 180))
        outcomes.append({
            "candidate_id": rng.choice(candidates)["candidate_id"],
            "job_id": rng.choice(jobs)["job_id"],
            "applied_at": applied.isoformat().replace("+00:00", "Z"),
            "shortlisted": rng.randint(0, 1)
        })

    return {"candidates": candidates, "jobs": jobs, "outcomes": outcomes}
