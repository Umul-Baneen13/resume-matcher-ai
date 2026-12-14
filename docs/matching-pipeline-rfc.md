\# Engineering RFC: Resume-to-Job Matching



\## 1. Two-stage architecture



The system matches 50,000 candidates against 5,000 active jobs and returns the top 100 jobs per candidate.



\*\*Stage 1 — Recall:\*\* Normalize candidate and job skills, then use a skill-to-job inverted index to quickly find likely matches. If fewer than 100 jobs are found, use vector search to fill the shortlist. Keep the best 100 using a simple skill-overlap score. Target: under 25 ms p95.



\*\*Stage 2 — Explainable ranking:\*\* Score each shortlisted job from 0–100: required-skill coverage 70%, preferred-skill coverage 20%, and relevant experience evidence 10%. Return matched and missing skills. If at least half of mandatory skills are missing, cap the score at 49 so resume wording cannot hide a poor required-skill fit. Target: under 125 ms p95; combined target under 150 ms p95.



\## 2. Canonical skill taxonomy



Trim spaces, ignore letter case, and map aliases to canonical skills:



| Alias | Canonical |

|---|---|

| Vue3 | vue |

| Vue.js | vue |

| sklearn | scikit-learn |

| scikit learn | scikit-learn |

| Postgres | postgresql |

| PostgreSQL | postgresql |

| Node.js | nodejs |

| NodeJS | nodejs |

| React.js | react |

| Amazon Web Services | aws |



Store mandatory skills separately from nice-to-have skills. Mandatory skills drive the main score and missing-skill penalty; preferred skills can improve ranking but cannot replace missing requirements.



\## 3. API response contract



```json

{

&#x20; "candidate\_id": "C0042",

&#x20; "job\_id": "J0102",

&#x20; "score": 72,

&#x20; "matched\_required": \["python", "postgresql"],

&#x20; "missing\_required": \["fastapi"],

&#x20; "matched\_preferred": \["docker"],

&#x20; "score\_breakdown": {

&#x20;   "required\_coverage": 70,

&#x20;   "preferred\_coverage": 10,

&#x20;   "experience\_evidence": 5,

&#x20;   "missing\_required\_penalty": 13,

&#x20;   "mandatory\_missing\_cap\_applied": false

&#x20; },

&#x20; "model\_version": "rules-v1",

&#x20; "upskilling\_tip": "Learn FastAPI basics and build a small API project."

}

