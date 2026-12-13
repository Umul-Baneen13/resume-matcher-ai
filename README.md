\# Resume Matcher AI — Week 1



This project creates reproducible synthetic data for a resume matching system. It uses no real personal data and no paid API keys.



\## Requirements



\- Python 3.11

\- Git



\## Setup



Run these commands in PowerShell from the repository root:



```powershell

py -3.11 -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

pip install -r requirements.txt


## Dataset files

The generator produces three JSONL files in `data/synthetic/`:
- `candidates.jsonl` — 300 synthetic candidate profiles
- `jobs.jsonl` — 60 synthetic job postings
- `outcomes.jsonl` — 1,200 synthetic application outcomes

These generated files are ignored by Git. Run the documented command to recreate them locally.
