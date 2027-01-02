"""Measure local latency of POST /api/v1/match (100 timed requests) and print markdown tables.

Usage (from the project folder):
    set PYTHONPATH=src        (PowerShell: $env:PYTHONPATH="src")
    python scripts/measure_latency.py
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RESUME = ("BSCS graduate. Skills: Python, SQL, FastAPI, Git, pandas. Built and deployed a REST API "
          "using FastAPI and PostgreSQL. Wrote unit tests and worked with scikit-learn on a small "
          "ML project. " * 3)
PAYLOADS = [
    dict(candidate_resume=RESUME, candidate_years_exp=1.5, job_title="Junior AI Engineer",
         required_skills=["python", "fastapi", "sql", "docker"], preferred_skills=["pytest", "redis"]),
    dict(candidate_resume=RESUME, candidate_years_exp=0, job_title="Data Analyst",
         required_skills=["sql", "python", "pandas", "tableau"], preferred_skills=["power-bi", "excel"]),
    dict(candidate_resume=RESUME, candidate_years_exp=2, job_title="Backend Developer",
         required_skills=["python", "fastapi", "postgresql"], preferred_skills=["docker", "kubernetes"]),
    dict(candidate_resume=RESUME, candidate_years_exp=1, job_title="ML Engineer",
         required_skills=["python", "scikit-learn", "pandas", "machine-learning"], preferred_skills=["pytorch"]),
    dict(candidate_resume=RESUME, candidate_years_exp=3, job_title="Full Stack Developer",
         required_skills=["python", "javascript", "react", "sql"], preferred_skills=["typescript", "docker"]),
]


def pct(values: list[float], p: float) -> float:
    """Nearest-rank percentile."""
    s = sorted(values)
    return s[max(1, math.ceil(p / 100 * len(s))) - 1]


def row(name: str, vals: list[float]) -> str:
    return (f"| {name} | {statistics.median(vals):.2f} | {pct(vals, 95):.2f} | "
            f"{pct(vals, 99):.2f} | {statistics.mean(vals):.2f} | {max(vals):.2f} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--mode", choices=["auto", "client", "direct"], default="auto")
    args = ap.parse_args()

    mode = args.mode
    if mode == "auto":
        try:
            import fastapi.testclient  # noqa: F401
            mode = "client"
        except ImportError:
            mode = "direct"

    server_ms: list[float] = []
    if mode == "client":
        from fastapi.testclient import TestClient
        from matcher.api.main import app

        t0 = time.perf_counter()
        with TestClient(app) as client:  # runs lifespan: loads + fits the matcher once
            startup_ms = (time.perf_counter() - t0) * 1000

            def call(p):
                r = client.post("/api/v1/match", json=p)
                assert r.status_code == 200, r.text
                server_ms.append(r.json()["latency_ms"])

            first = time.perf_counter()
            call(PAYLOADS[0])
            first_ms = (time.perf_counter() - first) * 1000
            for i in range(args.warmup):
                call(PAYLOADS[i % len(PAYLOADS)])
            server_ms.clear()
            times = []
            for i in range(args.n):
                t = time.perf_counter()
                call(PAYLOADS[i % len(PAYLOADS)])
                times.append((time.perf_counter() - t) * 1000)
    else:
        from matcher.api.service import load_matcher, run_match

        t0 = time.perf_counter()
        matcher = load_matcher()
        startup_ms = (time.perf_counter() - t0) * 1000

        def call(p):
            run_match(matcher, p["candidate_resume"], p["candidate_years_exp"], p["job_title"],
                      p["required_skills"], p["preferred_skills"])

        first = time.perf_counter()
        call(PAYLOADS[0])
        first_ms = (time.perf_counter() - first) * 1000
        for i in range(args.warmup):
            call(PAYLOADS[i % len(PAYLOADS)])
        times = []
        for i in range(args.n):
            t = time.perf_counter()
            call(PAYLOADS[i % len(PAYLOADS)])
            times.append((time.perf_counter() - t) * 1000)

    # Bottleneck breakdown (in-process, median of n runs)
    from matcher.api.service import job_text, load_matcher
    from matcher.taxonomy.normalizer import extract_skills

    m = load_matcher()
    p0 = PAYLOADS[0]
    jt = job_text(p0["job_title"], p0["required_skills"], p0["preferred_skills"])
    ext, cos = [], []
    for _ in range(args.n):
        t = time.perf_counter(); extract_skills(p0["candidate_resume"]); ext.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter(); m._cosine(jt, p0["candidate_resume"]); cos.append((time.perf_counter() - t) * 1000)

    print(f"Mode: {mode} | timed requests: {args.n} | warm-up: {args.warmup}\n")
    print("| Metric (ms) | p50 | p95 | p99 | mean | max |")
    print("|---|---|---|---|---|---|")
    print(row("End-to-end request" + (" (TestClient)" if mode == "client" else " (in-process)"), times))
    if server_ms:
        print(row("Server-side latency_ms field", server_ms))
    print(f"\nFirst request after startup: {first_ms:.2f} ms | Startup (load + TF-IDF fit): {startup_ms:.2f} ms\n")
    print("| Component (median ms) | Time |")
    print("|---|---|")
    print(f"| Skill extraction (regex taxonomy) | {statistics.median(ext):.2f} |")
    print(f"| TF-IDF transform + cosine | {statistics.median(cos):.2f} |")


if __name__ == "__main__":
    main()
