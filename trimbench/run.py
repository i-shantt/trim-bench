"""Run both trim builds over every suite.

  python -I -m trimbench.run             all suites, all points, parallel
  python -I -m trimbench.run --scores    per-line model scores (see below)
  python -I -m trimbench.run --latency   sequential timing pass (see below)

Outputs go to results/raw/runs/<suite>.<version>.jsonl.gz: one record per
(case, point) with the kept line ranges and the sha256 of trim's output. The
records hold no timings, so a re-run on any machine should give identical
files (`make verify-runs` checks this).

`--scores` writes each line's keep probability from trim.Score (the model
without Compress's selection rules) to cache/scores/, for the equal-budget
ranking comparison in metrics.py.

The latency pass runs one call at a time (one worker) on a fixed sample of
cases, one warm-up call and then REPEATS timed calls per case and point, and
keeps the median. It writes results/raw/latency.jsonl.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import platform
import random
import subprocess
import tempfile

from . import suites as S

SUITES = ("hotpotqa", "musique", "haystack_gap", "haystack_control", "haystack_dense_gap", "haystack_dense_control")
POINTS = {
    "trim1": ("conservative", "balanced", "aggressive"),
    "trim2": ("conservative", "balanced", "aggressive", "max", "smart_max"),
}
# Extra trim-2 points on MuSiQue: `balanced` with Lambda scaled, to trace a
# cut-vs-evidence curve so trim-2 can be compared with trim-1 at trim-1's cut.
EXTRA_POINTS = {"musique": {"trim2": ("balanced@0.6", "balanced@0.8", "balanced@1.25", "balanced@1.6")}}
COMMITS = {
    "trim1": "8c1ea7c26f0daf16dfa0644b2132a7c7cf81c869",
    "trim2": "d5f6dd1c47e2e26a6abe12cd38cb326e44bc0624",
}
RUN_DIR = os.path.join("results", "raw", "runs")
LATENCY_PATH = os.path.join("results", "raw", "latency.jsonl")
LATENCY_PER_SUITE = 40
REPEATS = 5


def binary(version: str) -> str:
    return os.path.join("bin", f"harness-{version}")


def run_harness(version: str, cases_path: str, points, workers: int | None = None, repeat: int = 1) -> list[dict]:
    cmd = [binary(version), "-points", ",".join(points), "-repeat", str(repeat)]
    if workers:
        cmd += ["-workers", str(workers)]
    out = subprocess.run(cmd + [cases_path], check=True, capture_output=True, text=True).stdout
    return [json.loads(line) for line in out.splitlines()]


def write_gz_jsonl(path: str, rows: list[dict]) -> None:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, filename="") as gz:
        for r in rows:
            gz.write((json.dumps(r, sort_keys=True) + "\n").encode())
    with open(path, "wb") as f:
        f.write(buf.getvalue())


def read_gz_jsonl(path: str) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def run_path(suite: str, version: str) -> str:
    return os.path.join(RUN_DIR, f"{suite}.{version}.jsonl.gz")


def points_for(suite: str, version: str) -> tuple:
    return POINTS[version] + EXTRA_POINTS.get(suite, {}).get(version, ())


def run_all(out_dir: str = RUN_DIR, only: set | None = None) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for suite in SUITES:
        if only and suite not in only:
            continue
        for version in POINTS:
            rows = run_harness(version, S.suite_path(suite), points_for(suite, version))
            for r in rows:
                del r["ns"]
            path = os.path.join(out_dir, f"{suite}.{version}.jsonl.gz")
            write_gz_jsonl(path, rows)
            print(f"{suite} {version}: {len(rows)} records -> {path}")


SCORE_DIR = os.path.join("cache", "scores")


def score_path(suite: str, version: str) -> str:
    return os.path.join(SCORE_DIR, f"{suite}.{version}.jsonl")


def run_scores() -> None:
    """Per-line keep probabilities from trim.Score, for the equal-budget
    ranking comparison. Large, so kept in cache/ rather than committed."""
    os.makedirs(SCORE_DIR, exist_ok=True)
    for suite in SUITES:
        for version in POINTS:
            cmd = [binary(version), "-scores", S.suite_path(suite)]
            with open(score_path(suite, version), "w", encoding="utf-8") as f:
                subprocess.run(cmd, check=True, stdout=f)
            print(f"scores {suite} {version} -> {score_path(suite, version)}")


def latency_sample(suite: str) -> list[dict]:
    cases = S.read_suite(suite)
    rng = random.Random(f"latency:{suite}")
    return sorted(rng.sample(cases, LATENCY_PER_SUITE), key=lambda c: c["id"])


def cpu_name() -> str:
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or "unknown"


def run_latency() -> None:
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for suite in SUITES:
            sample = latency_sample(suite)
            path = os.path.join(tmp, f"{suite}.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for c in sample:
                    f.write(json.dumps({"id": c["id"], "context": c["context"], "query": c["query"]}) + "\n")
            tokens = {c["id"]: c["meta"]["tokens"] for c in sample}
            for version, points in POINTS.items():
                for r in run_harness(version, path, points, workers=1, repeat=REPEATS):
                    rows.append({"suite": suite, "version": version, "id": r["id"], "point": r["point"],
                                 "tokens": tokens[r["id"]], "ns": r["ns"], "ns_all": r["ns_all"]})
            print(f"latency {suite}: done")
    meta = {"cpu": cpu_name(), "machine": platform.machine(), "system": platform.system(),
            "workers": 1, "repeats": REPEATS, "warmup": 1, "cases_per_suite": LATENCY_PER_SUITE}
    with open(LATENCY_PATH, "w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--scores", action="store_true")
    ap.add_argument("--out-dir", default=RUN_DIR)
    ap.add_argument("--suites", default="", help="comma-separated subset of suites (default: all)")
    args = ap.parse_args(argv)
    if args.latency:
        run_latency()
    elif args.scores:
        run_scores()
    else:
        run_all(args.out_dir, set(args.suites.split(",")) - {""} or None)


if __name__ == "__main__":
    main()
