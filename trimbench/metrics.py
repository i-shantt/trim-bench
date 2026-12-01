"""Per-case metrics from the suites and the cached trim runs.

For every case and method this records whether the method returned the
context unchanged, the cl100k_base token count of its output (markers
included), and which evidence lines survived. Methods:

  trim1/<point>, trim2/<point>   the trim runs in results/raw/runs
  bm25@<trim run>                BM25 lines under that run's kept-line token
                                 budget (only where the run compressed)
  bm25/<f>                       BM25 lines under f x the case's line tokens
  score:<version>/<f>            lines ranked by trim.Score (the model alone,
                                 without Compress's selection rules) under
                                 the same budget as bm25/<f>

It also records, per evidence line, its mid-rank under BM25 and under each
model's trim.Score (share of lines that score higher, ties split).

Output: results/raw/cases/<suite>.jsonl, one line per case.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

from . import baselines, run, suites, text

CASE_DIR = os.path.join("results", "raw", "cases")
FRACTIONS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)


def _entry(lines, keep, evidence, unchanged=False, reason=""):
    out = "\n".join(lines) if unchanged else text.render(lines, keep)
    return {
        "u": int(unchanged),
        "r": reason,
        "t": text.count_tokens(out),
        "k": "".join("1" if keep[e["line"]] else "0" for e in evidence),
    }, out


def _ranks(scores: list[float], evidence: list[dict]) -> list[float]:
    """Per evidence line: its mid-rank as a share of the case's lines, i.e.
    (lines scoring higher + half the other lines with the same score) / n.
    0 is the top line; a line tied with most of the context sits near 0.5."""
    n = len(scores)
    out = []
    for e in evidence:
        v = scores[e["line"]]
        higher = sum(1 for s in scores if s > v)
        ties = sum(1 for s in scores if s == v) - 1
        out.append(round((higher + 0.5 * ties) / n, 4))
    return out


def case_metrics(case: dict, runs: dict, model_scores: dict) -> dict:
    lines = case["context"].split("\n")
    ev = case["evidence"]
    line_tokens = text.count_tokens_many([ln + "\n" for ln in lines])
    scores = baselines.bm25_scores(lines, case["query"])
    m = {}
    for name, r in sorted(runs.items()):
        if r["n_lines"] != len(lines):
            raise ValueError(f"{case['id']} {name}: line count mismatch")
        keep = text.ranges_to_mask(r["kept"], len(lines))
        m[name], out = _entry(lines, keep, ev, r["unchanged"], r["reason"])
        if text.sha256(out) != r["out_sha256"]:
            raise ValueError(f"{case['id']} {name}: re-rendered output does not match trim's output")
        if not r["unchanged"]:
            budget = sum(t for t, k in zip(line_tokens, keep) if k)
            m["bm25@" + name], _ = _entry(lines, baselines.select_budget(scores, line_tokens, budget), ev)
    total = sum(line_tokens)
    for f in FRACTIONS:
        budget = int(f * total)
        m[f"bm25/{f}"], _ = _entry(lines, baselines.select_budget(scores, line_tokens, budget), ev)
        for version, sc in sorted(model_scores.items()):
            if len(sc) != len(lines):
                raise ValueError(f"{case['id']} {version}: score count mismatch")
            m[f"score:{version}/{f}"], _ = _entry(lines, baselines.select_budget(sc, line_tokens, budget), ev)
    ranks = {"bm25": _ranks(scores, ev)}
    for version, sc in sorted(model_scores.items()):
        ranks[version] = _ranks(sc, ev)
    return {
        "id": case["id"],
        "cluster": case["cluster"],
        "rank": ranks,
        "tokens": case["meta"]["tokens"],
        "lines": len(lines),
        "meta": {k: v for k, v in case["meta"].items() if k in ("type", "format", "template", "hops", "level")},
        "evidence": [{"hop": e["hop"], "overlap": e["overlap"]} for e in ev],
        "m": m,
    }


def _job(args):
    return case_metrics(*args)


def compute(suite: str, workers: int = 8) -> list[dict]:
    cases = suites.read_suite(suite)
    by_case: dict = {c["id"]: {} for c in cases}
    for version in run.POINTS:
        for r in run.read_gz_jsonl(run.run_path(suite, version)):
            by_case[r["id"]][f"{version}/{r['point']}"] = r
    model_scores: dict = {c["id"]: {} for c in cases}
    for version in run.POINTS:
        with open(run.score_path(suite, version), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                model_scores[r["id"]][version] = r["scores"]
    jobs = [(c, by_case[c["id"]], model_scores[c["id"]]) for c in cases]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_job, jobs, chunksize=4))


def main() -> None:
    os.makedirs(CASE_DIR, exist_ok=True)
    for suite in run.SUITES:
        rows = compute(suite)
        with open(os.path.join(CASE_DIR, f"{suite}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        print(f"{suite}: {len(rows)} cases")


if __name__ == "__main__":
    main()
