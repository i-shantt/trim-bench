"""Per-case metrics from the suites and the cached trim runs.

For every case and method this records whether the method returned the
context unchanged, the cl100k_base token count of its output (markers
included), and which evidence lines survived. Methods:

  trim1/<point>, trim2/<point>   the trim runs in results/raw/runs
  bm25@<trim run>                BM25 lines under that run's kept-line token
                                 budget (only where the run compressed)
  score@<trim run>               lines ranked by that version's trim.Score
                                 under the same budget (the run's selection
                                 replaced by greedy ranking)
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


LEVELS = ("ERROR", "WARN", "INFO", "DEBUG")


def _is_hex(c: str) -> bool:
    return c in "0123456789abcdefABCDEF"


def trim2_template(s: str) -> str:
    """Python port of trim-2's template() (features.go at d5f6dd1): digit runs
    (with hex, '.', ':') become '0', hex runs of 8+ become '0', letters are
    lowercased. Words, including entity names, are kept."""
    out = []
    i = 0
    while i < len(s):
        c = s[i]
        if c.isascii() and c.isdigit():
            while i < len(s) and (_is_hex(s[i]) or s[i] in ".:"):
                i += 1
            out.append("0")
            continue
        if _is_hex(c):
            j = i
            while j < len(s) and _is_hex(s[j]):
                j += 1
            if j - i >= 8:
                out.append("0")
                i = j
                continue
        out.append(c.lower() if "A" <= c <= "Z" else c)
        i += 1
    return "".join(out)


def log_stats(lines: list[str], masks: dict) -> dict:
    """For log cases: per level, line count and lines kept by each method;
    and how many WARN lines have a trim-2 template seen at most twice."""
    level = [ln.split(" ")[1] if " " in ln else "" for ln in lines]
    out = {"levels": {}}
    for lv in LEVELS:
        idx = [i for i, x in enumerate(level) if x == lv]
        out["levels"][lv] = {"lines": len(idx), "kept": {m: sum(1 for i in idx if keep[i]) for m, keep in sorted(masks.items())}}
    tmpl = [trim2_template(ln.strip()) for ln in lines]
    count: dict = {}
    for t in tmpl:
        count[t] = count.get(t, 0) + 1
    warn = [i for i, x in enumerate(level) if x == "WARN"]
    out["warn_lines"] = len(warn)
    out["warn_rare_template"] = sum(1 for i in warn if count[tmpl[i]] <= 2)
    return out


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
    masks = {}
    for name, r in sorted(runs.items()):
        if r["n_lines"] != len(lines):
            raise ValueError(f"{case['id']} {name}: line count mismatch")
        keep = text.ranges_to_mask(r["kept"], len(lines))
        masks[name] = keep
        m[name], out = _entry(lines, keep, ev, r["unchanged"], r["reason"])
        if text.sha256(out) != r["out_sha256"]:
            raise ValueError(f"{case['id']} {name}: re-rendered output does not match trim's output")
        if not r["unchanged"]:
            budget = sum(t for t, k in zip(line_tokens, keep) if k)
            m["bm25@" + name], _ = _entry(lines, baselines.select_budget(scores, line_tokens, budget), ev)
            version = name.split("/")[0]
            if version in model_scores:
                m["score@" + name], _ = _entry(lines, baselines.select_budget(model_scores[version], line_tokens, budget), ev)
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
    row = {
        "id": case["id"],
        "cluster": case["cluster"],
        "rank": ranks,
        "tokens": case["meta"]["tokens"],
        "lines": len(lines),
        "meta": {k: v for k, v in case["meta"].items() if k in ("type", "format", "template", "hops", "level", "decoys")},
        "evidence": [{"hop": e["hop"], "overlap": e["overlap"]} for e in ev],
        "m": m,
    }
    if case["meta"].get("format") == "log":
        row["log"] = log_stats(lines, masks)
    return row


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


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="", help="comma-separated subset of suites (default: all)")
    only = set(ap.parse_args(argv).suites.split(",")) - {""}
    os.makedirs(CASE_DIR, exist_ok=True)
    for suite in run.SUITES:
        if only and suite not in only:
            continue
        rows = compute(suite)
        with open(os.path.join(CASE_DIR, f"{suite}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        print(f"{suite}: {len(rows)} cases")


if __name__ == "__main__":
    main()
