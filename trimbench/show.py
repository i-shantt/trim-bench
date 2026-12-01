"""Show one case: the query, each evidence line and whether a method kept it,
its rank under each scorer, and the first kept lines.

  python -I -m trimbench.show haystack_control log-auth-06 trim2/balanced
  python -I -m trimbench.show musique 2hop__96410_47902 trim1/balanced --lines 40

Needs the built suite (make suites) and the committed runs.
"""

from __future__ import annotations

import argparse
import json
import os

from . import run, suites, text


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("suite")
    ap.add_argument("case_id")
    ap.add_argument("method", help="e.g. trim1/balanced or trim2/max")
    ap.add_argument("--lines", type=int, default=20, help="how many kept lines to print")
    args = ap.parse_args(argv)
    version, point = args.method.split("/")
    case = next(c for c in suites.read_suite(args.suite) if c["id"] == args.case_id)
    rec = next(r for r in run.read_gz_jsonl(run.run_path(args.suite, version)) if r["id"] == args.case_id and r["point"] == point)
    lines = case["context"].split("\n")
    keep = text.ranges_to_mask(rec["kept"], len(lines))
    ranks = {}
    with open(os.path.join("results", "raw", "cases", f"{args.suite}.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] == args.case_id:
                ranks = r.get("rank", {})
    print(f"query: {case['query']}")
    print(f"{args.method}: unchanged={rec['unchanged']} {rec['reason']} kept {sum(keep)} of {len(lines)} lines")
    for k, e in enumerate(case["evidence"]):
        rk = ", ".join(f"{s} {100 * v[k]:.1f}%" for s, v in sorted(ranks.items()))
        print(f"  evidence hop={e['hop']} line={e['line']} kept={keep[e['line']]} rank: {rk}")
        print(f"    {lines[e['line']][:200]}")
    ev = {e["line"] for e in case["evidence"]}
    shown = 0
    for i, k in enumerate(keep):
        if k and shown < args.lines:
            print(("E " if i in ev else "  ") + f"{i:6d} {lines[i][:160]}")
            shown += 1


if __name__ == "__main__":
    main()
