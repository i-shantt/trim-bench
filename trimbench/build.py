"""Build the frozen suites into cache/suites and write manifests/.

  python -I -m trimbench.build            build all suites, write manifests
  python -I -m trimbench.build --check    rebuild and compare with manifests
  python -I -m trimbench.build --check --suites haystack --limit 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

from . import haystack, suites

SEED = "2026-12-01"
DATASETS = {
    "hotpotqa": {
        "path": "data/hotpotqa/validation.parquet",
        "url": "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet",
        "revision": "1908d6afbbead072334abe2965f91bd2709910ab",
        "sha256": "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
        "split": "distractor/validation",
        "license": "CC BY-SA 4.0",
    },
    "musique": {
        "path": "data/musique/musique_ans_v1.0_dev.jsonl",
        "url": "https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321/musique_ans_v1.0_dev.jsonl",
        "revision": "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321",
        "sha256": "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
        "split": "answerable dev (v1.0), Hugging Face mirror of the official release",
        "license": "CC BY 4.0",
    },
}
HOTPOT_N = 300
MUSIQUE_PER_HOPS = 100


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified(name: str) -> str:
    d = DATASETS[name]
    got = file_sha256(d["path"])
    if got != d["sha256"]:
        sys.exit(f"{d['path']}: sha256 {got}, expected {d['sha256']}")
    return d["path"]


def _source(name: str) -> dict:
    return {k: v for k, v in DATASETS[name].items() if k != "path"}


def build_all(which: set) -> dict:
    out = {}
    if "hotpotqa" in which:
        rows = suites.load_hotpot(verified("hotpotqa"))
        out["hotpotqa"] = (suites.build_hotpot(rows, HOTPOT_N, SEED), _source("hotpotqa"),
                           {"seed": SEED, "n": HOTPOT_N, "tokens": [suites.QA_MIN_TOKENS, suites.QA_MAX_TOKENS]})
    if "musique" in which:
        rows = suites.load_musique(verified("musique"))
        out["musique"] = (suites.build_musique(rows, MUSIQUE_PER_HOPS, SEED), _source("musique"),
                          {"seed": SEED, "per_hop_count": MUSIQUE_PER_HOPS, "tokens": [suites.QA_MIN_TOKENS, suites.QA_MAX_TOKENS]})
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="hotpotqa,musique,haystack")
    ap.add_argument("--check", action="store_true", help="compare with manifests, write nothing")
    ap.add_argument("--limit", type=int, default=0, help="with --check haystack: only the first N cases")
    args = ap.parse_args(argv)
    which = set(args.suites.split(","))
    built = build_all(which)
    if "haystack" in which:
        only = None
        if args.limit:
            with open(os.path.join(suites.MANIFEST_DIR, "haystack_gap.json"), encoding="utf-8") as f:
                only = {c["id"] for c in json.load(f)["cases"][: args.limit]}
        for variant, names in haystack.SUITE_NAMES.items():
            gap, ctrl = haystack.build(SEED, only, variant)
            b = {"seed": SEED, "tokens": [haystack.MIN_TOKENS, haystack.MAX_TOKENS], "min_gap_lines": haystack.MIN_GAP,
                 "variant": variant, "hop_shaped_filler_share": haystack.P_HOP[variant]}
            src = {"generator": "trimbench/haystack.py", "templates": len(haystack.TEMPLATES)}
            built[names["gap"]] = (gap, src, b)
            built[names["ctrl"]] = (ctrl, src, b)
    bad = 0
    for name, (cases, source, build) in built.items():
        if args.check:
            with open(os.path.join(suites.MANIFEST_DIR, f"{name}.json"), encoding="utf-8") as f:
                want = {c["id"]: c for c in json.load(f)["cases"]}
            got = suites.manifest(name, cases, source, build)["cases"]
            for c in got:
                if want.get(c["id"]) != c:
                    bad += 1
                    print(f"{name} {c['id']}: differs from manifest")
            print(f"{name}: checked {len(got)} cases")
        else:
            suites.write_suite(name, cases, source, build)
            toks = [c["meta"]["tokens"] for c in cases]
            print(f"{name}: {len(cases)} cases, tokens {min(toks)}-{max(toks)}, mean {sum(toks) / len(toks):.0f}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
