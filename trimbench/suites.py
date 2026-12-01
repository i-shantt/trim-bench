"""Case format, suite files, manifests, and the padded multi-hop QA builders.

A case is a dict:
  id, suite, cluster, query, context (lines joined by "\\n", no final newline),
  evidence: [{"line": int, "hop": int | None, "overlap": bool}], meta: dict.
"""

from __future__ import annotations

import json
import os
import random

from . import text

SUITE_DIR = os.path.join("cache", "suites")
MANIFEST_DIR = "manifests"

QA_MIN_TOKENS, QA_MAX_TOKENS = 8000, 32000


def suite_path(name: str) -> str:
    return os.path.join(SUITE_DIR, f"{name}.jsonl")


def write_suite(name: str, cases: list[dict], source: dict, build: dict) -> None:
    os.makedirs(SUITE_DIR, exist_ok=True)
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    with open(suite_path(name), "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(os.path.join(MANIFEST_DIR, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(manifest(name, cases, source, build), f, indent=1, ensure_ascii=False)
        f.write("\n")


def manifest(name: str, cases: list[dict], source: dict, build: dict) -> dict:
    return {
        "suite": name,
        "source": source,
        "build": build,
        "cases": [
            {
                "id": c["id"],
                "cluster": c["cluster"],
                "sha256": text.sha256(c["context"]),
                "tokens": c["meta"]["tokens"],
                "lines": c["context"].count("\n") + 1,
                "evidence_lines": [e["line"] for e in c["evidence"]],
            }
            for c in cases
        ],
    }


def read_suite(name: str) -> list[dict]:
    with open(suite_path(name), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def annotate_overlap(query: str, lines: list[str], evidence: list[dict]) -> None:
    for e in evidence:
        e["overlap"] = text.shares_word(query, lines[e["line"]])


def assemble(paragraphs: list[dict], rng: random.Random) -> tuple[list[str], dict]:
    """Shuffle paragraphs and lay them out as a Markdown-like document:
    "## title", then the paragraph's lines, then a blank line.
    Returns the lines and a map (paragraph key, line offset) -> line index."""
    order = list(paragraphs)
    rng.shuffle(order)
    lines: list[str] = []
    where: dict = {}
    for k, p in enumerate(order):
        if k:
            lines.append("")
        lines.append("## " + p["title"])
        for j, ln in enumerate(p["lines"]):
            where[(p["key"], j)] = len(lines)
            lines.append(ln)
    return lines, where


def _block_tokens(p: dict) -> int:
    return text.count_tokens("## " + p["title"] + "\n" + "\n".join(p["lines"]) + "\n\n")


def pad(own: list[dict], pool: list[dict], rng: random.Random, target: int, cache: dict) -> list[dict]:
    """Add paragraphs from pool (skipping titles already present) until the
    estimated document length reaches target tokens."""
    titles = {p["title"] for p in own}
    out = list(own)
    total = 0
    for p in own:
        if p["key"] not in cache:
            cache[p["key"]] = _block_tokens(p)
        total += cache[p["key"]]
    for idx in rng.sample(range(len(pool)), len(pool)):
        if total >= target:
            break
        p = pool[idx]
        if p["title"] in titles:
            continue
        if p["key"] not in cache:
            cache[p["key"]] = _block_tokens(p)
        titles.add(p["title"])
        out.append(p)
        total += cache[p["key"]]
    return out


def _finish(case: dict, lines: list[str]) -> dict:
    case["context"] = "\n".join(lines)
    annotate_overlap(case["query"], lines, case["evidence"])
    case["meta"]["tokens"] = text.count_tokens(case["context"])
    return case


# ---------------------------------------------------------------- HotpotQA


def load_hotpot(path: str) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def hotpot_valid(row: dict) -> bool:
    ctx = dict(zip(row["context"]["title"], row["context"]["sentences"]))
    for t, s in zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"]):
        if t not in ctx or s >= len(ctx[t]) or not ctx[t][s].strip():
            return False
    return len(set(row["context"]["title"])) == len(row["context"]["title"])


def _hotpot_paragraphs(row: dict) -> list[dict]:
    out = []
    for t, sents in zip(row["context"]["title"], row["context"]["sentences"]):
        kept = [(j, " ".join(s.split())) for j, s in enumerate(sents) if s.strip()]
        out.append({"key": f"{row['id']}/{t}", "title": t, "lines": [s for _, s in kept], "sent_ids": [j for j, _ in kept]})
    return out


def build_hotpot(rows: list[dict], n: int, seed: str) -> list[dict]:
    """Sentence-per-line documents: the question's own 10 paragraphs (2 gold,
    8 distractors) plus paragraphs from other dev questions, shuffled, padded
    to a length drawn uniformly from 8k-32k cl100k tokens."""
    valid = [r for r in rows if hotpot_valid(r)]
    rng = random.Random(f"hotpotqa:{seed}")
    picked = rng.sample(valid, n)
    picked_ids = {r["id"] for r in picked}
    pool, seen = [], set()
    for r in rows:
        if r["id"] in picked_ids:
            continue
        for p in _hotpot_paragraphs(r):
            if p["title"] not in seen:
                seen.add(p["title"])
                pool.append(p)
    cache: dict = {}
    cases = []
    for r in picked:
        crng = random.Random(f"hotpotqa:{seed}:{r['id']}")
        target = crng.randint(QA_MIN_TOKENS, QA_MAX_TOKENS)
        own = _hotpot_paragraphs(r)
        lines, where = assemble(pad(own, pool, crng, target, cache), crng)
        by_title = {p["title"]: p for p in own}
        evidence = []
        for t, s in zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]):
            p = by_title[t]
            evidence.append({"line": where[(p["key"], p["sent_ids"].index(s))], "hop": None})
        evidence.sort(key=lambda e: e["line"])
        case = {
            "id": r["id"],
            "suite": "hotpotqa",
            "cluster": r["id"],
            "query": r["question"],
            "evidence": evidence,
            "meta": {"type": r["type"], "level": r["level"], "answer": r["answer"], "target_tokens": target},
        }
        cases.append(_finish(case, lines))
    return cases


# ---------------------------------------------------------------- MuSiQue


def load_musique(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def hop_depths(decomposition: list[dict]) -> list[int]:
    """Depth of each sub-question in the reasoning graph: 1 when it does not
    use an earlier answer ("#k"), else 1 + the deepest step it uses."""
    import re

    depth: list[int] = []
    for step in decomposition:
        refs = [int(m) - 1 for m in re.findall(r"#(\d+)", step["question"])]
        depth.append(1 + max((depth[r] for r in refs), default=0))
    return depth


def _musique_paragraphs(row: dict) -> list[dict]:
    return [
        {"key": f"{row['id']}/{p['idx']}", "title": p["title"], "lines": [" ".join(p["paragraph_text"].split())], "idx": p["idx"]}
        for p in row["paragraphs"]
    ]


def build_musique(rows: list[dict], per_hops: int, seed: str) -> list[dict]:
    """Paragraph-per-line documents: the question's own ~20 paragraphs plus
    paragraphs from other dev questions, shuffled, padded to 8k-32k tokens.
    Stratified: per_hops questions each with 2, 3 and 4 sub-questions."""
    rng = random.Random(f"musique:{seed}")
    picked = []
    for k in (2, 3, 4):
        group = [r for r in rows if r["id"].startswith(f"{k}hop")]
        picked += rng.sample(group, per_hops)
    picked_ids = {r["id"] for r in picked}
    pool, seen = [], set()
    for r in rows:
        if r["id"] in picked_ids:
            continue
        for p in _musique_paragraphs(r):
            sig = (p["title"], p["lines"][0])
            if sig not in seen:
                seen.add(sig)
                pool.append(p)
    cache: dict = {}
    cases = []
    for r in picked:
        crng = random.Random(f"musique:{seed}:{r['id']}")
        target = crng.randint(QA_MIN_TOKENS, QA_MAX_TOKENS)
        own = _musique_paragraphs(r)
        lines, where = assemble(pad(own, pool, crng, target, cache), crng)
        key_of = {p["idx"]: p["key"] for p in own}
        depths = hop_depths(r["question_decomposition"])
        evidence = []
        for step, d in zip(r["question_decomposition"], depths):
            evidence.append({"line": where[(key_of[step["paragraph_support_idx"]], 0)], "hop": d})
        case = {
            "id": r["id"],
            "suite": "musique",
            "cluster": r["id"],
            "query": r["question"],
            "evidence": evidence,
            "meta": {"type": r["id"].split("__")[0], "answer": r["answer"], "target_tokens": target, "hops": len(depths)},
        }
        cases.append(_finish(case, lines))
    return cases
