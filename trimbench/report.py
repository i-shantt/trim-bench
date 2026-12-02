"""Generate results/REPORT.md, results/summary.json and results/curve_*.svg
from the cached per-case metrics (results/raw/cases) and latency runs
(results/raw/latency.jsonl). Stdlib only; deterministic."""

from __future__ import annotations

import json
import os
import random
import statistics

from . import stats, svg

RESULTS = "results"
CASE_DIR = os.path.join(RESULTS, "raw", "cases")
LATENCY = os.path.join(RESULTS, "raw", "latency.jsonl")
SUITES = ("hotpotqa", "musique", "haystack_gap", "haystack_control", "haystack_dense_gap", "haystack_dense_control")
SUITE_TITLE = {
    "hotpotqa": "HotpotQA, long (sentence per line)",
    "musique": "MuSiQue, long (paragraph per line)",
    "haystack_gap": "Haystack, lexical gap",
    "haystack_control": "Haystack, control",
    "haystack_dense_gap": "Haystack, dense distractors, lexical gap",
    "haystack_dense_control": "Haystack, dense distractors, control",
}
GAP_CONTROL = {"main": ("haystack_gap", "haystack_control"), "dense": ("haystack_dense_gap", "haystack_dense_control")}
T1 = ("conservative", "balanced", "aggressive")
T2 = ("conservative", "balanced", "aggressive", "max", "smart_max")
TRIM = [f"trim1/{p}" for p in T1] + [f"trim2/{p}" for p in T2]
PAIRS = [("conservative", "conservative"), ("balanced", "balanced"), ("aggressive", "aggressive"), ("aggressive", "max")]
FRACTIONS = ("0.02", "0.05", "0.1", "0.2", "0.3", "0.5")
COMMITS = {"trim1": "8c1ea7c", "trim2": "d5f6dd1"}


def load(suite: str) -> list[dict]:
    with open(os.path.join(CASE_DIR, f"{suite}.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def passed(m: dict) -> bool:
    return "0" not in m["k"]


def cut(r: dict, m: dict) -> float:
    return 1 - m["t"] / r["tokens"]


def r4(x):
    return None if x is None else round(x, 4)


def est(items, seed):
    v = stats.ratio(items)
    ci = stats.boot_ci(items, seed)
    return {"value": r4(v), "ci95": None if ci is None else [r4(ci[0]), r4(ci[1])], "n": len(items)}


def pct(e, signed=False, ci=True):
    if e is None or e["value"] is None:
        return "n/a"
    f = "{:+.1f}" if signed else "{:.1f}"
    s = f.format(100 * e["value"])
    if ci and e.get("ci95"):
        s += " [" + f.format(100 * e["ci95"][0]) + ", " + f.format(100 * e["ci95"][1]) + "]"
    return s


# ---------------------------------------------------------------- sections


def describe(suite, rows):
    toks = [r["tokens"] for r in rows]
    ev = [e for r in rows for e in r["evidence"]]
    return {
        "cases": len(rows),
        "clusters": len({r["cluster"] for r in rows}),
        "tokens_min": min(toks),
        "tokens_max": max(toks),
        "tokens_mean": round(sum(toks) / len(toks)),
        "lines_mean": round(sum(r["lines"] for r in rows) / len(rows)),
        "evidence_lines": len(ev),
        "evidence_no_overlap_share": r4(sum(not e["overlap"] for e in ev) / len(ev)),
    }


def main_table(suite, rows):
    out = {}
    for name in TRIM:
        comp = [r for r in rows if not r["m"][name]["u"]]
        res = {
            "fail_closed": len(rows) - len(comp),
            "evidence_kept_all": est([(r["cluster"], passed(r["m"][name]), 1) for r in rows], f"{suite}:{name}:pass"),
            "token_cut_all": est([(r["cluster"], cut(r, r["m"][name]), 1) for r in rows], f"{suite}:{name}:cut"),
            "evidence_kept_compressed": est([(r["cluster"], passed(r["m"][name]), 1) for r in comp], f"{suite}:{name}:passc"),
            "token_cut_compressed": est([(r["cluster"], cut(r, r["m"][name]), 1) for r in comp], f"{suite}:{name}:cutc"),
            "bm25_same_budget_kept": est([(r["cluster"], passed(r["m"]["bm25@" + name]), 1) for r in comp], f"{suite}:{name}:bm25"),
        }
        out[name] = res
    return out


def paired(suite, rows):
    out = {}
    for p1, p2 in PAIRS:
        a, b = f"trim1/{p1}", f"trim2/{p2}"
        both = [r for r in rows if not r["m"][a]["u"] and not r["m"][b]["u"]]
        key = f"{b} vs {a}"
        out[key] = {
            "d_evidence_kept_all": est([(r["cluster"], passed(r["m"][b]) - passed(r["m"][a]), 1) for r in rows], f"{suite}:{key}:dpass"),
            "d_token_cut_all": est([(r["cluster"], cut(r, r["m"][b]) - cut(r, r["m"][a]), 1) for r in rows], f"{suite}:{key}:dcut"),
            "both_compressed": len(both),
            "d_evidence_kept_both": est([(r["cluster"], passed(r["m"][b]) - passed(r["m"][a]), 1) for r in both], f"{suite}:{key}:dpassb"),
            "d_token_cut_both": est([(r["cluster"], cut(r, r["m"][b]) - cut(r, r["m"][a]), 1) for r in both], f"{suite}:{key}:dcutb"),
            "only_trim2_kept": sum(passed(r["m"][b]) and not passed(r["m"][a]) for r in both),
            "only_trim1_kept": sum(passed(r["m"][a]) and not passed(r["m"][b]) for r in both),
            "trim1_kept_both": est([(r["cluster"], passed(r["m"][a]), 1) for r in both], f"{suite}:{key}:ka"),
            "trim2_kept_both": est([(r["cluster"], passed(r["m"][b]), 1) for r in both], f"{suite}:{key}:kb"),
            "trim1_cut_both": r4(sum(cut(r, r["m"][a]) for r in both) / len(both)) if both else None,
            "trim2_cut_both": r4(sum(cut(r, r["m"][b]) for r in both) / len(both)) if both else None,
            "trim1_unchanged": sum(r["m"][a]["u"] for r in rows),
            "trim2_unchanged": sum(r["m"][b]["u"] for r in rows),
            "one_hop_cases_both": sum(1 for r in both if r["evidence"] and max((e["hop"] or 0) for e in r["evidence"]) == 1),
        }
    return out


HEADLINE = [
    ("hotpotqa", "balanced", "balanced", "HotpotQA, 8k-32k tokens"),
    ("musique", "balanced", "balanced", "MuSiQue, 8k-32k tokens"),
    ("musique", "aggressive", "aggressive", "MuSiQue, nearest named points (not matched)"),
    ("haystack_gap", "balanced", "balanced", "Haystack, later hops share no query word"),
    ("haystack_control", "balanced", "balanced", "Haystack control, every hop names the query entity"),
]


def md_headline(summary):
    lines = [
        "| Suite | Point | Compressed by both | trim-1 kept | trim-2 kept | Δ kept | trim-1 cut | trim-2 cut | Δ cut | Unchanged, trim-1 / trim-2 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for suite, p1, p2, title in HEADLINE:
        r = summary["suites"][suite]["paired"][f"trim2/{p2} vs trim1/{p1}"]
        n = summary["suites"][suite]["describe"]["cases"]
        lines.append(
            f"| {title} | `{p1}` | {r['both_compressed']} of {n} | {pct(r['trim1_kept_both'], ci=False)}% | "
            f"{pct(r['trim2_kept_both'], ci=False)}% | {pct(r['d_evidence_kept_both'], True)} | "
            f"{100 * r['trim1_cut_both']:.1f}% | {100 * r['trim2_cut_both']:.1f}% | {pct(r['d_token_cut_both'], True)} | "
            f"{r['trim1_unchanged']} / {r['trim2_unchanged']} |"
        )
    return lines


def equal_budget(suite, rows):
    out = {}
    for f in FRACTIONS:
        row = {}
        for m in ("bm25", "score:trim1", "score:trim2"):
            k = f"{m}/{f}"
            row[m] = {
                "evidence_kept": est([(r["cluster"], passed(r["m"][k]), 1) for r in rows], f"{suite}:{k}:pass"),
                "token_cut": r4(sum(cut(r, r["m"][k]) for r in rows) / len(rows)),
            }
        a, b = f"score:trim1/{f}", f"score:trim2/{f}"
        row["d_trim2_minus_trim1"] = est([(r["cluster"], passed(r["m"][b]) - passed(r["m"][a]), 1) for r in rows], f"{suite}:eq{f}:d")
        out[f] = row
    return out


def by_hop(suite, rows):
    """Evidence-line kept rate by hop position, over cases the method
    compressed, and the share of compressed multi-hop cases that kept hop 1
    but dropped a later hop."""
    hops = sorted({e["hop"] for r in rows for e in r["evidence"] if e["hop"] is not None})
    if not hops:
        return None
    out = {}
    for name in TRIM:
        comp = [r for r in rows if not r["m"][name]["u"]]
        res = {}
        for h in hops:
            items = []
            for r in comp:
                ks = [k == "1" for k, e in zip(r["m"][name]["k"], r["evidence"]) if e["hop"] == h]
                if ks:
                    items.append((r["cluster"], sum(ks), len(ks)))
            res[f"hop{h}"] = est(items, f"{suite}:{name}:hop{h}")
        multi = [r for r in comp if any(e["hop"] and e["hop"] > 1 for e in r["evidence"])]
        items = []
        for r in multi:
            first = all(k == "1" for k, e in zip(r["m"][name]["k"], r["evidence"]) if e["hop"] == 1)
            later = all(k == "1" for k, e in zip(r["m"][name]["k"], r["evidence"]) if e["hop"] > 1)
            items.append((r["cluster"], first and not later, 1))
        res["first_kept_later_dropped"] = est(items, f"{suite}:{name}:fkld")
        out[name] = res
    return out


def hop_paired(suite, rows):
    """Per hop, on cases both versions compressed at the same point name:
    each version's evidence-line kept rate and the paired difference."""
    hops = sorted({e["hop"] for r in rows for e in r["evidence"] if e["hop"] is not None})
    if not hops:
        return None
    out = {}
    for p in T1:
        a, b = f"trim1/{p}", f"trim2/{p}"
        both = [r for r in rows if not r["m"][a]["u"] and not r["m"][b]["u"]]
        res = {"cases": len(both)}
        for h in hops:
            ia, ib, idiff = [], [], []
            for r in both:
                ka = [k == "1" for k, e in zip(r["m"][a]["k"], r["evidence"]) if e["hop"] == h]
                kb = [k == "1" for k, e in zip(r["m"][b]["k"], r["evidence"]) if e["hop"] == h]
                if ka:
                    ia.append((r["cluster"], sum(ka), len(ka)))
                    ib.append((r["cluster"], sum(kb), len(kb)))
                    idiff.append((r["cluster"], sum(kb) - sum(ka), len(ka)))
            res[f"hop{h}"] = {"trim1": est(ia, f"{suite}:hp:{p}:{h}:a"), "trim2": est(ib, f"{suite}:hp:{p}:{h}:b"),
                              "d": est(idiff, f"{suite}:hp:{p}:{h}:d")}
        out[p] = res
    return out


def md_hop_paired(res):
    hops = [k for k in next(iter(res.values())) if k.startswith("hop")]
    lines = ["| Point | Cases | " + " | ".join(f"Hop {h[3:]}: trim-1 / trim-2 / Δ" for h in hops) + " |",
             "|---|---:|" + "---:|" * len(hops)]
    for p, r in res.items():
        cells = [f"{pct(r[h]['trim1'], ci=False)} / {pct(r[h]['trim2'], ci=False)} / {pct(r[h]['d'], True)}" for h in hops]
        lines.append(f"| {p} | {r['cases']} | " + " | ".join(cells) + " |")
    return lines


TOP = 0.05


def rank_by_hop(suite, rows):
    """Where each evidence line ranks among the case's lines, by scorer and
    hop: median rank (share of lines scoring higher) and the share of hop
    lines in the top 5% of lines."""
    hops = sorted({e["hop"] for r in rows for e in r["evidence"] if e["hop"] is not None})
    if not hops or "rank" not in rows[0]:
        return None
    out = {}
    for scorer in ("bm25", "trim1", "trim2"):
        res = {}
        for h in hops:
            vals, items = [], []
            for r in rows:
                rk = [x for x, e in zip(r["rank"][scorer], r["evidence"]) if e["hop"] == h]
                if rk:
                    vals += rk
                    items.append((r["cluster"], sum(x < TOP for x in rk), len(rk)))
            res[f"hop{h}"] = {"median_rank": r4(statistics.median(vals)),
                              "top5": est(items, f"{suite}:rank:{scorer}:hop{h}")}
        out[scorer] = res
    fmts = sorted({r["meta"].get("format") for r in rows if r["meta"].get("format")})
    if fmts:
        out["median_rank_by_format"] = {
            scorer: {fmt: {f"hop{h}": r4(statistics.median(
                [x for r in rows if r["meta"]["format"] == fmt for x, e in zip(r["rank"][scorer], r["evidence"]) if e["hop"] == h]))
                for h in hops} for fmt in fmts}
            for scorer in ("bm25", "trim1", "trim2")}
    return out


def by_overlap(suite, rows):
    out = {}
    for name in TRIM:
        comp = [r for r in rows if not r["m"][name]["u"]]
        res = {}
        for flag, label in ((True, "overlap"), (False, "no_overlap")):
            items = []
            for r in comp:
                ks = [k == "1" for k, e in zip(r["m"][name]["k"], r["evidence"]) if e["overlap"] == flag]
                if ks:
                    items.append((r["cluster"], sum(ks), len(ks)))
            res[label] = est(items, f"{suite}:{name}:{label}")
        out[name] = res
    return out


def gap_vs_control(gap, ctrl, tag):
    """Paired by case: the two variants differ only in the hop 2 and 3 lines,
    so 1-hop cases are dropped."""
    c_by = {r["id"]: r for r in ctrl}
    multi = [r for r in gap if max(e["hop"] for e in r["evidence"]) > 1]
    out = {}
    for name in TRIM:
        both = [r for r in multi if not r["m"][name]["u"] and not c_by[r["id"]]["m"][name]["u"]]
        out[name] = {
            "control_kept": est([(r["cluster"], passed(c_by[r["id"]]["m"][name]), 1) for r in multi], f"gc:{tag}:{name}:c"),
            "gap_kept": est([(r["cluster"], passed(r["m"][name]), 1) for r in multi], f"gc:{tag}:{name}:g"),
            "d_gap_minus_control": est([(r["cluster"], passed(r["m"][name]) - passed(c_by[r["id"]]["m"][name]), 1) for r in multi], f"gc:{tag}:{name}:d"),
            "both_compressed": len(both),
            "d_gap_minus_control_both": est([(r["cluster"], passed(r["m"][name]) - passed(c_by[r["id"]]["m"][name]), 1) for r in both], f"gc:{tag}:{name}:db"),
        }
    # Common case set: cases that both versions compressed in both variants,
    # so the two versions are compared on the same cases and ceilings.
    for p in T1:
        a, b = f"trim1/{p}", f"trim2/{p}"
        four = [r for r in multi if not any(x["m"][n]["u"] for x in (r, c_by[r["id"]]) for n in (a, b))]
        res = {"cases": len(four)}
        for v, n in (("trim1", a), ("trim2", b)):
            res[v] = {
                "control_kept": est([(r["cluster"], passed(c_by[r["id"]]["m"][n]), 1) for r in four], f"gc:{tag}:common:{p}:{v}:c"),
                "gap_kept": est([(r["cluster"], passed(r["m"][n]), 1) for r in four], f"gc:{tag}:common:{p}:{v}:g"),
                "d": est([(r["cluster"], passed(r["m"][n]) - passed(c_by[r["id"]]["m"][n]), 1) for r in four], f"gc:{tag}:common:{p}:{v}:d"),
            }
        out[f"common/{p}"] = res
    return out


def md_gc_common(res):
    lines = ["| Point | Common cases | trim-1 control → gap | trim-1 Δ | trim-2 control → gap | trim-2 Δ |", "|---|---:|---:|---:|---:|---:|"]
    for k, r in res.items():
        if not k.startswith("common/"):
            continue
        a, b = r["trim1"], r["trim2"]
        lines.append(f"| {k.split('/')[1]} | {r['cases']} | {pct(a['control_kept'], ci=False)}% → {pct(a['gap_kept'], ci=False)}% | "
                     f"{pct(a['d'], True)} | {pct(b['control_kept'], ci=False)}% → {pct(b['gap_kept'], ci=False)}% | {pct(b['d'], True)} |")
    return lines


def log_levels(rows):
    """Share of log lines kept per level, over log cases each method compressed."""
    logs = [r for r in rows if "log" in r]
    if not logs:
        return None
    out = {}
    for name in TRIM:
        comp = [r for r in logs if not r["m"][name]["u"]]
        res = {"cases": len(comp), "of": len(logs)}
        for lv in ("ERROR", "WARN", "INFO", "DEBUG"):
            tot = sum(r["log"]["levels"][lv]["lines"] for r in comp)
            kept = sum(r["log"]["levels"][lv]["kept"][name] for r in comp)
            res[lv] = r4(kept / tot) if tot else None
        out[name] = res
    warn = sum(r["log"]["warn_lines"] for r in logs)
    out["warn_rare_template_share"] = r4(sum(r["log"]["warn_rare_template"] for r in logs) / warn) if warn else None
    return out


def md_levels(res):
    lines = ["| Method | Log cases compressed | ERROR kept | WARN kept | INFO kept | DEBUG kept |", "|---|---:|---:|---:|---:|---:|"]
    for name in TRIM:
        r = res[name]
        cells = [("n/a" if r[lv] is None else f"{100 * r[lv]:.1f}%") for lv in ("ERROR", "WARN", "INFO", "DEBUG")]
        lines.append(f"| {name} | {r['cases']} of {r['of']} | " + " | ".join(cells) + " |")
    lines += ["", f"WARN lines whose trim-2 `template()` (Python port in metrics.py) occurs at most twice in their case: "
              f"{100 * res['warn_rare_template_share']:.1f}%. trim-2's semantic adjustment raises such rare WARN lines to a score floor "
              "in log-shaped contexts. Entity names are words, which `template()` keeps, so most synthetic WARN lines count as rare."]
    return lines


def misses(rows, a="trim1/balanced", b="trim2/balanced"):
    """Cases both compressed where trim-1 kept every evidence line and trim-2
    did not: count by format and by which hops trim-2 dropped."""
    sel = [r for r in rows if not r["m"][a]["u"] and not r["m"][b]["u"] and passed(r["m"][a]) and not passed(r["m"][b])]
    by_fmt, by_hop = {}, {}
    for r in sel:
        f = r["meta"].get("format", "")
        by_fmt[f] = by_fmt.get(f, 0) + 1
        for k, e in zip(r["m"][b]["k"], r["evidence"]):
            if k == "0":
                key = f"{f}/hop{e['hop']}"
                by_hop[key] = by_hop.get(key, 0) + 1
    return {"cases": len(sel), "by_format": dict(sorted(by_fmt.items())), "dropped_lines_by_format_hop": dict(sorted(by_hop.items()))}


DECOY_BINS = ((0, 4), (5, 8), (9, 12))


def by_decoys(suite, rows):
    """Evidence kept (all cases) by the number of filler lines naming E0."""
    if "decoys" not in rows[0]["meta"]:
        return None
    out = {}
    for name in TRIM:
        res = {}
        for lo, hi in DECOY_BINS:
            sel = [r for r in rows if lo <= r["meta"]["decoys"] <= hi]
            res[f"{lo}-{hi}"] = est([(r["cluster"], passed(r["m"][name]), 1) for r in sel], f"{suite}:decoys:{name}:{lo}")
        out[name] = res
    return out


def md_decoys(res):
    bins = [f"{lo}-{hi}" for lo, hi in DECOY_BINS]
    lines = ["| Method | " + " | ".join(f"{b} decoys" for b in bins) + " |", "|---|" + "---:|" * len(bins)]
    for name, r in res.items():
        lines.append(f"| {name} | " + " | ".join(f"{pct(r[b], ci=False)}% (n={r[b]['n']})" for b in bins) + " |")
    return lines


def by_format(rows):
    fmts = sorted({r["meta"].get("format") for r in rows if r["meta"].get("format")})
    out = {}
    for name in TRIM:
        res = {}
        for fmt in fmts:
            rs = [r for r in rows if r["meta"]["format"] == fmt]
            comp = [r for r in rs if not r["m"][name]["u"]]
            res[fmt] = {
                "cases": len(rs),
                "fail_closed": len(rs) - len(comp),
                "evidence_kept_all": r4(sum(passed(r["m"][name]) for r in rs) / len(rs)),
                "evidence_kept_compressed": r4(sum(passed(r["m"][name]) for r in comp) / len(comp)) if comp else None,
                "token_cut_all": r4(sum(cut(r, r["m"][name]) for r in rs) / len(rs)),
            }
        out[name] = res
    return out


def fail_reasons(rows):
    out = {}
    for name in TRIM:
        c = {}
        for r in rows:
            m = r["m"][name]
            if m["u"]:
                c[m["r"]] = c.get(m["r"], 0) + 1
        out[name] = dict(sorted(c.items()))
    return out


def latency():
    if not os.path.exists(LATENCY):
        return None
    with open(LATENCY, encoding="utf-8") as f:
        lines = [json.loads(line) for line in f]
    meta, rows = lines[0]["meta"], lines[1:]
    out = {"meta": meta, "by_suite": {}, "by_size": {}}
    for suite in SUITES:
        for name in TRIM:
            v, p = name.split("/")
            ms = sorted(r["ns"] / 1e6 for r in rows if r["suite"] == suite and r["version"] == v and r["point"] == p)
            if ms:
                out["by_suite"].setdefault(suite, {})[name] = {
                    "cases": len(ms), "p50_ms": round(statistics.median(ms), 1),
                    "p90_ms": round(ms[int(0.9 * (len(ms) - 1))], 1),
                }
    bins = [(0, 15000), (15000, 30000), (30000, 60000)]
    for name in ("trim1/balanced", "trim2/balanced"):
        v, p = name.split("/")
        for lo, hi in bins:
            sel = [r for r in rows if r["version"] == v and r["point"] == p and lo <= r["tokens"] < hi]
            if sel:
                ms = [r["ns"] / 1e6 for r in sel]
                out["by_size"].setdefault(name, {})[f"{lo // 1000}k-{hi // 1000}k"] = {
                    "cases": len(sel), "mean_tokens": round(sum(r["tokens"] for r in sel) / len(sel)),
                    "p50_ms": round(statistics.median(ms), 1),
                }
    return out


# ---------------------------------------------------------------- markdown


def md_main(suite, res):
    lines = [
        "| Method | Fail-closed | Evidence kept, all cases | Token cut, all cases | Evidence kept, compressed cases | Token cut, compressed | BM25 at same budget |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in res.items():
        lines.append(
            f"| {name} | {r['fail_closed']} | {pct(r['evidence_kept_all'])} | {pct(r['token_cut_all'])} | "
            f"{pct(r['evidence_kept_compressed'])} (n={r['evidence_kept_compressed']['n']}) | {pct(r['token_cut_compressed'], ci=False)} | "
            f"{pct(r['bm25_same_budget_kept'])} |"
        )
    return lines


def md_paired(res):
    lines = [
        "| Comparison | Δ evidence kept, all cases | Δ token cut, all cases | Both compressed | Δ evidence kept, both compressed | Only trim-2 kept / only trim-1 kept |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, r in res.items():
        lines.append(
            f"| {key} | {pct(r['d_evidence_kept_all'], True)} | {pct(r['d_token_cut_all'], True)} | {r['both_compressed']} | "
            f"{pct(r['d_evidence_kept_both'], True)} | {r['only_trim2_kept']} / {r['only_trim1_kept']} |"
        )
    return lines


def md_equal(res):
    lines = [
        "| Budget (share of line tokens) | BM25 | trim-1 scores | trim-2 scores | Δ trim-2 − trim-1 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for f, r in res.items():
        lines.append(
            f"| {f} | {pct(r['bm25']['evidence_kept'], ci=False)} | {pct(r['score:trim1']['evidence_kept'], ci=False)} | "
            f"{pct(r['score:trim2']['evidence_kept'], ci=False)} | {pct(r['d_trim2_minus_trim1'], True)} |"
        )
    return lines


def md_hop(res):
    hops = [k for k in next(iter(res.values())) if k.startswith("hop")]
    head = "| Method | " + " | ".join(f"Hop {h[3:]} lines kept" for h in hops) + " | Hop 1 kept, later hop dropped |"
    lines = [head, "|---|" + "---:|" * (len(hops) + 1)]
    for name, r in res.items():
        cells = [pct(r[h]) for h in hops]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {pct(r['first_kept_later_dropped'])} |")
    return lines


def md_rank(res):
    by_fmt = res.get("median_rank_by_format")
    res = {k: v for k, v in res.items() if k != "median_rank_by_format"}
    hops = list(next(iter(res.values())).keys())
    lines = ["| Scorer | " + " | ".join(f"Hop {h[3:]}: in top 5% / median rank" for h in hops) + " |",
             "|---|" + "---:|" * len(hops)]
    names = {"bm25": "BM25", "trim1": "trim-1 `Score`", "trim2": "trim-2 `Score`"}
    for scorer, r in res.items():
        cells = [f"{pct(r[h]['top5'])} / {100 * r[h]['median_rank']:.1f}%" for h in hops]
        lines.append(f"| {names[scorer]} | " + " | ".join(cells) + " |")
    if by_fmt:
        fmts = list(by_fmt["bm25"].keys())
        lines += ["", "Median rank by carrier format (lower is better):", "",
                  "| Scorer | " + " | ".join(f"{f} hop {h[3:]}" for f in fmts for h in hops) + " |",
                  "|---|" + "---:|" * (len(fmts) * len(hops))]
        for scorer, r in by_fmt.items():
            lines.append(f"| {names[scorer]} | " + " | ".join(f"{100 * r[f][h]:.1f}%" for f in fmts for h in hops) + " |")
    return lines


def md_overlap(res):
    lines = ["| Method | Lines sharing a query word | Lines sharing no query word |", "|---|---:|---:|"]
    for name, r in res.items():
        lines.append(f"| {name} | {pct(r['overlap'])} (n={r['overlap']['n']}) | {pct(r['no_overlap'])} (n={r['no_overlap']['n']}) |")
    return lines


def md_gc(res):
    lines = [
        "| Method | Control: all hops kept | Gap: all hops kept | Δ gap − control | Compressed in both | Δ, compressed in both |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in res.items():
        if name.startswith("common/"):
            continue
        lines.append(
            f"| {name} | {pct(r['control_kept'])} | {pct(r['gap_kept'])} | {pct(r['d_gap_minus_control'], True)} | "
            f"{r['both_compressed']} | {pct(r['d_gap_minus_control_both'], True)} |"
        )
    return lines


def md_format(res):
    fmts = list(next(iter(res.values())).keys())
    lines = ["| Method | " + " | ".join(fmts) + " |", "|---|" + "---|" * len(fmts)]
    for name, r in res.items():
        cells = []
        for f in fmts:
            x = r[f]
            cells.append(f"{100 * x['evidence_kept_all']:.0f}% kept, {100 * x['token_cut_all']:.0f}% cut, {x['fail_closed']} unchanged")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def md_fail(all_reasons):
    lines = ["| Suite | Method | Unchanged | Reasons |", "|---|---|---:|---|"]
    for suite, res in all_reasons.items():
        for name, c in res.items():
            if c:
                reasons = "; ".join(f"{k} ({v})" for k, v in c.items())
                lines.append(f"| {suite} | {name} | {sum(c.values())} | {reasons} |")
    return lines


def md_latency(lat):
    if lat is None:
        return ["Latency was not measured."]
    m = lat["meta"]
    lines = [
        f"Machine: {m['cpu']} ({m['system']} {m['machine']}). One call at a time, one warm-up call, median of "
        f"{m['repeats']} timed calls per case; {m['cases_per_suite']} cases per suite. Wall time of `trim.Compress` in process; "
        "Go process start-up is not included.",
        "",
        "| Suite | " + " | ".join(TRIM) + " |",
        "|---|" + "---:|" * len(TRIM),
    ]
    for suite, res in lat["by_suite"].items():
        lines.append(f"| {suite} | " + " | ".join(f"{res[n]['p50_ms']} / {res[n]['p90_ms']}" for n in TRIM) + " |")
    lines += ["", "Cells are p50 / p90 milliseconds per call.", "", "| Input size | Cases | Mean tokens | trim-1 balanced p50 ms | trim-2 balanced p50 ms |", "|---|---:|---:|---:|---:|"]
    a, b = lat["by_size"].get("trim1/balanced", {}), lat["by_size"].get("trim2/balanced", {})
    for k in a:
        lines.append(f"| {k} | {a[k]['cases']} | {a[k]['mean_tokens']} | {a[k]['p50_ms']} | {b[k]['p50_ms']} |")
    return lines


def curve_svg(suite, res_main, res_eq):
    series = []
    pts1 = [(res_main[f"trim1/{p}"]["token_cut_all"]["value"], res_main[f"trim1/{p}"]["evidence_kept_all"]["value"], p) for p in T1]
    pts2 = [(res_main[f"trim2/{p}"]["token_cut_all"]["value"], res_main[f"trim2/{p}"]["evidence_kept_all"]["value"], p) for p in T2 if p != "smart_max"]
    series.append({"label": "trim-1 Compress (named points)", "points": pts1, "color": "#c2410c", "marker": True, "dash": False})
    series.append({"label": "trim-2 Compress (named points)", "points": pts2, "color": "#1d4ed8", "marker": True, "dash": False})
    for m, color, label in (("bm25", "#6b7280", "BM25 lines, fixed budgets"),
                            ("score:trim1", "#c2410c", "trim-1 scores, fixed budgets"),
                            ("score:trim2", "#1d4ed8", "trim-2 scores, fixed budgets")):
        pts = [(res_eq[f][m]["token_cut"], res_eq[f][m]["evidence_kept"]["value"], "") for f in FRACTIONS]
        series.append({"label": label, "points": pts, "color": color, "marker": False, "dash": True})
    return svg.line_chart(SUITE_TITLE[suite], "token cut (cl100k_base, mean over cases)", "cases with all evidence kept", series)


README = "README.md"
START, END = "<!-- headline:start (generated by trimbench.report) -->", "<!-- headline:end -->"


CURVE = ("balanced@0.6", "balanced@0.8", "balanced", "balanced@1.25", "balanced@1.6")


def _interp(xs, ys, x):
    pts = sorted(zip(xs, ys))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return None


def matched_cut(suite, rows, t1="trim1/aggressive"):
    """trim-2's evidence kept at trim-1's exact mean cut: interpolate the
    trim-2 `balanced` Lambda curve (CURVE) at trim-1's cut, on the cases every
    run compressed. Cluster bootstrap for the difference."""
    names = [t1] + [f"trim2/{p}" for p in CURVE]
    if any(n not in rows[0]["m"] for n in names):
        return None
    common = [r for r in rows if all(not r["m"][n]["u"] for n in names)]

    def stat(sample):
        c1 = sum(cut(r, r["m"][t1]) for r in sample) / len(sample)
        k1 = sum(passed(r["m"][t1]) for r in sample) / len(sample)
        xs = [sum(cut(r, r["m"][f"trim2/{p}"]) for r in sample) / len(sample) for p in CURVE]
        ys = [sum(passed(r["m"][f"trim2/{p}"]) for r in sample) / len(sample) for p in CURVE]
        return c1, k1, xs, ys, _interp(xs, ys, c1)

    c1, k1, xs, ys, k2 = stat(common)
    by: dict = {}
    for r in common:
        by.setdefault(r["cluster"], []).append(r)
    cl = sorted(by)
    rng = random.Random(f"{suite}:matched_cut")
    ds = []
    for _ in range(stats.B):
        st = stat([r for c in rng.choices(cl, k=len(cl)) for r in by[c]])
        if st[4] is not None:
            ds.append(st[4] - st[1])
    ds.sort()
    return {
        "trim1": t1, "cases": len(common), "trim1_cut": r4(c1), "trim1_kept": r4(k1),
        "trim2_curve": {p: {"cut": r4(x), "kept": r4(y)} for p, x, y in zip(CURVE, xs, ys)},
        "trim2_kept_at_trim1_cut": r4(k2),
        "delta": {"value": r4(None if k2 is None else k2 - k1),
                  "ci95": [r4(ds[int(0.025 * len(ds))]), r4(ds[int(0.975 * len(ds)) - 1])] if len(ds) > 20 else None,
                  "n": len(common)},
    }


def selection_vs_ranking(suite, rows):
    """Per trim-2 point, on the cases it compressed: Compress against greedy
    selection by trim-2's raw Score under the same kept-line budget, and, at
    `balanced`, where the evidence lines Compress dropped were already outside
    that budget under the raw Score."""
    out = {}
    for p in T2[:4]:
        name, alt = f"trim2/{p}", f"score@trim2/{p}"
        comp = [r for r in rows if not r["m"][name]["u"] and alt in r["m"]]
        out[p] = {
            "cases": len(comp),
            "compress_kept": est([(r["cluster"], passed(r["m"][name]), 1) for r in comp], f"{suite}:{p}:sel:c"),
            "score_kept": est([(r["cluster"], passed(r["m"][alt]), 1) for r in comp], f"{suite}:{p}:sel:s"),
            "d_score_minus_compress": est([(r["cluster"], passed(r["m"][alt]) - passed(r["m"][name]), 1) for r in comp], f"{suite}:{p}:sel:d"),
            "compress_cut": r4(sum(cut(r, r["m"][name]) for r in comp) / len(comp)) if comp else None,
        }
        dropped = outside = 0
        by_hop_outside: dict = {}
        for r in comp:
            for e, kc, ks in zip(r["evidence"], r["m"][name]["k"], r["m"][alt]["k"]):
                if kc == "0":
                    dropped += 1
                    if ks == "0":
                        outside += 1
                        h = str(e["hop"])
                        by_hop_outside[h] = by_hop_outside.get(h, 0) + 1
        out[p].update({"dropped_lines": dropped, "dropped_outside_score_budget": outside,
                       "outside_by_hop": dict(sorted(by_hop_outside.items()))})
    return out


def md_matched(mc, sv):
    lines = []
    if mc:
        lines += [f"trim-1 `{mc['trim1'].split('/')[1]}` on the {mc['cases']} cases every run compressed: cut {100 * mc['trim1_cut']:.1f}%, "
                  f"all evidence kept {100 * mc['trim1_kept']:.1f}%. trim-2 `balanced` with Lambda scaled:", "",
                  "| trim-2 run | Cut | All evidence kept |", "|---|---:|---:|"]
        for p, v in mc["trim2_curve"].items():
            lines.append(f"| `{p}` | {100 * v['cut']:.1f}% | {100 * v['kept']:.1f}% |")
        d = mc["delta"]
        lines += ["", f"Interpolated at trim-1's cut, trim-2 keeps all evidence in {100 * mc['trim2_kept_at_trim1_cut']:.1f}% of cases: "
                  f"{pct(d, True)} points against trim-1.", ""]
    lines += ["Selection against ranking: Compress against lines taken greedily by trim-2's raw `Score` under the same "
              "kept-line budget, on the cases each point compressed. The last columns count evidence lines Compress dropped, "
              "and how many of them the raw `Score` already ranked outside that budget.", "",
              "| Point | Cases | Compress cut | Compress kept | Greedy by `Score` kept | Δ (greedy − Compress) | Dropped lines | Outside the budget under `Score` |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p, v in sv.items():
        lines.append(f"| `{p}` | {v['cases']} | {100 * v['compress_cut']:.1f}% | {pct(v['compress_kept'], ci=False)} | {pct(v['score_kept'], ci=False)} | "
                     f"{pct(v['d_score_minus_compress'], True)} | {v['dropped_lines']} | {v['dropped_outside_score_budget']} "
                     f"(by hop: {', '.join(f'{h}: {n}' for h, n in v['outside_by_hop'].items())}) |")
    return lines


def update_readme(head):
    """Replace the generated headline block in README.md, if present."""
    if not os.path.exists(README):
        return
    with open(README, encoding="utf-8") as f:
        text_ = f.read()
    if START not in text_ or END not in text_:
        return
    a, b = text_.index(START) + len(START), text_.index(END)
    text_ = text_[:a] + "\n" + "\n".join(head) + "\n" + text_[b:]
    with open(README, "w", encoding="utf-8") as f:
        f.write(text_)


def main() -> None:
    data = {s: load(s) for s in SUITES}
    summary: dict = {"commits": COMMITS, "suites": {}}
    md = [
        "# trim-1 vs trim-2: results",
        "",
        "Generated by `python -m trimbench.report` from `results/raw/`. Do not edit by hand.",
        "",
        f"trim-1 at commit `{COMMITS['trim1']}`, trim-2 at commit `{COMMITS['trim2']}` (github.com/caveman-ai/trim-1). "
        "Token counts are cl100k_base (tiktoken). A case passes when every labelled evidence line is in the output. "
        "A case returned unchanged (fail-closed) keeps all its evidence and cuts 0%; it is counted that way in the "
        "\"all cases\" columns and left out of the \"compressed cases\" columns. Brackets are 95% cluster bootstrap intervals "
        f"({stats.B} resamples; clusters are questions for the QA suites and chain templates for the haystack suites).",
        "",
        "## Suites",
        "",
        "| Suite | Cases | Clusters | Tokens (min-max, mean) | Mean lines | Evidence lines | Evidence lines sharing no query word |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    reasons = {}
    for suite, rows in data.items():
        d = describe(suite, rows)
        summary["suites"][suite] = {"describe": d}
        md.append(f"| {suite} | {d['cases']} | {d['clusters']} | {d['tokens_min']}-{d['tokens_max']}, {d['tokens_mean']} | "
                  f"{d['lines_mean']} | {d['evidence_lines']} | {100 * d['evidence_no_overlap_share']:.1f}% |")
    for suite, rows in data.items():
        s = summary["suites"][suite]
        s["main"] = main_table(suite, rows)
        s["paired"] = paired(suite, rows)
        s["equal_budget"] = equal_budget(suite, rows)
        s["by_overlap"] = by_overlap(suite, rows)
        hop = by_hop(suite, rows)
        if hop:
            s["by_hop"] = hop
        if suite.startswith("haystack"):
            s["by_format"] = by_format(rows)
        reasons[suite] = fail_reasons(rows)
        s["fail_closed_reasons"] = reasons[suite]
        md += ["", f"## {SUITE_TITLE[suite]} (`{suite}`)", "", "### Operating points", ""] + md_main(suite, s["main"])
        md += ["", "### Paired: trim-2 minus trim-1 on the same cases", ""] + md_paired(s["paired"])
        md += ["", "### Equal budget: lines ranked by each model's scores", "",
               "Lines ranked by `trim.Score` (the model alone, without Compress's selection rules) or by BM25 and taken "
               "greedily up to the same token budget. Evidence kept, all cases.", ""] + md_equal(s["equal_budget"])
        if hop:
            md += ["", "### By hop", "", "Share of evidence lines kept, by hop position, over cases the method compressed. "
                   "Last column: share of compressed multi-hop cases that kept every hop-1 line but lost a later one.", ""] + md_hop(hop)
        hp = hop_paired(suite, rows)
        if hp:
            s["hop_paired"] = hp
            md += ["", "### By hop, paired", "",
                   "Evidence lines kept by hop, on cases both versions compressed at the same point name. "
                   "Δ is trim-2 minus trim-1 in points.", ""] + md_hop_paired(hp)
        rk = rank_by_hop(suite, rows)
        if rk:
            s["rank_by_hop"] = rk
            md += ["", "### Where evidence lines rank, by hop", "",
                   "Rank of each evidence line among all lines of its case under each scorer, over all cases. "
                   "Median rank is the line's mid-rank as a share of the case's lines (0% is the top line; ties are split, "
                   "so a line tied with most of the context sits near 50%).", ""] + md_rank(rk)
        if suite == "musique":
            mc = matched_cut(suite, rows)
            sv = selection_vs_ranking(suite, rows)
            s["matched_cut_vs_trim1_aggressive"] = mc
            s["selection_vs_ranking"] = sv
            md += ["", "### Matched cut, and selection against ranking", ""] + md_matched(mc, sv)
        md += ["", "### By lexical overlap with the query", "", "Evidence lines kept, over cases the method compressed.", ""] + md_overlap(s["by_overlap"])
        if suite.startswith("haystack"):
            md += ["", "### By carrier format", ""] + md_format(s["by_format"])
            lv = log_levels(rows)
            s["log_levels"] = lv
            md += ["", "### Log lines kept by level", "", "Over the log cases each method compressed (all lines, not only evidence).", ""] + md_levels(lv)
            dc = by_decoys(suite, rows)
            s["by_decoys"] = dc
            md += ["", "### By number of decoys", "", "All-hops-kept rate (all cases) by the number of filler lines that name the query's entity E0.", ""] + md_decoys(dc)
            s["misses_trim2_vs_trim1_balanced"] = misses(rows)
            mm = s["misses_trim2_vs_trim1_balanced"]
            md += ["", f"Cases both compressed at `balanced` where trim-1 kept every hop and trim-2 did not: {mm['cases']}. "
                   f"By format: {', '.join(f'{k} {v}' for k, v in mm['by_format'].items()) or 'none'}. "
                   f"Dropped hop lines by format and hop: {', '.join(f'{k} {v}' for k, v in mm['dropped_lines_by_format_hop'].items()) or 'none'}."]
        with open(os.path.join(RESULTS, f"curve_{suite}.svg"), "w", encoding="utf-8") as f:
            f.write(curve_svg(suite, s["main"], s["equal_budget"]))
        md += ["", f"![evidence kept vs token cut](curve_{suite}.svg)"]
    summary["gap_vs_control"] = {}
    for tag, (g, c) in GAP_CONTROL.items():
        gc = gap_vs_control(data[g], data[c], tag)
        summary["gap_vs_control"][tag] = gc
        md += ["", f"## Lexical gap vs control (paired, 2- and 3-hop cases, `{g}` vs `{c}`)", "",
               "Same filler, same positions, same entities; only the hop 2 and hop 3 lines differ. "
               "A negative Δ is the cost of the later hops sharing no word with the query.", ""] + md_gc(gc)
        md += ["", "Same comparison on the common set: cases both versions compressed in both variants. "
               "A version that loses more on the control has less room to drop on the gap.", ""] + md_gc_common(gc)
    md += ["", "## Fail-closed cases", ""] + md_fail(reasons)
    head = md_headline(summary)
    md[md.index("## Suites"):md.index("## Suites")] = [
        "## Headline", "",
        "Same cases for both versions: cases each version compressed at the point named. Kept is the share of those cases "
        "with every evidence line kept; cut is the mean cl100k_base token cut on those cases. Δ is trim-2 minus trim-1 in "
        "points. The last column counts cases each version returned unchanged (of all cases).", ""] + head + [""]
    with open(os.path.join(RESULTS, "headline.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(head) + "\n")
    update_readme(head)
    lat = latency()
    summary["latency"] = lat
    md += ["", "## Latency", ""] + md_latency(lat)
    with open(os.path.join(RESULTS, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(RESULTS, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote results/REPORT.md, results/summary.json, results/headline.md, results/curve_*.svg")


if __name__ == "__main__":
    main()
