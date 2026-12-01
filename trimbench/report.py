"""Generate results/REPORT.md, results/summary.json and results/curve_*.svg
from the cached per-case metrics (results/raw/cases) and latency runs
(results/raw/latency.jsonl). Stdlib only; deterministic."""

from __future__ import annotations

import json
import os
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
        }
    return out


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
    return out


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
        md += ["", "### By lexical overlap with the query", "", "Evidence lines kept, over cases the method compressed.", ""] + md_overlap(s["by_overlap"])
        if suite.startswith("haystack"):
            md += ["", "### By carrier format", ""] + md_format(s["by_format"])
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
    md += ["", "## Fail-closed cases", ""] + md_fail(reasons)
    lat = latency()
    summary["latency"] = lat
    md += ["", "## Latency", ""] + md_latency(lat)
    with open(os.path.join(RESULTS, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(RESULTS, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote results/REPORT.md, results/summary.json, results/curve_*.svg")


if __name__ == "__main__":
    main()
