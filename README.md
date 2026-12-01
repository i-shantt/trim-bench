# trim-1 vs trim-2 on public multi-hop and haystack suites

Caveman's trim-1 model card names its main loss: it drops later hops that
share no words with the query, and that is the main cause of its haystack
losses (75.0% evidence kept at `balanced`). On 2026-11-30, trim-2 replaced
trim-1 in [caveman-ai/trim-1](https://github.com/caveman-ai/trim-1) (PR #7).
trim-2 adds "2-hop anchor-propagation" features. It has no public model card
or public-suite numbers yet.

**Question:** does trim-2 keep the later hops that trim-1 drops, and at what
token cut and latency?

**Short answer, on these suites:** no measurable recovery. When the
later hops share no word with the query, trim-2 keeps them about as often as
trim-1 does, or less often. What changed most is elsewhere: trim-2 almost
never returns a context unchanged, cuts harder at the same operating-point
name, and its model ranks multi-hop QA evidence a little better than trim-1's
at the same token budget.

Numbers at `balanced` (the default for both). "Kept" is the share of cases
where every labelled evidence line survived. Brackets are 95% cluster
bootstrap intervals. Full tables: [results/REPORT.md](results/REPORT.md).

| Suite (cases) | trim-1 kept / token cut | trim-2 kept / token cut | trim-2 − trim-1, kept |
|---|---|---|---|
| HotpotQA, 8k-32k tokens (300) | 94.0% / 87.0% | 96.3% / 87.8% | +2.3 [−0.3, +5.0] |
| MuSiQue, 8k-32k tokens (300) | 60.0% / 76.9% | 30.3% / 91.2% | −29.7 [−35.3, −24.0] |
| Haystack, later hops share no query word (300) | 72.3% / 40.0% | 46.0% / 66.8% | −26.3 [−48.3, −5.3] |
| Haystack control, every hop shares a query word (300) | 100.0% / 44.9% | 84.3% / 70.4% | −15.7 [−26.0, −7.0] |

These rows count a context returned unchanged as keeping its evidence, with a
0% cut. That flatters trim-1 on the haystack: it returned 117 of 300 gap
contexts unchanged at `balanced` (trim-2: 1). The per-hop and paired
sections below separate the two.

## The entity-chain question

Haystack, lexical gap, cases each version compressed at `balanced`. Share of
evidence lines kept by hop position:

| | Hop 1 | Hop 2 | Hop 3 |
|---|---:|---:|---:|
| trim-1 balanced (183 compressed) | 100.0% | 58.9% | 30.0% |
| trim-2 balanced (299 compressed) | 96.0% | 43.3% | 27.5% |
| trim-1 conservative (138 compressed) | 100.0% | 67.3% | 45.8% |
| trim-2 conservative (294 compressed) | 100.0% | 61.4% | 35.9% |

Both versions keep the first hop (it names the query's entity) and lose
later hops. These rows use different case sets, because trim-1 returned many
contexts unchanged. On the 182 cases both versions compressed at `balanced`,
trim-2 kept all hops in 1.1 points more cases [−19.2, +20.0], with 35 cases
kept only by trim-2 and 33 only by trim-1. By hop on those cases: hop 2
58.9% vs 57.5%, hop 3 30.0% vs 37.1% (trim-1 vs trim-2), all intervals
spanning zero. At `conservative` (132 cases), hop 2 goes from 66.0% to 80.2%
(+14.1 [−6.9, +34.3]): a possible gain that this sample cannot confirm.

The control variant gives a second, paired view. It has identical filler,
positions and entities; only hops 2 and 3 change, so that they also name the
query's entity. On the 2- and 3-hop cases each version compressed in both
variants, moving from control to gap costs trim-1 57.3 points of
all-hops-kept [42.8, 69.2] (143 cases) and trim-2 47.9 points [36.2, 60.0]
(240 cases).

Ranking the lines by each model's raw `trim.Score` shows where the
propagation features might act. Hop-2 lines rank higher under trim-2 than
under trim-1 in code (median rank 7.2% vs 13.4% of lines) and logs (19.3%
vs 32.0%), and lower in JSONL (40.0% vs 34.8%) and prose (27.1% vs 10.9%).
Hop-3 lines, two steps from the query, rank lower under trim-2 in JSONL,
logs and prose, and about the same in code (29.8% vs 29.3%). Over all
formats, 20.4% of hop-2 lines rank in the top 5% of their context under
trim-2, against 16.2% under trim-1.

On MuSiQue, where each sub-question's paragraph is labelled, trim-2 keeps
hop-1 paragraphs at 91.0% and hop-2 paragraphs at 46.4% (`balanced`), against
96.7% and 71.9% for trim-1. Most of that gap comes from how hard trim-2's
named points cut, not from its ranking: at the same token budget, lines
ranked by trim-2's `Score` keep all evidence in 70.0% of MuSiQue cases
against 66.0% for trim-1's (20% budget; difference +4.0 [−1.0, +8.7]), and
82.0% against 75.3% at a 30% budget (+6.7 [+2.3, +11.3]).

## Other findings

- **trim-2 rarely fails closed.** trim-1 returned 117 of 300 haystack-gap
  contexts unchanged at `balanced` (cut below its 10% minimum), 114 of them
  logs and JSONL. trim-2 returned 1. On the QA suites, trim-2 returned 12 of
  600 contexts unchanged because the question contains "how many", which its
  exhaustive-query rule treats as a count-all request. Every fail-closed
  case is listed by reason in the report and kept out of the
  compressed-case columns.
- **trim-2 cuts harder at the same point name.** On MuSiQue, `balanced` cuts
  91.2% of tokens for trim-2 against 76.9% for trim-1, and trim-2's
  `conservative` (88.1%) cuts about as hard as trim-1's `aggressive` (91.4%).
  On HotpotQA the two `balanced` points cut about the same (87.8% vs 87.0%).
- **HotpotQA:** trim-2 is as good or better at every point. At `aggressive`
  it keeps all evidence in 92.0% of cases against 82.0% for trim-1 (+10.0
  [+5.7, +14.3]) while cutting 3.5 points less.
- **Control haystack:** trim-2 drops some hop lines that name the query's
  entity, which trim-1 keeps. On the 190 control cases both versions
  compressed at `balanced`, trim-1 kept every hop in all of them and trim-2
  missed at least one in 16 (−8.4 points [−16.2, −2.6]). In the log cases,
  trim-2 at `balanced` kept about 73% of ERROR and WARN lines and 5-8% of
  INFO and DEBUG lines (trim-1, on the logs it compressed: 95% of ERROR lines
  and 69-73% of the rest), so hop lines logged at INFO were often dropped.
- **By format (gap, `balanced`):** trim-2 keeps all hops in 83% of code
  cases at a 31% cut, where trim-1 keeps 43% at a 79% cut. On JSONL, trim-2
  keeps 20% at a 91% cut, where trim-1 returned 53 of 75 contexts unchanged.
- **BM25 reference:** on HotpotQA, MuSiQue and the gap haystack, BM25 lines
  under the same token budget keep less evidence than either version at
  every operating point. On the control haystack, where every hop names the
  query's entity, BM25 keeps all of them at most budgets.

## Latency

Apple M4 laptop, one call at a time, in-process `trim.Compress`, median of 5
timed calls after a warm-up, 40 cases per suite. p50 per call at `balanced`:

| Input size | Cases | trim-1 | trim-2 |
|---|---:|---:|---:|
| 8k-15k tokens (mean 11.8k) | 46 | 6.9 ms | 26.3 ms |
| 15k-30k tokens (mean 22.0k) | 100 | 11.4 ms | 43.5 ms |
| 30k-50k tokens (mean 39.8k) | 94 | 18.3 ms | 85.0 ms |

trim-2 is about 4 to 5 times slower on these inputs. Latency barely depends
on the operating point for either version. The trim-1 card quotes 22 ms p50 at 20k
tokens and trim-2's README about 250 ms for a 50k-token log on an M5 Max;
the inputs differ from mine.

## Credit and context

Caveman's own numbers for trim-1, from its model card (frozen 2026-10-11
holdout, `balanced`): long multi-hop QA 94.4% evidence kept at 88.9% token
cut; haystack 75.0% at 54.4%; 7.2 ms p50 at 5,000 tokens. The card states the
entity-chain limitation itself. My trim-1 numbers land close to the card's on
the long QA suite (94.0% at 87.0% on HotpotQA), which suggests the padded QA
suite is of similar difficulty for trim-1. My haystack is built differently from
theirs, so its numbers are not comparable to the card's 75.0%. Caveman's own
trim2-bench (in JuliusBrussee/caveman) runs trim-2 `smart_max` on 32
self-built tasks against no compression; it does not compare with trim-1.

trim-2 is new, and its README says the operating points are calibrated per
payload shape. These suites may sit outside what it was tuned for. This is a
measurement, not a bug report: nothing here shows a defect, only how each
version behaves on these inputs.

## What was measured

- **Versions:** trim-1 at `8c1ea7c` (last trim-1 commit), trim-2 at `d5f6dd1`
  (HEAD after PR #7). Both built from source with `go build`; the harness
  calls `trim.Compress` in process and recovers the kept lines from the
  output markers, checking every kept line byte for byte.
- **Operating points:** `conservative`, `balanced`, `aggressive` for both;
  `max` and `smart_max` for trim-2.
- **Metric:** a case passes when every labelled evidence line is in the
  output, as on the trim-1 card. Token cut is 1 − output tokens / input
  tokens with cl100k_base (tiktoken 0.13.0), markers included, averaged over
  cases.
- **Paired comparisons:** same cases for both versions, cluster bootstrap
  (2,000 resamples). Clusters are questions for the QA suites and the 20
  chain templates for the haystack, so haystack intervals are wide.
- **Reference points:** BM25 over lines, taking the highest-scoring lines up
  to the same kept-line token budget as each trim run, or up to fixed
  budgets. Also each model's raw `trim.Score` ranking under the same fixed
  budgets, which compares the models without their selection rules.
- **Fail-closed:** counted and reported per suite with trim's reason string.
- **Not measured:** reader-model accuracy on the trimmed context (the
  evidence analysis answers the question, so no API calls were made and
  nothing was spent), a dense retriever reference, trim's own private suites, and agent traces or code
  retrieval.

## Suites

All suites are frozen: built deterministically from seeded RNGs, with a
manifest of per-case SHA-256 hashes in [manifests/](manifests/).

- **HotpotQA, long** (300 cases). Distractor-setting validation questions
  (Hugging Face `hotpotqa/hotpot_qa`, revision `1908d6a`, CC BY-SA 4.0). Each
  document holds the question's 10 paragraphs plus paragraphs from other dev
  questions (no repeated titles), shuffled and padded to a length drawn
  uniformly from 8k-32k tokens. Each paragraph is a `## title` line followed
  by one sentence per line. Evidence: the human-marked supporting sentences.
- **MuSiQue, long** (300 cases: 100 each with 2, 3 and 4 sub-questions).
  Answerable dev set v1.0 (Hugging Face mirror `dgslibisey/MuSiQue`, revision
  `c8f4f8c`, CC BY 4.0). Same padding, but one paragraph per line. Evidence:
  the supporting paragraph of each sub-question. Hop position is the
  sub-question's depth in the decomposition graph (1 if it does not use an
  earlier answer).
- **Haystack, lexical gap** (300 cases, 10k-50k tokens). 20 chain templates,
  5 each in logs, JSONL, Python code and prose; 15 cases per template (3
  one-hop, 6 two-hop, 6 three-hop). The query names an entity E0. Hop 1 links
  E0 to E1, hop 2 links E1 to E2, hop 3 links E2 to E3. Hops 2 and 3 share no
  content word with the query; the builder checks this, including prefixes
  such as fail/failed. Hop lines sit at least 20 lines apart. The filler is
  in the same format: generic lines, 10% lines in the shape of hop lines
  with fresh entities (so a hop line is not structurally unique), and up to
  12 lines that name E0 without being evidence. No filler line names E1-E3.
- **Haystack, control** (300 cases). Byte-identical to the gap suite except
  that hops 2 and 3 also name E0 or another query word.
- **Haystack, dense distractors** (gap and control, 300 each). Same chains,
  but half the filler lines are hop-shaped. In logs this makes 38% of lines
  WARN or ERROR (20% in the main suite). It is a stress variant; results are
  in the report and agree in direction with the main suite.

One design change came after seeing results. My first haystack build used
half hop-shaped filler, which made roughly 40% of log lines WARN or ERROR. trim-2
keeps most WARN and ERROR lines in logs, so that mix was unrealistic and hard
on it. I lowered the share to 10% for the main suite and kept the heavy mix as
the dense variant, so both are reported.

An illustrative chain from the log deploy template (gap variant, 3 hops):

```
query: Why did the shipping-daemon deploy fail?
hop 1: ERROR deployer: rollout of shipping-daemon aborted, blocked on job blob-indexer-80
hop 2: WARN scheduler: job blob-indexer-80 evicted from host ap-75
hop 3: ERROR kubelet: host ap-75 reports disk pressure on /var/log (83% used)
```

## Reproduce

Needs Go 1.23+, Python 3.10+, and about 1 GB of disk.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-data.txt && .venv/bin/pip install -e .
make bench PY=.venv/bin/python     # data, suites, both trim builds, runs, metrics, latency, report
make verify-runs PY=.venv/bin/python   # re-run both builds; outputs must match results/raw/runs byte for byte
make check PY=.venv/bin/python     # tests, then regenerate results/ from results/raw
.venv/bin/python -I -m trimbench.show haystack_control log-auth-06 trim2/balanced   # look at one case
```

`make bench` clones caveman-ai/trim-1 into `third_party/` at the two pinned
commits and builds the harness against each with `go build -modfile`.
`results/raw/runs` holds every kept-line range and the SHA-256 of trim's
output for every case and point; `results/raw/cases` holds the per-case
metrics the report is built from. `results/REPORT.md`, `results/summary.json`
and the curves are generated, never edited by hand.

## Limitations

- **Synthetic haystack.** The chains, entities and filler are generated from
  templates. Real logs, JSON and prose differ, and trim-2's shape-specific
  rules (for example keeping ERROR lines in logs) may matter more or less on
  real data. The haystack has only 20 templates, so its intervals are wide.
- **Padded QA.** HotpotQA and MuSiQue documents are concatenated Wikipedia
  paragraphs, not natural long documents. Both versions may have trained on
  these datasets' train splits; the trim-1 card says its QA suites are
  in-distribution in this sense.
- **One machine, one run.** Outputs are deterministic and re-run
  byte-identical, but latency is from one laptop.
- **Tokenizer.** Token cuts use cl100k_base, as the trim-1 card does. Other
  tokenizers would give somewhat different cuts.
- **Evidence kept is not answer accuracy.** A reader model may still answer
  without a dropped line, or fail with all lines kept. Not measured here.
- **Selection rules.** The equal-budget `Score` rankings leave out
  Compress's context lines, headers and trim-2's score refinement, so they
  compare the models, not the products.
