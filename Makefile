# Reproduce: make bench   (downloads data, builds suites, runs both trim builds)
# Check:     make check   (tests, then regenerates results/ from results/raw)
#
# Set GO and PY if they are not on PATH, e.g.
#   make bench GO=/path/to/go PY=.venv/bin/python

GO ?= go
PY ?= python3
TRIM_REPO = https://github.com/caveman-ai/trim-1
TRIM1_COMMIT = 8c1ea7c26f0daf16dfa0644b2132a7c7cf81c869
TRIM2_COMMIT = d5f6dd1c47e2e26a6abe12cd38cb326e44bc0624
HOTPOT_URL = https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet
MUSIQUE_URL = https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321/musique_ans_v1.0_dev.jsonl

.PHONY: check test report check-suites trim data suites runs scores metrics latency bench verify-runs clean

check: test report

test:
	$(PY) -m unittest discover -s tests
	cd harness && $(GO) test ./align/

report:
	$(PY) -I -m trimbench.report

# Rebuild every suite and compare with manifests/ (needs the datasets).
check-suites:
	$(PY) -I -m trimbench.build --check

# ---- trim builds, pinned

third_party/trim1:
	git clone --quiet $(TRIM_REPO) $@
	git -C $@ checkout --quiet $(TRIM1_COMMIT)

third_party/trim2:
	git clone --quiet $(TRIM_REPO) $@
	git -C $@ checkout --quiet $(TRIM2_COMMIT)

bin/harness-trim1: third_party/trim1 harness/main.go harness/align/align.go harness/go.trim1.mod
	cd harness && $(GO) build -modfile=go.trim1.mod -o ../bin/harness-trim1 .

bin/harness-trim2: third_party/trim2 harness/main.go harness/align/align.go harness/go.trim2.mod
	cd harness && $(GO) build -modfile=go.trim2.mod -o ../bin/harness-trim2 .

trim: bin/harness-trim1 bin/harness-trim2

# ---- benchmark pipeline

data/hotpotqa/validation.parquet:
	mkdir -p data/hotpotqa
	curl -sSL -o $@ $(HOTPOT_URL)

data/musique/musique_ans_v1.0_dev.jsonl:
	mkdir -p data/musique
	curl -sSL -o $@ $(MUSIQUE_URL)

data: data/hotpotqa/validation.parquet data/musique/musique_ans_v1.0_dev.jsonl

suites: data
	$(PY) -I -m trimbench.build

runs: trim
	$(PY) -I -m trimbench.run

scores: trim
	$(PY) -I -m trimbench.run --scores

metrics:
	$(PY) -I -m trimbench.metrics

latency: trim
	$(PY) -I -m trimbench.run --latency

bench: suites runs scores metrics latency report

# Re-run both builds and confirm the outputs match results/raw/runs byte for byte.
verify-runs: trim suites
	rm -rf cache/verify
	$(PY) -I -m trimbench.run --out-dir cache/verify
	for f in results/raw/runs/*.jsonl.gz; do cmp $$f cache/verify/$$(basename $$f) || exit 1; done
	@echo "runs match"

clean:
	rm -rf bin cache
