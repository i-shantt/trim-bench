// Command harness runs trim.Compress over a JSONL file of cases and writes one
// JSONL record per (case, operating point) with the kept line ranges.
//
// The same source builds against trim-1 or trim-2: go.trim1.mod and
// go.trim2.mod point the trim module at a pinned checkout (see the Makefile).
//
// Input lines: {"id": "...", "context": "...", "query": "..."}
// Output lines: {"id", "point", "unchanged", "reason", "kept", "n_lines",
// "out_bytes", "out_sha256", "ns"} in input order, points in flag order.
package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"reflect"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	trim "github.com/caveman-ai/trim-1"

	"trimbench/harness/align"
)

type input struct {
	ID      string `json:"id"`
	Context string `json:"context"`
	Query   string `json:"query"`
}

type record struct {
	ID        string   `json:"id"`
	Point     string   `json:"point"`
	Unchanged bool     `json:"unchanged"`
	Reason    string   `json:"reason"`
	Kept      [][2]int `json:"kept"`
	NLines    int      `json:"n_lines"`
	OutBytes  int      `json:"out_bytes"`
	OutSHA256 string   `json:"out_sha256"`
	NS        int64    `json:"ns"`
	NSAll     []int64  `json:"ns_all,omitempty"`
}

func main() {
	points := flag.String("points", "balanced", "comma-separated operating points")
	workers := flag.Int("workers", runtime.NumCPU(), "parallel workers (use 1 for latency)")
	repeat := flag.Int("repeat", 1, "timed calls per case and point; with repeat > 1 one untimed warm-up call runs first and ns is the median")
	scores := flag.Bool("scores", false, "write each case's per-line keep probabilities from trim.Score instead of running Compress")
	flag.Parse()
	if flag.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "usage: harness [flags] cases.jsonl")
		os.Exit(2)
	}
	cases, err := readCases(flag.Arg(0))
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	if *scores {
		if err := writeScores(cases, *workers); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	pts := strings.Split(*points, ",")
	type job struct{ c, p int }
	out := make([]record, len(cases)*len(pts))
	errs := make([]error, len(out))
	jobs := make(chan job)
	var wg sync.WaitGroup
	for w := 0; w < *workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				k := j.c*len(pts) + j.p
				out[k], errs[k] = run(cases[j.c], pts[j.p], *repeat)
			}
		}()
	}
	for c := range cases {
		for p := range pts {
			jobs <- job{c, p}
		}
	}
	close(jobs)
	wg.Wait()
	w := bufio.NewWriter(os.Stdout)
	enc := json.NewEncoder(w)
	for k, r := range out {
		if errs[k] != nil {
			fmt.Fprintf(os.Stderr, "%s %s: %v\n", r.ID, r.Point, errs[k])
			os.Exit(1)
		}
		if err := enc.Encode(r); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
	if err := w.Flush(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// options maps a point name to Compress options. "name@s" means the named
// point's Policy with Lambda multiplied by s (trim-2 only), used to trace a
// cut-vs-evidence curve around a point.
func options(point string) (trim.Options, string, error) {
	name, scale, ok := strings.Cut(point, "@")
	if !ok {
		return trim.Options{Point: point}, point, nil
	}
	s, err := strconv.ParseFloat(scale, 64)
	if err != nil {
		return trim.Options{}, "", fmt.Errorf("bad point %q", point)
	}
	p, found := trim.Points[name]
	if !found {
		return trim.Options{}, "", fmt.Errorf("unknown point %q", name)
	}
	// Set Lambda by name: trim-1's Policy has no such field, and the same source
	// builds against both versions.
	f := reflect.ValueOf(&p).Elem().FieldByName("Lambda")
	if !f.IsValid() || f.Kind() != reflect.Float64 {
		return trim.Options{}, "", fmt.Errorf("point %q: this trim version has no Lambda", point)
	}
	f.SetFloat(f.Float() * s)
	return trim.Options{Policy: &p}, "custom", nil
}

func run(c input, point string, repeat int) (record, error) {
	r := record{ID: c.ID, Point: point, NLines: strings.Count(c.Context, "\n") + 1}
	opts, wantPoint, err := options(point)
	if err != nil {
		return r, err
	}
	var res trim.Result
	if repeat > 1 {
		trim.Compress(c.Context, c.Query, opts)
	}
	for i := 0; i < repeat; i++ {
		t0 := time.Now()
		res = trim.Compress(c.Context, c.Query, opts)
		r.NSAll = append(r.NSAll, time.Since(t0).Nanoseconds())
	}
	r.NS = median(r.NSAll)
	if repeat == 1 {
		r.NSAll = nil
	}
	r.Unchanged, r.Reason = res.Unchanged, res.Reason
	if res.Point != wantPoint {
		return r, fmt.Errorf("asked for point %q, got %q", point, res.Point)
	}
	kept, err := align.Kept(c.Context, res.Output)
	if err != nil {
		return r, err
	}
	if res.Unchanged && res.Output != c.Context {
		return r, fmt.Errorf("unchanged result differs from input")
	}
	r.Kept = kept
	r.OutBytes = len(res.Output)
	sum := sha256.Sum256([]byte(res.Output))
	r.OutSHA256 = hex.EncodeToString(sum[:])
	return r, nil
}

func median(v []int64) int64 {
	s := append([]int64(nil), v...)
	sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
	return s[len(s)/2]
}

func readCases(path string) ([]input, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var cases []input
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 64<<20)
	for sc.Scan() {
		var c input
		if err := json.Unmarshal(sc.Bytes(), &c); err != nil {
			return nil, err
		}
		cases = append(cases, c)
	}
	return cases, sc.Err()
}

type scoreRecord struct {
	ID     string    `json:"id"`
	Scores []float64 `json:"scores"`
}

// writeScores runs trim.Score (the model alone, without Compress's selection
// policy) and writes one record per case, in input order.
func writeScores(cases []input, workers int) error {
	out := make([]scoreRecord, len(cases))
	errs := make([]error, len(cases))
	jobs := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				lines, sc, err := trim.Score(cases[i].Context, cases[i].Query)
				if err == nil && len(lines) != strings.Count(cases[i].Context, "\n")+1 {
					err = fmt.Errorf("%s: Score returned %d lines", cases[i].ID, len(lines))
				}
				out[i], errs[i] = scoreRecord{ID: cases[i].ID, Scores: sc}, err
			}
		}()
	}
	for i := range cases {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	w := bufio.NewWriter(os.Stdout)
	enc := json.NewEncoder(w)
	for i, r := range out {
		if errs[i] != nil {
			return errs[i]
		}
		if err := enc.Encode(r); err != nil {
			return err
		}
	}
	return w.Flush()
}
