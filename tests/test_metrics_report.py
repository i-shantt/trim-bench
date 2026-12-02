import unittest

from trimbench import metrics, report, text


def fake_case():
    lines = [f"line {i} filler words" for i in range(40)]
    lines[5] = "the ledger api deploy failed"
    lines[30] = "job cfg loader evicted"
    return {
        "id": "c1", "cluster": "c1", "query": "why did the ledger-api deploy fail",
        "context": "\n".join(lines),
        "evidence": [{"line": 5, "hop": 1, "overlap": True}, {"line": 30, "hop": 2, "overlap": False}],
        "meta": {"tokens": text.count_tokens("\n".join(lines))},
    }


class MetricsTest(unittest.TestCase):
    def test_case_metrics(self):
        case = fake_case()
        lines = case["context"].split("\n")
        keep = [i in (4, 5, 6) for i in range(40)]
        out = text.render(lines, keep)
        runs = {
            "trim1/balanced": {"n_lines": 40, "kept": [[4, 7]], "unchanged": False, "reason": "", "out_sha256": text.sha256(out)},
            "trim2/balanced": {"n_lines": 40, "kept": [[0, 40]], "unchanged": True, "reason": "cut below the minimum",
                               "out_sha256": text.sha256(case["context"])},
        }
        scores = {"trim1": [0.0] * 40, "trim2": [1.0 if i == 30 else 0.0 for i in range(40)]}
        r = metrics.case_metrics(case, runs, scores)
        self.assertEqual(r["m"]["trim1/balanced"]["k"], "10")
        self.assertEqual(r["m"]["trim2/balanced"], {"u": 1, "r": "cut below the minimum", "t": case["meta"]["tokens"], "k": "11"})
        self.assertIn("bm25@trim1/balanced", r["m"])
        self.assertNotIn("bm25@trim2/balanced", r["m"])
        self.assertEqual(r["m"]["score:trim2/0.1"]["k"][1], "1")

    def test_rejects_wrong_output_hash(self):
        case = fake_case()
        runs = {"trim1/balanced": {"n_lines": 40, "kept": [[4, 7]], "unchanged": False, "reason": "", "out_sha256": "0" * 64}}
        with self.assertRaises(ValueError):
            metrics.case_metrics(case, runs, {})


class ReportTest(unittest.TestCase):
    def rows(self):
        def m(u, k, t):
            return {"u": u, "r": "x" if u else "", "t": t, "k": k}

        rows = []
        for i in range(10):
            ms = {}
            for name in report.TRIM:
                if name.startswith("trim1"):
                    ms[name] = m(1, "11", 100) if i < 4 else m(0, "10", 20)
                else:
                    ms[name] = m(0, "11", 30)
                ms["bm25@" + name] = m(0, "01", 20)
            rows.append({"id": str(i), "cluster": str(i), "tokens": 100, "lines": 10, "meta": {},
                         "evidence": [{"hop": 1, "overlap": True}, {"hop": 2, "overlap": False}], "m": ms})
        return rows

    def test_fail_closed_counted_separately(self):
        res = report.main_table("t", self.rows())["trim1/balanced"]
        self.assertEqual(res["fail_closed"], 4)
        self.assertAlmostEqual(res["evidence_kept_all"]["value"], 0.4)  # unchanged cases keep everything
        self.assertEqual(res["evidence_kept_compressed"]["value"], 0.0)
        self.assertEqual(res["evidence_kept_compressed"]["n"], 6)
        self.assertAlmostEqual(res["token_cut_all"]["value"], 0.48)

    def test_paired_and_hops(self):
        rows = self.rows()
        p = report.paired("t", rows)["trim2/balanced vs trim1/balanced"]
        self.assertEqual(p["both_compressed"], 6)
        self.assertEqual(p["only_trim2_kept"], 6)
        self.assertAlmostEqual(p["d_evidence_kept_both"]["value"], 1.0)
        h = report.by_hop("t", rows)["trim1/balanced"]
        self.assertEqual(h["hop1"]["value"], 1.0)
        self.assertEqual(h["hop2"]["value"], 0.0)
        self.assertEqual(h["first_kept_later_dropped"]["value"], 1.0)


if __name__ == "__main__":
    unittest.main()


class ExtrasTest(unittest.TestCase):
    def test_trim2_template_port(self):
        self.assertEqual(metrics.trim2_template("2026-03-04T10:22:31.400Z WARN job blob-indexer-80 on ap-75"),
                         "0-0-0t0z warn job blob-indexer-0 on ap-0")
        self.assertEqual(metrics.trim2_template("deadbeef12 cafe K5995e"), "0 cafe k0")

    def test_log_stats(self):
        lines = ["t0 WARN a x", "t1 WARN a x", "t2 WARN b y", "t3 INFO z"]
        st = metrics.log_stats(lines, {"m": [True, False, True, False]})
        self.assertEqual(st["levels"]["WARN"], {"lines": 3, "kept": {"m": 2}})
        self.assertEqual(st["warn_lines"], 3)
        self.assertEqual(st["warn_rare_template"], 3)  # digits collapse: "t0 warn a x" twice, "t0 warn b y" once

    def test_update_readme_block(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "README.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"a\n{report.START}\nold\n{report.END}\nb\n")
            old = report.README
            report.README = path
            try:
                report.update_readme(["| x |"])
            finally:
                report.README = old
            with open(path, encoding="utf-8") as f:
                self.assertEqual(f.read(), f"a\n{report.START}\n| x |\n{report.END}\nb\n")

    def test_interp(self):
        self.assertAlmostEqual(report._interp([0.9, 0.95], [0.4, 0.2], 0.925), 0.3)
        self.assertAlmostEqual(report._interp([0.95, 0.9], [0.2, 0.4], 0.9), 0.4)
        self.assertIsNone(report._interp([0.9, 0.95], [0.4, 0.2], 0.97))
