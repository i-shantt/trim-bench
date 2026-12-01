import json
import os
import unittest

from trimbench import haystack, text

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def one_per_format():
    seen, out = set(), []
    for tpl in haystack.TEMPLATES:
        if tpl["fmt"] not in seen:
            seen.add(tpl["fmt"])
            out.append(tpl)
    return out


class HaystackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = [haystack.build_case(t, 3, 3, "unit-test") for t in one_per_format()]

    def test_overlap_conditions(self):
        for gap, ctrl in self.pairs:
            for case, want_later in ((gap, False), (ctrl, True)):
                lines = case["context"].split("\n")
                for e in case["evidence"]:
                    shares = text.shares_word(case["query"], lines[e["line"]])
                    self.assertEqual(shares, e["hop"] == 1 or want_later, (case["id"], e))
                    self.assertEqual(shares, e["overlap"])

    def test_variants_differ_only_at_later_hops(self):
        for gap, ctrl in self.pairs:
            g, c = gap["context"].split("\n"), ctrl["context"].split("\n")
            self.assertEqual(len(g), len(c))
            diff = {i for i, (a, b) in enumerate(zip(g, c)) if a != b}
            later = {e["line"] for e in gap["evidence"] if e["hop"] > 1}
            self.assertEqual(diff, later)
            self.assertEqual([e["line"] for e in gap["evidence"]], [e["line"] for e in ctrl["evidence"]])

    def test_filler_never_names_chain_entities(self):
        # build_case raises if any non-hop line names E1..E3. These two cases
        # had a decoy naming the chain's city before the guard was added.
        tpl = next(t for t in haystack.TEMPLATES if t["name"] == "employer")
        for k in (9, 11):
            haystack.build_case(tpl, k, haystack.HOP_COUNTS[k], "2026-12-01")

    def test_hops_are_spread_out(self):
        for gap, _ in self.pairs:
            pos = sorted(e["line"] for e in gap["evidence"])
            for a, b in zip(pos, pos[1:]):
                self.assertGreaterEqual(b - a, haystack.MIN_GAP)

    def test_size_in_range(self):
        for gap, _ in self.pairs:
            self.assertGreaterEqual(gap["meta"]["tokens"], haystack.MIN_TOKENS)
            self.assertLessEqual(gap["meta"]["tokens"], haystack.MAX_TOKENS + 1000)

    def test_deterministic(self):
        tpl = one_per_format()[0]
        a = haystack.build_case(tpl, 3, 3, "unit-test")
        self.assertEqual(a[0]["context"], self.pairs[0][0]["context"])

    def test_matches_committed_manifest(self):
        with open(os.path.join(ROOT, "manifests", "haystack_gap.json"), encoding="utf-8") as f:
            want = {c["id"]: c for c in json.load(f)["cases"]}
        tpl = haystack.TEMPLATES[0]
        gap, _ = haystack.build_case(tpl, 0, haystack.HOP_COUNTS[0], "2026-12-01")
        self.assertEqual(text.sha256(gap["context"]), want[gap["id"]]["sha256"])


if __name__ == "__main__":
    unittest.main()
