import unittest

from trimbench import baselines


class BaselineTest(unittest.TestCase):
    def test_bm25_prefers_matching_line(self):
        lines = ["the cat sat", "ledger api failed to deploy", "", "unrelated words here"]
        s = baselines.bm25_scores(lines, "why did the ledger-api deploy fail")
        self.assertEqual(max(range(len(s)), key=s.__getitem__), 1)
        self.assertEqual(s[2], 0.0)
        self.assertEqual(s[3], 0.0)

    def test_select_budget_respects_budget_and_order(self):
        scores = [0.1, 5.0, 3.0, 4.0]
        toks = [1, 10, 2, 5]
        keep = baselines.select_budget(scores, toks, 8)
        # takes line 3 (5 tokens), skips line 1 (too big), takes line 2, then line 0
        self.assertEqual(keep, [True, False, True, True])
        self.assertLessEqual(sum(t for t, k in zip(toks, keep) if k), 8)

    def test_select_budget_zero(self):
        self.assertEqual(baselines.select_budget([1.0, 2.0], [1, 1], 0), [False, False])


if __name__ == "__main__":
    unittest.main()
