import unittest

from trimbench import text


class TextTest(unittest.TestCase):
    def test_words_split_identifiers(self):
        self.assertEqual(text.words("ledger-api fetchLedgerURL DEFAULT_RPC v2"),
                         ["ledger", "api", "fetch", "ledger", "url", "default", "rpc", "v", "2"])

    def test_shares_word(self):
        q = "Why did the ledger-api deploy fail?"
        self.assertTrue(text.shares_word(q, "rollout of ledger-api aborted"))
        self.assertTrue(text.shares_word(q, "deployment failed"))  # prefix of 4+ letters
        self.assertFalse(text.shares_word(q, "job cfg-loader-7 evicted from host rk-44"))
        self.assertFalse(text.shares_word(q, "why did the"))  # stopwords only

    def test_digits_match_exactly(self):
        self.assertTrue(text.shares_word("code 401", "got 401"))
        self.assertFalse(text.shares_word("code 401", "got 4010"))

    def test_render_matches_trim_markers(self):
        lines = ["a", "b", "c", "d", "e"]
        keep = [True, False, False, True, False]
        self.assertEqual(text.render(lines, keep), "a\n… 2 lines …\nd\n… 1 line …")
        self.assertEqual(text.render(lines, [True] * 5), "a\nb\nc\nd\ne")

    def test_ranges_to_mask(self):
        self.assertEqual(text.ranges_to_mask([[0, 2], [4, 5]], 6), [True, True, False, False, True, False])


if __name__ == "__main__":
    unittest.main()
