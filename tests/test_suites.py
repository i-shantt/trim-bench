import random
import unittest

from trimbench import suites


class SuitesTest(unittest.TestCase):
    def test_hop_depths(self):
        steps = [{"question": "Green >> performer"}, {"question": "#1 >> spouse"}]
        self.assertEqual(suites.hop_depths(steps), [1, 2])
        steps = [{"question": "a"}, {"question": "b"}, {"question": "#1 and #2"}, {"question": "#3 x"}]
        self.assertEqual(suites.hop_depths(steps), [1, 1, 2, 3])

    def test_assemble_maps_lines(self):
        paras = [
            {"key": "p1", "title": "One", "lines": ["s1", "s2"]},
            {"key": "p2", "title": "Two", "lines": ["t1"]},
        ]
        lines, where = suites.assemble(paras, random.Random(0))
        self.assertEqual(lines[where[("p1", 1)]], "s2")
        self.assertEqual(lines[where[("p2", 0)]], "t1")
        self.assertIn("## One", lines)
        self.assertIn("", lines)
        self.assertNotEqual(lines[-1], "")

    def test_hotpot_valid(self):
        row = {
            "context": {"title": ["A", "B"], "sentences": [["x.", " y."], ["z."]]},
            "supporting_facts": {"title": ["A", "B"], "sent_id": [1, 0]},
        }
        self.assertTrue(suites.hotpot_valid(row))
        row["supporting_facts"]["sent_id"] = [2, 0]
        self.assertFalse(suites.hotpot_valid(row))


if __name__ == "__main__":
    unittest.main()
