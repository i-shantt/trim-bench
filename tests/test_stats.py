import unittest

from trimbench import stats


class StatsTest(unittest.TestCase):
    def test_ratio(self):
        self.assertAlmostEqual(stats.ratio([("a", 1, 1), ("b", 0, 1), ("c", 1, 2)]), 0.5)
        self.assertIsNone(stats.ratio([]))

    def test_ci_is_deterministic_and_brackets_value(self):
        items = [(str(i % 7), float(i % 3 == 0), 1) for i in range(90)]
        a = stats.boot_ci(items, "seed", b=500)
        b = stats.boot_ci(items, "seed", b=500)
        self.assertEqual(a, b)
        v = stats.ratio(items)
        self.assertLessEqual(a[0], v)
        self.assertGreaterEqual(a[1], v)

    def test_constant_gives_point_interval(self):
        items = [(str(i), 1.0, 1) for i in range(20)]
        self.assertEqual(stats.boot_ci(items, "s", b=200), (1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
