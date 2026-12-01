"""Cluster bootstrap for ratio statistics, stdlib only.

Every statistic in the report is a ratio of sums over cases: a pass rate
(passes / cases), a mean token cut (sum of cuts / cases), a paired difference
(sum of per-case differences / cases), or a line-level rate (kept lines /
lines). Cases are grouped into clusters (one case per cluster for the QA
suites; one chain template per cluster for the haystack suites), clusters are
resampled with replacement, and the 2.5th and 97.5th percentiles of the
resampled ratio give the 95% interval.
"""

from __future__ import annotations

import math
import random

B = 2000


def ratio(items: list[tuple[str, float, float]]) -> float | None:
    den = sum(d for _, _, d in items)
    return sum(n for _, n, _ in items) / den if den else None


def boot_ci(items: list[tuple[str, float, float]], seed: str, b: int = B) -> tuple[float, float] | None:
    """items: (cluster, numerator, denominator) per case."""
    sums: dict = {}
    for c, n, d in items:
        s = sums.setdefault(c, [0.0, 0.0])
        s[0] += n
        s[1] += d
    nums = [v[0] for v in sums.values()]
    dens = [v[1] for v in sums.values()]
    k = len(nums)
    if k == 0 or sum(dens) == 0:
        return None
    rng = random.Random(seed)
    stats = []
    idx = range(k)
    for _ in range(b):
        pick = rng.choices(idx, k=k)
        den = sum(dens[i] for i in pick)
        if den:
            stats.append(sum(nums[i] for i in pick) / den)
    stats.sort()
    lo = stats[int(math.floor(0.025 * len(stats)))]
    hi = stats[int(math.ceil(0.975 * len(stats))) - 1]
    return lo, hi
