"""Reference selectors: BM25 over lines, picked greedily under a token budget."""

from __future__ import annotations

import math
from collections import Counter

from . import text

K1, B = 1.2, 0.75


def bm25_scores(lines: list[str], query: str) -> list[float]:
    """Okapi BM25 with each line as a document. Query terms are its content
    words (stopwords dropped); lines keep all their words."""
    docs = [text.words(ln) for ln in lines]
    n = len(docs)
    avg = sum(len(d) for d in docs) / n if n else 0.0
    q = sorted(text.content_words(query))
    df = Counter()
    for d in docs:
        for w in set(d):
            df[w] += 1
    idf = {w: math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) for w in q}
    scores = []
    for d in docs:
        if not d:
            scores.append(0.0)
            continue
        tf = Counter(d)
        s = 0.0
        norm = K1 * (1 - B + B * len(d) / avg)
        for w in q:
            f = tf.get(w, 0)
            if f:
                s += idf[w] * f * (K1 + 1) / (f + norm)
        scores.append(s)
    return scores


def select_budget(scores: list[float], line_tokens: list[int], budget: int) -> list[bool]:
    """Take lines in descending score (ties: earlier line first), skipping any
    that would overflow the budget, until nothing more fits."""
    keep = [False] * len(scores)
    left = budget
    for i in sorted(range(len(scores)), key=lambda i: (-scores[i], i)):
        if line_tokens[i] <= left:
            keep[i] = True
            left -= line_tokens[i]
        if left <= 0:
            break
    return keep
