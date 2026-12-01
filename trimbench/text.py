"""Word splitting, lexical overlap, token counting and output rendering."""

from __future__ import annotations

import functools
import hashlib
import re

_WORD = re.compile(r"[^\W_]+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")

# Function words and question words. Overlap checks ignore these, so "the" or
# "what" never count as a shared word between a query and a line.
STOPWORDS = frozenset(
    """
    a an and are as at be been being but by can could did do does doing for from
    had has have having he her hers him his how i if in into is it its itself me
    my no nor not of off on once only or our ours out over own s same she should
    so some such t than that the their theirs them then there these they this
    those through to too under until up very was we were what when where which
    while who whom why will with would you your yours
    """.split()
)


def words(text: str) -> list[str]:
    """Lowercased words, with identifiers split at '_', '-', '.', and camelCase."""
    out = []
    for chunk in _WORD.findall(text):
        if chunk.isascii():
            out.extend(part.lower() for part in _CAMEL.findall(chunk))
        else:
            out.append(chunk.lower())
    return out


def content_words(text: str) -> set[str]:
    return {w for w in words(text) if w not in STOPWORDS}


def _related(a: str, b: str) -> bool:
    if a == b:
        return True
    if a.isdigit() or b.isdigit():
        return False
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    return len(short) >= 4 and long_.startswith(short)


def shares_word(query: str, line: str) -> bool:
    """True when the line has a content word of the query, or a word one
    extends (fail/failed, deploy/deployment). Digits must match exactly."""
    q = content_words(query)
    if not q:
        return False
    for w in content_words(line):
        for v in q:
            if _related(w, v):
                return True
    return False


@functools.lru_cache(maxsize=1)
def _encoding():
    import tiktoken  # imported lazily so the report step needs only the stdlib

    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoding().encode(text, disallowed_special=()))


def count_tokens_many(texts: list[str]) -> list[int]:
    enc = _encoding()
    return [len(t) for t in enc.encode_ordinary_batch(texts)]


def marker(n: int) -> str:
    return "… 1 line …" if n == 1 else f"… {n} lines …"


def render(lines: list[str], keep: list[bool]) -> str:
    """Same output format as trim: kept lines verbatim, each removed run
    replaced by one marker line."""
    out = []
    i = 0
    while i < len(lines):
        if keep[i]:
            out.append(lines[i])
            i += 1
            continue
        j = i
        while j < len(lines) and not keep[j]:
            j += 1
        out.append(marker(j - i))
        i = j
    return "\n".join(out)


def ranges_to_mask(ranges: list[list[int]], n: int) -> list[bool]:
    keep = [False] * n
    for a, b in ranges:
        for i in range(a, b):
            keep[i] = True
    return keep


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
