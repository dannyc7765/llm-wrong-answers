"""BM25 (Okapi) retrieval over paragraphs, written out so it can be tested."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

_TOKEN = re.compile(r"[a-z0-9]+")

# A short English stopword list. Question words (what, when, ...) are dropped
# because they appear in every question and carry no topic signal.
STOPWORDS = frozenset(
    """a an the of in on at to for from by with and or but is are was were be been
    being it its this that these those as do does did what which who whom whose when
    where why how there their they them he she his her i you we our your not no
    has have had into than then so if""".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25 with the Lucene-style idf log(1 + (N - df + 0.5) / (df + 0.5))."""

    def __init__(self, docs: Sequence[str], k1: float = 1.2, b: float = 0.75) -> None:
        if not docs:
            raise ValueError("empty corpus")
        self.k1 = k1
        self.b = b
        self.doc_tfs = [Counter(tokenize(d)) for d in docs]
        self.doc_lens = [sum(tf.values()) for tf in self.doc_tfs]
        self.avgdl = sum(self.doc_lens) / len(docs)
        df: Counter[str] = Counter()
        for tf in self.doc_tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: str) -> list[float]:
        q_terms = tokenize(query)
        out = []
        for tf, dl in zip(self.doc_tfs, self.doc_lens, strict=True):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            for t in q_terms:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out

    def top_k(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return (doc index, score) for the k best docs; ties broken by lower index."""
        s = self.scores(query)
        order = sorted(range(len(s)), key=lambda i: (-s[i], i))
        return [(i, s[i]) for i in order[:k]]


def recall_at_k(retrieved: Sequence[Sequence[str]], gold: Sequence[str], k: int) -> float:
    """Share of queries whose gold id is among the first k retrieved ids."""
    if len(retrieved) != len(gold):
        raise ValueError("retrieved and gold must have the same length")
    if not gold:
        raise ValueError("no queries")
    hits = sum(g in list(r)[:k] for r, g in zip(retrieved, gold, strict=True))
    return hits / len(gold)
