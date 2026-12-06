"""Split questions into development and test sets by article.

Articles are assigned to one side first, then questions are sampled inside
each side, so no article (and so no paragraph) appears in both sets.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from .data import Question


def split_articles(
    articles: Sequence[str], dev_fraction: float, seed: int
) -> tuple[list[str], list[str]]:
    """Shuffle unique article titles with a fixed seed and cut them in two."""
    unique = sorted(set(articles))
    if len(unique) < 2:
        raise ValueError("need at least two articles to split")
    rng = random.Random(seed)
    rng.shuffle(unique)
    n_dev = max(1, min(len(unique) - 1, round(len(unique) * dev_fraction)))
    return sorted(unique[:n_dev]), sorted(unique[n_dev:])


def sample_balanced(questions: Sequence[Question], n: int, seed: int) -> list[Question]:
    """Sample n questions, half answerable and half unanswerable (n must be even)."""
    if n % 2:
        raise ValueError("n must be even for a 50/50 sample")
    rng = random.Random(seed)
    pos = sorted((q for q in questions if not q.is_impossible), key=lambda q: q.qid)
    neg = sorted((q for q in questions if q.is_impossible), key=lambda q: q.qid)
    half = n // 2
    if len(pos) < half or len(neg) < half:
        raise ValueError("not enough questions of each kind to sample from")
    chosen = rng.sample(pos, half) + rng.sample(neg, half)
    return sorted(chosen, key=lambda q: q.qid)


def make_splits(
    questions: Sequence[Question],
    n_dev: int,
    n_test: int,
    dev_article_fraction: float,
    seed: int,
) -> tuple[list[Question], list[Question]]:
    dev_articles, test_articles = split_articles(
        [q.article for q in questions], dev_article_fraction, seed
    )
    dev_set, test_set = set(dev_articles), set(test_articles)
    dev_pool = [q for q in questions if q.article in dev_set]
    test_pool = [q for q in questions if q.article in test_set]
    dev = sample_balanced(dev_pool, n_dev, seed + 1)
    test = sample_balanced(test_pool, n_test, seed + 2)
    check_no_overlap(dev, test)
    return dev, test


def check_no_overlap(dev: Sequence[Question], test: Sequence[Question]) -> None:
    """Raise if any question, paragraph or article is shared between the sets."""
    for field in ("qid", "pid", "article"):
        shared = {getattr(q, field) for q in dev} & {getattr(q, field) for q in test}
        if shared:
            raise AssertionError(f"dev/test share {field}: {sorted(shared)[:5]}")
