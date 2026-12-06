import pytest

from wrong_answers.data import Question
from wrong_answers.split import check_no_overlap, make_splits, sample_balanced, split_articles


def test_split_articles_is_disjoint_and_complete():
    arts = [f"art{i}" for i in range(35)] * 3
    dev, test = split_articles(arts, 0.34, seed=1)
    assert set(dev).isdisjoint(test)
    assert set(dev) | set(test) == set(arts)
    assert len(dev) == 12


def test_split_articles_is_deterministic():
    arts = [f"art{i}" for i in range(20)]
    assert split_articles(arts, 0.3, 7) == split_articles(arts, 0.3, 7)
    assert split_articles(arts, 0.3, 7) != split_articles(arts, 0.3, 8)


def test_sample_balanced_half_and_half(mini):
    questions, _ = mini
    s = sample_balanced(questions, 4, seed=0)
    assert sum(q.is_impossible for q in s) == 2
    with pytest.raises(ValueError):
        sample_balanced(questions, 3, seed=0)


def test_make_splits_no_overlap(mini):
    questions, _ = mini
    dev, test = make_splits(questions, n_dev=2, n_test=4, dev_article_fraction=0.25, seed=3)
    assert len(dev) == 2 and len(test) == 4
    assert {q.article for q in dev}.isdisjoint({q.article for q in test})
    assert {q.pid for q in dev}.isdisjoint({q.pid for q in test})


def test_check_no_overlap_catches_shared_article():
    q1 = Question("x", "Same", "0-0", "q?", "c", ("a",), False)
    q2 = Question("y", "Same", "0-1", "q?", "c", ("a",), False)
    with pytest.raises(AssertionError):
        check_no_overlap([q1], [q2])
