import math

import pytest

from wrong_answers.retrieval import BM25, recall_at_k, tokenize

DOCS = [
    "The red fox lives in the northern forest.",
    "Mount Kilimanjaro is the highest mountain in Africa.",
    "Python is a programming language created by Guido van Rossum.",
    "Foxes eat rabbits and berries.",
]


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("What is the Red-Fox?") == ["red", "fox"]


def test_relevant_doc_ranks_first():
    bm = BM25(DOCS)
    assert bm.top_k("Who created the Python language?", 1)[0][0] == 2
    assert bm.top_k("highest mountain in Africa", 1)[0][0] == 1


def test_no_overlap_scores_zero_and_ties_break_by_index():
    bm = BM25(DOCS)
    assert all(s == 0.0 for s in bm.scores("zebra"))
    assert [i for i, _ in bm.top_k("zebra", 3)] == [0, 1, 2]


def test_idf_rarer_term_weighs_more():
    bm = BM25(["fox cat", "fox dog", "fox bird"])
    assert bm.idf["cat"] > bm.idf["fox"]
    assert math.isclose(bm.idf["fox"], math.log(1 + 0.5 / 3.5))


def test_bm25_hand_computed_score():
    bm = BM25(["fox fox", "dog"], k1=1.2, b=0.75)
    # doc0: tf=2, dl=2, avgdl=1.5 ; idf(fox) with N=2, df=1
    idf = math.log(1 + 1.5 / 1.5)
    norm = 1.2 * (1 - 0.75 + 0.75 * 2 / 1.5)
    assert bm.scores("fox")[0] == pytest.approx(idf * 2 * 2.2 / (2 + norm))


def test_recall_at_k():
    retrieved = [["p1", "p2", "p3"], ["p4", "p5", "p6"], ["p7", "p8", "p9"]]
    gold = ["p1", "p6", "p0"]
    assert recall_at_k(retrieved, gold, 1) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, gold, 3) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        recall_at_k(retrieved, gold[:2], 1)
