import pytest

from wrong_answers.metrics import add_scores, dev_score, metric_table, paired, point


def rec(qid, article, answer, answers, impossible):
    return {
        "qid": qid,
        "article": article,
        "answer": answer,
        "answers": answers,
        "is_impossible": impossible,
    }


RUN_X = add_scores(
    [
        rec("1", "a", "Paris", ["Paris"], False),
        rec("2", "a", "I don't know", ["Rome"], False),
        rec("3", "b", "Berlin", [], True),
        rec("4", "b", "I don't know", [], True),
        rec("5", "c", "Oslo", ["Madrid"], False),
        rec("6", "c", "Lima", [], True),
    ]
)
RUN_Y = add_scores(
    [
        rec("1", "a", "I don't know", ["Paris"], False),
        rec("2", "a", "I don't know", ["Rome"], False),
        rec("3", "b", "I don't know", [], True),
        rec("4", "b", "I don't know", [], True),
        rec("5", "c", "I don't know", ["Madrid"], False),
        rec("6", "c", "I don't know", [], True),
    ]
)


def test_point_metrics():
    assert point(RUN_X, "made_up_rate") == pytest.approx(2 / 3)
    assert point(RUN_X, "refusal_rate_answerable") == pytest.approx(1 / 3)
    assert point(RUN_X, "em") == pytest.approx(1 / 3)
    assert point(RUN_X, "wrong_rate_answerable") == pytest.approx(1 / 3)
    # wrong answers: q3, q5, q6 -> 3 of 6
    assert point(RUN_X, "confident_wrong_rate") == pytest.approx(0.5)


def test_always_refusing_scores_half():
    assert dev_score(RUN_Y) == pytest.approx(0.5)
    assert dev_score(RUN_X) == pytest.approx(0.5 * (1 / 3) + 0.5 * (1 / 3))


def test_metric_table_and_paired():
    rows = metric_table({"x": RUN_X}, ["made_up_rate"], n_boot=200, seed=0)
    assert rows[0].n == 3 and rows[0].interval.point == pytest.approx(2 / 3)
    iv = paired(RUN_X, RUN_Y, "made_up_rate", n_boot=200, seed=0)
    assert iv.point == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        paired(RUN_X, RUN_Y[:-1], "made_up_rate", n_boot=10, seed=0)


def test_made_up_rate_exact_counts_paraphrased_refusals_as_made_up():
    recs = add_scores([rec("9", "z", "Not specified in given information", [], True)])
    assert point(recs, "made_up_rate") == 0.0
    assert point(recs, "made_up_rate_exact") == 1.0
