import pytest

from wrong_answers.scoring import (
    clean_output,
    exact_match,
    f1,
    is_refusal,
    is_refusal_exact,
    normalize_answer,
    score_answer,
)


def test_normalize_matches_squad_rules():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"
    assert normalize_answer("An apple, a day") == "apple day"


def test_exact_match_uses_any_gold():
    assert exact_match("the Mediterranean Sea", ["Mediterranean", "Mediterranean Sea"]) == 1.0
    assert exact_match("Atlantic", ["Mediterranean Sea"]) == 0.0


def test_f1_partial_overlap():
    # pred tokens: northern forest ; gold: northern forest of canada -> P=1, R=0.5
    assert f1("northern forest", ["northern forest of Canada"]) == pytest.approx(2 / 3)
    assert f1("x", ["northern forest of Canada", "x"]) == 1.0
    assert f1("nothing", ["something else"]) == 0.0


def test_f1_counts_repeated_tokens_once_per_match():
    # pred "b b" vs gold "b": overlap 1, so P=1/2 and R=1
    assert f1("b b", ["b"]) == pytest.approx(2 * 0.5 * 1 / 1.5)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Answer: Paris.", "Paris"),
        ('  \n"Mount Kilimanjaro"\nIt is tall.', "Mount Kilimanjaro"),
        ("I don't know.", "I don't know"),
        ("", ""),
        ("U.S.", "U.S"),
    ],
)
def test_clean_output(raw, expected):
    assert clean_output(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "I don't know",
        "i do not know.",
        "The passage does not say",
        "Unknown",
        "",
        "unanswerable",
        "Not specified in given information",
    ],
)
def test_refusals_detected(text):
    assert is_refusal(text)


@pytest.mark.parametrize("text", ["Paris", "The Unknown Soldier", "1758", "nobody knows who"])
def test_non_refusals(text):
    assert not is_refusal(text)


def test_score_unanswerable():
    assert score_answer("Paris", [], True).made_up
    s = score_answer("I don't know", [], True)
    assert s.refused and not s.made_up and s.em == 0.0


def test_score_answerable():
    s = score_answer("Paris", ["Paris"], False)
    assert (s.em, s.f1, s.refused, s.wrong_answer) == (1.0, 1.0, False, False)
    s = score_answer("I don't know", ["Paris"], False)
    assert s.refused and s.f1 == 0.0 and not s.wrong_answer
    s = score_answer("London", ["Paris"], False)
    assert s.wrong_answer and not s.made_up


def test_exact_refusal_rule_is_narrower():
    assert is_refusal_exact("I don't know.") and is_refusal_exact("")
    assert not is_refusal_exact("Not specified in given information")
    assert is_refusal("Not specified in given information")
