import pytest

from wrong_answers.prompts import VARIANTS, build_messages


def test_baseline_has_no_idk_permission():
    msgs = build_messages("A", "base", "Who?")
    assert "I don't know" not in msgs[1]["content"]


@pytest.mark.parametrize("setup", ["B", "C", "D"])
def test_idk_setups_allow_abstaining(setup):
    for v in VARIANTS[setup]:
        ps = [("T", "text")] if setup in "CD" else []
        assert "I don't know" in build_messages(setup, v, "Who?", ps)[1]["content"]


def test_passages_required_only_for_c_and_d():
    with pytest.raises(ValueError):
        build_messages("C", "v1", "Who?")
    with pytest.raises(ValueError):
        build_messages("B", "v1", "Who?", [("T", "x")])
    msg = build_messages("D", "v1", "Who?", [("T1", "first"), ("T2", "second")])[1]["content"]
    assert "Passage 1 (T1):\nfirst" in msg and "Passage 2 (T2):\nsecond" in msg
