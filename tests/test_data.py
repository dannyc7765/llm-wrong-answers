from wrong_answers.data import Question, read_questions, write_questions


def test_parse_counts_and_fields(mini):
    questions, paragraphs = mini
    assert len(questions) == 10
    assert len(paragraphs) == 5
    a1 = next(q for q in questions if q.qid == "a1")
    assert a1.article == "Alpha" and a1.pid == "0-0"
    assert a1.answers == ("the northern forest", "northern forest")
    assert not a1.is_impossible


def test_unanswerable_has_no_gold_answers(mini):
    questions, _ = mini
    a2 = next(q for q in questions if q.qid == "a2")
    assert a2.is_impossible and a2.answers == ()  # plausible_answers are ignored


def test_jsonl_round_trip(mini, tmp_path):
    questions, _ = mini
    path = tmp_path / "q.jsonl"
    write_questions(path, questions)
    back = read_questions(path)
    assert back == questions
    assert isinstance(back[0], Question)
