"""Checks on the committed split files (skipped if they are not generated yet)."""

import json
from pathlib import Path

import pytest

from wrong_answers.data import read_questions
from wrong_answers.split import check_no_overlap

SPLITS = Path(__file__).resolve().parents[1] / "data" / "splits"


@pytest.mark.skipif(not (SPLITS / "test.jsonl").exists(), reason="splits not generated")
def test_committed_splits_do_not_overlap():
    dev = read_questions(SPLITS / "dev.jsonl")
    test = read_questions(SPLITS / "test.jsonl")
    cfg = json.loads((SPLITS / "manifest.json").read_text(encoding="utf-8"))["config"]
    assert len(dev) == cfg["n_dev"] and len(test) == cfg["n_test"]
    check_no_overlap(dev, test)
    for qs in (dev, test):
        assert sum(q.is_impossible for q in qs) == len(qs) // 2
        assert len({q.qid for q in qs}) == len(qs)
