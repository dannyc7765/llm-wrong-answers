from __future__ import annotations

import json
from pathlib import Path

import pytest

from wrong_answers.data import Paragraph, Question, parse_squad

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def mini() -> tuple[list[Question], list[Paragraph]]:
    raw = json.loads((FIXTURES / "mini_squad.json").read_text(encoding="utf-8"))
    return parse_squad(raw)
