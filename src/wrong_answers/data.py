"""Load SQuAD 2.0 and turn it into flat question and paragraph records."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SQUAD_DEV_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
SQUAD_DEV_SHA256 = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"


@dataclass(frozen=True)
class Question:
    qid: str
    article: str
    pid: str  # id of the paragraph the question was written against
    question: str
    context: str
    answers: tuple[str, ...]  # gold answers; empty when unanswerable
    is_impossible: bool

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["answers"] = list(self.answers)
        return d

    @staticmethod
    def from_json(d: dict[str, Any]) -> Question:
        return Question(
            qid=d["qid"],
            article=d["article"],
            pid=d["pid"],
            question=d["question"],
            context=d["context"],
            answers=tuple(d["answers"]),
            is_impossible=bool(d["is_impossible"]),
        )


@dataclass(frozen=True)
class Paragraph:
    pid: str
    article: str
    text: str


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_squad_dev(path: Path) -> Path:
    """Download the SQuAD 2.0 dev file if missing and check its hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(SQUAD_DEV_URL, path)  # noqa: S310 - fixed https URL
    digest = sha256_of(path)
    if digest != SQUAD_DEV_SHA256:
        raise ValueError(f"SHA-256 mismatch for {path}: {digest}")
    return path


def parse_squad(raw: dict[str, Any]) -> tuple[list[Question], list[Paragraph]]:
    """Flatten SQuAD JSON. Paragraph ids are '<article index>-<paragraph index>'."""
    questions: list[Question] = []
    paragraphs: list[Paragraph] = []
    for a_idx, article in enumerate(raw["data"]):
        title = article["title"]
        for p_idx, para in enumerate(article["paragraphs"]):
            pid = f"{a_idx}-{p_idx}"
            context = para["context"]
            paragraphs.append(Paragraph(pid=pid, article=title, text=context))
            for qa in para["qas"]:
                impossible = bool(qa.get("is_impossible", False))
                answers = () if impossible else tuple(a["text"] for a in qa["answers"])
                questions.append(
                    Question(
                        qid=qa["id"],
                        article=title,
                        pid=pid,
                        question=qa["question"].strip(),
                        context=context,
                        answers=answers,
                        is_impossible=impossible,
                    )
                )
    return questions, paragraphs


def load_squad(path: Path) -> tuple[list[Question], list[Paragraph]]:
    with path.open(encoding="utf-8") as f:
        return parse_squad(json.load(f))


def write_questions(path: Path, questions: list[Question]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for q in questions:
            f.write(json.dumps(q.to_json(), ensure_ascii=False) + "\n")


def read_questions(path: Path) -> list[Question]:
    with path.open(encoding="utf-8") as f:
        return [Question.from_json(json.loads(line)) for line in f if line.strip()]
