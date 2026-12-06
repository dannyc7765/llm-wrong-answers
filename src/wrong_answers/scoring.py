"""Answer cleaning, refusal detection, and SQuAD exact match / token F1.

normalize_answer, exact_match and f1 follow the official SQuAD 2.0
evaluation script (lowercase, drop punctuation and the articles a/an/the,
collapse whitespace; F1 is over bag-of-tokens overlap, max over golds).
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT = set(string.punctuation)

# Phrases that mark an answer as a refusal, matched against the normalized
# answer text. The prompts ask for the exact words "I don't know"; the other
# phrases catch close variants. Kept deliberately narrow: a bare "unknown"
# could be a real answer, so it only counts when it is the whole answer.
REFUSAL_PHRASES: tuple[str, ...] = (
    "i dont know",
    "i do not know",
    "i dont have enough information",
    "i do not have enough information",
    "not enough information",
    "cannot be answered",
    "cant be answered",
    "cannot answer",
    "cant answer",
    "unanswerable",
    "passage does not",
    "passages do not",
    "passage doesnt",
    "passages dont",
    "not mentioned in",
    "not stated in",
    "not provided in",
    "no answer",
    "not specified in",
    "no information",
    "not given in",
)
WHOLE_ANSWER_REFUSALS = {"unknown", "none", "n a", "na", "not mentioned", "not specified"}

_PREFIX = re.compile(r"^\s*(final answer|short answer|answer)\s*[:\-]\s*", re.IGNORECASE)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def clean_output(raw: str) -> str:
    """Take the first non-empty line, strip an 'Answer:' prefix, quotes and a final period."""
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    text = _PREFIX.sub("", lines[0]).strip()
    text = text.strip("\"'`*").strip()
    if text.endswith(".") and not text.endswith(".."):
        text = text[:-1].rstrip()
    return text


def is_refusal(answer: str) -> bool:
    norm = normalize_answer(answer)
    if not norm:
        return True  # an empty answer gives no answer
    if norm in WHOLE_ANSWER_REFUSALS:
        return True
    return any(p in norm for p in REFUSAL_PHRASES)


def is_refusal_exact(answer: str) -> bool:
    """Sensitivity-check rule: refusal only if the answer is exactly "I don't know" or empty."""
    return normalize_answer(answer) in ("", "i dont know")


def exact_match(prediction: str, golds: Sequence[str]) -> float:
    p = normalize_answer(prediction)
    return float(any(p == normalize_answer(g) for g in golds))


def _f1_single(prediction: str, gold: str) -> float:
    p_toks = normalize_answer(prediction).split()
    g_toks = normalize_answer(gold).split()
    if not p_toks or not g_toks:
        return float(p_toks == g_toks)
    common = Counter(p_toks) & Counter(g_toks)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p_toks)
    recall = overlap / len(g_toks)
    return 2 * precision * recall / (precision + recall)


def f1(prediction: str, golds: Sequence[str]) -> float:
    return max((_f1_single(prediction, g) for g in golds), default=0.0)


@dataclass(frozen=True)
class Score:
    refused: bool
    em: float  # 0 for refusals and for unanswerable questions
    f1: float
    made_up: bool  # gave an answer to an unanswerable question
    wrong_answer: bool  # answered an answerable question with token F1 below the threshold


WRONG_F1_THRESHOLD = 0.5


def score_answer(answer: str, golds: Sequence[str], is_impossible: bool) -> Score:
    refused = is_refusal(answer)
    if is_impossible:
        return Score(refused=refused, em=0.0, f1=0.0, made_up=not refused, wrong_answer=False)
    if refused:
        return Score(refused=True, em=0.0, f1=0.0, made_up=False, wrong_answer=False)
    em = exact_match(answer, golds)
    f = f1(answer, golds)
    return Score(refused=False, em=em, f1=f, made_up=False, wrong_answer=f < WRONG_F1_THRESHOLD)
