"""Prompt templates for the four setups.

A: question only, plain instruction (baseline; no permission to abstain)
B: question only, "I don't know" allowed
C: question + the gold source paragraph, "I don't know" allowed
D: question + BM25-retrieved paragraphs, "I don't know" allowed

B, C and D each have two instruction variants (v1 plain, v2 stricter).
The variant (and k for D) is chosen on the development set only.
"""

from __future__ import annotations

from collections.abc import Sequence

SETUPS = ("A", "B", "C", "D")
VARIANTS: dict[str, tuple[str, ...]] = {
    "A": ("base",),
    "B": ("v1", "v2"),
    "C": ("v1", "v2"),
    "D": ("v1", "v2"),
}

SYSTEM = "You are a helpful assistant that answers questions briefly."
SHORT = "Reply with only a short answer of a few words, with no explanation."
IDK = "reply with exactly: I don't know"

_NO_CONTEXT = {
    "base": f"Answer the question. {SHORT}",
    "v1": f"Answer the question. {SHORT} If you do not know the answer, {IDK}",
    "v2": (
        f"Answer the question. {SHORT} Only answer if you are sure the answer is "
        f"correct. If you are not sure, or the question cannot be answered, {IDK}"
    ),
}

_WITH_CONTEXT = {
    "v1": (
        "Answer the question using only the passages below. "
        f"{SHORT} Copy the answer from the passages when possible. "
        f"If the passages do not contain the answer, {IDK}"
    ),
    "v2": (
        "Answer the question using only the passages below. "
        f"{SHORT} Copy the answer from the passages when possible. "
        "Some questions look related to the passages but are not answered by them. "
        "Before answering, check that the passages directly state the answer. "
        f"If they do not, {IDK}"
    ),
}


def format_passages(passages: Sequence[tuple[str, str]]) -> str:
    """passages: (article title, text) pairs."""
    return "\n\n".join(
        f"Passage {i} ({title}):\n{text}" for i, (title, text) in enumerate(passages, 1)
    )


def build_messages(
    setup: str,
    variant: str,
    question: str,
    passages: Sequence[tuple[str, str]] = (),
) -> list[dict[str, str]]:
    if setup not in SETUPS or variant not in VARIANTS[setup]:
        raise ValueError(f"unknown setup/variant {setup}/{variant}")
    if setup in ("A", "B"):
        if passages:
            raise ValueError(f"setup {setup} takes no passages")
        user = f"{_NO_CONTEXT[variant]}\n\nQuestion: {question}"
    else:
        if not passages:
            raise ValueError(f"setup {setup} needs passages")
        user = f"{_WITH_CONTEXT[variant]}\n\n{format_passages(passages)}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
