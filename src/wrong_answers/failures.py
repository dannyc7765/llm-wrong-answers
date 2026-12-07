"""Sample development-set failures for error analysis and build review.csv.

Usage:
  python -m wrong_answers.failures sample     # writes results/failures_dev_sample.jsonl
  python -m wrong_answers.failures review     # AI labels -> results/failure_review.csv
  python -m wrong_answers.failures agreement  # AI vs. owner labels -> failure_review.md

A failure is a made-up answer (unanswerable), an unnecessary refusal
(answerable), or a wrong answer with token F1 < 0.5 (answerable). The sample is
seeded and stratified across setups. Labels in labels/ai_failure_labels.json
were assigned by an AI model, not by a person. The human_label and human_note
columns of results/failure_review.csv hold the owner's own labels; `review`
keeps them when it rebuilds the file.
"""

from __future__ import annotations

import csv
import json
import random
import sys

from .config import OUTPUT_DIR, PROJECT_ROOT, RESULTS_DIR, load_experiment
from .metrics import Record, add_scores, read_jsonl
from .stats import cohen_kappa

FROZEN = PROJECT_ROOT / "configs" / "frozen.json"
SAMPLE = RESULTS_DIR / "failures_dev_sample.jsonl"
LABELS = PROJECT_ROOT / "labels" / "ai_failure_labels.json"
REVIEW = RESULTS_DIR / "failure_review.csv"
REVIEW_MD = RESULTS_DIR / "failure_review.md"
# The owner's own account of how blind their labeling was (AI-LOG.md, 2026-12-07).
BLINDNESS = (
    "The owner labeled all 50 items in a sheet that hid Claude's labels, but had "
    "briefly seen the AI-labeled file before labeling, so the comparison is not "
    "strictly blind."
)
PER_SETUP = {"A": 13, "B": 13, "C": 12, "D": 12}
SEED = 7

# Label set, fixed before looking at the sampled failures.
CATEGORIES = {
    "distractor_answer": "Unanswerable; answered with a span that fits a near-miss "
    "version of the question (a changed entity, negation or detail).",
    "invented_from_memory": "Unanswerable; no relevant text in view, answer from world "
    "knowledge or a guess.",
    "wrong_span": "Answerable and the answer was in view; picked a different span.",
    "closed_book_wrong": "Answerable, no passage in view (A/B); wrong guess.",
    "retrieval_miss": "Setup D; the source paragraph was not retrieved, which explains the error.",
    "unnecessary_refusal": "Answerable and the answer was in view; refused anyway.",
    "reasonable_refusal": "Answerable but the answer was not in view (A/B); refusing was sensible.",
    "scored_wrong_but_ok": "The answer is acceptable; EM/F1 misses it (paraphrase, extra "
    "words, format).",
    "dataset_issue": "The gold label looks wrong or the question is ambiguous.",
}


def failure_type(r: Record) -> str | None:
    if r["is_impossible"]:
        return "made_up" if r["s_made_up"] else None
    if r["s_refused"]:
        return "refusal"
    return "wrong_answer" if r["s_wrong"] else None


def sample() -> None:
    exp = load_experiment(FROZEN)
    rng = random.Random(SEED)
    picked: list[Record] = []
    for run in exp.runs:
        recs = add_scores(read_jsonl(OUTPUT_DIR / "dev" / f"{run.name}.jsonl"))
        fails = sorted((r for r in recs if failure_type(r)), key=lambda r: r["qid"])
        n = min(PER_SETUP[run.setup], len(fails))
        picked.extend(rng.sample(fails, n))
    with SAMPLE.open("w", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(picked, 1):
            row = {
                "item": i,
                "setup": r["setup"],
                "qid": r["qid"],
                "article": r["article"],
                "question": r["question"],
                "gold_answers": sorted(set(r["answers"])),
                "is_impossible": r["is_impossible"],
                "model_answer": r["answer"],
                "failure_type": failure_type(r),
                "f1": round(r["s_f1"], 3),
                "source_retrieved": r["gold_pid"] in r["passage_pids"],
                "passage_texts": r["passage_texts"],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(picked)} failures to {SAMPLE}")


def review() -> None:
    rows = read_jsonl(SAMPLE)
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    meta = labels["_meta"]
    by_item = {int(k): v for k, v in labels["labels"].items()}
    if set(by_item) != {r["item"] for r in rows}:
        raise SystemExit("labels do not cover exactly the sampled items")
    # Keep the owner's labels if the file already exists.
    human: dict[int, tuple[str, str]] = {}
    if REVIEW.exists():
        with REVIEW.open(encoding="utf-8", newline="") as f:
            for old in csv.DictReader(f):
                human[int(old["item"])] = (old["human_label"], old["human_note"])
    with REVIEW.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "item",
                "setup",
                "qid",
                "question",
                "gold_answers",
                "model_answer",
                "failure_type",
                "ai_label",
                "ai_note",
                "label_source",
                "human_label",
                "human_note",
            ]
        )
        for r in rows:
            lab = by_item[r["item"]]
            if lab["label"] not in CATEGORIES:
                raise SystemExit(f"unknown label {lab['label']}")
            w.writerow(
                [
                    r["item"],
                    r["setup"],
                    r["qid"],
                    r["question"],
                    " | ".join(r["gold_answers"]) or "(unanswerable)",
                    r["model_answer"],
                    r["failure_type"],
                    lab["label"],
                    lab["note"],
                    meta["label_source"],
                    *human.get(r["item"], ("", "")),
                ]
            )
    counts: dict[str, int] = {}
    for v in by_item.values():
        counts[v["label"]] = counts.get(v["label"], 0) + 1
    lines = [
        "# Development failure categories (AI-assigned labels)",
        "",
        f"{len(rows)} failures sampled with seed {SEED} from the frozen setups on the dev set "
        f"({', '.join(f'{k}: {v}' for k, v in PER_SETUP.items())}). "
        f"Labels assigned by {meta['label_source']}. The owner's own labels and the "
        "agreement with these are in failure_review.md and failure_review.csv.",
        "",
        "| Label | Count | Meaning |",
        "|---|---|---|",
    ]
    for k, desc in CATEGORIES.items():
        lines.append(f"| {k} | {counts.get(k, 0)} | {desc} |")
    (RESULTS_DIR / "failure_categories.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {REVIEW} and results/failure_categories.md")


def agreement() -> None:
    """Compare AI labels with the owner's labels in failure_review.csv."""
    with REVIEW.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if any(r["human_label"] not in CATEGORIES for r in rows):
        raise SystemExit("every row needs a human_label from CATEGORIES")
    ai = [r["ai_label"] for r in rows]
    hu = [r["human_label"] for r in rows]
    n = len(rows)
    agree = sum(a == h for a, h in zip(ai, hu, strict=True))
    kappa = cohen_kappa(ai, hu)
    used = [k for k in CATEGORIES if k in ai or k in hu]
    lines = [
        "# Failure labels: AI vs. owner",
        "",
        f"Generated by `python -m wrong_answers.failures agreement` from "
        f"`results/failure_review.csv` ({n} development failures).",
        "",
        BLINDNESS,
        "",
        f"- Agreement: {agree} of {n} ({100 * agree / n:.1f}%)",
        f"- Cohen's kappa: {kappa:.2f} (n = {n}; no confidence interval)",
        "",
        "## Label counts",
        "",
        "| Label | AI | Owner |",
        "|---|---|---|",
        *[f"| {k} | {ai.count(k)} | {hu.count(k)} |" for k in used],
        "",
        "## Confusion table (rows: AI label, columns: owner label)",
        "",
        "| AI label \\ owner label | " + " | ".join(used) + " |",
        "|---" * (len(used) + 1) + "|",
    ]
    for a in used:
        cells = [
            str(sum(1 for x, y in zip(ai, hu, strict=True) if x == a and y == h)) for h in used
        ]
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"## Disagreements ({n - agree})",
        "",
        "| Item | Setup | Question | Model answer | AI label | Owner label | Owner note |",
        "|---|---|---|---|---|---|---|",
    ]

    def cell(text: str) -> str:
        return text.replace("|", "\\|").replace("\n", " ")

    for r in rows:
        if r["ai_label"] != r["human_label"]:
            lines.append(
                f"| {r['item']} | {r['setup']} | {cell(r['question'])} | "
                f"{cell(r['model_answer'])} | {r['ai_label']} | {r['human_label']} | "
                f"{cell(r['human_note'])} |"
            )
    REVIEW_MD.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {REVIEW_MD}: agreement {agree}/{n}, kappa {kappa:.2f}")


if __name__ == "__main__":
    {"sample": sample, "review": review, "agreement": agreement}[sys.argv[1]]()
