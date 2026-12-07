"""Sample development-set failures for error analysis and build review.csv.

Usage:
  python -m wrong_answers.failures sample   # writes results/failures_dev_sample.jsonl
  python -m wrong_answers.failures review   # merges labels/ai_failure_labels.json -> review.csv

A failure is a made-up answer (unanswerable), an unnecessary refusal
(answerable), or a wrong answer with token F1 < 0.5 (answerable). The sample is
seeded and stratified across setups. Labels in labels/ai_failure_labels.json
were assigned by an AI model, not by a person; review.csv carries an empty
human_label column for the owner to fill in.
"""

from __future__ import annotations

import csv
import json
import random
import sys

from .config import OUTPUT_DIR, PROJECT_ROOT, RESULTS_DIR, load_experiment
from .metrics import Record, add_scores, read_jsonl

FROZEN = PROJECT_ROOT / "configs" / "frozen.json"
SAMPLE = RESULTS_DIR / "failures_dev_sample.jsonl"
LABELS = PROJECT_ROOT / "labels" / "ai_failure_labels.json"
REVIEW = PROJECT_ROOT / "review.csv"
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
    with REVIEW.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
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
                    "",
                    "",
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
        f"Labels assigned by {meta['label_source']}; not reviewed by a person. "
        "See review.csv.",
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


if __name__ == "__main__":
    {"sample": sample, "review": review}[sys.argv[1]]()
