"""Run the model for every run in a config on one split; write raw JSONL.

Usage:
  python -m wrong_answers.run --split dev --config configs/dev_grid.json
  python -m wrong_answers.run --split test --config configs/frozen.json

Each output line holds the question, the raw model text, the cleaned answer,
the retrieved passage ids, the full config and the git commit. Runs resume:
questions already in the output file are skipped.

The test split only runs from configs/frozen.json, on a clean tree whose HEAD
carries the 'frozen-config' tag, so the test set is run once with a fixed setup.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import (
    OUTPUT_DIR,
    PROJECT_ROOT,
    RAW_SQUAD,
    SPLIT_DIR,
    ExperimentConfig,
    RunSpec,
    git_commit,
    git_tags_at_head,
    load_experiment,
)
from .data import Paragraph, Question, load_squad, read_questions
from .prompts import build_messages
from .scoring import clean_output

FROZEN_TAG = "frozen-config"


def load_retrieval(path: Path) -> dict[str, list[str]]:
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["qid"]: r["pids"] for r in rows}


def passages_for(
    run: RunSpec, q: Question, retrieved: dict[str, list[str]], paras: dict[str, Paragraph]
) -> list[Paragraph]:
    if run.setup == "C":
        return [paras[q.pid]]
    if run.setup == "D":
        assert run.k is not None
        return [paras[pid] for pid in retrieved[q.qid][: run.k]]
    return []


def done_qids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["qid"] for line in f if line.strip()}


def check_test_allowed(config_path: Path) -> None:
    if config_path.resolve() != (PROJECT_ROOT / "configs" / "frozen.json").resolve():
        raise SystemExit("test split runs only with configs/frozen.json")
    commit = git_commit()
    if commit.endswith("-dirty") or commit == "unknown":
        raise SystemExit("test split needs a clean git tree")
    if FROZEN_TAG not in git_tags_at_head():
        raise SystemExit(f"HEAD must carry the '{FROZEN_TAG}' tag to run the test split")


def run_one(
    model: Any,
    exp: ExperimentConfig,
    run: RunSpec,
    split: str,
    questions: list[Question],
    retrieved: dict[str, list[str]],
    paras: dict[str, Paragraph],
    commit: str,
) -> None:
    out_path = OUTPUT_DIR / split / f"{run.name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen = done_qids(out_path)
    todo = [q for q in questions if q.qid not in seen]
    print(f"[{split}] {run.name}: {len(todo)} to do, {len(seen)} done", flush=True)
    with out_path.open("a", encoding="utf-8", newline="\n") as f:
        for i, q in enumerate(todo, 1):
            ps = passages_for(run, q, retrieved, paras)
            msgs = build_messages(
                run.setup, run.variant, q.question, [(p.article, p.text) for p in ps]
            )
            t0 = time.perf_counter()
            raw, n_prompt = model.generate(msgs)
            rec = {
                "qid": q.qid,
                "split": split,
                "article": q.article,
                "gold_pid": q.pid,
                "question": q.question,
                "answers": list(q.answers),
                "is_impossible": q.is_impossible,
                "setup": run.setup,
                "variant": run.variant,
                "k": run.k,
                "passage_pids": [p.pid for p in ps],
                "passage_titles": [p.article for p in ps],
                "passage_texts": [p.text for p in ps],
                "raw_output": raw,
                "answer": clean_output(raw),
                "prompt_tokens": n_prompt,
                "seconds": round(time.perf_counter() - t0, 3),
                "model": exp.model.name,
                "model_revision": exp.model.revision,
                "config": exp.raw,
                "git_commit": commit,
                "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"  {run.name} {i}/{len(todo)}", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument(
        "--limit", type=int, default=None, help="only the first N questions (smoke test)"
    )
    ap.add_argument("--only", default=None, help="only the run with this name")
    args = ap.parse_args(argv)

    if args.split == "test":
        check_test_allowed(args.config)
    exp = load_experiment(args.config)
    commit = git_commit()
    questions = read_questions(SPLIT_DIR / f"{args.split}.jsonl")
    if args.limit:
        questions = questions[: args.limit]
    retrieved = load_retrieval(OUTPUT_DIR / args.split / "retrieval.jsonl")
    _, paragraphs = load_squad(RAW_SQUAD)
    paras = {p.pid: p for p in paragraphs}

    from .model import LocalModel

    model = LocalModel(exp.model)
    for run in exp.runs:
        if args.only and run.name != args.only:
            continue
        run_one(model, exp, run, args.split, questions, retrieved, paras, commit)


if __name__ == "__main__":
    main()
