"""Download SQuAD 2.0 dev, build the article-level split, and run BM25 retrieval.

Usage: python -m wrong_answers.prepare
Writes data/splits/{dev,test}.jsonl, data/splits/manifest.json and
outputs/{dev,test}/retrieval.jsonl (top-10 paragraph ids per question).
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import DATA_CONFIG, OUTPUT_DIR, RAW_SQUAD, SPLIT_DIR, load_json
from .data import Paragraph, Question, download_squad_dev, load_squad, sha256_of, write_questions
from .retrieval import BM25
from .split import make_splits

TOP_N = 10


def retrieve_all(
    questions: list[Question], paragraphs: list[Paragraph], k1: float, b: float, top_n: int
) -> list[dict[str, object]]:
    index = BM25([p.text for p in paragraphs], k1=k1, b=b)
    rows: list[dict[str, object]] = []
    for q in questions:
        hits = index.top_k(q.question, top_n)
        rows.append(
            {
                "qid": q.qid,
                "gold_pid": q.pid,
                "pids": [paragraphs[i].pid for i, _ in hits],
                "scores": [round(s, 4) for _, s in hits],
            }
        )
    return rows


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    cfg = load_json(DATA_CONFIG)
    download_squad_dev(RAW_SQUAD)
    questions, paragraphs = load_squad(RAW_SQUAD)
    dev, test = make_splits(
        questions,
        n_dev=cfg["n_dev"],
        n_test=cfg["n_test"],
        dev_article_fraction=cfg["dev_article_fraction"],
        seed=cfg["seed"],
    )
    write_questions(SPLIT_DIR / "dev.jsonl", dev)
    write_questions(SPLIT_DIR / "test.jsonl", test)
    manifest = {
        "source": "SQuAD 2.0 dev-v2.0.json",
        "sha256": sha256_of(RAW_SQUAD),
        "config": cfg,
        "dev_articles": sorted({q.article for q in dev}),
        "test_articles": sorted({q.article for q in test}),
        "n_dev": len(dev),
        "n_test": len(test),
        "n_corpus_paragraphs": len(paragraphs),
    }
    (SPLIT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for name, qs in (("dev", dev), ("test", test)):
        rows = retrieve_all(qs, paragraphs, cfg["bm25_k1"], cfg["bm25_b"], TOP_N)
        write_jsonl(OUTPUT_DIR / name / "retrieval.jsonl", rows)
    print(f"dev={len(dev)} test={len(test)} corpus={len(paragraphs)} paragraphs")


if __name__ == "__main__":
    main()
