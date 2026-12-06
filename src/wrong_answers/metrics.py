"""Score raw output records and aggregate them into metrics with bootstrap CIs."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .scoring import is_refusal_exact, score_answer
from .stats import Interval, bootstrap_paired_diff, bootstrap_ratio, cluster_sums

Record = dict[str, Any]

# name -> (numerator(record), denominator(record)); each metric is sum(num)/sum(den).
MetricFn = Callable[[Record], float]
METRICS: dict[str, tuple[MetricFn, MetricFn]] = {
    "made_up_rate": (lambda r: r["s_made_up"], lambda r: r["is_impossible"]),
    "refusal_rate_answerable": (lambda r: r["s_refused"], lambda r: not r["is_impossible"]),
    "em": (lambda r: r["s_em"], lambda r: not r["is_impossible"]),
    "f1": (lambda r: r["s_f1"], lambda r: not r["is_impossible"]),
    "wrong_rate_answerable": (lambda r: r["s_wrong"], lambda r: not r["is_impossible"]),
    "made_up_rate_exact": (lambda r: r["s_made_up_exact"], lambda r: r["is_impossible"]),
    "confident_wrong_rate": (lambda r: r["s_made_up"] or r["s_wrong"], lambda r: True),
}

METRIC_LABELS = {
    "made_up_rate": "Made-up answers (unanswerable)",
    "made_up_rate_exact": "Made-up answers, exact-phrase refusal rule (sensitivity)",
    "refusal_rate_answerable": "Refusals (answerable)",
    "em": "Exact match (answerable)",
    "f1": "Token F1 (answerable)",
    "wrong_rate_answerable": "Wrong answers, F1<0.5 (answerable)",
    "confident_wrong_rate": "All confident wrong answers (secondary)",
}


def read_jsonl(path: Path) -> list[Record]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def add_scores(records: Sequence[Record]) -> list[Record]:
    """Return copies of the records with s_* score fields added."""
    out = []
    for r in records:
        s = score_answer(r["answer"], r["answers"], r["is_impossible"])
        out.append(
            {
                **r,
                "s_refused": s.refused,
                "s_em": s.em,
                "s_f1": s.f1,
                "s_made_up": s.made_up,
                "s_wrong": s.wrong_answer,
                "s_made_up_exact": r["is_impossible"] and not is_refusal_exact(r["answer"]),
            }
        )
    return out


def _arrays(records: Sequence[Record], metric: str, articles: Sequence[str]) -> tuple[Any, Any]:
    num_fn, den_fn = METRICS[metric]
    num = [float(num_fn(r)) * float(den_fn(r)) for r in records]
    den = [float(den_fn(r)) for r in records]
    return cluster_sums(num, den, [r["article"] for r in records], articles)


@dataclass(frozen=True)
class MetricRow:
    run: str
    metric: str
    interval: Interval
    n: int  # number of questions in the denominator


def point(records: Sequence[Record], metric: str) -> float:
    num_fn, den_fn = METRICS[metric]
    den = sum(float(den_fn(r)) for r in records)
    num = sum(float(num_fn(r)) * float(den_fn(r)) for r in records)
    return num / den if den else float("nan")


def metric_table(
    runs: dict[str, list[Record]], metrics: Sequence[str], n_boot: int, seed: int
) -> list[MetricRow]:
    rows = []
    for name, recs in runs.items():
        articles = sorted({r["article"] for r in recs})
        for m in metrics:
            cn, cd = _arrays(recs, m, articles)
            rows.append(MetricRow(name, m, bootstrap_ratio(cn, cd, n_boot, seed), int(cd.sum())))
    return rows


def paired(a: list[Record], b: list[Record], metric: str, n_boot: int, seed: int) -> Interval:
    """CI for metric(a) - metric(b); a and b must cover the same questions."""
    a_sorted = sorted(a, key=lambda r: r["qid"])
    b_sorted = sorted(b, key=lambda r: r["qid"])
    if [r["qid"] for r in a_sorted] != [r["qid"] for r in b_sorted]:
        raise ValueError("paired comparison needs the same questions in both runs")
    articles = sorted({r["article"] for r in a_sorted})
    return bootstrap_paired_diff(
        _arrays(a_sorted, metric, articles), _arrays(b_sorted, metric, articles), n_boot, seed
    )


def dev_score(records: Sequence[Record]) -> float:
    """Pre-registered tuning criterion: mean of answerable F1 and correct-refusal rate
    on unanswerable questions (= 1 - made-up rate). Refusing everything scores 0.5."""
    return 0.5 * point(records, "f1") + 0.5 * (1 - point(records, "made_up_rate"))
