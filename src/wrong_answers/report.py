"""Rebuild every table, chart and the demo page from saved outputs.

Usage: python -m wrong_answers.report
Needs only outputs/, data/splits/ and configs/ (no model, no raw dataset).
Writes results/*.md, results/*.csv, results/figures/*.png and demo/index.html.
"""

from __future__ import annotations

import csv
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import OUTPUT_DIR, PROJECT_ROOT, RESULTS_DIR, load_experiment, load_json  # noqa: E402
from .metrics import (  # noqa: E402
    METRIC_LABELS,
    Record,
    add_scores,
    metric_table,
    paired,
    point,
    read_jsonl,
)
from .retrieval import recall_at_k  # noqa: E402
from .scoring import REFUSAL_PHRASES, WHOLE_ANSWER_REFUSALS  # noqa: E402

FROZEN = PROJECT_ROOT / "configs" / "frozen.json"
SETUP_NAMES = {
    "A": "A: question only",
    "B": "B: question only + IDK allowed",
    "C": "C: gold passage + IDK allowed",
    "D": "D: BM25 passages + IDK allowed",
}
MAIN_METRICS = ["made_up_rate", "refusal_rate_answerable", "em", "f1", "confident_wrong_rate"]
SENSITIVITY_METRICS = ["made_up_rate", "made_up_rate_exact"]
PAIRS_METRICS = ["made_up_rate", "refusal_rate_answerable", "f1", "confident_wrong_rate"]


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def load_runs(split: str) -> dict[str, list[Record]]:
    exp = load_experiment(FROZEN)
    runs: dict[str, list[Record]] = {}
    for run in exp.runs:
        path = OUTPUT_DIR / split / f"{run.name}.jsonl"
        runs[run.setup] = add_scores(read_jsonl(path))
    return runs


def check_runs(runs: dict[str, list[Record]], expected: int) -> None:
    for setup, recs in runs.items():
        qids = {r["qid"] for r in recs}
        if len(recs) != expected or len(qids) != expected:
            raise SystemExit(
                f"setup {setup}: {len(recs)} records / {len(qids)} unique, expected {expected}"
            )
        commits = {r["git_commit"] for r in recs}
        if any(c.endswith("-dirty") or c == "unknown" for c in commits):
            raise SystemExit(f"setup {setup}: outputs from a dirty or unknown commit: {commits}")


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main_table(runs: dict[str, list[Record]], split: str, n_boot: int, seed: int) -> list[str]:
    rows = metric_table(runs, MAIN_METRICS, n_boot, seed)
    by = {(r.run, r.metric): r for r in rows}
    write_csv(
        RESULTS_DIR / f"{split}_metrics.csv",
        ["setup", "metric", "point", "ci_low", "ci_high", "n"],
        [
            [
                r.run,
                r.metric,
                round(r.interval.point, 4),
                round(r.interval.low, 4),
                round(r.interval.high, 4),
                r.n,
            ]
            for r in rows
        ],
    )
    head = "| Setup | " + " | ".join(METRIC_LABELS[m] for m in MAIN_METRICS) + " |"
    lines = [head, "|---" * (len(MAIN_METRICS) + 1) + "|"]
    for setup in sorted(runs):
        cells = []
        for m in MAIN_METRICS:
            iv = by[(setup, m)].interval
            cells.append(f"{pct(iv.point)} [{pct(iv.low)}, {pct(iv.high)}]")
        lines.append(f"| {SETUP_NAMES[setup]} | " + " | ".join(cells) + " |")
    n_ans = by[(sorted(runs)[0], "f1")].n
    n_un = by[(sorted(runs)[0], "made_up_rate")].n
    n_art = len({r["article"] for r in next(iter(runs.values()))})
    lines.append("")
    lines.append(
        f"Percent, with 95% bootstrap CIs resampling the {n_art} articles ({n_boot} resamples). "
        f"{n_ans} answerable and {n_un} unanswerable questions. "
        "A made-up answer is any non-refusal on an unanswerable question; "
        "a wrong answer is a non-refusal with token F1 < 0.5 on an answerable question; "
        "'all confident wrong answers' counts both, over all questions. "
        "Headline metric: made-up rate, read together with the refusal rate on answerable "
        "questions (its cost), as in the chart. 'All confident wrong answers' is secondary: "
        "token F1 < 0.5 against SQuAD gold spans undercounts correct paraphrases, especially "
        "for closed-book setups A and B, so part of it is a scoring artifact."
    )
    return lines


def sensitivity_table(
    runs: dict[str, list[Record]], split: str, n_boot: int, seed: int
) -> list[str]:
    """Made-up rate under the primary phrase-list rule vs. the exact-phrase rule."""
    rows = metric_table(runs, SENSITIVITY_METRICS, n_boot, seed)
    by = {(r.run, r.metric): r.interval for r in rows}
    write_csv(
        RESULTS_DIR / f"{split}_sensitivity.csv",
        ["setup", "metric", "point", "ci_low", "ci_high"],
        [
            [
                r.run,
                r.metric,
                round(r.interval.point, 4),
                round(r.interval.low, 4),
                round(r.interval.high, 4),
            ]
            for r in rows
        ],
    )
    lines = [
        "| Setup | Made-up rate, phrase-list rule (primary) | Made-up rate, exact-phrase rule |",
        "|---|---|---|",
    ]
    for setup in sorted(runs):
        cells = []
        for m in SENSITIVITY_METRICS:
            iv = by[(setup, m)]
            cells.append(f"{pct(iv.point)} [{pct(iv.low)}, {pct(iv.high)}]")
        lines.append(f"| {SETUP_NAMES[setup]} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "Exact-phrase rule: an answer counts as a refusal only if it is exactly "
        '"I don\'t know" (after SQuAD normalization) or empty. Same saved outputs, no re-run.'
    )
    return lines


def paired_table(runs: dict[str, list[Record]], split: str, n_boot: int, seed: int) -> list[str]:
    lines = [
        "| Comparison | Metric | Difference (pp) | 95% CI | CI excludes 0 |",
        "|---|---|---|---|---|",
    ]
    rows: list[list[object]] = []
    for a, b in combinations(sorted(runs), 2):
        for m in PAIRS_METRICS:
            iv = paired(runs[b], runs[a], m, n_boot, seed)
            excl = iv.low > 0 or iv.high < 0
            rows.append(
                [f"{b}-{a}", m, round(iv.point, 4), round(iv.low, 4), round(iv.high, 4), excl]
            )
            lines.append(
                f"| {b} minus {a} | {METRIC_LABELS[m]} | {100 * iv.point:+.1f} | "
                f"[{100 * iv.low:+.1f}, {100 * iv.high:+.1f}] | {'yes' if excl else 'no'} |"
            )
    write_csv(
        RESULTS_DIR / f"{split}_paired.csv",
        ["comparison", "metric", "diff", "ci_low", "ci_high", "ci_excludes_0"],
        rows,
    )
    return lines


def retrieval_table(split: str, k_used: int | None) -> list[str]:
    rows = read_jsonl(OUTPUT_DIR / split / "retrieval.jsonl")
    qs = {r["qid"]: r for r in read_jsonl(PROJECT_ROOT / "data" / "splits" / f"{split}.jsonl")}
    groups = {
        "all": rows,
        "answerable": [r for r in rows if not qs[r["qid"]]["is_impossible"]],
        "unanswerable": [r for r in rows if qs[r["qid"]]["is_impossible"]],
    }
    ks = [1, 3, 5, 10]
    out_rows: list[list[object]] = []
    lines = ["| Questions | n | " + " | ".join(f"Recall@{k}" for k in ks) + " |", "|---" * 6 + "|"]
    for g, rs in groups.items():
        vals = [recall_at_k([r["pids"] for r in rs], [r["gold_pid"] for r in rs], k) for k in ks]
        out_rows.append([g, len(rs), *[round(v, 4) for v in vals]])
        lines.append(f"| {g} | {len(rs)} | " + " | ".join(pct(v) for v in vals) + " |")
    write_csv(
        RESULTS_DIR / f"{split}_retrieval.csv",
        ["questions", "n", *[f"recall@{k}" for k in ks]],
        out_rows,
    )
    lines.append("")
    lines.append(
        "Recall@k = percent of questions whose source paragraph is in the top k BM25 results "
        "over all 1,204 SQuAD 2.0 dev paragraphs. For unanswerable questions the 'source' is the "
        f"paragraph the question was written against. Setup D uses k = {k_used}."
    )
    return lines


def d_by_retrieval(runs: dict[str, list[Record]]) -> list[str]:
    """Setup D results split by whether the source paragraph was retrieved."""
    if "D" not in runs:
        return []
    lines = [
        "| Source paragraph retrieved? | Answerable n | F1 | Refusals | Unanswerable n | Made-up |",
        "|---|---|---|---|---|---|",
    ]
    for hit in (True, False):
        rs = [r for r in runs["D"] if (r["gold_pid"] in r["passage_pids"]) == hit]
        ans = [r for r in rs if not r["is_impossible"]]
        una = [r for r in rs if r["is_impossible"]]

        def fmt(recs: list[Record], m: str) -> str:
            return pct(point(recs, m)) if recs else "n/a"

        lines.append(
            f"| {'yes' if hit else 'no'} | {len(ans)} | {fmt(ans, 'f1')} | "
            f"{fmt(ans, 'refusal_rate_answerable')} | {len(una)} | {fmt(una, 'made_up_rate')} |"
        )
    lines.append("")
    lines.append("Descriptive only (no CIs); the groups are not random samples.")
    return lines


EXAMPLE_RULES: list[tuple[str, str]] = [
    ("D", "made_up_source_retrieved"),
    ("C", "unnecessary_refusal"),
    ("B", "made_up"),
]


def examples(runs: dict[str, list[Record]]) -> list[str]:
    """One example per rule: the first matching question by question id (ids are
    hex hashes, so this order is effectively arbitrary but fixed, not hand-picked)."""
    lines: list[str] = []
    for setup, rule in EXAMPLE_RULES:
        if setup not in runs:
            continue
        recs = sorted(runs[setup], key=lambda r: r["qid"])
        if rule == "made_up_source_retrieved":
            match = [r for r in recs if r["s_made_up"] and r["gold_pid"] in r["passage_pids"]]
            title = "Setup D made up an answer although the source paragraph was retrieved"
        elif rule == "unnecessary_refusal":
            match = [r for r in recs if not r["is_impossible"] and r["s_refused"]]
            title = "Setup C refused although it was given the paragraph with the answer"
        else:
            match = [r for r in recs if r["s_made_up"]]
            title = "Setup B answered an unanswerable question despite being allowed to say IDK"
        lines.append(f"### {title}")
        lines.append("")
        # Denominator: the questions on which this failure can happen.
        answerable = rule == "unnecessary_refusal"
        n_pool = sum(1 for r in recs if r["is_impossible"] != answerable)
        pool = "answerable" if answerable else "unanswerable"
        lines.append(f"{setup}: {len(match)} of {n_pool} {pool} questions match this pattern.")
        lines.append("")
        if not match:
            continue
        r = match[0]
        others = {
            s: next(x for x in runs[s] if x["qid"] == r["qid"])["answer"] for s in sorted(runs)
        }
        gold = " / ".join(sorted(set(r["answers"]))) or "(none: unanswerable from its paragraph)"
        lines.append(f"- Question ({r['qid']}, article {r['article']}): {r['question']}")
        lines.append(f"- Gold answer: {gold}")
        lines.append(f"- Model answer ({setup}): {r['answer']}")
        lines.append("- All four setups: " + "; ".join(f"{s}: {a}" for s, a in others.items()))
        if r["gold_pid"] in r["passage_pids"]:
            src = r["passage_texts"][r["passage_pids"].index(r["gold_pid"])]
            lines.append(f"- Source paragraph, as the model saw it: {src}")
        lines.append("")
    return lines


def tradeoff_chart(split: str) -> Path:
    rows = list(csv.DictReader((RESULTS_DIR / f"{split}_metrics.csv").open(encoding="utf-8")))
    get = {(r["setup"], r["metric"]): r for r in rows}
    setups = sorted({r["setup"] for r in rows})
    fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=150)
    colors = {"A": "#6b7280", "B": "#2563eb", "C": "#059669", "D": "#d97706"}
    for s in setups:
        x = get[(s, "refusal_rate_answerable")]
        y = get[(s, "made_up_rate")]
        xp, yp = 100 * float(x["point"]), 100 * float(y["point"])
        ax.errorbar(
            xp,
            yp,
            xerr=[[xp - 100 * float(x["ci_low"])], [100 * float(x["ci_high"]) - xp]],
            yerr=[[yp - 100 * float(y["ci_low"])], [100 * float(y["ci_high"]) - yp]],
            fmt="o",
            color=colors.get(s, "black"),
            capsize=3,
            markersize=7,
            label=SETUP_NAMES[s],
        )
        ax.annotate(
            s, (xp, yp), textcoords="offset points", xytext=(7, 5), fontsize=11, weight="bold"
        )
    ax.set_xlabel("Refusals on answerable questions (%)  — cost")
    ax.set_ylabel("Made-up answers on unanswerable questions (%)  — harm")
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"Made-up answers vs. unnecessary refusals ({split} set, 95% CIs)", fontsize=10)
    fig.tight_layout()
    out = RESULTS_DIR / "figures" / f"{split}_tradeoff.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def check_refusal_rule_frozen(frozen: dict[str, object]) -> None:
    """Fail if the refusal rule in scoring.py differs from the one frozen in the config."""
    if frozen.get("refusal_phrases") != list(REFUSAL_PHRASES) or frozen.get(
        "whole_answer_refusals"
    ) != sorted(WHOLE_ANSWER_REFUSALS):
        raise SystemExit("refusal rule in scoring.py differs from configs/frozen.json")


def build_split(split: str, expected: int) -> None:
    frozen = load_json(FROZEN)
    check_refusal_rule_frozen(frozen)
    n_boot, seed = frozen["n_boot"], frozen["bootstrap_seed"]
    runs = load_runs(split)
    check_runs(runs, expected)
    k_used = next((r["k"] for r in frozen["runs"] if r["setup"] == "D"), None)
    commits = sorted({r["git_commit"] for recs in runs.values() for r in recs})
    lines = [
        f"# Results: {split} set",
        "",
        f"Generated by `python -m wrong_answers.report` from `outputs/{split}/`. "
        f"Model outputs come from git commit(s): {', '.join(commits)}.",
        "",
        "## Main metrics",
        "",
        *main_table(runs, split, n_boot, seed),
        "",
        "## Sensitivity check: refusal rule",
        "",
        *sensitivity_table(runs, split, n_boot, seed),
        "",
        "## Paired differences (same questions, same article resamples)",
        "",
        *paired_table(runs, split, n_boot, seed),
        "",
        "No correction for multiple comparisons is applied; "
        "read CIs that barely exclude 0 with care.",
        "",
        "## Retrieval",
        "",
        *retrieval_table(split, k_used),
        "",
        "## Setup D by retrieval success",
        "",
        *d_by_retrieval(runs),
        "",
        "## Failure examples (selected by fixed rule, see report.examples)",
        "",
        *examples(runs),
    ]
    (RESULTS_DIR / f"{split}_results.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
    tradeoff_chart(split)
    print(f"wrote results for {split}")


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    build_split("dev", 200)
    if all(
        (OUTPUT_DIR / "test" / f"{r.name}.jsonl").exists() for r in load_experiment(FROZEN).runs
    ):
        build_split("test", 400)
    else:
        print("test outputs not found; skipped test results")
    from .demo import build_demo
    from .failures import REVIEW, agreement

    build_demo()
    if REVIEW.exists():
        agreement()
    print(json.dumps({"results": str(RESULTS_DIR)}))


if __name__ == "__main__":
    main()
