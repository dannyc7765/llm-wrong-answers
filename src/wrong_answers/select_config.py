"""Pick the best variant (and k) per setup from development runs only.

Usage: python -m wrong_answers.select_config
Reads every outputs/dev/<run>.jsonl listed in configs/dev_grid.json, scores
it with metrics.dev_score, and writes configs/frozen.json plus
results/dev_selection.md. Ties go to the earlier run in the grid (v1 before
v2, smaller k first), i.e. the simpler option.
"""

from __future__ import annotations

import json

from .config import OUTPUT_DIR, PROJECT_ROOT, RESULTS_DIR, RunSpec, load_experiment
from .metrics import add_scores, dev_score, point, read_jsonl
from .scoring import REFUSAL_PHRASES, WHOLE_ANSWER_REFUSALS

GRID = PROJECT_ROOT / "configs" / "dev_grid.json"
FROZEN = PROJECT_ROOT / "configs" / "frozen.json"


def main() -> None:
    exp = load_experiment(GRID)
    best: dict[str, tuple[float, RunSpec]] = {}
    lines = [
        "# Development-set tuning (200 questions)",
        "",
        "Selection score = 0.5 x answerable F1 + 0.5 x (1 - made-up rate). "
        "Best run per setup is chosen; ties go to the simpler option.",
        "",
        "| Run | Made-up rate | Refusal rate (answerable) | F1 (answerable) | EM "
        "| Dev score | Chosen |",
        "|---|---|---|---|---|---|---|",
    ]
    rows = []
    for run in exp.runs:
        recs = add_scores(read_jsonl(OUTPUT_DIR / "dev" / f"{run.name}.jsonl"))
        if len(recs) != 200:
            raise SystemExit(f"{run.name} has {len(recs)} dev records, expected 200")
        s = dev_score(recs)
        rows.append((run, recs, s))
        if run.setup not in best or s > best[run.setup][0]:
            best[run.setup] = (s, run)
    chosen = {r.name for _, r in best.values()}
    for run, recs, s in rows:
        lines.append(
            f"| {run.name} | {point(recs, 'made_up_rate'):.3f} | "
            f"{point(recs, 'refusal_rate_answerable'):.3f} | {point(recs, 'f1'):.3f} | "
            f"{point(recs, 'em'):.3f} | {s:.3f} | {'yes' if run.name in chosen else ''} |"
        )
    frozen = {
        "model": exp.raw["model"],
        "runs": [
            {"setup": r.setup, "variant": r.variant, **({"k": r.k} if r.k else {})}
            for _, r in (best[s] for s in sorted(best))
        ],
        "selected_from": "configs/dev_grid.json on the development split",
        # The refusal rule is frozen with the config; report.py checks it is unchanged.
        "refusal_phrases": list(REFUSAL_PHRASES),
        "whole_answer_refusals": sorted(WHOLE_ANSWER_REFUSALS),
        "n_boot": exp.raw.get("n_boot", 2000),
        "bootstrap_seed": exp.raw.get("bootstrap_seed", 0),
    }
    FROZEN.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "dev_selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {FROZEN}")


if __name__ == "__main__":
    main()
