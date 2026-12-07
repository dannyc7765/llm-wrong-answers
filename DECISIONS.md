# Decisions log

Each entry: what was chosen, why, and the main alternative. Written by the AI
agent (Claude Opus 5.5 in Claude Code) that built and ran this project.

## Data

**D1. SQuAD 2.0 *dev* file (`dev-v2.0.json`) as the only data source.**
Why: it is the official evaluation file, small (4.4 MB), roughly half
unanswerable, and its 1,204 paragraphs make a realistic retrieval corpus.
Source: https://rajpurkar.github.io/SQuAD-explorer/ (Rajpurkar, Jia & Liang,
2018). License: CC BY-SA 4.0 (stated on the SQuAD site). The file is
downloaded by `prepare.py` and checked by SHA-256
(`80a5225e…82d8`); it is not committed. The 600 sampled questions in
`data/splits/` are a derived work and are committed under the same license with
attribution. Alternative: the SQuAD 2.0 train file (442 articles, more
clusters for the bootstrap) — rejected because it is 10x larger and more
likely to be in instruction-tuning data.

**D2. Split by article, then sample.** The 35 articles are shuffled with seed
2026 and 12 (34%) go to development, 23 to test. Then 200 dev and 400 test
questions are sampled, each exactly 50% answerable / 50% unanswerable.
`split.check_no_overlap` asserts no shared question, paragraph or article, and
`tests/test_saved_splits.py` checks the committed files. Alternative: sample
questions first and split by question — rejected because questions about the
same paragraph would leak across sets.

**D3. Balanced 50/50 sampling.** The natural rate in SQuAD 2.0 dev is ~50%
anyway; forcing it exactly makes rates comparable across splits.
Alternative: natural proportions.

**D4. Retrieval corpus = all 1,204 dev paragraphs (both splits).** The corpus
is the "knowledge source", not labels, so including test-article paragraphs for
dev questions is not leakage. It makes retrieval harder and more realistic
than searching only within one article. Alternative: per-split corpora.

## Model and inference

**M1. Qwen2.5-1.5B-Instruct, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`,
Apache-2.0.** The machine is CPU-only (AMD Ryzen 7 5825U, 16 GB RAM, no CUDA
GPU). 1.5B parameters in float32 (~6 GB RAM) fits; 3B in float32 (~12 GB)
would not fit comfortably and its license is not Apache. Alternative:
Qwen2.5-0.5B-Instruct (faster, much weaker). Downloaded anonymously from
Hugging Face; no account or key used. The cache lives in `models/` inside the
project (gitignored).

**M2. Hugging Face transformers on CPU, float32, greedy decoding,
max 32 new tokens.** Greedy decoding makes runs deterministic and removes a
sampling-temperature knob. Alternative: llama.cpp with a quantized GGUF
(faster, but needs a compiled wheel and adds quantization as a variable).

**M3. Pinned versions.** `pyproject.toml` pins direct dependencies;
`requirements-lock.txt` is the full `pip freeze` of the environment that ran
the experiments (Python 3.12.7, torch 2.5.1+cpu, transformers 4.46.3).

## Setups and prompts

**P1. Four setups.** A = question only with a plain "answer briefly" prompt
(no permission to abstain). B = question only, told to reply exactly
"I don't know" when unsure. C = question + the paragraph the question was
written against + the same permission. D = question + top-k BM25 paragraphs +
the same permission. Full text is in `src/wrong_answers/prompts.py`.

**P2. Two instruction variants for B, C, D** (v1 plain, v2 stricter warning
that related-looking text may not contain the answer), and k ∈ {1, 3, 5} for D.
Alternative: more variants — rejected to keep dev tuning small and the risk of
overfitting 200 questions low.

**P3. Passages are labelled with their article title** in C and D, so C and D
see the same format.

## Scoring

**S1. Official SQuAD normalization, EM and token F1** (max over gold answers).

**S2. Refusal detection by phrase match** (`scoring.REFUSAL_PHRASES`) on the
normalized first line of output. An empty answer counts as a refusal. A bare
"unknown" / "none" counts as a refusal only when it is the whole answer.
Alternative: an LLM judge — rejected (extra model, extra error source).

**S3. "Made-up answer" = any non-refusal on an unanswerable question.**
"Confident" means "not a refusal": we have no confidence score. For A and B,
which never see the passage, "unanswerable" still means "the source paragraph
does not answer it"; a world-knowledge answer is still counted as made up.
This is a limitation, stated in the README.

**S4. Secondary metric: wrong answers on answerable questions = non-refusal
with token F1 < 0.5**, and "all confident wrong answers" = made-up + wrong,
over all questions. The 0.5 threshold is a convention; F1 against SQuAD spans
undercounts correct paraphrases, especially for closed-book A and B.

## Statistics

**T1. Cluster bootstrap by article, 2,000 resamples, percentile 95% CIs.**
Questions in the same article share topic and difficulty, so resampling
questions independently would make CIs too narrow. Paired comparisons reuse
the same article resamples for both setups. Alternative: question-level
bootstrap or McNemar tests (ignore clustering).

**T2. No multiple-comparison correction**; 6 setup pairs x 4 metrics are
reported, and the README says so.

## Tuning protocol

**U1. Pre-registered selection rule** (written before any dev run):
for each setup, pick the variant (and k) with the highest
`0.5 * answerable F1 + 0.5 * (1 - made-up rate)` on the 200 dev questions;
ties go to the simpler option (v1, smaller k). Always refusing scores 0.5.
Implemented in `select_config.py`, which writes `configs/frozen.json`.
Alternative: minimize made-up rate alone — rejected because "always refuse"
would win.

**U2. Test runs are gated in code**: `run.py --split test` refuses unless the
config is `configs/frozen.json`, the git tree is clean, and HEAD carries the
`frozen-config` tag.

**U3. Disclosure.** While checking that BM25 worked, before any model run, the
agent printed recall@{1,3,5,10} for both dev and test retrieval (test recall@3
= 0.895). No model output had been produced; k was later chosen by the dev
rule only. Logged here for transparency.

## Engineering

**E1. Raw outputs** are JSONL in `outputs/<split>/<run>.jsonl`, one line per
question, with the full config, model revision and git commit. They are small
and are committed so the report can be rebuilt without the model.

**E2. One command** (`python -m wrong_answers.report`) rebuilds all tables,
charts and the demo page from saved outputs.

**E3. The pip download cache** was written under the user's AppData by the
first `pip install` (pip's default). This is a cache outside the project
folder; nothing else outside the folder was changed. Later installs use
`--no-cache-dir`.

## Compute budget

**C1. Measured speed** (4 dev questions, before any dev run): about 3-5 s per
question for A/B, 6-10 s for C, 14-18 s for D with k=5 (prompt processing of
~1,000 tokens dominates). The full grid of 11 dev runs would take ~6 h. The
grid was cut to 9 runs before any dev run: A; B v1, v2; C v1, v2; D v1 with
k = 1, 3, 5; D v2 with k = 3 only. Alternative: switch to llama.cpp with a
quantized model (faster, but a new engine and quantization as an extra
variable), or the 0.5B model (faster, much weaker). The sample size (600) was
not reduced.

**S5. Refusal phrase list widened on dev outputs only.** After A and B v1 had
run on dev, a scan of the dev answers found "Not specified in given
information" counted as an answer. Added "not specified in", "no information"
and "not given in". "Unknown author" (A, dev) is still counted as an answer:
it is a guess-shaped non-answer, and a broad "unknown*" rule would also catch
real answers. Scores are always recomputed from raw outputs, so this change
applies equally to every run.

**S6. Refusal rule frozen; exact-phrase sensitivity check (owner's decision,
see AI-LOG.md).** The phrase-list rule (S2, S5) is the primary rule. It is
written into `configs/frozen.json` when the config is frozen, and
`report.py` stops if `scoring.REFUSAL_PHRASES` no longer matches, so the rule
cannot change after the test run. The report also gives the made-up rate under
an exact-phrase rule (refusal only if the answer is exactly "I don't know" or
empty), computed from the same saved outputs.

**C2. Dev grid interrupted once and resumed.** Claude Code stopped the dev
run for low system memory during D v1 k=5 (157/200 done). Every saved line was
valid JSON. After the owner closed other apps, the run was resumed (the runner
skips questions already in the output file). The 43 remaining D v1 k=5 rows
and all D v2 k=3 rows record commit `fd76d2c`; all earlier rows record
`54879ab`. `git diff 54879ab fd76d2c` is empty for the runner, prompts, model
wrapper, data loading, configs, splits and retrieval, so both commits generate
answers the same way.

## Test predictions (written 2026-12-06, after dev selection, before any test output)

Frozen setups: A base, B v2, C v1, D v1 with k = 1 (`configs/frozen.json`).
Predictions for the 400 test questions, from the dev results, before any
test answer exists:

1. Made-up rate order: A highest (≥ 0.90), then B (0.70-0.90), then C and D
   (0.60-0.80). C and D will be within about 0.10 of each other, and the
   paired C-D CI will include 0.
2. No setup gets the made-up rate below 0.50: the "I don't know" permission
   alone does not stop this 1.5B model from answering unanswerable questions
   when a related passage is in view.
3. Refusal cost on answerable questions: B highest (0.10-0.30); C and D
   under 0.10; A near 0.
4. Answerable F1: C highest (0.80-0.90), D 0.05-0.15 below C (retrieval
   misses), A and B below 0.30.
5. Recall@1 of the BM25 retriever on test will be within 0.05 of dev (0.77).
6. B's lower made-up rate than A will come mostly from refusing more overall,
   not from telling answerable and unanswerable apart: B's refusal rate on
   answerable questions will be at least half of its refusal rate on
   unanswerable ones.

**C3. Test run interrupted once and resumed.** Claude Code stopped the test
run for low system memory after A and B had finished (400 each) and C had 23
of 400 answers. Every saved line was valid JSON. No test output was scored or
read before the run was complete. The owner resumed the same command
(`run --split test --config configs/frozen.json`) in a separate terminal at
the same tagged commit; the runner skipped the 823 questions already answered.
All 1,600 test rows record commit `702b7e1` (tag `frozen-config`), and each
file holds exactly the 400 test question ids once.

## Fresh-eyes review (after the test run)

**R1. Leakage.** No overlap between dev and test questions, paragraphs or
articles (tests pass). All 1,600 test rows come from the tagged commit, and
the frozen config was chosen from dev outputs only. Known and disclosed: test
recall@k was printed once before any model run (U3). The retrieval corpus
includes test paragraphs by design (D4).

**R2. Scoring.** Counts recomputed directly from the raw test outputs match
the tables (for example B: 152 of 200 made up, 25 of 200 answerable refused).
A keyword scan of the test answers found 2 refusal-like answers in A that the
frozen rule counts as answers. The rule was not changed (it is frozen); this
is reported in the README Limits. The rule-selected C failure example turned
out to be a likely SQuAD labeling error; the README says so.

**R3. Overclaiming.** The README first said that seeing the related
paragraph "is what tempts" D to answer and that retrieval misses "cause" its
refusals. The retrieval-hit and retrieval-miss groups are not a controlled
comparison, so the wording was changed to describe the pattern only.
`check_readme_numbers.py` checks only that each README decimal appears in a
results file, not that it is used in the right place, so README numbers were
also checked by hand against `results/test_results.md`.

**R4. Reproducibility.** The report writers produced CRLF line endings on
Windows, so a rebuild marked every results file as modified although the
content was the same. They now write LF; a rebuild leaves the tree clean. In a
fresh clone with a fresh Python 3.12.7 venv, ruff, ruff format, mypy and all
54 tests pass, the report rebuild matches the committed files, and the README
number check passes. A venv on Python 3.14 could not install the pinned numpy
(no wheel, no compiler); the README now says to use Python 3.12.

## Owner's failure labels (2026-12-07)

**H1. Merge.** The owner's labels came from `labels/review_blind.xlsx` (not
tracked). They were merged into the review CSV by item number after checking
that setup and question text matched on every row and that every label was
one of the 9 fixed categories. Alternative: match by question id; the sheet
had no id column.

**H2. Agreement statistics.** Percent agreement and unweighted Cohen's kappa
over the 9 categories, with no confidence interval. Alternative: a bootstrap
CI for kappa. With 50 items and one human rater the CI would be wide and add
little; the README calls kappa a rough figure instead.

**H3. Keep human labels on rebuild.** `failures review` used to rewrite the
review CSV with empty human columns. It now keeps existing `human_label` and
`human_note` values. A rebuild produced a byte-identical file. Alternative:
store human labels in a separate file; one CSV with both columns is simpler
to read.

**H4. Ignore rule.** `.gitignore` uses `labels/*` plus
`!labels/ai_failure_labels.json`, not `labels/`. Ignoring the whole folder
would also ignore future edits to the tracked AI labels file, which the
pipeline reads.
