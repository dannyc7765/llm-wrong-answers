# Does the fix actually work? Measuring LLM wrong answers

[![ci](https://github.com/dannyc7765/llm-wrong-answers/actions/workflows/ci.yml/badge.svg)](https://github.com/dannyc7765/llm-wrong-answers/actions/workflows/ci.yml)

## Question and answer

On a mix of SQuAD 2.0 questions that do and do not have an answer in their
source paragraph, which setup makes a small model give the fewest confident
made-up answers, and how many answerable questions does it wrongly refuse?
With Qwen2.5-1.5B-Instruct, no setup came close to fixing the problem: on 200
unanswerable test questions the model still answered 72.5% (D, BM25 retrieval)
to 100.0% (A, question only) of the time. Allowing "I don't know" (B) and
giving the correct paragraph (C) each cut made-up answers by 20 to 25 points
against A, but C did not beat B (difference +3.5 points, 95% CI
[-3.7, +10.4]), and D's lower rate came with 10.5% refusals on answerable
questions and 15.4 points less answerable F1 than C.

## Results (test set, 400 questions, run once)

| Setup | Made-up answers (unanswerable) | Refusals (answerable) | Exact match (answerable) | Token F1 (answerable) | All confident wrong answers (secondary) |
|---|---|---|---|---|---|
| A: question only | 100.0 [100.0, 100.0] | 0.5 [0.0, 1.7] | 5.5 [2.9, 8.7] | 14.8 [11.8, 18.1] | 92.5 [89.2, 95.1] |
| B: question only + IDK allowed | 76.0 [68.1, 83.7] | 12.5 [8.5, 17.2] | 5.5 [2.9, 8.4] | 14.7 [11.4, 17.8] | 74.8 [68.5, 80.7] |
| C: gold passage + IDK allowed | 79.5 [73.3, 84.6] | 0.5 [0.0, 1.8] | 75.0 [67.8, 81.7] | 86.1 [81.5, 90.3] | 44.5 [39.5, 49.1] |
| D: BM25 passages + IDK allowed | 72.5 [65.1, 79.0] | 10.5 [6.6, 15.0] | 62.0 [53.1, 70.7] | 70.8 [62.8, 78.2] | 44.0 [39.2, 48.7] |

Percent, with 95% bootstrap CIs that resample the 23 test articles (2,000
resamples). 200 answerable and 200 unanswerable questions. The headline is
the made-up rate, read together with the refusal rate on answerable questions
(its cost). "All confident wrong answers" is secondary: token F1 < 0.5
against SQuAD gold spans undercounts correct paraphrases, especially for the
closed-book setups A and B. Full tables, paired differences and retrieval
results: [`results/test_results.md`](results/test_results.md).

![Made-up answers vs. refusals on the test set](results/figures/test_tradeoff.png)

Paired differences on the same questions (percentage points, 95% CI):

- B minus A: made-up -24.0 [-31.9, -16.3], refusals +12.0 [+8.0, +16.5].
- C minus A: made-up -20.5 [-26.7, -15.4], refusals +0.0 [-1.4, +1.6],
  F1 +71.4.
- C minus B: made-up +3.5 [-3.7, +10.4] (no clear difference).
- D minus C: made-up -7.0 [-11.1, -3.6], refusals +10.0 [+6.0, +14.6],
  F1 -15.4 [-20.5, -10.9].

Where D's lower made-up rate comes from (descriptive, no CIs): when BM25
retrieved the paragraph an unanswerable question was written against, D
made up an answer 83.1% of the time; when it retrieved some other paragraph,
37.0%. That fits the idea that a closely related paragraph tempts the model
to answer, but the two groups are not a controlled comparison. On answerable
questions, D refused only when retrieval missed the source (45.7% refusals
when it was missed, 0.0 when it was found).

Refusal-rule sensitivity check: counting only an exact "I don't know" (or an
empty answer) as a refusal changes the made-up rate by at most half a point
(B: 76.0 vs 76.5; A, C, D unchanged), so the result does not depend on the
phrase list.

Pre-registered predictions (written in [`DECISIONS.md`](DECISIONS.md) before
the test run) vs. outcome: the made-up rate order and "no setup below 50%"
held. Three predictions missed: the C-D made-up difference does exclude 0
(-7.0), D refused more than predicted (10.5% vs. under 10%), and D's F1 gap
to C (15.4) was just outside the predicted 5 to 15. Retrieval recall@1 matched
dev (77.0), but that prediction was not independent: test recall had been
printed once before any model run (DECISIONS U3).

## Three failure examples

Chosen by a fixed rule in `report.examples` (first matching question by
question id), not by hand. The first and third rules matched the same question.

1. **D made up an answer although the right paragraph was retrieved** (128 of
   200 unanswerable questions). *"Water from broke through and joined the
   westward flow to the Pacific?"* The paragraph says the water broke through
   the Purus Arch and joined the *easterly* flow toward the Atlantic, so
   SQuAD marks it unanswerable. D answered "Solimões Basin" (C gave the same
   answer).
2. **C refused although it had the paragraph with the answer** (1 of 200
   answerable questions).
   *"What Harvard Alumni was the Palestine Prime Minister?"* Gold answers:
   Benjamin Netanyahu / Benazir Bhutto. The paragraph lists Netanyahu as the
   *Israeli* and Bhutto as the *Pakistani* prime minister, so C's "I don't
   know" is arguably correct: this one looks like a dataset error, not a
   model error.
3. **B answered although it may say "I don't know"** (152 of 200
   unanswerable questions).
   Same question as example 1: A and B both answered "Snake River", a
   world-knowledge guess with no passage in view.

AI-assigned categories for 50 sampled development failures are in
[`results/failure_categories.md`](results/failure_categories.md). The most
common were answers built from a near-miss paragraph (15) and answers from
memory with no relevant text in view (12).

**Human review.** I labeled the same 50 failures myself and agreed with
Claude's label on 35 of 50 (70.0%, Cohen's kappa 0.64). I labeled all 50 in
a sheet that hid Claude's labels, but I had briefly seen the AI-labeled file
before labeling, so the comparison is not strictly blind. Most disagreements
are on setups C and D: I called fewer answers near-miss (7 vs. 15) and more
answers from memory (15 vs. 12). I marked 6 items as dataset issues where
Claude marked 1; in my notes on 3 of them (items 34, 35 and 42) I say the
passage contradicts the SQuAD gold label, so those look like bad gold labels.
Every disagreement, with both labels and my notes:
[`results/failure_review.md`](results/failure_review.md).

## Method

- **Data.** SQuAD 2.0 dev file (Rajpurkar, Jia & Liang, 2018; license `CC BY-SA 4.0`),
  checked by SHA-256. The 35 articles are split with a fixed seed into 12
  development and 23 test articles; 200 dev and 400 test questions are
  sampled, each exactly half answerable. A test checks that no question,
  paragraph or article appears in both.
- **Model.** Qwen2.5-1.5B-Instruct (pinned revision, Apache-2.0) with
  Hugging Face transformers on CPU, float32, greedy decoding, at most 32 new
  tokens.
- **Setups.** A: question only. B: question only, told to answer exactly
  "I don't know" when unsure. C: question plus the paragraph it was written
  against, same permission. D: question plus the top-k BM25 paragraphs from
  all 1,204 paragraphs, same permission. Prompts are in
  `src/wrong_answers/prompts.py`.
- **Tuning.** Nine dev runs (two instruction variants for B, C and D; k = 1,
  3, 5 for D). A rule fixed before any dev run picked one per setup:
  highest 0.5 x answerable F1 + 0.5 x (1 - made-up rate). It chose A base,
  B v2, C v1 and D v1 with k = 1 ([`results/dev_selection.md`](results/dev_selection.md)).
  The config was frozen, committed and tagged `frozen-config`; the code
  refuses to run the test split from anything else.
- **Scoring.** Official SQuAD normalization, exact match and token F1. A
  refusal is detected by a fixed phrase list on the first line of output
  (frozen with the config). A made-up answer is any non-refusal on an
  unanswerable question.
- **Statistics.** Cluster bootstrap over articles (2,000 resamples,
  percentile CIs); paired differences reuse the same article resamples. No
  correction for multiple comparisons.
- **Retrieval.** BM25 (k1 = 1.2, b = 0.75). Test recall@1 77.0, recall@5
  92.5 ([`results/test_retrieval.csv`](results/test_retrieval.csv)).

Every choice, with the alternative considered, is in
[`DECISIONS.md`](DECISIONS.md).

## Limits

- Only 35 articles (23 in test), so the article-level bootstrap CIs are
  unstable: a few articles can move them, and the CI bounds themselves are
  rough.
- One 1.5B model on CPU. Larger models, other model families or sampling
  may behave differently; nothing here says how GPT-class models behave.
- The exact-phrase sensitivity check is reported (above); it shows the
  phrase list barely matters here. A keyword scan of the test answers found
  2 refusal-like answers in A that the frozen rule counts as answers
  ("Unknown exact number, estimates vary" and "No inventor is credited for
  this specific concept"), so A's rates may be very slightly off.
- "Unanswerable" means unanswerable from the source paragraph. For A and B,
  which never see it, a correct world-knowledge answer still counts as made
  up.
- F1 against SQuAD spans undercounts paraphrases, which affects the
  secondary "all confident wrong" metric most.
- Tuning used 200 dev questions and 9 runs; some selected variants won by
  small margins. D was tested only with k = 1, the dev winner.
- Some SQuAD labels look wrong (example 2, and 3 of the 50 reviewed
  failures). Scoring uses the gold labels as given. The SQuAD 2.0 dev file is
  public and may be in the model's training data.
- The 50 failure labels were checked by one person (me), not strictly blind,
  and on dev failures only. Kappa from 50 items has no confidence interval and
  is a rough figure.
- The test run was interrupted once for low memory and resumed at the same
  tagged commit; no answer was generated twice (DECISIONS C3).

## How to reproduce

Use Python `3.12` (the pinned numpy has no prebuilt wheel for newer versions).
Rebuild every table, chart and the demo page from the saved outputs (no
model, no download):

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m wrong_answers.report
python scripts/check_readme_numbers.py        # every README decimal is in results/
pytest -q && ruff check src tests scripts && mypy
```

Re-run the model from scratch (CPU, several hours; the float32 model needs about 6 GB of RAM):

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[model,dev]"
python -m wrong_answers.prepare                                    # data, split, BM25
python -m wrong_answers.run --split dev --config configs/dev_grid.json
python -m wrong_answers.select_config                              # writes configs/frozen.json
git add configs/frozen.json && git commit -m "freeze" && git tag frozen-config  # test gate
python -m wrong_answers.run --split test --config configs/frozen.json
python -m wrong_answers.report
```

The demo page is `demo/index.html` (open it in a browser; no server). Exact
package versions are in `requirements-lock.txt`.

## How this was built

AI tools wrote and ran this project. Claude (Opus 5.5, in Claude Code) wrote
the code, tests, prompts, configs and documentation, including this README,
and ran the experiments. I wrote the brief (`CLAUDE.md`) and made the
decisions logged in [`AI-LOG.md`](AI-LOG.md): at real decision points (the
dev tuning rule, the refusal rule, the headline metric) Claude stopped and
gave me two options with trade-offs, and I chose. I approved the frozen config
before the one-time test run. The 50 failure-category labels were first
assigned by Claude; I then labeled the same 50 myself (see Human review
above), and both sets are in
[`results/failure_review.csv`](results/failure_review.csv). Claude wrote the
code that computes the agreement. AI-LOG.md also has sections for
AI suggestions I rejected and mistakes caught in review, left empty where
nothing happened. Routine choices Claude made on its own are in
[`DECISIONS.md`](DECISIONS.md).

## License

Code: MIT, see [`LICENSE`](LICENSE).

- **SQuAD 2.0** (Rajpurkar, Jia & Liang, 2018) is licensed `CC BY-SA 4.0`. The
  full dataset file is not included; `prepare` downloads it. The 600 sampled
  questions, with their paragraphs and gold answers, do appear in
  `data/splits/`, `outputs/`, `results/` and `demo/index.html`. That text
  stays under `CC BY-SA 4.0`, not MIT.
- **Qwen2.5-1.5B-Instruct** is licensed Apache-2.0. The model weights are not
  included; they are downloaded from Hugging Face when the model is run.
