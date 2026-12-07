# Project: Does the fix actually work? Measuring LLM wrong answers

## Mode
Build, run and polish this whole project end to end. Make sensible choices on routine matters, record each in DECISIONS.md with the reason and the alternative, and keep going until the "Done" list passes.

## Decision points
Stop at real decision points (model choice, metric definitions, scoring rules, what to report). Give me 2 options with trade-offs, wait for my choice, and log my choice and reason in AI-LOG.md. No quizzes.

## Owner
Emory CS senior (May 2027) targeting data, software and AI/ML roles. This is an AI-assisted portfolio project. I need to understand and defend it in interviews.

## Question
On questions where some have an answer in the source text and some do not, which setup gives the fewest confident wrong answers, and what does it cost in unnecessary refusals?

## Setups to compare
- A: question only (baseline)
- B: question only, better prompt that allows "I don't know"
- C: question plus the correct source passage, with "I don't know" allowed
- D: question plus passages found by BM25 retrieval, with "I don't know" allowed

## Data and method
- Dataset: SQuAD 2.0. Check source and license.
- 600 questions, fixed seed: 200 development, 400 held-out test.
- Split by article, with a test proving no overlap.
- One small open instruct model that runs on this machine. Pin versions.
- Tune only on development data. Write predictions in DECISIONS.md, freeze and tag the config, then run the test set once.

## Metrics
- Answerable: exact match, token F1, refusal rate
- Unanswerable: rate of made-up answers
- Retrieval: recall at k
- Bootstrap 95% confidence intervals resampled by article, with paired comparisons
- Categorize 50 development failures. Mark these labels as AI-assigned, and create review.csv with an empty column for my own labels.

## Engineering
- One command reproduces tables and charts from saved outputs
- Raw outputs as JSONL with config and git commit
- Typed, small modules; pytest for scoring, splitting, retrieval and statistics
- GitHub Actions for lint and tests on small fixtures, no model download
- No secrets or large files in git
- A small local demo page showing all four answers and retrieved passages, after everything else passes

## README, in this order
1. Question and answer in three sentences
2. One results table and one chart (made-up answers against refusals)
3. Three real failure examples
4. Method
5. Limits
6. How to reproduce
7. Authorship: state that AI tools wrote and ran the project. Do not claim I wrote, reviewed or hand-labeled anything unless I have told you I did.

## Hard limits
- Spend no money, use no paid API, and use no account or key I have not set up for this project.
- Do not delete or change anything outside this folder. Commit locally. Push to main only when I explicitly say "push"; otherwise do not push or publish.
- Never invent, cherry-pick or adjust results. Every number comes from code that ran. Report null or negative results.
- If the hardware cannot finish a full run, shrink the sample or model, and say so in the README.

## Done
- [ ] Tests and lint pass from a clean environment
- [ ] Frozen test run finished and results reproducible with one command
- [ ] Every README number matches a generated file
- [ ] A fresh-eyes review for leakage, scoring bugs and overclaiming, with fixes applied
- [ ] Final summary listing what was built, the real results, and what I still need to check
