# AI log

Record of how the owner and the AI agent (Claude Opus 5.5 in Claude Code)
worked on this project. Entries are added only for things that actually
happened. Routine choices the AI made on its own are in DECISIONS.md.

## Decisions I made

- 2026-12-06: Published the project to a GitHub repo
  (`dannyc7765/llm-wrong-answers`), public, after asking the AI to first check
  that no secrets, tokens or large data files were committed. The check found
  none. Reason: not stated.
- 2026-12-06: Made the repo private again. It goes public again only after I
  have seen the README and the final results.
- 2026-12-06: STUDY.md and review.csv stay local only (added to .gitignore).
  Reason: not stated.
- 2026-12-06: Changed the working rules in CLAUDE.md. Removed "no questions to
  me" and the STUDY.md requirement. Added: stop at real decision points (model
  choice, metric definitions, scoring rules, what to report), give 2 options
  with trade-offs, wait for my choice, and log it here.
- 2026-12-06: The README Limits section must say that there are only 35
  articles, so article-level bootstrap CIs are unstable, and that the model is
  a 1.5B model on CPU.
- 2026-12-06: Dev tuning rule. Options given: (1) balanced score
  0.5 x answerable F1 + 0.5 x (1 - made-up rate); (2) lowest made-up rate
  among runs refusing at most 20% of answerable questions. Chose (1), the
  rule the AI had already set. Kept the pre-registered rule (DECISIONS U1)
  because it was fixed before any dev outputs existed; changing the selection
  rule after seeing dev results would undermine the one-time test run.
- 2026-12-06: Refusal rule. Options given: (1) phrase list (current);
  (2) exact "I don't know" only. Chose (1) as the primary rule, frozen with the
  config before the test run, with no changes to it after that. Also report the
  made-up rate under the exact-phrase rule as a sensitivity check, computed
  from saved outputs (no re-run). Reason: exact-only would count paraphrased
  refusals like "Not specified in given information" as made-up answers, which
  measures wording, not the model making things up. Reporting both shows the
  result doesn't depend on the list.
- 2026-12-06: README headline metric. Options given: (1) made-up rate on
  unanswerable questions only; (2) all confident wrong answers (made-up plus
  answerable answered with token F1 < 0.5). Chose (1): made-up rate as the
  headline, always shown next to the refusal rate on answerable questions
  (the cost), matching the chart. "All confident wrong" stays in the results
  table as a secondary metric, with a note that F1 < 0.5 against SQuAD spans
  undercounts correct paraphrases, especially for closed-book A and B.
  Reason: made-up rate is exactly what SQuAD 2.0's unanswerable labels
  measure; the all-wrong metric mixes in a scoring artifact.
- 2026-12-06: Approved the frozen config (A base, B v2, C v1, D v1 k=1, chosen
  by the dev rule) and the one-time test run, after seeing `configs/frozen.json`
  and the dev results table.
- 2026-12-06: The README gets a "How I used AI" section linking this file, and
  its Limits must also say that the exact-phrase refusal sensitivity check is
  reported.
- 2026-12-07: Labeled the 50 sampled dev failures myself, in a sheet that
  hid Claude's labels. I had briefly seen the AI-labeled file before
  labeling, so the comparison is not strictly blind. Options given: (1)
  report my labels and the agreement in the README; (2) keep them private
  and leave the README unchanged. Chose (1). The merged labels are committed
  as `results/failure_review.csv`, which replaces the decision above to keep
  review.csv local. `results/failure_review.md` (agreement, Cohen's kappa,
  confusion table, every disagreement with my note) is generated from that
  file. My labeling workbooks in `labels/` stay out of git. The README gets
  a "Human review" paragraph, and Limits and "How this was built" no longer
  say the labels are unreviewed.
- 2026-12-07: I asked for the README to say that my 6 `dataset_issue`
  labels point to likely bad SQuAD gold labels. The AI noted that only 3 of
  my notes (items 34, 35, 42) say the passage contradicts the gold label;
  for items 31 and 37 my notes say the question is not answerable, which
  agrees with the gold label, and item 45 has no note. The README says 3.
- 2026-12-07: Told the AI to push. After the push, `gh repo view` showed the
  repo was already public, so the visibility did not need to change.
  Changed CLAUDE.md: the AI may push to main when I explicitly say "push".

## AI suggestions I rejected

## Mistakes caught in review
