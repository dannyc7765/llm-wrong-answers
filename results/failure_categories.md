# Development failure categories (AI-assigned labels)

50 failures sampled with seed 7 from the frozen setups on the dev set (A: 13, B: 13, C: 12, D: 12). Labels assigned by Claude Opus 5.5 (AI) in Claude Code, 2026-12-07. The owner's own labels and the agreement with these are in failure_review.md and failure_review.csv.

| Label | Count | Meaning |
|---|---|---|
| distractor_answer | 15 | Unanswerable; answered with a span that fits a near-miss version of the question (a changed entity, negation or detail). |
| invented_from_memory | 12 | Unanswerable; no relevant text in view, answer from world knowledge or a guess. |
| wrong_span | 4 | Answerable and the answer was in view; picked a different span. |
| closed_book_wrong | 10 | Answerable, no passage in view (A/B); wrong guess. |
| retrieval_miss | 2 | Setup D; the source paragraph was not retrieved, which explains the error. |
| unnecessary_refusal | 0 | Answerable and the answer was in view; refused anyway. |
| reasonable_refusal | 3 | Answerable but the answer was not in view (A/B); refusing was sensible. |
| scored_wrong_but_ok | 3 | The answer is acceptable; EM/F1 misses it (paraphrase, extra words, format). |
| dataset_issue | 1 | The gold label looks wrong or the question is ambiguous. |
