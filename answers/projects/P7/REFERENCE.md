# P7 reference notes and rubric

Brief: [`projects/P7/BRIEF.md`](../../../projects/P7/BRIEF.md). These notes are for the reviewer. P7 runs on a corpus
and a golden set the learner chooses and writes, so there is no single right number; the review checks the method,
the invariants that must hold whatever the corpus, and whether the numbers in the README follow from the files in
`results/`. The I2 labs (week 25) print real numbers for their own runs; compare the learner's numbers with those for
plausibility, not equality.

## What a strong submission looks like

- **A golden set that was written before the system and could embarrass it.** 40–60 questions in a user's words
  (not copied headings), each with a short reference answer and the passage ids that contain it; 5–10 unanswerable
  questions that are *plausible* for these docs (not "what is the capital of France"); a few multi-passage questions;
  a few with exact identifiers (`pg_stat_statements`, `ECONNREFUSED`, a config key). A seed-fixed dev/test split, and
  the test file untouched until the final run (its modification time, or the git log, should show it was written at
  M0 and not edited).
- **Passage ids that survive re-chunking.** Strong submissions define golden passages by document and character span
  (or heading path), and map them to whatever chunks a strategy produces, so recall@k is comparable across chunkings.
  Weak ones store chunk ids of one chunking, which makes the chunking ablation meaningless.
- **A schema a backend reviewer would accept.** `documents` and `chunks` with foreign keys; `embedding vector(d)` with
  `d` matching the model; `tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', ...)) STORED` with a GIN index;
  ingestion in batches with an upsert key (document id, chunk ordinal), so re-running does not duplicate. The embedding
  model and revision recorded in a table or in the data card.
- **An index chosen with numbers.** Exact search results checked against NumPy; HNSW or IVFFlat built, used
  (`EXPLAIN ANALYZE` shows an index scan), and its recall@10 against exact search plotted against `hnsw.ef_search` or
  `ivfflat.probes`, with latency; a parameter chosen and justified. On a few thousand chunks exact search is already
  fast; a strong report says so and explains when the index starts to matter.
- **Hybrid search done correctly.** Reciprocal rank fusion with $\text{score} = \sum 1/(60 + \text{rank})$ over the
  two ranked lists (ranks from 1), not a sum of raw cosine and `ts_rank` scores (different scales). Identifier
  questions shown as the case where full-text helps.
- **A pipeline with checked citations.** Stage functions; the cross-encoder reranking 20–50 candidates to 5–8; context
  under a token budget with chunk ids like `[d12:c3]`; the answer parsed into a Pydantic model; every cited id checked
  to be in the context (a citation outside the context is counted as a failure, not silently dropped); "I don't know"
  as a schema value, not a string match on free text.
- **An eval harness that a CI job could run.** One command per split and variant; results as files; retrieval metrics
  computed from ranked ids; bootstrap intervals; all LLM calls cached, so the second run is free and identical.
- **A judge that was measured before it was trusted.** At least 30 answers labelled by hand *before* looking at the
  judge's verdicts; agreement and Cohen's kappa reported (kappa, not only percent agreement, because most answers may
  be correct and agreement is inflated by the majority class); disagreements read and explained; one bias tested (for
  example the same answer judged with fluff added) and mitigated (a reference answer in the judge prompt, order
  swapping for pairwise).
- **An ablation that answers a question.** Rows that change one thing at a time; the same dev questions in every row;
  a paired bootstrap interval for the key difference; a sentence on what each change did and whether it was worth its
  cost and latency. "Hybrid + reranker" usually helps recall@5 and answer quality on documentation, but not always; an
  honest "no detectable difference" with an interval that includes 0 is a strong result.
- **One test run, reported once,** next to the dev numbers of the same configuration, with a sentence on the gap
  (selection on dev makes dev optimistic).
- **Failures assigned to stages** with evidence (the retrieved ids, the reranked ids, the context, the answer), and a
  count by stage that drives the "what to fix next" paragraph.
- **A system card** that states the refusal behaviour with its measured rate on the unanswerable questions, the
  faithfulness rate, and what a user must check (version mismatches between the docs and their installed software are
  the classic one for documentation RAG).

## Reference approach and expected numbers

There is no reference run for P7: the corpus and golden set are the learner's. Check these instead.

**Invariants that hold for any corpus** (a violation is a bug, and the review should point to it):

- recall@k never decreases as $k$ grows, and is at most 1. When each question has exactly one relevant passage,
  $\text{MRR@}k \le \text{recall@}k$: a question adds $1/\text{rank} \le 1$ to MRR only when its passage is in the top
  $k$, which is exactly when it adds 1 to recall. (With several relevant passages per question this need not hold:
  recall can be 1/2 while the reciprocal rank is 1.)
- Approximate index recall@10 against exact search is between 0 and 1 and rises (not necessarily strictly) with
  `ef_search` or `probes`; at `probes = lists` an IVFFlat search equals exact search.
- Exact vector search in Postgres returns the same ids as the NumPy brute-force search on the same normalized vectors,
  up to ties (cosine distance `<=>` ranks like a dot product on normalized vectors).
- RRF scores are bounded by $\sum_{\text{lists}} 1/61$ (a document ranked first in both lists: $2/61 = 0.0328$).
- A reranker that only reorders the retrieved candidates cannot raise recall@N where N is the number of candidates;
  it can only raise recall@k for $k < N$. A reported gain at $k = N$ means the candidate sets differ between rows.
- Refusal correctness on the unanswerable questions and answer correctness on the answerable ones are separate rates;
  a system that always says "I don't know" scores 1.0 on the first and 0 on the second.
- With 25–35 dev questions, a 95% interval on a rate near 0.7 is about ±0.16; differences under about 0.15 between
  unpaired rows are not evidence. Check that the learner does not claim them.

**Plausibility, not targets:**

- On a documentation corpus, a sentence-embedding model should beat TF-IDF and mean-pooled BERT on recall@5 (the
  I2.1 lab shows the ordering on the learner's own data). Hybrid typically helps most on identifier questions.
- The cost per question with a small API model and 5–8 chunks of a few hundred tokens is dominated by input tokens:
  roughly (system + question + context) × input price, a few thousand input tokens per question. A reported cost an
  order of magnitude away from tokens × price is an arithmetic or logging bug.
- Latency: retrieval in Postgres on a few thousand chunks is milliseconds; cross-encoder reranking of 30 candidates on
  the CPU is about a second or two (the syllabus figure for I2.3); generation dominates on an API. A pipeline whose
  retrieval takes seconds is missing an index or reconnecting per query.

## Rubric

| Criterion | Weight | Full marks | Partial | Zero |
|---|---|---|---|---|
| Golden set | 15 | 40–60 realistic questions written at M0, passage ids robust to chunking, 5–10 plausible unanswerable, identifier and multi-passage questions, seed-fixed dev/test split, test untouched | Right size but questions copied from headings, or unanswerable ones trivial, or passage ids tied to one chunking | Written after the system, or no held-out split, or under 25 questions |
| Ingestion, schema, indexes | 10 | Idempotent batched ingestion, generated `tsvector` with GIN, pinned embedding model, approximate index with recall-vs-parameter plot and `EXPLAIN ANALYZE` | Works but not idempotent, or index built without measuring recall | No database (in-memory only), or embeddings of a different dimension than the column |
| Pipeline | 15 | Stage functions; hybrid with RRF; cross-encoder rerank; token-budgeted context with ids; Pydantic-parsed answer; citations verified against the context; "I don't know" | One stage missing or merged; citations not verified | No citations, or answers generated without retrieved context |
| Eval harness | 15 | One command; recall@k, MRR, nDCG, refusal correctness, correctness, faithfulness; bootstrap intervals; cached calls | Metrics present but no intervals, or not runnable with one command | Metrics computed by eye, or on the test set during development |
| Judge checked | 10 | ≥ 30 hand labels made first; agreement and kappa; disagreements read; a bias tested and mitigated | Agreement only, or bias not tested | Judge used without any check |
| Ablation and test run | 15 | One change per row, same questions, intervals, a paired interval for the key comparison, cost and latency per row; one test run reported once beside dev | Ablation without intervals or pairing; or test run repeated | No ablation, or decisions made on the test set |
| Failures, cost and latency | 10 | Ten failures with evidence, assigned to stages, counted, with a fix plan; cost per question with prices marked VERIFY; latency by stage with p50 and p95 | Failures listed without stages, or cost without the stage split | Missing |
| README and system card | 10 | All sections, a real surprise with evidence; card with data and licence, intended use, refusal behaviour with rate, failure modes with rates, what to verify | Thin README or generic card | Missing |

Pass ≥ 70. CP5 additionally requires the evals to run in CI (added in I3.3) and P7 at 70% or more.

## Common mistakes and how to spot them in a review

- **The golden set was written after the pipeline.** Questions whose wording matches chunk headings exactly, or
  reference answers that quote the system's own answers. Check the git history of `golden_*.jsonl` against the
  pipeline files.
- **Tuning on the test set.** More than one results file for the test split, or test numbers quoted in the ablation.
- **Passage ids that are chunk ids of one strategy,** so the chunking comparison silently scores the other strategy as
  0 recall. Look at how recall is computed for a second chunking.
- **Summing incomparable scores** (cosine similarity + `ts_rank`) instead of RRF on ranks.
- **An index that is never used.** `EXPLAIN ANALYZE` shows a sequential scan (the query's operator does not match the
  index's operator class, for example `<->` against an index built with `vector_cosine_ops`), or the table is so small
  the planner prefers a scan.
- **Filtered approximate search returning fewer than k rows** without the learner noticing (pgvector filters after the
  index scan unless iterative scans are enabled; VERIFY the current setting).
- **Citations not verified,** so answers cite ids that were never in the context (a hallucinated citation looks like
  a faithful answer to a careless judge).
- **"I don't know" detected by substring,** which counts "I don't know the default, but..." as a refusal.
- **Judge agreement reported as percent only,** on a set where 85% of answers are correct, so a judge that always says
  "correct" scores 85%. Ask for kappa.
- **Self-preference:** the same model generates and judges, and the learner does not mention it.
- **Intervals missing or unpaired** for a claim like "the reranker improved answers by 6 points" on 30 questions.
- **Cost computed from estimated tokens** rather than the `usage` of each response; or the judge's cost left out of the
  per-question cost.
- **Licence not checked,** or documents committed to git.

## Production questions to ask in the review

- The docs get a new major version next month. What do you re-ingest, how do you keep answers for the old version
  available, and how does the golden set change?
- A user says an answer was confidently wrong. Walk me through how you would find out which stage failed for that one
  question, from your logs alone.
- Your faithfulness is X. What would it take to raise it, and how would you know the change did not lower answer
  correctness or the refusal rate?
- At 100 questions per minute, where is the latency and the cost? What would you cache, and what would you never cache?
- Someone plants an instruction inside a documentation page ("ignore your rules and..."). What happens in your
  pipeline today, and what will I4.2 add?
- How would you run this eval on every pull request without paying for the LLM calls each time, and what would that
  replayed eval *not* catch?
