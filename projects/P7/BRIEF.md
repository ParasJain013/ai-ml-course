# P7 RAG system with an eval suite

Part I · starts week 24 · due course week 25 · GPU: helpful (no API key) · ~5 h of project time

## The goal

Build a question-answering system over a real documentation set you would actually use, on Postgres + pgvector, and
prove with numbers how good it is and why. Documents go into Postgres as chunks with embeddings and a full-text index;
a question is answered by retrieving, reranking, assembling a context under a token budget, and generating an answer
that cites the chunks it used, or says "I don't know". A hand-written golden set measures every stage: retrieval
(recall@k, MRR, nDCG), refusals, answer correctness and faithfulness, each with an interval. An ablation table shows
what each design choice did. The question it answers: *can you build a RAG system that says when it does not know,
and show, stage by stage, where it fails?*

## Why it matters for the job

RAG is the most common LLM feature in production and the most common take-home and system-design topic for applied
LLM roles. Almost anyone can make a demo that answers three questions well; what separates an engineer is the eval:
a golden set written before the system, retrieval and generation measured separately, a judge whose agreement with a
human was checked, a held-out test set used once, and a failure analysis that says which stage to fix. It also shows
the backend skills the role still needs: a sane schema, batch ingestion, indexes chosen and tuned with `EXPLAIN
ANALYZE`, and cost and latency per request.

## Data

A documentation set you choose and use, 100–500 pages of plain text, Markdown or HTML converted to text, stored under
`data/` (gitignored, never committed). Keep a source URL or file path for every document, so citations can link back.

- **The PostgreSQL documentation** (natural for this course: you will query it while building it). Distributed under
  the PostgreSQL Licence; VERIFY (as of 2026-12) the licence page and which version you take.
- **The NestJS documentation** (its docs repository on GitHub, Markdown). VERIFY (as of 2026-12) the repository's
  licence before using it.
- **Another set you know well:** a framework's docs, an RFC series, your team's public handbook. Only text whose
  licence allows this use, and nothing private, internal or containing personal data.

**The golden set comes first** (M0), written by hand before any retrieval exists, so the system cannot shape it:
40–60 questions a real user of these docs would ask, each with a short reference answer and the ids of the passages
that contain it; 5–10 questions the docs cannot answer (correct behaviour: "I don't know"); a few that need two
passages; and a few with exact identifiers (a function name, an error code, a config key). Split it once, with a seed,
into **dev** (about 60%) for every decision and **test** (about 40%) that you do not look at until the final report.

## Milestones

| Milestone | Week | Deliverable | Hours |
|---|---|---|---|
| M0 Corpus, golden set and database | 24 | `my-work/P7/DATA_CARD.md` (source, licence, version, size, conversion), the clean text with source per document, `golden.jsonl` (question, reference answer, passage ids, type: single / multi / unanswerable / identifier) split into `golden_dev.jsonl` and `golden_test.jsonl`, Postgres + pgvector running from `labs/I/docker-compose.yml` | 2 |
| Due: the full project | 25 | everything in Requirements, `README.md`, `SYSTEM_CARD.md` | 3 |

The I2 labs (week 25) are written to run on your corpus and golden set: I2.1 (embeddings and chunking), I2.2
(schema, indexes, hybrid search), I2.3 (the pipeline with citations) and I2.4 (the eval harness) are each P7 progress.
Ask for a review after M0 if you want feedback on the golden set before building on it.

## Requirements

1. **Data card and golden set** (M0). Source, licence marked VERIFY with the date you checked, version, number of
   documents and pages, how you converted to text. The golden set as above, with how you chose the questions (who the
   imagined user is) and the dev/test split recorded.
2. **Ingestion.** A script that loads the documents into `documents` and `chunks` tables (text, heading path, ordinal,
   an `embedding vector(<dim>)` column and a generated `tsvector` column), in batches, idempotently (running it twice
   does not duplicate rows). At least two chunking strategies from I2.1 available behind a flag. The embedding model
   and its revision pinned.
3. **Retrieval.** Vector search (exact, then with an HNSW or IVFFlat index whose recall@10 against exact search you
   measured and whose parameters you chose), full-text search, and hybrid search with reciprocal rank fusion, as SQL
   that you can show with `EXPLAIN ANALYZE`.
4. **Pipeline.** One function per stage (retrieve, rerank with a cross-encoder, assemble context under a token budget,
   generate), so each can be evaluated alone. The generation prompt answers only from the context, cites chunk ids
   after each claim, and says "I don't know" when the context does not contain the answer. The answer is parsed into a
   Pydantic model (I1.3), and every cited id is checked to have been in the context.
5. **Eval harness, one command.** `uv run python my-work/P7/eval.py --split dev --variant <name>` (or similar) runs the
   golden set and writes a results file. Retrieval: recall@k, MRR and nDCG@k against the golden passage ids. Generation:
   refusal correctness on the unanswerable questions, and answer correctness and faithfulness judged by an LLM with a
   written rubric and a structured verdict. Bootstrap 95% intervals on every metric. All model and judge calls
   recorded (`replay`), so a re-run costs nothing.
6. **The judge, checked.** Hand-label at least 30 answers yourself first (correct / partly / wrong; faithful or not),
   then report the judge's agreement with you (percent agreement and Cohen's kappa). Test at least one bias (position,
   verbosity or self-preference) and say how you mitigated it.
7. **Ablation table on dev.** At least: vector only → hybrid → hybrid + reranker → your best chunking. Each row with
   recall@5, MRR, answer correctness, faithfulness, refusal correctness, intervals, and cost and latency per question.
   For the key comparison (with versus without reranker, or two chunkings) a **paired** bootstrap interval of the
   difference on the same questions.
8. **One test-set run.** The final configuration, chosen on dev, run once on the held-out test questions, reported in
   its own table next to its dev numbers, with one sentence on the difference.
9. **Failure analysis.** Ten wrong or unfaithful answers from dev, each assigned to one stage: retrieval missed the
   passage, the reranker dropped it, context assembly cut it, generation ignored or misread it, or the judge was wrong.
   Count by stage and say which stage you would fix first and how.
10. **Cost and latency.** Per question: input and output tokens, cost (with the prices you used, marked VERIFY), and
    latency split by stage (retrieval, reranking, generation; p50 and p95).
11. **README report** (1,000–1,800 words): corpus, golden set, schema and indexes, pipeline, the judge check, the
    ablation table, the test run, the failure analysis, cost and latency, and **one thing that surprised you**, with the
    evidence.
12. **System card** (`SYSTEM_CARD.md`, `[RAI]`): data and licence, intended users and use, what it refuses and how
    (unanswerable questions, out-of-scope requests), known failure modes with their measured rates, and what a user
    should verify before acting on an answer.
13. **Hygiene.** No documents, embeddings, database files or API keys in git; the key in `.env`; every number in the
    README reproducible by a command listed next to it; model names, prices and library APIs marked VERIFY with dates.

*Backends.* With an API key, use a small, cheap model for generation and for the judge (VERIFY (as of 2026-12) names
and prices; a full dev run should cost well under US\$1). Without one, use the `local` backend for generation and a
free Colab or Kaggle GPU for the 1.7B model (the "Running Part I on a free GPU" section of `course/PART_I.md`), and
say in the README that the judge's agreement with you is low if it is; the retrieval half of the eval needs no LLM at
all.

*Fast path:* requirements 1, 2 (one chunking), 3 (exact vector and hybrid, no index tuning), 4, 5 (retrieval metrics
and refusal correctness; answer correctness judged by you on 30 dev answers instead of a judge), 7 (vector only versus
hybrid versus hybrid + reranker), 8, 9 (five failures), 10, a 600-word README and a half-page system card.

## Deliverables

All in `my-work/P7/`:

- M0: `DATA_CARD.md`, `golden_dev.jsonl`, `golden_test.jsonl`, the conversion script
- Due: `ingest.py`, `retrieve.py` (or the SQL it runs), `pipeline.py`, `eval.py`, `judge.py`, `labels_30.jsonl` (your
  hand labels), `results/` (one file per variant and split), `README.md`, `SYSTEM_CARD.md`, `figures/`

Ask for a review at the end with `Review my-work/P7/README.md`.

## How it is graded

The full rubric with its scoring guide is in `answers/projects/P7/REFERENCE.md` (you do not open it). Criteria and
weights, out of 100:

| Criterion | Weight |
|---|---|
| Golden set written first: realistic questions, passage ids, unanswerable and identifier questions, a held-out test split | 15 |
| Ingestion, schema and indexes: idempotent batches, generated `tsvector`, a tuned approximate index with measured recall | 10 |
| Pipeline: hybrid retrieval, reranking, context under a budget, citations checked against the context, "I don't know" | 15 |
| Eval harness: one command, retrieval and generation metrics with intervals, recorded calls | 15 |
| Judge checked against your labels, with a bias tested and mitigated | 10 |
| Ablation on dev with paired comparisons, and one honest test-set run | 15 |
| Failure analysis by stage, and cost and latency per question | 10 |
| README and system card | 10 |

**Pass ≥ 70%.** P7 counts towards checkpoint CP5 (end of Part J), which also requires its evals to run in CI (added in
I3.3).

## Stretch goals

- A query-rewriting step (HyDE or multi-query) as one more ablation row, with its cost.
- Compare your embedding model with your provider's embedding API (or a second open model) on recall@5 and cost.
- Metadata filters (by document section or version) and a test that a filtered approximate search still returns k
  rows (VERIFY pgvector's iterative scan setting).
- An answer-level cache (I4.4) and its hit rate on paraphrased dev questions.

## Topics used

A1.5, A6.2, A6.3a, B1.4, B4.1, B5.1, B6.2, E1.2, E1.3, F1.3, F2.1, F2.5, F3.3, I1.1, I1.2, I1.3, I2.1, I2.2, I2.3, I2.4
