# I2.3 The RAG pipeline: retrieval, reranking, context assembly, citations

**Core** · Part I, week I2 (course week 25) · ~2.5 h (+ ~1 h for the RAG paper) · Lab:
[`labs/I/i2_3_rag_pipeline.py`](../../labs/I/i2_3_rag_pipeline.py)

## Why it matters

Retrieval-augmented generation (RAG) is the most common way LLMs are put to work on a company's own documents: find
the passages that answer the question, put them in the prompt, and have the model answer from them with citations.
Each stage can fail on its own. Retrieval misses the passage. The reranker drops it. The context budget cuts it. The
model ignores it, invents a fact, or cites a passage it was never shown. So build the pipeline as **one function per
stage**, each one testable and timed. That is how you debug it, and how I2.4 evaluates it. This lesson builds the four
stages on the PostgreSQL docs from I2.1 and I2.2: hybrid retrieval of 30 candidates, a cross-encoder reranker, context
assembly under a token budget, and generation with citations that are parsed and checked. The small local model is
deliberately weak, so you will see every failure a large model makes less often but still makes.

## Prerequisite check

- Can you run the I2.2 hybrid query (vector + full-text fused with RRF)? If not, revisit
  [I2.2](i2_2_postgres_pgvector.md).
- Do you know why retrieve-then-rank uses a cheap model first and an expensive one second? If not, revisit
  [B6.2](../B/b6_2_ranking_metrics.md).
- Can you explain the difference between an encoder that reads one text and one that reads a pair? If not, revisit
  [F2.1](../F/f2_1_bert_gpt_t5.md) (BERT's sentence-pair input).
- Can you count tokens with a tokenizer and explain why a prompt has a budget? If not, revisit
  [F1.3](../F/f1_3_bpe_tokenization.md).
- Can you validate a model's output with Pydantic and pass extra data to a validator? If not, revisit
  [I1.3](i1_3_structured_output.md).
- Have you seen few-shot examples in a prompt? If not, revisit [I1.2](i1_2_prompting.md).

## Intuition

**The pipeline is four functions.**

```
question ──► retrieve(q) ──► 30 candidates ──► rerank(q, hits) ──► 6 best ──► assemble(hits) ──► context
                                                                                                  │
answer ◄── parse + check citations ◄── generate(system prompt + context + question) ◄─────────────┘
```

Each arrow carries a plain data structure (a list of hits, a context with its ids, a string). So you can test each
stage alone, swap one out (vector only instead of hybrid, no reranker), and time each one. This is the same reason you
split a backend request handler into a repository, a service and a controller.

**Why rerank? Two kinds of encoder.** The retriever is a **bi-encoder** (I2.1): it encodes the question and each passage
*separately* into vectors, and the score is their cosine. Passage vectors are computed once at ingest, so a query costs
one encoding plus an index lookup, which takes milliseconds. The price is that the question and the passage never see
each other inside the model. A **cross-encoder** reads the pair together, `[CLS] question [SEP] passage [SEP]`, through
one BERT-style encoder. Every question word can attend to every passage word, and a small head on the `[CLS]` vector
outputs one relevance number (a logit). It judges relevance better, but nothing can be precomputed: scoring $N$
passages takes $N$ forward passes *per question*. Hence retrieve-then-rank: the cheap bi-encoder plus full-text search
cut 622 chunks (or 50 million) down to 30, and the cross-encoder reorders those 30. A reranker can only reorder; if the
right chunk is not among the 30, it stays missing.

**Context assembly is packing under a budget.** The model's context is limited and costs money per token. More text
also makes the answer worse past a point: irrelevant passages distract a model, and long contexts are read unevenly
(the "lost in the middle" effect of [F2.5](../F/f2_5_efficient_attention.md): facts in the middle of a long prompt are
used less than facts at the start or end). So: take reranked chunks greedily while they fit the token budget. Then put
them in an order a reader would use, grouped by document with the best document first and in reading order inside.
Remove the 50 tokens adjacent windows share (I2.2's chunks overlap). Give every chunk a short id like `[d21:c8]`
(document 21, chunk 8) that the model can cite.

**Generation is an instruction plus a check.** The system prompt says: answer only from the context, end each sentence
with the id it came from, and reply exactly "I don't know" when the context lacks the answer. An instruction is a
request, not a guarantee. So the answer is **parsed** into sentences and citation ids, and **validated**: every cited id
must be one that was in the context. A citation to an id that was never shown is invented. This check is cheap and
certain. It cannot tell whether the cited chunk actually *supports* the sentence; that is **faithfulness**, which needs a
judge (I2.4).

**Bridge from backend engineering.** The pipeline is a request pipeline with a cache-like first stage and an expensive
second stage, like a search service that pulls candidates from an index and then calls a slower scoring service. The
citation check is input validation on the model's output. Where the analogy breaks: no stage is deterministic in
*quality*. A correct-looking answer with valid citations can still be wrong, and the only way to know how often is to
measure on labelled questions (I2.4).

## The math

### Symbols

| Symbol | Meaning |
|---|---|
| $q$ | the question (text) |
| $p_j$ | the $j$-th candidate passage (chunk text, with its heading path) |
| $f(\cdot) \in \mathbb{R}^{d}$ | the bi-encoder: maps one text to a unit vector, $d = 384$ |
| $g(q, p) \in \mathbb{R}^{h}$ | the cross-encoder's final `[CLS]` vector for the pair read together, $h = 384$ |
| $\mathbf{w} \in \mathbb{R}^{h}, b$ | the cross-encoder's scoring head (a weight vector and a bias) |
| $N$ | number of chunks in the corpus (622 here) |
| $K$ | number of candidates retrieved (30) |
| $n$ | number of chunks kept after reranking (6) |
| $B$ | context budget in tokens (1200) |
| $\ell_j$ | length of chunk $j$ in tokens, plus the tokens of its label line |
| $C$ | the set of ids placed in the context |
| $A$ | the set of ids the answer cites |

**Two scores.** The bi-encoder's score is the cosine of two separately computed vectors; the cross-encoder's is a linear
head on a vector computed from both texts at once:

$$s_{\text{bi}}(q, p_j) = f(q)^\top f(p_j), \qquad s_{\text{cross}}(q, p_j) = \mathbf{w}^\top g(q, p_j) + b.$$

$s_{\text{cross}}$ is a raw logit; only its order matters for reranking. Applying the sigmoid $\sigma(s)$ would turn it
into a 0–1 number, but would not change the order.

**Cost per question,** in encoder forward passes:

$$\text{bi-encoder: } 1 \ (\text{the } N \text{ passage vectors were computed at ingest}), \qquad \text{cross-encoder over everything: } N, \qquad \text{retrieve-then-rank: } 1 + K.$$

With $N = 622$ and $K = 30$ that is 31 passes instead of 622. With $N = 50$ million it is still 31.

**Greedy packing under a budget.** Walk the reranked chunks $j = 1, \dots, n$ in score order and keep chunk $j$ if it
still fits:

$$\text{keep } j \iff \sum_{i \text{ kept before } j} \ell_i + \ell_j \le B.$$

A chunk that does not fit is skipped, and later, shorter chunks may still fit. When two kept chunks are consecutive
windows of one document, the overlap is counted once, so the second costs $\ell_j - 50$ (the shared tokens).

**The citation check** is a set inclusion:

$$\text{valid} \iff A \subseteq C, \qquad \text{invalid ids} = A \setminus C.$$

## Worked example by hand

A budget of $B = 600$ tokens and four reranked candidates (id, score, tokens): `d4:c2` (0.91, 250), `d4:c3` (0.88, 250),
`d9:c0` (0.40, 180), `d1:c7` (0.12, 230). Chunks c2 and c3 of document 4 are consecutive windows that share 50 tokens.

1. `d4:c2`: 250 tokens, total 0 + 250 = 250 ≤ 600 → kept.
2. `d4:c3`: it follows `d4:c2`, so only 250 − 50 = 200 new tokens; 250 + 200 = 450 ≤ 600 → kept.
3. `d9:c0`: 450 + 180 = 630 > 600 → skipped.
4. `d1:c7`: 450 + 230 = 680 > 600 → skipped.

The context holds $C = \{$`d4:c2`, `d4:c3`$\}$, 450 tokens. Without deduplication `d4:c3` would have cost 250, the total
would be 500, and `d9:c0` still would not fit (680). Deduplication matters most when several neighbours are kept.

Now the model answers and cites $A = \{$`d4:c3`, `d9:c0`, `d2:c5`$\}$. Then $A \setminus C = \{$`d2:c5`, `d9:c0`$\}$, so
two citations are invalid. `d9:c0` was a real candidate that was cut by the budget, and `d2:c5` was never retrieved.
The model may have known those facts from pretraining, but the citation points to text it was not shown, so the answer
is rejected.

The lab prints the same steps:

```
d4:c2 score 0.91: needs 250 tokens -> kept, total 250/600
d4:c3 score 0.88: needs 200 tokens -> kept, total 450/600
d9:c0 score 0.40: needs 180 tokens -> skipped, total 450/600
d1:c7 score 0.12: needs 230 tokens -> skipped, total 450/600
cited ['d2:c5', 'd4:c3', 'd9:c0']; in context ['d4:c2', 'd4:c3']; invalid ['d2:c5', 'd9:c0']
```

## Key plot

![recall@k on 22 answerable dev questions for k from 1 to 10. Hybrid retrieval in RRF order rises from 0.59 at k = 1 to 0.89 at k = 3, stays flat to k = 7, and reaches 0.98 at k = 9. After cross-encoder reranking it starts at 0.70 at k = 1, dips below hybrid at k = 3 and 4 (0.80 and 0.84), passes it from k = 5 (0.91) and reaches 0.98 at k = 7. A dotted line marks the ceiling of 0.98, the recall of all 30 candidates, and a vertical line marks the 6 chunks kept for the context](img/i2_3_recall_rerank.png)

Read it at the vertical line (6 chunks kept): reranking raises recall from 0.886 to 0.932 there and makes the top-1
chunk right far more often (0.59 → 0.70). It is not better at every $k$, though: at $k = 3$ it is worse (0.795 vs
0.886). With 22 questions, one question is 0.045 of recall, so differences of one or two questions are noise until I2.4
puts intervals on them. Nothing can go above the dotted ceiling: the one evidence string that is not among the 30
candidates stays missing.

## From scratch

Run the lab: `uv run python labs/I/i2_3_rag_pipeline.py`. Postgres must be running (`docker compose -f
labs/I/docker-compose.yml up -d`); the lab ingests the chunks itself if I2.2 has not. The first run takes about 4
minutes, most of it the 360M model writing 26 answers. Later runs reuse the recorded answers from
`data/llm_cassettes/i2_rag_local.jsonl` and take about a minute. Lines that start with `~` vary between runs.

**Data.** The same 34 pages and 622 chunks as I2.2 (fixed windows of 256 tokens with 50 overlap), and the 26 dev
questions, 4 of which are unanswerable by design (the docs do not contain the answer):

```
~ ingest wrote 0 documents / 0 chunks in 0.1 s (0 / 0 when I2.2 or an earlier run already stored them)
34 documents, 622 chunks in rag.chunks; 26 dev questions (4 unanswerable)
```

**Stage 1, retrieve.** `retrieve(q)` runs I2.2's hybrid SQL (vector and full-text lists of 30, fused with RRF,
$k_{\text{rrf}} = 60$) and returns `Hit` objects. Each has a label `d{document id}:c{chunk ordinal}`:

```
'What is the default value of work_mem?': 30 candidates; top 3:
  [d21:c8] rrf 0.0323 runtime-config-resource: 'increasing hash_mem_multiplier in environments where spilling by query'
  [d21:c6] rrf 0.0318 runtime-config-resource: 'want max_prepared_transactions to be at least as large as max_connecti'
  [d21:c9] rrf 0.0318 runtime-config-resource: 'significantly larger than work_mem. Larger settings might improve perf'
```

**Stage 2, rerank.** `cross_scores` loads `cross-encoder/ms-marco-MiniLM-L6-v2` (a 6-layer MiniLM trained on MS MARCO
passage ranking) with `AutoModelForSequenceClassification`. It tokenizes each (question, heading path + chunk) pair as
one input; `truncation="only_second"` cuts the passage, never the question, at 512 tokens. It returns the head's logit,
`logits[:, 0]`. The lab checks this against the library's `CrossEncoder.predict`, then times why you cannot rerank
everything:

```
cross-encoder logits for 30 pairs match sentence-transformers' CrossEncoder.predict(): OK
after reranking: [d21:c8] 6.21, [d21:c6] 5.11, [d21:c9] 5.00
~ cross-encoder: 24.4 ms per pair -> 15.2 s to score all 622 chunks for one question, 0.73 s for 30 candidates; embedding + exact vector search: 13.0 ms
~ reranking 26 x 30 candidates took 22.9 s
```

At about 25 ms per pair on this CPU, reranking all 622 chunks would take 15 seconds per question, and a corpus of a
million chunks would take hours. Thirty candidates take under a second, while the embedding plus vector search takes
13 ms. Recall before and after, on the 22 answerable questions:

```
recall@1 : hybrid 0.591 -> hybrid + rerank 0.705
recall@3 : hybrid 0.886 -> hybrid + rerank 0.795
recall@5 : hybrid 0.886 -> hybrid + rerank 0.909
recall@10: hybrid 0.977 -> hybrid + rerank 0.977
recall@30 (the ceiling reranking cannot exceed): 0.977
```

**Stage 3, assemble.** `assemble(hits)` counts tokens with the *generator's* tokenizer (the budget is about the
generator's context, so use its token counts). It packs greedily, sorts the kept chunks by document and ordinal, trims
the text a neighbouring window already showed (marked `(continues)`), and labels each chunk with its id and its heading:

```
6 reranked chunks -> context of 1077 tokens (budget 1200), ids ['d21:c6', 'd21:c8', 'd21:c9', 'd21:c11'], dropped ['d21:c7', 'd21:c10']
[d21:c6] (Resource Consumption > Memory) want max_prepared_transactions to be at least as large as max_connections, so that every session can have a prepared transaction pending. |  | When running a standby server, you must set this parameter to the same or higher value than on the primary server. Otherwise, queries will not be allowed in the standby server. |  | work_mem (integer) |  | Sets the base maximum  ...
```

(` | ` stands for a line break in this printout.) Two of the six reranked chunks did not fit: four chunks of about 250
tokens plus labels fill most of 1200.

**Stage 4, generate, parse, check.** The LLM backend is copied from I1.3. `LLM_BACKEND=local` runs
`SmolLM2-360M-Instruct` on the CPU, `api` calls the provider's API, and `replay` reuses only recorded replies. Every
request and reply is recorded in a cassette that also works as an exact cache. The prompt has three parts: the system
prompt (answer only from the context, end each sentence with `[dX:cY]`, else reply exactly "I don't know."), two
worked examples (a **few-shot** prompt, I1.2: one cited answer, one refusal), and the context with the question:

```python
msg = f"<context>\n{ctx.text}\n</context>\n\nQuestion: {g['question']}"
raw = llm(SYSTEM, SHOTS + [{"role": "user", "content": msg}], max_tokens=MAX_ANSWER, tag="generate").text
```

The few-shot examples are there because of a measurement. With the system prompt alone, the 360M model wrote no
citation and no refusal on any of the 26 questions. `parse_answer` splits the reply into sentences and pulls out the
`[dX:cY]` ids. The Pydantic model `RagAnswer` receives the context's ids as *validation context* and rejects any cited
id outside them:

```python
@field_validator("sentences")
@classmethod
def citations_in_context(cls, v, info: ValidationInfo):
    allowed = set((info.context or {}).get("allowed", []))
    bad = sorted({c for s in v for c in s.citations if c not in allowed})
    if bad:
        raise ValueError(f"cites ids that were not in the context: {bad}")
    return v

RagAnswer.model_validate(parse_answer(raw), context={"allowed": ctx.ids})
```

Each reply gets one of four outcomes: **refused** ("I don't know"), **cited** (every sentence has a valid citation),
**uncited** (parsed, but at least one sentence has no citation) or **rejected** (cites an id not in the context). The
real output:

```
~ 26 questions answered in 190 s (0 replies reused from the cassette)
Q What is the default value of work_mem?
  context ['d21:c6', 'd21:c8', 'd21:c9', 'd21:c11']
  A 'The default value of work_mem is 64MB [d21:c3].'
  -> rejected: cites ids that were not in the context: ['d21:c3']
Q What kinds of comparisons can a hash index handle?
  context ['d15:c0', 'd15:c1', 'd15:c2', 'd29:c2']
  A 'The default value of temp_buffers is 8MB [d7:c3].'
  -> rejected: cites ids that were not in the context: ['d7:c3']
every dev question (u = unanswerable by design):
  q01   rejected 'The default value of work_mem is 64MB [d21:c3].'
  q03   rejected 'The default value of temp_buffers is 8MB [d7:c3].'
  q04   uncited  'The default transaction isolation level in PostgreSQL is Read Committed.'
  q05   refused  "I don't know."
  q07   uncited  'A partial index is an index that contains entries for only a portion of a table,'
  q09   refused  "I don't know."
  q11   uncited  'ON CONFLICT DO NOTHING in an INSERT clause will prevent the INSERT command from '
  q12   uncited  'The default behavior of row level security is to deny access to all rows. When r'
  q13   uncited  'The GIN index type is preferred for full-text search.'
  q17   rejected 'The default value of temp_buffers is 8MB [d7:c3].'
  q20   uncited  'EXPLAIN ANALYZE is a command that displays the execution plan for a query. It sh'
  q21   uncited  'The central rule of write-ahead logging is that only the WAL file needs to be fl'
  q22   uncited  'The RECURSIVE modifier in a WITH query is used to refer to the output of a recur'
  q24   uncited  'The pg_dump output formats that let you choose and reorder what gets restored ar'
  q26   uncited  'PostgreSQL supports the following partitioning methods natively: Range Partition'
  q27   refused  "I don't know."
  q29   uncited  'The SQLSTATE code for serialization_failure is 40001.'
  q30   refused  "I don't know."
  q31   cited    'The default of maintenance_work_mem is 64MB [d21:c9].'
  q34   refused  "I don't know."
  q35   uncited  'The CREATE INDEX statement in PostgreSQL is used to create an index on a column.'
  q36   refused  "I don't know."
  q40 u uncited  'To upgrade a cluster from PostgreSQL 16 to 18 with pg_upgrade, follow these step'
  q41 u refused  "I don't know."
  q43 u uncited  'The maximum size of a single PostgreSQL database is 1000.'
  q44 u refused  "I don't know."
unanswerable questions refused: 2/4; answerable questions refused: 6/22
outcomes of the answers that were not refusals: cited 1, uncited 14, rejected 3 (of 18)
~ retrieve p50 0.02 s, max 0.02 s
~ rerank   p50 0.88 s, max 0.98 s
~ generate p50 6.62 s, max 13.06 s
~ generation tokens: input 35,009, output 750 over 26 calls
```

Greedy decoding is deterministic on one machine, but another CPU can round differently and change a word, so your
answers may differ slightly on a fresh run. The failures, one by one:

- **An invented fact with an invented citation** (q01). The context holds the `work_mem` default (4MB). The model wrote
  64MB, which is the default of `maintenance_work_mem`, a few lines away in the same chunks. It then cited `d21:c3`, an
  id it was never shown. The citation check caught this one; a 64MB answer citing `d21:c8` would have passed it.
- **Copying the example** (q03, q17). The model returned the few-shot answer about `temp_buffers` word for word, for
  questions about hash indexes and the size of numeric values. Small models copy examples; the citation check caught both,
  because `d7:c3` exists only in the example.
- **Format obeyed once.** Only 1 of 18 non-refusals cited every sentence. Most answers look plausible (q04 and q29 are
  right) but carry no citation, so a user cannot check them.
- **Wrong refusals and missing refusals.** 6 of 22 answerable questions were refused, for example the `VACUUM FULL`
  lock (q05), whose answer was in the context. Only 2 of 4 unanswerable questions were refused. On q43 the model
  answered "1000" to a question the docs do not answer.
- **Latency is generation.** Retrieval takes 0.02 s and reranking 0.9 s, while generation takes 6.6 s (median)
  for about 30 output tokens on this CPU. Input is 35,009 tokens for 750 output tokens: RAG prompts are mostly context,
  which is why prompt caching (I4.4) and the context budget matter for cost.

None of this means the pipeline is wrong. It means the stage-by-stage checks work. A larger model (the `GPU_SCALE` 1.7B,
or `LLM_BACKEND=api`) cites and refuses far more reliably; measure it rather than assume it, which is I2.4's job.

## With the libraries

The lab already uses the standard pieces: `sentence-transformers` for the bi-encoder and the `CrossEncoder` class
(checked against the from-scratch logits), Postgres with pgvector for retrieval, a tokenizer for the budget, and
Pydantic for the output contract. Frameworks such as LlamaIndex and LangChain wrap these stages as "retrievers",
"node postprocessors" (rerankers) and "response synthesizers" (VERIFY (as of 2026-12) the current class names).
They save glue code. They also hide the prompt, the budget and the ordering, which are exactly what you tune and debug.
Build it by hand once, as here, so that when you use a framework you know which knob each class turns.

Hosted rerankers (an API that takes a query and a list of passages and returns scores) and hosted embedding APIs
replace the two local models with an HTTP call; the pipeline shape does not change (VERIFY (as of 2026-12) providers
and prices).

## In practice

- **When to use it:**
  - RAG when answers must come from documents that change, are private, or must be cited. If the knowledge is stable and
    the problem is *style or format*, fine-tuning may fit better (J1.4).
  - A reranker when recall@30 is high but recall@5 is not: it moves the right chunk into the context. It cannot help
    when the chunk is not retrieved at all; fix retrieval (hybrid, chunking) first.
  - 5 to 8 chunks and a budget of one to a few thousand tokens as a start; more context is not automatically better.
- **Failure modes:**
  - *Invented citations:* always check cited ids against the context ids; reject, or retry once with the error.
  - *Valid citation, unsupported claim:* the check above cannot see this; a faithfulness judge can (I2.4).
  - *Copying few-shot examples:* use examples whose topic is obviously unrelated, and check that no answer equals an
    example's answer.
  - *Over- and under-refusal:* measure both on labelled unanswerable and answerable questions; tune the prompt or
    threshold, not by eye.
  - *Budget eats the right chunk:* log the dropped ids; the right chunk is often in `dropped`.
  - *Prompt injection through documents:* a retrieved page can contain "ignore previous instructions"; context is data,
    never instructions (I4.2).
  - *Stale index:* answers cite outdated chunks after the docs change; re-ingest by content hash (I2.2).
- **Defaults that work:**
  - Hybrid retrieval of 30 to 100, a cross-encoder down to 5 to 8, a budget counted with the generator's tokenizer.
  - Labels like `[d12:c3]` that are short, unique per request and easy to validate.
  - Chunks grouped by document in reading order, best document first; trim overlaps.
  - A system prompt that says "only from the context", "cite after each sentence" and an exact refusal string; plus
    a parse-and-validate step that decides what the user sees.
  - Time and log each stage per request (ids retrieved, kept, dropped, cited), so a bad answer can be traced to a stage.

## Exercises

Save your work to `my-work/I/i2_3_rag_pipeline.md` (and `.py`) and ask for a review.

1. **By hand:** (a) Budget $B = 500$ tokens. Reranked candidates (id, tokens): `d3:c4` 220, `d3:c5` 220 (consecutive
   with `d3:c4`, 40 tokens shared), `d8:c1` 150, `d2:c0` 90. Pack them greedily with deduplication and give the kept
   ids and total tokens. (b) The answer cites `d3:c5`, `d2:c0` and `d6:c2`. Which citations are invalid? (c) Retrieval
   embeds the question once (12 ms) and searches (5 ms); the cross-encoder takes 25 ms per pair. Compute the latency
   of reranking 30 candidates, and of reranking a 100,000-chunk corpus without retrieval. (d) The cross-encoder's
   logits for three passages are 6.2, −1.0 and 2.5. Give their order, and their sigmoids to three decimals. Does the
   sigmoid change the order?
2. **Code:** Measure what the context budget and the chunk order do. Copy the lab's pipeline into your own script.
   (a) For budgets $B \in \{300, 600, 1200, 2400\}$ count, over the 22 answerable dev questions, how often at least one
   evidence-containing chunk survives assembly (the "context recall"), and the mean context tokens. (b) At $B = 1200$,
   regenerate the answers with the chunks in *reversed* order (worst first) and compare the outcome counts (refused,
   cited, uncited, rejected) with the lab's. Use a separate cassette file so the lab's recordings are untouched. Report
   both in a table and say what you would conclude, and what you would not, from 26 questions.
3. **Think:** Your company's RAG assistant over internal runbooks answers an on-call engineer with a confident,
   well-cited command that is from an outdated runbook version, and it causes an incident. Trace the failure stage by
   stage (ingest, retrieval, rerank, assembly, generation, citation check). For each, say what could have caught it
   (metadata, filters, freshness, prompt, a check, a UI choice) and what you would log so the post-mortem can tell
   which stage failed.

## Takeaways

1. Build RAG as one function per stage: retrieve (hybrid, 30), rerank (cross-encoder, 6), assemble (budget, order,
   ids), generate (answer, cite, refuse), then parse and validate. Each stage is tested, timed and logged on its own.
2. A cross-encoder reads question and passage together and ranks better, but costs one forward pass per pair (about 25
   ms here, 15 s for 622 chunks). So it reranks a short candidate list; it cannot recover a chunk that retrieval missed
   (the 0.977 ceiling).
3. Reranking raised recall at the 6 kept chunks (0.886 → 0.932) and at $k = 1$ (0.59 → 0.70) but was worse at $k = 3$;
   on 22 questions, differences of one question are noise until you have intervals.
4. Instructions are requests: the 360M model cited every sentence in 1 of 18 answers, invented a citation, copied an
   example, refused 6 answerable questions and answered 2 unanswerable ones. The citation check catches invented ids,
   not unsupported claims.
5. Generation dominates latency (6.6 s median vs 0.9 s rerank and 0.02 s retrieval on CPU) and input tokens dominate
   cost (35,009 in vs 750 out), so the context budget is a quality, latency and cost knob at once.

**What builds on this:** [I2.4](i2_4_rag_evals.md) (judging correctness and faithfulness of these answers, with
intervals); [I3.2](i3_2_mcp.md) (this search served as an MCP tool); [I4.2](i4_2_llm_security.md) (prompt injection
through retrieved documents); [I4.4](i4_4_caching.md) (prompt and semantic caching for these prompts); P7 (this
pipeline).

**References:** P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", NeurIPS 2020
(reading guide: [papers/2020_rag.md](../../papers/2020_rag.md)). R. Nogueira and K. Cho, "Passage Re-ranking with
BERT", arXiv 2019 (the cross-encoder reranker). N. F. Liu et al., "Lost in the Middle: How Language Models Use Long
Contexts", TACL 2024. Sentence-Transformers documentation on cross-encoders, https://www.sbert.net/ (VERIFY (as of
2026-12) link).
