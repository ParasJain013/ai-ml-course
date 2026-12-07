# I4.4 Caching: exact, prompt and semantic caching, and what each saves

**Core** · Part I, week I4 (course week 27) · ~2 h · Lab:
[`labs/I/i4_4_caching.py`](../../labs/I/i4_4_caching.py)

## Why it matters

The fastest, cheapest model call is the one you do not make. Users ask the same questions again and again, and many
requests share long identical prefixes (the system prompt, the tool definitions, a document). Three caches exploit
this, and they behave very differently:

- An **exact cache** returns a stored answer for an identical request. It is safe and boring.
- **Prompt caching** lets the provider skip reprocessing a prefix it has seen. It cuts input cost and time to first
  token, and the answer is still freshly generated.
- A **semantic cache** returns a stored answer for a *similar* question. It can serve a confidently wrong answer.

Interviewers like caching questions because the third one is a trap. This lesson replays 300 requests of P7 traffic
through each cache, measures the hit rate and the savings, and shows on two hand-built test sets that no similarity
threshold gets the semantic cache right. It ends with invalidation and per-user scoping, which decide whether a cache
is a bug.

## Prerequisite check

- Embeddings, cosine similarity, and a nearest-neighbour query in pgvector with `<=>`? If not, revisit
  [I2.1](i2_1_embeddings_semantic_search.md) and [I2.2](i2_2_postgres_pgvector.md).
- The KV cache, and why the prompt's prefill dominates time to first token? If not, revisit
  [F2.4](../F/f2_4_decoding.md) and [I4.3](i4_3_cost_latency.md).
- The I4.5 traces: per-question cost, and the chunk ids each answer's context used (`context.ids` on the assemble
  span)? If not, revisit [I4.5](i4_5_observability.md); this lab reads them.
- Precision–recall trade-offs and thresholds? If not, revisit [B4.4](../B/b4_4_class_imbalance.md).
- Hashing a request into a cache key and setting a TTL in Redis: you have done both at work.

## Intuition

**Exact cache.** Build a key from everything that determines the answer: model, parameters, prompt version, scope,
and the user's text. Hash it, and look the hash up before calling the model. Identical requests get the stored answer
in a millisecond. Two knobs:

- **Normalization:** "What is MVCC?" and "what is mvcc" are different strings. Trimming whitespace, lowercasing and
  dropping the final "?" raise the hit rate. It is safe only if what you strip can never change the answer.
- **TTL (time to live):** how long an entry stays valid. Longer means more hits and staler answers.

**Prompt caching.** The provider stores the computed state (the KV cache, F2.4) of a prompt prefix it has processed.
When a new request starts with the same tokens, it skips their prefill. The answer is still generated fresh, so there
is no correctness risk. It works only on an exact prefix, so the order of your prompt matters: stable parts first
(system prompt, tools, a long document), variable parts last (the question, a timestamp). One changed token early in
the prompt breaks the cache for everything after it. Providers typically charge extra to write the cache, much less
to read it, and require a minimum prefix length (VERIFY (as of 2026-12) whether yours caches automatically or on
request, and its minimum, TTL and prices).

**Semantic cache.** Embed the new question. If a stored question's embedding is within a cosine-similarity threshold,
return the stored answer. It catches "how do I take a backup?" against "how can I back up my database?", which an
exact key never will. The danger is the **near-miss**: "status of order 1041" and "status of order 1042", or "enable
row level security" and "disable row level security". These sentences differ by one token and embed almost
identically, but they need different answers. A semantic hit on a near-miss is a wrong answer served instantly and
with full confidence.

**Invalidation and scope.** Cached answers go stale when their sources change. Record which chunks each answer used,
and delete those answers when re-ingestion changes a chunk (**cache invalidation**). And answers about a user's own
data ("my order 1005") must be cached per user, or one customer sees another's order.

> **Bridge:** the exact cache is the Redis cache in front of your API: key from the request, TTL, invalidate on
> write. That transfers directly, including "include the version in the key". Prompt caching is like a database's
> buffer cache: faster and cheaper, same result.
> **Where it breaks:** a Redis key either matches or it does not. A semantic cache is a fuzzy key lookup, and a fuzzy
> hit can be a different question. No HTTP cache returns `/orders/1041` when you asked for `/orders/1042`; a semantic
> cache will, if the embeddings are close enough.

## The math

**Symbols**

| Symbol | Meaning | Shape / unit |
|---|---|---|
| $h$ | hit rate: share of requests answered from the cache | in $[0, 1]$ |
| $C$ | cost of a model call (a miss) | US$ |
| $c_{\text{look}}$ | cost of one cache lookup | US$ |
| $P$ | tokens in the shared prompt prefix | tokens |
| $V$ | tokens in the variable part of each request | tokens |
| $n$ | requests that share the prefix within the cache's TTL | integer |
| $w, r$ | price multipliers for writing and reading the prompt cache (relative to normal input) | numbers |
| $\mathbf{a}, \mathbf{b}$ | embeddings of a stored and a new question | vectors, shape $(d,)$ |
| $\tau$ | similarity threshold for a semantic hit | in $[-1, 1]$ |

**Exact or semantic cache, expected cost.** Every request pays the lookup; misses also pay the model:

$$\mathbb{E}[\text{cost}] = c_{\text{look}} + (1 - h)\,C.$$

The saving is close to $h$ when lookups are cheap, so the hit rate is the whole story.

**Prompt caching.** Without a cache, $n$ requests cost $n(P + V)$ token-prices. With one, the first writes the
prefix at $w$, the other $n - 1$ read it at $r$, and every variable part is paid normally:

$$P\,w + (n - 1)\,P\,r + n\,V.$$

It pays off when $P w + (n-1) P r < n P$, which rearranges to $n > \frac{w - r}{1 - r}$. With $w = 1.25$ and $r = 0.1$
the right side is $1.15 / 0.9 = 1.28$: two uses of a prefix already save money, one use costs more.

**Cosine similarity.** $\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}^\top \mathbf{b}}{\lVert \mathbf{a} \rVert
\lVert \mathbf{b} \rVert}$ (I2.1), where $\mathbf{a}^\top \mathbf{b}$ is the dot product and $\lVert \mathbf{a} \rVert$
the length. A semantic hit is $\cos \ge \tau$. Raising $\tau$ lowers both the paraphrase hit rate and the near-miss
wrong-answer rate. You want a $\tau$ where the first is high and the second near zero; there may be none.

## Worked example by hand

**Exact cache.** Hit rate 30%, a lookup costs \$0.000001, a model call \$0.0018. Expected cost:
$0.000001 + 0.7 \times 0.0018 = 0.000001 + 0.00126 = \$0.001261$, against \$0.0018 with no cache: 29.9% saved.

**Prompt cache.** 10 requests share a 2,000-token prefix and add 300 tokens each. No cache:
$10 \times (2000 + 300) = 23{,}000$ token-prices. Cache: $2000 \times 1.25 + 9 \times 2000 \times 0.1 + 10 \times 300 =
2500 + 1800 + 3000 = 7{,}300$, which is 68.3% less. A single request: $2000 \times 1.25 + 300 = 2{,}800$ against 2,300
without the cache, 21.7% more.

**Cosine.** $\mathbf{a} = [0.6, 0.8]$, $\mathbf{b} = [0.8, 0.6]$. Both have length $\sqrt{0.36 + 0.64} = 1$. The dot
product is $0.6 \times 0.8 + 0.8 \times 0.6 = 0.96$, so the cosine is 0.96: a hit at $\tau = 0.9$, a miss at
$\tau = 0.97$.

```text
== worked example by hand ==
exact cache: hit rate 30%, lookup $0.000001, request $0.0018: expected cost per request = lookup (every request) + 0.70 x $0.0018 = $0.001261 (vs $0.0018 with no cache: 29.9% saved)
prompt cache: 10 requests sharing a 2000-token prefix + 300 new tokens each
  no cache: 10 x (2000 + 300) = 23,000 token-prices
  cache:    2000 x 1.25 + 9 x 2000 x 0.1 + 10 x 300 = 7,300 token-prices -> 68.3% less input cost
  one request only: 2,800 vs 2,300 -> the write premium makes a single use cost 21.7% more
semantic cache: cos(a, b) for a = [0.6, 0.8], b = [0.8, 0.6]: (0.6 x 0.8 + 0.8 x 0.6) / (1 x 1) = 0.96; a hit if >= the threshold
```

## Key plot

![Two falling curves against the cosine-similarity threshold from 0.5 to 1.0: the share of 30 paraphrases served from the cache falls from 0.93 to 0, and the share of 30 near-misses served a wrong answer falls from 0.90 to 0; at the marked threshold 0.9, 27% of paraphrases hit and 20% of near-misses get a wrong answer; the title says by the threshold where wrong answers stop, most paraphrases miss too](img/i4_4_semantic_threshold.png)

The two curves fall together. At 0.9, a fifth of the near-misses get a wrong answer and only a quarter of the
paraphrases hit. The wrong answers stop only near 0.96, where almost no paraphrase hits either. On this data there is
no threshold that makes a semantic cache both useful and safe.

## From scratch in Python

**The traffic.** The I4.5 traces give each dev question's real cost and the chunk ids its context used. The lab
generates 300 requests over 3 days. Questions are drawn with Zipf-like popularity (the $k$-th most popular has weight
$1/k^{1.1}$, so a few questions dominate, as in real support traffic). Each request is typed in one of seven ways:
as written, with stray spaces, lowercased, without the "?", or with "hi," or "quick question:" in front:

```text
== data: traces and a replayed traffic stream ==
26 traced questions: mean model cost $0.001491; ~ measured model latency median 16.1 s (6 timed)
300 requests over 3 days, 23 distinct questions, 88 distinct strings; top question asked 93 times
examples: ['what does explain analyze do', 'What is the difference between json and jsonb?', 'How many digits can a numeric value have? ', 'Which error is 57014?']
```

**Exact cache.** `normalize(text, level)` has three levels: 0 as typed; 1 also Unicode NFC (one byte form for
characters that can be written two ways), trimmed, whitespace collapsed; 2 also casefolded (lowercased, including non-English letters) and trailing `?.!`
removed. `cache_key` hashes a JSON object of model, `max_tokens`, temperature, prompt version, scope and the
normalized question with SHA-256. `replay_exact(level, ttl)` replays the traffic through a dictionary:

```text
== exact cache: hit rate by normalization and TTL ==
normalization as typed                     hits 212/300 = 70.7%, saved $0.3128
normalization + whitespace                 hits 230/300 = 76.7%, saved $0.3391
normalization + case and end punctuation   hits 253/300 = 84.3%, saved $0.3740
TTL 1:00:00          hits 22.0%
TTL 1 day, 0:00:00   hits 73.0%
TTL 7 days, 0:00:00  hits 84.3%
upper bound (every repeat of a question is a hit): 92.3%; what stays out of reach for an exact key is 'hi, ...' and 'quick question: ...'
```

Popular traffic makes exact caching very effective: 70.7% with no normalization at all, 84.3% with it. The ceiling
is 92.3%: 300 requests with 23 distinct questions means at most 277 repeats. The gap from 84.3% to 92.3% is the
"hi, …" and "quick question: …" forms, which an exact key cannot match. The TTL matters as much as normalization.
Requests are spread over three days, so a 1-hour TTL keeps only 22%. Choose the TTL from how often your sources
change, not from the hit rate.

**The same cache in Postgres:** a table `llmcache.exact` with the key as primary key and an `expires_at`. A lookup
ignores expired rows; a miss upserts with `INSERT ... ON CONFLICT (key) DO UPDATE`. The lab asserts it gets exactly
the in-memory hit count:

```text
== exact cache in Postgres ==
Postgres cache, TTL 1 day: 219 hits, same as the in-memory replay: OK
rows: 47; expired at the end: 21
```

**Prompt caching: the layout decides.** The local backend caches the longest prefix it has already computed, as a
provider does. Four questions about one long VACUUM passage, each sent in two layouts with `max_tokens=1`, so the
timing is the prefill alone. "Stable prefix first" puts the request id and timestamp at the end of the user message.
"Variable text first" puts them at the start of the system prompt, a common mistake when people template a date into
the system prompt:

```text
== prompt caching: the layout decides ==
stable prefix first  prompt tokens [1471, 1472, 1470, 1468], reused from cache [0, 1424, 1424, 1425]
~ stable prefix first prefill seconds [12.02, 1.17, 1.55, 1.16]
variable text first  prompt tokens [1469, 1470, 1468, 1466], reused from cache [0, 0, 0, 0]
~ variable text first prefill seconds [11.55, 13.02, 13.86, 11.57]
stable prefix shared by requests 2-4: 1424 tokens of 1472 (97%)
input cost of the 4 requests at provider-style prices: $0.005881 without, $0.002391 with prompt caching (59% less)
P7's own stable prefix (system prompt + 2 examples) is 263 tokens: below a 1024-token minimum, so a provider would not cache it at all; the context changes with every question
```

Same tokens, same answers. With the stable prefix first, requests 2–4 reuse 1,424 of about 1,470 tokens, and prefill
drops from 12 s to about 1.2 s, ten times faster. With a timestamp at the front, nothing is ever reused. At
provider-style prices (write 1.25×, read 0.1×; VERIFY (as of 2026-12)) the input cost falls 59%.

The last line is the honest part for P7. Its stable prefix is only 263 tokens, below a typical minimum cacheable
length (1,024 in this lab's assumption), and the retrieved context, the bulk of the prompt, changes with every
question. Prompt caching pays for agents with long tool definitions, chat over one long document, and long system
prompts. It does little for a RAG pipeline whose context is new each time.

**Semantic cache.** Two test sets of 30 pairs (stored question, new question). Paraphrases should hit ("What is the default
value of work_mem?" against "What's work_mem set to by default?"). Near-misses must not
("status of order 1041" / "1042", "enable" / "disable row level security", "error 42P01" / "42P07"). `pair_cosines`
embeds both sides with the I2.1 model and computes the cosine in NumPy:

```text
== semantic cache: paraphrases against near-misses ==
cosine of paraphrase pairs:  min 0.154, median 0.817, max 0.974
cosine of near-miss pairs:   min 0.306, median 0.699, max 0.954
threshold 0.80: paraphrase hit rate 57%, near-miss wrong-answer rate 33%
threshold 0.85: paraphrase hit rate 43%, near-miss wrong-answer rate 30%
threshold 0.90: paraphrase hit rate 27%, near-miss wrong-answer rate 20%
threshold 0.95: paraphrase hit rate 7%, near-miss wrong-answer rate 3%
thresholds with >= 80% paraphrase hits AND <= 5% wrong answers: none
near-misses that look most alike: 'What is the status of order 1042?' ~ 'What is the status of order 1041?' 0.954; 'What is error 42P07?' ~ 'What is error 42P01?' 0.942; 'How do I disable row level security?' ~ 'How do I enable row level security?' 0.942; 'What lock does plain VACUUM take?' ~ 'What lock does VACUUM FULL take?' 0.925
```

The two distributions overlap heavily. The most dangerous near-misses score 0.92–0.95, higher than the median
paraphrase (0.817). Embeddings of short questions are dominated by the shared words; one changed digit or "enable"
versus "disable" barely moves them. A stronger embedding model or a second-stage check may shift the curves; whether it removes the overlap is
something to measure, not assume (exercise 2).

**With pgvector.** The stored questions go into `llmcache.semantic` with an HNSW index, and `lookup(question,
threshold, scope)` asks for the nearest stored question in the same scope with `ORDER BY embedding <=> %s LIMIT 1`.
pgvector's similarities match NumPy's to 1e-5 (it stores float32):

```text
== semantic cache with pgvector ==
pgvector cosine similarities match NumPy (to 1e-5, the float32 storage): OK
at threshold 0.9: 6 of 30 near-miss questions are served their near-miss partner's answer (wrong), e.g.:
  asked 'What is the status of order 1042?' -> served the answer to 'What is the status of order 1041?'
  asked 'How do I disable row level security?' -> served the answer to 'How do I enable row level security?'
  asked 'What lock does plain VACUUM take?' -> served the answer to 'What lock does VACUUM FULL take?'
1 more served a different stored question's answer; read them, a hit can be right:
  asked 'What is the default value of maintenance_work_mem?' -> served the answer to 'What is the default of maintenance_work_mem?'
```

The last line is a useful surprise. "What is the default value of maintenance_work_mem?" was written as a near-miss
of a *work_mem* question, but the cache holds a genuine paraphrase of it, and serving that answer is correct. Wrong
and right hits look identical to the cache; only a person reading them can tell. That is why a semantic cache needs
its own labelled test set and a sample of hits reviewed in production.

**Invalidation and scoping.** Each cached answer stores `source_chunks`, the chunk ids from its I4.5 trace. When
re-ingestion changes a chunk, one `DELETE ... WHERE %s = ANY(source_chunks)` removes every answer built on it. Then
one customer's order question is cached under `user:1`:

```text
== invalidation and scoping ==
re-ingestion changed chunk d32:c19: deleted 3 of 83 cached answers that cited it, e.g. 'What is the default transaction isolation level in PostgreSQL?'
user 2 asks "What's the status of my order 1005?":
  without scoping: nearest is 'Order 1005 is processing.' at 0.994 -> another customer's order status
  scoped to user:2: None (a miss: the model answers from user 2's own data); scoped to user:1: hit 'What is the status of my order 1005?' at 0.994
```

Without scoping, user 2 would be served user 1's order status at a similarity of 0.994: a data leak through the
cache. Scope is part of the key for the exact cache and a filter (`WHERE scope = %s`) for the semantic one.

## With your provider and a library

Provider prompt caching is either automatic or switched on by marking a cache breakpoint in the request; the
response's `usage` then reports cached input tokens separately (VERIFY (as of 2026-12) your provider's field names,
minimum length, TTL and prices). Read those fields into the I4.5 trace (`gen_ai.usage.cache_read_input_tokens` in the
lab) so the saving is measured, not assumed. For exact and semantic caches, libraries and gateways exist (VERIFY
(as of 2026-12) current options), but the exact cache is twenty lines over Postgres or Redis. The parts that need
thought, namely the key, the scope, the TTL, invalidation and the near-miss test set, are yours either way.

## In practice

- **When to use it:**
  - **Exact cache:** almost always for repeated, non-personal questions at temperature 0, with the prompt version
    and model in the key and a TTL matched to how often sources change.
  - **Prompt caching:** whenever a long stable prefix repeats within the provider's TTL: agents with many tools, chat
    over one document, long instructions. Put the stable part first.
  - **Semantic cache:** only where a wrong hit is cheap (FAQ-style answers with no ids, numbers or negations), with a
    high threshold, a near-miss test set, and hits sampled for review. Never for questions about a user's own data
    without scoping.
- **Failure modes:**
  - *A key missing a field:* the prompt version or model is not in the key, so a prompt fix keeps serving old answers.
  - *No scope:* one user's cached answer is served to another.
  - *A timestamp or request id at the start of the prompt:* the prompt cache never hits.
  - *Stale answers:* the docs changed and the TTL is a month. Invalidate by source.
  - *Semantic thresholds tuned on paraphrases only:* without near-misses you will choose a threshold that serves
    wrong answers.
  - *Caching at temperature > 0 or for creative tasks:* users expect variety; a cache returns the same text.
- **Defaults that work:**
  - Exact cache key = hash(model, parameters, prompt version, scope, normalized messages); normalization limited to
    whitespace and Unicode form unless tested further.
  - Cache hits marked on the trace (`llm.cache_hit`), with hit rate and saving on the dashboard.
  - Semantic cache off by default; on only with a measured near-miss rate near zero at the chosen threshold.

## Exercises

Save your work to `my-work/I/i4_4_caching.md` (and `.py`) and ask for a review.

1. **By hand:** (a) A model call costs \$0.003 and takes 2.4 s; a cache lookup costs \$0.00002 and takes 15 ms. At a
   40% hit rate, what are the expected cost and the expected latency per request? Above what hit rate does the cache
   save money at all? (b) A 4,000-token prefix with 500 new tokens per request, write 1.25×, read 0.1×. What do 1, 2
   and 20 requests cost with and without prompt caching, in token-prices? (c) Compute the cosine similarity of
   $\mathbf{a} = [1, 2, 2]$ and $\mathbf{b} = [2, 1, 2]$, and say whether it is a hit at $\tau = 0.9$.
2. **Code:** Copy the lab. (a) Add 10 near-misses of your own in categories the set lacks (negation: "Can I …" against
   "Can't I …"; units: "in MB" against "in GB"; time: "PostgreSQL 16" against "PostgreSQL 17") and 10 paraphrases, and
   rerun the threshold sweep. (b) Add a second-stage check to the semantic cache: on a candidate hit, run the I2.1
   cross-encoder (or a rule that requires every number and every negation word to match between the two questions)
   and serve the cached answer only if it agrees. Report paraphrase hit rate and near-miss wrong-answer rate at
   $\tau = 0.85$ with and without the second stage.
3. **Think:** A product manager wants a semantic cache in front of the bookstore agent "to cut the bill by 40%". Write
   your answer: which requests could be cached and how, which must never be, what the key and scope would be, how
   you would measure the saving and the wrong-answer rate before launch, and the one number that would make you say
   no.

## Takeaways

1. Expected cost with a cache is $c_{\text{look}} + (1 - h)C$: the hit rate is the saving. On popular P7 traffic an
   exact cache hit 84.3% with normalization and a 7-day TTL.
2. The exact-cache key must hold everything that determines the answer (model, parameters, prompt version, scope,
   normalized text); the TTL and source-based invalidation keep it fresh.
3. Prompt caching reuses a prefix's computation: stable parts first, variable parts last; it pays from the second use
   ($n > (w - r)/(1 - r)$) and here cut prefill tenfold and input cost by 59%. P7's 263-token stable prefix is too
   short to benefit.
4. A semantic cache is a fuzzy key: near-misses ("order 1041" against "1042") score 0.92–0.95, above the median
   paraphrase, and no threshold here gave 80% paraphrase hits with at most 5% wrong answers.
5. Scope every cache that touches user data: unscoped, user 2 was served user 1's order status at similarity 0.994.

**What builds on this:** [J2.1](../J/j2_1_model_serving.md) (serving, where the KV and prefix caches live);
[L2.2](../L/l2_2_ml_system_design.md) (caching in ML system-design interviews); P7 hardening (an exact cache with the
key and invalidation above, and its hit rate on your traces).
