# Answer key: I4.4 Caching: exact, prompt and semantic caching, and what each saves

Lesson: [`lessons/I/i4_4_caching.md`](../../../lessons/I/i4_4_caching.md)

## Exercise 1 (by hand)

**Solution:**

(a) Every request pays the lookup; the 60% that miss also pay the model.

- Cost: $0.00002 + 0.6 \times 0.003 = 0.00002 + 0.0018 = \$0.00182$, against \$0.003 with no cache (39.3% less).
- Latency: $0.015 + 0.6 \times 2.4 = 0.015 + 1.44 = 1.455$ s on average, against 2.4 s. (The *distribution* is
  bimodal: 40% of users wait 15 ms, 60% wait 2.415 s. The mean describes nobody, as in I4.5.)
- Break-even: the cache saves money when $c_{\text{look}} + (1 - h)C < C$, that is $h > c_{\text{look}}/C =
  0.00002/0.003 = 0.67\%$. Almost any hit rate pays for the lookup; the cost of a cache is mostly in staleness and
  wrong hits, not in lookups.

(b) $P = 4000$, $V = 500$, $w = 1.25$, $r = 0.1$. Without caching, $n(P + V) = 4500n$. With caching,
$Pw + (n-1)Pr + nV = 5000 + 400(n - 1) + 500n$.

| $n$ | Without | With | Change |
|---|---|---|---|
| 1 | 4,500 | $5000 + 0 + 500 = 5{,}500$ | 22.2% more |
| 2 | 9,000 | $5000 + 400 + 1000 = 6{,}400$ | 28.9% less |
| 20 | 90,000 | $5000 + 7600 + 10000 = 22{,}600$ | 74.9% less |

Break-even from the lesson: $n > (w - r)/(1 - r) = 1.28$, so from the second request, as the table shows.

(c) $\mathbf{a}^\top \mathbf{b} = 1 \times 2 + 2 \times 1 + 2 \times 2 = 8$. $\lVert \mathbf{a} \rVert = \sqrt{1 + 4 + 4} =
3$, $\lVert \mathbf{b} \rVert = 3$. Cosine $= 8/9 = 0.889$: **a miss** at $\tau = 0.9$.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) expected cost \$0.00182 with the lookup on every request | 1.5 |
| (a) expected latency 1.455 s (and ideally the bimodal note) | 1.5 |
| (a) break-even hit rate 0.67% | 1 |
| (b) both formulas written, and the six numbers | 3 |
| (b) single use costs more, two uses already save | 1 |
| (c) dot product, both norms, 0.889, a miss | 2 |

**Likely mistakes:**
- Charging the lookup only on hits ($h \times c_{\text{look}}$). Every request looks up first, hit or miss.
- Applying the read price to the first request. The first request writes the cache at $w$.
- Forgetting the variable part $nV$, which caching never discounts.
- Using the dot product without dividing by the norms. Only for unit-length vectors (the lab's `normalize_embeddings`)
  is the dot product the cosine.

## Exercise 2 (code)

**Solution:** [`i4_4_caching_ex2.py`](i4_4_caching_ex2.py). It runs the lab quietly to reuse its embedder and test
sets, adds 10 near-misses and 10 paraphrases, and adds a "critical tokens" second stage. Real output:

```text
lab executed: the embedder and the two test sets are available

(a) 40 paraphrases and 40 near-misses (lab's 30 + my 10 each)
  my near-misses: cosine min 0.793, median 0.955, max 0.993
    0.993  'How do I convert a timestamp to a date?' ~ 'How do I convert a date to a timestamp?'
    0.985  'How do I copy data from a file into a table?' ~ 'How do I copy data from a table into a file?'
    0.968  'Does a unique index allow one NULL?' ~ 'Does a unique index allow many NULLs?'
    0.956  'Is the default work_mem 4 MB?' ~ 'Is the default work_mem 4 GB?'
  threshold 0.80: paraphrase hit rate 55%, near-miss wrong-answer rate 48%
  threshold 0.85: paraphrase hit rate 40%, near-miss wrong-answer rate 45%
  threshold 0.90: paraphrase hit rate 20%, near-miss wrong-answer rate 38%
  threshold 0.95: paraphrase hit rate 5%, near-miss wrong-answer rate 20%

(b) second-stage check on candidate hits at threshold 0.85
  cosine only                paraphrase hit rate 40% (16/40), near-miss wrong-answer rate 45% (18/40)
  cosine + critical tokens   paraphrase hit rate 32% (13/40), near-miss wrong-answer rate 8% (3/40)
  paraphrases the check wrongly rejects: [('What lock does VACUUM FULL take on a table?', 'Which table lock is acquired by VACUUM FULL?'), ('How do I list all databases in psql?', 'Which psql command shows every database?'), ('What is the default port of PostgreSQL?', 'Which port does Postgres listen on by default?')]
  near-misses that still get through: [('When was order 1006 shipped?', 'When was order 1006 ordered?'), ('How do I convert a timestamp to a date?', 'How do I convert a date to a timestamp?'), ('How do I copy data from a file into a table?', 'How do I copy data from a table into a file?')]
  with the check at threshold 0.70: paraphrase hit rate 50%, near-miss wrong-answer rate 18%
  with the check at threshold 0.75: paraphrase hit rate 40%, near-miss wrong-answer rate 12%
  with the check at threshold 0.80: paraphrase hit rate 40%, near-miss wrong-answer rate 10%
```

What a good write-up concludes:

- (a) The new near-misses are worse than the lab's: median cosine 0.955, and swapping two words ("timestamp to a
  date" against "date to a timestamp") scores 0.993. Sentence embeddings of short questions largely ignore word
  order, negation and units. With them added, the wrong-answer rate is higher than the paraphrase hit rate at every
  threshold from 0.85 up.
- (b) Requiring the same ids, numbers, all-caps keywords and polarity words cuts the wrong-answer rate at 0.85 from 45%
  to 8%, at the cost of a lower paraphrase hit rate (40% to 32%). It rejects true paraphrases when one side uses a
  word from the list and the other does not ("on", "all"), and it cannot see order ("from a file into a table"
  against "from a table into a file") or plain content words ("shipped" against "ordered"). 8% wrong answers is still
  far too many for anything a user relies on. The check makes the cache less dangerous; it does not make it safe. A
  model-based equivalence check (an LLM or a cross-encoder trained for paraphrase detection) is the next thing to try,
  and it must be measured on the same two sets, with its cost and latency added to every candidate hit.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) 10 near-misses in the requested categories (negation, units, versions) plus others, and 10 paraphrases | 2 |
| (a) the sweep rerun on the combined sets, with the hardest new pairs shown | 1.5 |
| (b) a second stage implemented and applied only to candidate hits | 2 |
| (b) paraphrase hit rate and wrong-answer rate at 0.85, with and without it | 1.5 |
| (b) lists what the check wrongly rejects and what still gets through, and explains why | 2 |
| States that the remaining wrong-answer rate is still too high to serve, with a next step | 1 |

**Likely mistakes:**
- Duplicating pairs that are already in the lab's sets, which inflates the counts (the first draft of this solution
  did this and had to replace two paraphrases).
- Running the second stage on all pairs instead of on candidate hits, which mixes up the two stages' effects.
- Reporting only the near-miss improvement and not the paraphrase hits lost.
- Building the check from a word list without testing it on paraphrases: a list that includes "to" or "from" rejects
  ordinary paraphrases.

## Exercise 3 (think)

**Strong answer:** "First split the agent's requests by type, from the traces. Questions about the user's own data
(order status, their account) must never come from a shared cache; at most an exact cache scoped to the user with a
TTL of minutes, and even then the tool calls should run, because the order may have changed. Catalogue questions
(prices, stock, shipping costs) depend on tool results that change, so the safe cache is on the tool layer: cache
`search_books` and `calculate_shipping` results by their arguments with short TTLs, invalidated when the catalogue
changes, rather than caching the agent's final answer. Generic policy questions ('what is your return policy?') can
use an exact cache on normalized text, keyed by model, prompt version and the policy document's version. A semantic
cache is the last step, only for the generic questions, with a near-miss test set built from our own traffic
(order numbers, 'cancel' against 'don't cancel', countries and weights) and a second-stage check. Before launch I
would replay a week of traffic through each layer to measure the hit rate and the cost saving per layer, measure the
wrong-answer rate of the semantic layer on the near-miss set and on a reviewed sample of its hits, and check that no
answer crosses users. The 40% target may be unrealistic: if most of the bill is personal-data questions, little of it
is cacheable. The number that makes me say no: any wrong-answer rate on the near-miss set above about 1% for the
semantic layer, or any cross-user hit at all."

**Weak answer:** "Embed each user message and return the cached answer when the similarity is above 0.95, which is
very strict, so wrong answers will be rare. That should give us the 40%."

**Why it is weak:** the lab's own sets show near-misses above 0.95 ("order 1042" against "1041" at 0.954; "date to
timestamp" at 0.993), so 0.95 is not strict; personal-data questions would cross users without scoping; tool results
change, so cached answers go stale; and there is no measurement of what share of traffic is cacheable at all.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Splits requests by type and excludes (or scopes) personal-data questions | 2 |
| Caches at the right layer (tool results, generic answers) with keys, TTLs and invalidation | 2 |
| Semantic cache restricted, with a domain near-miss set and a second stage | 2 |
| Measures hit rate and saving by replaying traces, and wrong-answer rate on the near-miss set and on sampled hits | 2 |
| Questions whether 40% is achievable from the traffic mix | 1 |
| Names a concrete no-go number (wrong-answer rate, any cross-user hit) | 1 |

## Scoring

Total 30 pts. Pass ≥ 70% (21 pts). Topic ids to revisit for each lost criterion: hit-rate and prompt-cache arithmetic
→ I4.4; cosine similarity and embeddings → I2.1 and A1.5; thresholds and the trade-off between two error rates →
B4.4; traces and replay → I4.5; scoping and least privilege → I4.2.
