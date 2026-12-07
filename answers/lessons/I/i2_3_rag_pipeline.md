# Answer key: I2.3 The RAG pipeline: retrieval, reranking, context assembly, citations

Lesson: [`lessons/I/i2_3_rag_pipeline.md`](../../../lessons/I/i2_3_rag_pipeline.md)

## Exercise 1 (by hand)

**Solution.**

(a) Walk the candidates in rerank order with $B = 500$:

1. `d3:c4`: 220 tokens, total $0 + 220 = 220 \le 500$ → kept.
2. `d3:c5`: it follows `d3:c4` in the same document, so it costs $220 - 40 = 180$ new tokens; $220 + 180 = 400 \le 500$
   → kept.
3. `d8:c1`: $400 + 150 = 550 > 500$ → skipped.
4. `d2:c0`: $400 + 90 = 490 \le 500$ → kept.

Kept `d3:c4`, `d3:c5`, `d2:c0`; 490 tokens. A shorter, lower-ranked chunk can fit after a longer one was skipped. That
is why the loop must `continue` past a chunk that does not fit, not `break`.

(b) $C = \{$`d3:c4`, `d3:c5`, `d2:c0`$\}$, $A = \{$`d3:c5`, `d2:c0`, `d6:c2`$\}$, $A \setminus C = \{$`d6:c2`$\}$: one
invalid citation. `d6:c2` was never among the candidates, so the model either invented the id or remembered it from
somewhere else. Either way the user cannot check the claim against what the model was shown.

(c) Reranking 30 candidates: $30 \times 25 = 750$ ms, plus retrieval $12 + 5 = 17$ ms, about 0.77 s per question.
Reranking the whole 100,000-chunk corpus: $100{,}000 \times 25$ ms $= 2{,}500$ s, about 42 minutes per question.

(d) Order: 6.2, then 2.5, then −1.0. Sigmoids: $\sigma(6.2) = 1/(1 + e^{-6.2}) = 0.998$, $\sigma(2.5) = 0.924$,
$\sigma(-1.0) = 0.269$. The sigmoid is strictly increasing, so the order is unchanged. Only the order matters for
reranking, so the lab keeps raw logits. (A sigmoid is useful if you want a threshold such as "drop candidates below
0.5", but such thresholds need calibrating on your data.)

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Kept ids and 490 tokens, with the overlap counted once and the skip-then-continue step | 4 |
| (b) `d6:c2` invalid, with the reason (never in the context) | 2 |
| (c) 0.77 s (or 0.75 s) and about 2,500 s | 3 |
| (d) Order, three sigmoids, and "monotonic, so no change" | 3 |

**Likely mistakes:**

- (a) Stopping at the first chunk that does not fit (`break` instead of `continue`), which loses `d2:c0`; or charging
  `d3:c5` its full 220 tokens.
- (b) Also marking `d3:c5` invalid because it "repeats" text of `d3:c4`. It was in the context, so the citation is
  valid.
- (c) Forgetting that the cross-encoder cost is per question, so it multiplies with traffic.
- (d) Computing $e^{6.2}$ instead of $e^{-6.2}$ in the denominator.

## Exercise 2 (code)

**Solution:** [`i2_3_rag_pipeline_ex2.py`](i2_3_rag_pipeline_ex2.py). It copies the lab's pipeline, varies the
budget, and generates the reversed-order answers into a separate cassette (the reading-order answers are reused from
the lab's). Real output (local backend):

```text
== (a) context recall by budget ==
budget  context recall  mean tokens  mean chunks
   300           0.500          273          1.0
   600           0.818          506          1.8
  1200           0.864         1052          3.9
  2400           0.955         1616          6.0
(6 reranked chunks are the most any budget can hold; at 2400 all 6 fit)

== (b) answers with the chunks in reverse order ==
~ 52 answers in 219 s (26 reused)
order                   refused    cited  uncited rejected
reading order (lab)           8        1       14        3
reversed                      7        1       18        0
questions whose outcome changed: 7 of 26 ['q01', 'q03', 'q05', 'q17', 'q21', 'q27', 'q34']
```

Interpretation a strong answer gives:

- **Budget.** Context recall rises steeply to 600 tokens and then slowly: 0.50 at one chunk, 0.82 at two, 0.86 at
  four, 0.95 when all six reranked chunks fit. At 1200 (the lab's setting) 3 of 22 questions lose their evidence to the
  budget. 2400 tokens recovers 2 of them for about 50% more input tokens per question. Whether that is worth it depends
  on what generation does with the extra text, which (a) does not measure.
- **Order.** Reversing the order changed 7 of 26 outcomes. All 3 rejections disappeared. q03 and q17 stopped copying
  the few-shot example and wrote uncited answers; q03's is wrong, since it claims hash indexes handle range
  comparisons. q01 became a refusal. Three questions that had been refused were answered: q05 correctly (ACCESS
  EXCLUSIVE) and q27 correctly (MATERIALIZED), q34 with a wrong error name. q21 became a refusal. Fully cited answers stayed at 1. Read the answers,
  not just the counts: "fewer rejections" here partly means "wrong answers that no longer trip the citation check". So
  order matters to this model, but not in a "best chunk first wins" way; the change mostly moved answers between
  failure modes.
- **What not to conclude.** On 26 questions, with one model at temperature 0, a change of 7 outcomes is consistent
  with sensitivity to small prompt changes in general. Any rewording might move as many. To claim an *order* effect
  you would compare several random orders, or several paraphrased prompts, against reversed, on more questions, and
  judge correctness rather than format (I2.4). "Lost in the middle" was shown for long contexts with many documents.
  4 chunks and about 1,000 tokens is not that regime.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| Context recall computed from kept chunks (not from the reranked list) at four budgets, with mean tokens | 4 |
| Reversed assembly that keeps every chunk's id and label, and the same budget | 3 |
| Separate cassette or `LLM_FRESH`, so the lab's recordings stay valid | 2 |
| Outcome table for both orders and the list of changed questions | 2 |
| Conclusion that separates what the data show from what 26 questions cannot show | 3 |

**Likely mistakes:**

- Computing context recall from the reranked top 6 instead of what `assemble` kept: the budget then has no effect.
- Reversing the chunks but keeping the `(continues)` trimming, which now joins text out of order. Each chunk needs its
  own full label in reverse.
- Writing the reversed answers into the lab's cassette. That is harmless for the cache (the keys differ), but it mixes
  experiments into the lab's recordings.
- Concluding "reading order is better" from one run.

## Exercise 3 (think)

**Strong answer:** a trace through every stage, each with a check and a log line.

- *Ingest:* two versions of the runbook were indexed and neither was marked superseded. Fix: store `version`,
  `effective_from`, `superseded_by` and `source_url` per document; re-ingest by content hash on every change;
  delete or flag old versions; alert when two documents have near-identical titles with different dates.
- *Retrieval:* the old version ranked high because its text matched the question best. Fix: filter `WHERE
  superseded_by IS NULL` (or demote old versions in the ranking), and filter by the service and environment the
  engineer is on call for. Log the retrieved ids with their versions.
- *Rerank:* the cross-encoder judges relevance, not freshness, so it cannot fix this. Log scores and kept ids.
- *Assembly:* put the version and date in each chunk's label line (`[d12:c3] (Runbook X, v3, 2025-04-02)`), so the
  model and the user can see it. Log dropped ids, since the current version may have been cut by the budget.
- *Generation:* the prompt says to prefer the most recent version and to say when sources conflict. A model cannot
  know which version is current unless the context says so.
- *Citation check:* the ids were valid, so it passed. Add a rule-based check that every cited document is current,
  and block or warn on superseded citations.
- *UI:* show the cited runbook's version and date next to the command, link to the source, and add a confirmation step
  for destructive commands. For incidents, the assistant should never be the only source.
- *Post-mortem logging:* per request the question, user, retrieved/reranked/kept/dropped/cited ids with versions,
  the prompt version, model, and answer. With that you can say "retrieval returned v2 and v3, the reranker put v2
  first, assembly kept both, the model followed v2".

**Weak answer:** "The model hallucinated; we should tell it in the prompt to use the latest information and add a
disclaimer." The model did not hallucinate: it faithfully used a retrieved document. The fault was in ingestion and
retrieval metadata, which a prompt cannot fix, and there is no logging plan.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Identifies ingestion/metadata (versioning, superseded docs) as the root cause | 2 |
| A retrieval-time filter or demotion based on that metadata | 2 |
| Says what rerank, assembly and the citation check can and cannot catch | 2 |
| A UI or process safeguard for destructive commands | 2 |
| Per-stage logging that lets the post-mortem pin the failing stage | 2 |

## Scoring

Total 36 pts. Pass ≥ 70% (26 pts). Topic ids to revisit for each lost criterion: packing, budgets and citation checks
→ I2.3; reranking cost and retrieve-then-rank → I2.3, B6.2; the cross-encoder → F2.1; experiment design and small
samples → I2.4, A6.3a; document metadata and filters → I2.2.
