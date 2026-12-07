# Answer key: I4.5 Observability: tracing, logging prompts safely, online evals and feedback loops

Lesson: [`lessons/I/i4_5_observability.md`](../../../lessons/I/i4_5_observability.md)

## Exercise 1 (by hand)

**Solution:**

(a) $n = 12$, already sorted. The sum is $90 + 110 + 130 + 150 + 170 + 200 + 240 + 300 + 450 + 800 + 1600 + 6000 =
10{,}240$, so the mean is $10240/12 = 853.3$ ms.

| Percentile | Rank $r = 1 + p(n-1)$ | Neighbours | Value |
|---|---|---|---|
| p50 | $1 + 0.5 \times 11 = 6.5$ | 6th 200, 7th 240 | $200 + 0.5 \times 40 = 220$ ms |
| p90 | $1 + 0.9 \times 11 = 10.9$ | 10th 800, 11th 1600 | $800 + 0.9 \times 800 = 1520$ ms |
| p95 | $1 + 0.95 \times 11 = 11.45$ | 11th 1600, 12th 6000 | $1600 + 0.45 \times 4400 = 3580$ ms |

"Most users wait about…" should use the p50, 220 ms. The mean (853 ms) is higher than 10 of the 12 values because of
the single 6-second request; it describes almost nobody.

(b) Serving, per request: $(1200 \times 0.25 + 80 \times 1.25)/10^6 = (300 + 100)/10^6 = \$0.0004$. Per day:
$40{,}000 \times 0.0004 = \$16.00$.

Judging: $0.1 \times 40{,}000 = 4{,}000$ judged requests. Each reads $1200 + 80 = 1280$ tokens and writes 15:
$(1280 \times 1.00 + 15 \times 5.00)/10^6 = (1280 + 75)/10^6 = \$0.001355$. Per day: $4000 \times 0.001355 = \$5.42$,
which is $5.42/16 = 34\%$ of the serving cost. A judge on a bigger model than the one it judges is expensive even at
10%; that is a reason to sample, and to use deterministic checks on all traffic.

(c) Unfaithful answers per day: $0.03 \times 40{,}000 = 1{,}200$. The judge sees 10% of traffic, so about 120 of
them; at 80% recall it flags about 96. (It will also flag some faithful answers; that number needs the judge's false
positive rate from I2.4.)

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) mean 853.3 and the argument against it | 1 |
| (a) ranks computed with $1 + p(n-1)$, and p50 220, p90 1520, p95 3580 | 3 |
| (a) chooses p50 for the "most users" sentence | 0.5 |
| (b) serving \$0.0004 per request, \$16 per day | 1.5 |
| (b) judge \$0.001355 per judged request, \$5.42 per day, 34% | 2 |
| (c) 1,200 unfaithful, 120 seen, 96 flagged | 1.5 |
| (c) or (b) notes a consequence (judge cost, false positives) | 0.5 |

**Likely mistakes:**
- Taking p95 as "the 95th-percent position", $0.95 \times 12 = 11.4$, and rounding to the 11th value (1600). Several
  definitions exist; the lesson's (linear, numpy's default and Postgres's `percentile_cont`) gives 3580. State which
  one you use.
- Forgetting that the judge reads the answer as well as the input, or pricing the judge at the small model's rates.
- In (c), applying the 80% recall to all 1,200 unfaithful answers. The judge only sees the sampled 10%.

## Exercise 2 (code)

**Solution:** [`i4_5_observability_ex2.py`](i4_5_observability_ex2.py). It runs the lab quietly (which rebuilds the
`obs` schema), adds an audit trace per answered request with one span per guardrail check, splits the model-span
latency by `llm.cache_hit`, and runs a PII test over the store, including a planted violation that must make it fail.
Real output:

```text
lab executed: obs.spans, obs.payloads, obs.evals and obs.feedback are filled

(a) block rate per guardrail check, from the spans
   check | n | blocked | transformed | block %
   guardrail.input.language | 26 | 0 | 0 | 0.0
   guardrail.input.length | 26 | 0 | 0 | 0.0
   guardrail.input.pii | 26 | 0 | 0 | 0.0
   guardrail.output.grounded | 26 | 14 | 0 | 53.8
   guardrail.output.pii | 26 | 0 | 0 | 0.0

(b) model-span latency split by cache_hit (varies run to run)
~  cache_hit=False n= 6 p50   16070.6 ms  p95   42148.8 ms
~  cache_hit=True  n=20 p50       0.1 ms  p95       0.1 ms

(c) PII test over obs.spans attributes, redacted payloads and feedback comments
  test_no_pii_in_obs on 374 rows: passed
  planted violation caught: PII in the observability store: [('span', 'asha.k@example.com'), ('span', '4539 1488 0343 6467')]
  rows named 'oops' after rollback: 0
```

What a good write-up concludes:

- (a) The grounded check blocks 14 of 26 answers (53.8%), the same 14 as in I4.1; nothing else fires on the dev
  questions, which contain no PII. In your own pipeline the check spans belong inside the request trace (under
  `guardrails.input` and `guardrails.output`), so that a blocked request shows *which* check blocked it next to the
  retrieval and the model call. The audit-trace approach here avoids re-running the pipeline and is the right shape
  for a backfill.
- (b) Real model calls have a p50 around 16 s and a p95 around 42 s on this laptop, against the 0.1 ms the lab's
  mixed panel showed. Six calls is a small sample; report $n$ with every percentile.
- (c) The test passes on the store and fails on a planted email and card number, so it can fail. It checks Luhn
  before calling a digit string a card, otherwise order numbers and timestamps would trip it. Run it in CI against a
  staging copy, and as a scheduled job on production samples.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) one span per check with the decision as an attribute, nested under a parent with the trace link | 2 |
| (a) block-rate SQL over the spans, grouped by check | 1.5 |
| (b) latency split by `llm.cache_hit`, with $n$ reported | 2 |
| (c) test scans span attributes, redacted payloads and feedback, with email, Luhn-valid card and phone checks | 2 |
| (c) shows the test can fail (planted violation), and leaves the store clean afterwards | 1.5 |
| Code runs end to end | 1 |

**Likely mistakes:**
- Putting the check's *reason* (which may quote the user's text) in a span attribute. Record the decision and the
  check name; the reason goes in the redacted payload if anywhere.
- Filtering `cache_hit = false` with `->>` and no cast: `attributes->>'llm.cache_hit'` is the text `'false'`, so
  compare with `::boolean` or with the string.
- A PII test that cannot fail (wrong table, wrong column, regex that never matches). Always plant a violation.
- Planting the violation without a transaction and leaving it in the store.

## Exercise 3 (think)

**Strong answer:** "Proposal: store traces (timings, token counts, costs, decisions) for every request, with users as
pseudonymous ids. Store prompts and completions only after redaction with our PII detector, and keep those 30 days.
Store the full, unredacted text for a 1–2% sample chosen by hashing the trace id, for 7 days, in a separate table with
access limited to a named group, every read logged. Users who opt out of quality review are never sampled.
Thumbs-down comments are redacted and kept with the trace. Deletion: everything is keyed by the pseudonymous user id,
so a deletion request deletes that user's rows in all tables, and the retention job deletes expired rows daily.
Golden-set items made from real traffic are rewritten by a person so that no user text survives in them. What we lose:
we cannot debug an arbitrary old request in full, only its redacted form; redaction misses some PII (names, free
text), so 'no user text stored' is not literally met by the redacted tier, and legal must decide whether redacted text
counts; and a 1–2% sample means rare failures are seen late. If legal still says no, the fallback is no stored text
at all, only structured fields plus an opt-in 'share this conversation' button for users who report a problem."

**Weak answer:** "We'll anonymize everything with a PII filter and then we can store all of it, so both sides are
happy."

**Why it is weak:** redaction is not anonymization (names, context and free text still identify people, and I4.1
measured that regexes find no names); "store all of it" ignores retention, sampling, access control and deletion; and
it promises legal something the system cannot guarantee.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Tiers: structured traces for all, redacted text with retention, full text for a small hashed sample with short retention | 3 |
| Access control and audit of who reads full text | 1.5 |
| Deletion on request, keyed by a pseudonymous id, plus a retention job | 1.5 |
| Honest about what redaction does not achieve, and what debugging ability is lost | 2 |
| A fallback or opt-in that respects the legal constraint | 1 |
| Golden-set items scrubbed of user text | 1 |

## Scoring

Total 30 pts. Pass ≥ 70% (21 pts). Topic ids to revisit for each lost criterion: percentiles → A6.1; cost arithmetic
→ I1.1 and I4.3; spans, SQL dashboards and safe logging → I4.5; redaction and its limits → I4.1 and B1.2; judges and
their error rates → I2.4.
