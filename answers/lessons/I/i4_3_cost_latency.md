# Answer key: I4.3 Cost and latency: token accounting, model routing, streaming, batching

Lesson: [`lessons/I/i4_3_cost_latency.md`](../../../lessons/I/i4_3_cost_latency.md)

## Exercise 1 (by hand)

**Solution:**

(a) $C = (2000 \times 3 + 150 \times 15)/10^6 = (6000 + 2250)/10^6 = \$0.00825$. Input share:
$6000/8250 = 72.7\%$. Trimmed and capped: $(1200 \times 3 + 100 \times 15)/10^6 = (3600 + 1500)/10^6 = \$0.0051$.
Saving: $1 - 5100/8250 = 38.2\%$, of which trimming the input gives $2400/8250 = 29.1$ points and capping the output
$750/8250 = 9.1$ points.

(b) $C_s = 0.2\,C_\ell$, so the break-even escalation rate is $1 - C_s/C_\ell = 1 - 0.2 = 0.8$. Passing on 70% means
$e = 0.3$: $C_{\text{routed}} = 0.2\,C_\ell + 0.3\,C_\ell = 0.5\,C_\ell$, **half** the large-only cost (if the kept
small answers are good enough).

(c) $0.6 + (250 - 1) \times 0.02 = 0.6 + 4.98 = 5.58$ s. With streaming the first word appears at the TTFT, 0.6 s.

(d) $L/S = 10/2.5 = 4$ requests per second, so at most $4 \times 60 = 240$ per minute.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) \$0.00825, 72.7% input | 1.5 |
| (a) \$0.0051 and a 38.2% saving | 1.5 |
| (b) break-even 0.8 from $1 - C_s/C_\ell$ | 1.5 |
| (b) routed cost 0.5 of large-only, with $e = 0.3$ named | 1.5 |
| (c) 5.58 s total, 0.6 s to the first word | 2 |
| (d) 240 per minute from $L/S$ | 2 |

**Likely mistakes:**
- Using $250 \times 0.02$ instead of $249 \times 0.02$: the first token is part of the TTFT. The difference (0.02 s)
  is small; the idea matters.
- Taking $e$ as the pass rate (0.7) instead of the escalation rate (0.3).
- Forgetting that escalated requests pay for both models, which gives $0.3\,C_\ell$ instead of $0.5\,C_\ell$.
- Computing throughput as $1/S$ (one at a time) and ignoring the limit of 10 in flight.

## Exercise 2 (code)

**Solution:** [`i4_3_cost_latency_ex2.py`](i4_3_cost_latency_ex2.py). It runs the lab quietly, then makes (or
replays) the three timed calls of the sweep and adds the loose router. Real output:

```text
lab executed: traces, the regex check, the four strategies and the small model's answers are available

(a) max_tokens sweep on one prompt (timings vary run to run)
~ max_tokens   8:   8 tokens out, TTFT 15.79 s, total 29.65 s, prompt 1264 tokens of which 0 reused from the previous call
~ max_tokens  32:  32 tokens out, TTFT  0.94 s, total 11.40 s, prompt 1264 tokens of which 1263 reused from the previous call
~ max_tokens  96:  96 tokens out, TTFT  0.31 s, total 31.49 s, prompt 1264 tokens of which 1263 reused from the previous call
~ seconds per token after the first: [1.979, 0.337, 0.328]
~ generation time (total - TTFT) ~= 8.38 s + 223 ms x tokens out

(b) loose signal: escalated 11/13 (break-even escalation rate 0.75)
strategy                   correct   cost per question
small only                   7/13            0.000416
large only                   6/13            0.001500
large, trimmed               6/13            0.001231
routed small -> large        6/13            0.001802
routed, loose signal         7/13            0.001704
small answers kept by the loose signal: ['q01', 'q09']; wrong by the regex check: ['q01']
small answers that cite anything at all: 2/13
```

What a good write-up concludes:

- (a) Calls 2 and 3 fit the formula: about 0.33 s per token after the first, so 96 tokens take about three times as
  long as 32. Call 1 does not: 2 s per token, because the laptop was busy during that call. One noisy point ruins the
  straight-line fit (an 8.4 s intercept for generation time is meaningless), so repeat each setting and use medians.
  The TTFTs differ for a different reason: calls 2 and 3 reuse 1,263 of 1,264 prompt tokens from the previous call,
  so prefill is skipped. That is prompt (prefix) caching, the subject of I4.4. A sweep that changes `max_tokens`
  must hold everything else fixed, including whether the cache is warm: run each setting cold (or each warm) and in
  shuffled order, or the TTFT column measures the cache instead of the prompt.
- (b) The loose signal keeps 2 of 13 small answers (escalates 11), still above the 0.75 break-even, so it costs 14%
  more than large-only (\$0.001704 against \$0.001500). It scores 7 of 13, one more than large-only, at this $n$ a
  difference of one question. One of the two kept answers (q01) is wrong. The small model cites something in only 2
  of 13 answers, so any citation-based signal escalates almost everything. Shipping decision: none of the routed
  variants. Either "large, trimmed" (P7's contract is cited answers, which the small model does not produce) or, if
  citations can be dropped from the contract, "small only", which needs a proper eval (more questions, human labels,
  intervals) first. The real fix for routing is a signal that the small model can pass when it is right.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) sweep implemented with `timed=True` and the same prompt for all three values | 1.5 |
| (a) per-token time computed from total − TTFT, and the noisy call identified rather than averaged in | 2 |
| (a) the TTFT drop explained by prefix reuse (the `cached_tokens` column), with a fix for the sweep design | 2 |
| (b) loose signal implemented; escalation rate, quality and cost next to the lab's strategies | 2 |
| (b) compared with the break-even rate; explains why it still costs more | 1 |
| (b) a shipping decision with a reason tied to the product's contract and the sample size | 1.5 |

**Likely mistakes:**
- Reading the falling TTFT as "longer answers start faster". The cache, not `max_tokens`, changed.
- Trusting the fitted intercept and slope without looking at the points.
- Declaring the loose router a win because it scored 7/13: one question at $n = 13$ is noise, and it costs more than
  the large model alone.
- Escalating on "refused" for unanswerable questions, where a refusal is the correct answer (not an issue on these 13,
  but it is in the full dev set).

## Exercise 3 (think)

**Strong answer:** "Traffic rose 10% but cost rose 112%, so cost per request roughly doubled. First query: cost per
day split by stage and by model from the spans, to see which line grew. Then tokens per request (input and output,
p50 and p95) per day, and requests per user. Three plausible causes: (1) input tokens per request doubled, for example
a retrieval change raised the number of chunks or the context budget, or a prompt version added long examples; it
shows as avg input tokens jumping on the day `prompt.version` or the retrieval config changed. (2) Output tokens grew,
for example a prompt change made answers verbose or `max_tokens` was raised; avg output tokens up, and latency up with
it. (3) A routing or model change: more requests going to the large model (escalation rate up), or the default model
changed to a pricier one; it shows as the cost-by-model split shifting with unchanged tokens. Also worth a query: a
few users or an integration retrying in a loop (cost per user, requests per trace), and lost cache hits (hit rate down
after a key change). First fixes: revert or trim the context to the old budget, or cap `max_tokens` to the answer
length we need; then run the offline eval on the golden set before and after, and watch the online judge's
unsupported rate and the thumbs-down rate for a week after the change."

**Weak answer:** "The provider probably raised prices, or usage grew. We should switch to a cheaper model and add
caching."

**Why it is weak:** it guesses instead of querying the traces, ignores that traffic only rose 10%, does not check
which stage or token count grew, and proposes changes (a cheaper model) that may hurt quality without any plan to
measure that.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Notes that cost per request doubled, since traffic rose only 10% | 1 |
| Ordered queries over the traces: cost by stage and model, tokens per request over time, cost per user | 3 |
| Three plausible causes, each with what it would look like in the data | 3 |
| Two first fixes that target the found cause | 1.5 |
| A quality check for the fixes: offline eval before and after, online signals after | 1.5 |

## Scoring

Total 30 pts. Pass ≥ 70% (21 pts). Topic ids to revisit for each lost criterion: token cost arithmetic → I1.1 and
I4.3; TTFT, prefill and decode → F2.4; prefix caching → I4.4; traces and dashboards → I4.5; comparing strategies on a
small eval → I2.4.
