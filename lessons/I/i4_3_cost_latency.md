# I4.3 Cost and latency: token accounting, model routing, streaming, batching

**Core** · Part I, week I4 (course week 27) · ~2 h · Lab:
[`labs/I/i4_3_cost_latency.py`](../../labs/I/i4_3_cost_latency.py)

## Why it matters

An LLM feature that costs \$0.004 a question is cheap in a demo and \$40,000 a year at 30,000 questions a day. It
also feels slow if the user stares at a spinner for six seconds. Cost and latency decide whether a feature ships,
which model it uses, and whether it survives its first invoice. They are also standard interview material: "your RAG
bill doubled, what do you do?" This lesson turns the I4.5 traces into a cost report by pipeline stage. It splits
latency into **time to first token** and generation time, and measures three savings against P7's quality: trimming
the context, **model routing**, and a batch API. It ends with concurrency against a rate limit. The honest finding
from the lab is that one of the three savings costs more than it saves on our system. You only learn that by
measuring.

## Prerequisite check

- The `usage` fields of a response and the price-per-million-tokens arithmetic? If not, revisit
  [I1.1](i1_1_llm_apis.md).
- Why generating each token needs one forward pass, and why the prompt is processed in one pass first (prefill and
  the KV cache)? If not, revisit [F2.4](../F/f2_4_decoding.md).
- The I4.5 traces in `obs.spans`, and the I2.4 human labels on the dev set? If not, run and read
  [I4.5](i4_5_observability.md) first; this lab reads its tables.
- The I2.3 citation check (every sentence cited, only ids from the context)? If not, revisit
  [I2.3](i2_3_rag_pipeline.md).
- Python `asyncio`: `async def`, `await`, `asyncio.gather`, `asyncio.Semaphore`. They work like `Promise.all` and a
  concurrency limiter such as `p-limit` in Node.

## Intuition

**You pay per token, in and out.** Every request is billed as input tokens × input price + output tokens × output
price. Output tokens cost several times more each. But a RAG request sends a lot more of them in than out: P7 sends
about 1,350 tokens and gets back about 30. So in a RAG system the context is the bill, and the cheapest token is the
one you do not send.

**Cost by stage.** A P7 request has several billable parts: embedding the question, reranking (a hosted reranker
charges per request), generation, and a share of the online judge (I4.5). Split the cost by stage before optimizing,
as you would profile before tuning code.

**Latency has two parts.** Before the first token appears, the model reads the whole prompt in one pass (prefill);
that wait is the time to first token (**TTFT**). After that, it produces one token per forward pass, each a short,
roughly constant step (F2.4). So

total ≈ TTFT + (output tokens − 1) × time per token.

Long prompts make the first token late. Long answers make the end late. With **streaming** (I1.1) the user starts
reading at the TTFT, so perceived latency is the TTFT even when the total is long.

**Three ways to spend less.**

1. **Trim the context.** Send the best 3 reranked chunks instead of 6. Fewer input tokens; maybe lower quality.
2. **Model routing.** Try a cheap model first; if its answer fails a check, pay for the big model too. It saves money
   only if most answers pass the check, because an escalated request pays for both models.
3. **Batch APIs** for work nobody is waiting for (the nightly eval run, backfills): submit many requests together,
   get results within hours, at a discount.

**Concurrency.** A provider limits requests (or tokens) per minute, a **rate limit**. Sending requests in parallel
raises **throughput** until you hit that limit. Past it, extra concurrency only produces `429 Too Many Requests` and
retries.

> **Bridge:** this is capacity planning and a cloud bill: cost per request, a profile by component, a cache or a
> cheaper instance type where it does not hurt, and a connection pool sized to the database's limit.
> **Where it breaks:** a REST endpoint costs about the same whatever the payload; an LLM call's cost scales with the
> size of every request and response. A prompt change is a cost change, and a more verbose answer is a latency
> change. Prompt design is a cost lever you review like an infrastructure change.

## The math

**Symbols**

| Symbol | Meaning | Shape / unit |
|---|---|---|
| $T_{\text{in}}, T_{\text{out}}$ | input and output tokens of a request | tokens |
| $c_{\text{in}}, c_{\text{out}}$ | prices per million input and output tokens | US$ |
| $C$ | cost of one request, $(T_{\text{in}} c_{\text{in}} + T_{\text{out}} c_{\text{out}})/10^6$ | US$ |
| $C_s, C_\ell$ | cost of one request on the small and the large model | US$ |
| $e$ | escalation rate: share of requests the router sends on to the large model | in $[0, 1]$ |
| $t_0$ | time to first token | s |
| $t_{\text{tok}}$ | time per generated token after the first | s |
| $L$ | the provider's limit on requests in flight at once | integer |
| $S$ | service time of one request | s |

**Trimming.** Cutting the input from $T_{\text{in}}$ to $T'_{\text{in}}$ saves $(T_{\text{in}} -
T'_{\text{in}})\,c_{\text{in}}/10^6$ per request. As a share of the cost, the saving is at most the input's share of
$C$. That share is large for RAG.

**Routing.** Every request pays for the small model; a share $e$ also pays for the large one:

$$C_{\text{routed}} = C_s + e\,C_\ell.$$

Routing is cheaper than "large only" when $C_s + e C_\ell < C_\ell$, that is when

$$e < 1 - \frac{C_s}{C_\ell}.$$

With a small model at a quarter of the price, the break-even escalation rate is $1 - 0.25 = 0.75$. Above it, routing
costs more than not routing. Quality also changes: kept small-model answers that are wrong now reach users.

**Latency.** $\text{total} \approx t_0 + (T_{\text{out}} - 1)\,t_{\text{tok}}$. A straight-line fit of measured
totals against output tokens estimates $t_{\text{tok}}$ (the slope) and roughly $t_0$ (the intercept).

**Throughput ceiling.** If at most $L$ requests can be in flight and each takes $S$ seconds, at most $L$ finish every
$S$ seconds:

$$\text{throughput} \le \frac{L}{S}.$$

This is Little's law (items in the system = arrival rate × time each spends there) solved for the rate.

## Worked example by hand

**One request** on the large tier (\$1.00 in, \$5.00 out per million): 1,400 in and 40 out cost
$(1400 \times 1 + 40 \times 5)/10^6 = (1400 + 200)/10^6 = \$0.0016$. Input is $1400/1600 = 88\%$ of it.

**Trimmed to 700 input tokens:** $(700 + 200)/10^6 = \$0.0009$, a saving of $1 - 0.0009/0.0016 = 43.8\%$.

**Routing** with a small tier at \$0.25 and \$1.25: $C_s = (1400 \times 0.25 + 40 \times 1.25)/10^6 = (350 + 50)/10^6 =
\$0.0004$. With 30% escalated: $0.0004 + 0.3 \times 0.0016 = \$0.00088$, 55% of large only. With 60%: \$0.00136, 85%.
With 80%: \$0.00168, 105%, more than not routing, as the break-even of 75% predicts.

**Latency** with $t_0 = 0.4$ s, $t_{\text{tok}} = 0.025$ s and 120 output tokens: $0.4 + 119 \times 0.025 = 3.375$ s.
With streaming, text appears after 0.4 s.

```text
== worked example by hand ==
large model, 1,400 in + 40 out: (1400 x 1.00 + 40 x 5.00) / 1e6 = $0.001600
trimmed to 700 in: $0.000900 -> saves 43.8% (input is 88% of this request's cost)
routing, small first ($0.000400) and 30% escalated: 0.000400 + 0.3 x 0.001600 = $0.000880 (55% of large only)
routing, small first ($0.000400) and 60% escalated: 0.000400 + 0.6 x 0.001600 = $0.001360 (85% of large only)
routing, small first ($0.000400) and 80% escalated: 0.000400 + 0.8 x 0.001600 = $0.001680 (105% of large only)
latency: TTFT 0.4 s + 119 more tokens x 0.025 s = 3.375 s total; with streaming the reader sees text after 0.4 s
```

## Key plot

![Scatter of four strategies by cost per million questions and share correct on 13 dev questions: small only at about 416 dollars and 0.54, large trimmed at 1,231 and 0.46, large only at 1,500 and 0.46, routed small to large at 1,802 and 0.46; the title says small only is cheapest and a gap of one question is noise at this n](img/i4_3_quality_vs_cost.png)

A quality-versus-cost chart: down and to the right is bad, up and to the left is good. Routing is the worst point,
the most expensive at no better quality. The small model scores one question higher than the large one, and at 13
questions that is noise, not evidence that the small model is better.

## From scratch in Python

**The price table** lives in one dictionary in config, `PRICES`. The "large" tier is I1.1's illustrative \$1.00/\$5.00;
the "small" tier is a quarter of that; embedding \$0.02 per million tokens; a hosted reranker \$2 per 1,000 requests;
batch at 50% of the price. These are illustrative tiers, not any provider's list price (VERIFY (as of 2026-12) against
your provider before quoting a number). On this laptop SmolLM2-360M stands in for "large" and SmolLM2-135M for
"small".

**A quality check we can run on any answer.** Comparing strategies needs a quality score for answers nobody has
labelled. `KEY` holds one regex per dev question for its key fact ("read committed", "GIN", "40001"), or a refusal for
the four unanswerable ones. `correct(gid, answer)` requires every regex to match. Before trusting it, the lab checks it
against the I2.4 human labels:

```text
== data: I4.5's traces and a quality check ==
26 traced dev questions with token counts
regex check vs human labels on the 18 labelled I2.3 answers: agree on 16; regex says correct 10, humans 8
disagreements: q20 (regex True, human False), q21 (regex True, human False)
```

It agrees on 16 of 18 and is lenient twice: the answer mentions the right fact but gets the question wrong. Good
enough to compare strategies, and every number below inherits that leniency.

**Cost per question by stage**, from the token counts on the I4.5 model spans and the price table:

```text
== cost per question by stage ==
tokens per question: 1346 in, 28.8 out (input is 97.9% of the tokens)
  embed        $0.000000    0.0%
  rerank       $0.002000   55.0%
  generate     $0.001491   41.0%
  judge (10%)  $0.000144    3.9%
  total        $0.003635 per question -> $3,635 per million questions
generation input tokens alone are 37.0% of the total: the context is the cost
```

Embedding a 12-token question costs nothing measurable. The hosted reranker is the biggest line, but only because of
the illustrative \$2 per 1,000 price. P7 reranks on its own CPU, where the cost is about 1.6 s of compute per question
(the rerank span in I4.5), not a bill. Within the model's cost, input is \$0.001346 of the \$0.001491, 90%. Check
your own reranker's pricing before you conclude anything from the top line.

**Saving 1: trim the context.** Keep the best `N_TRIM = 3` reranked chunks instead of 6 on the first 13 dev questions
(`N_EVAL`), reusing the reranked lists from the cost cell:

```text
== saving 1: trim the context ==
on the first 13 dev questions: input tokens 1334 -> 1084; cost $0.001500 -> $0.001231 (18% less)
correct: 6/13 with 6 chunks, 6/13 with 3
questions that changed: [('q12', True, False), ('q22', False, True)]
```

Halving the chunks cut input by only 19%, because the system prompt and the two worked examples (about 260 tokens)
and the question stay, and the context budget had already been trimming long chunks. Quality stayed at 6 of 13, but
two questions swapped: q12 lost the chunk it needed, and q22 got better without the distracting ones. "Same score"
hides changes in both directions; read the flips.

**Saving 2: model routing.** The small model answers first. `passes_check` is the I2.3 check: the answer parses,
cites only ids from the context, and either refuses or cites in every sentence. If it fails, the request escalates to
the large model:

```text
== saving 2: model routing ==
small model's answers that pass the check: 1/13; escalated 12
of the small answers that passed (and were kept), wrong by the regex check: 1
strategy                   correct   cost per question
small only                   7/13            0.000416
large only                   6/13            0.001500
large, trimmed               6/13            0.001231
routed small -> large        6/13            0.001802
```

The 135M model almost never cites, so 12 of 13 requests escalate. That escalation rate is far above the 75%
break-even, so routing costs 20% more than "large only". The one kept answer was wrong. Meanwhile "small only" scores
7 of 13 at under a third of the price. Two lessons. First, the router's signal decides everything: a check that the
cheap model nearly always fails makes routing a tax. Second, the small model is not worse *on what the regex
measures*, but it does not cite, and P7's contract is cited answers. Choose the signal and the quality measure from
what the product needs, then measure the escalation rate before you build the router.

**Latency.** Every live call so far was timed: 18 on the large model (the six timed I4.5 traces plus the trimmed
answers that were generated live rather than replayed) and 13 on the small one:

```text
== latency: time to first token and generation ==
~ large (360M): 18 timed calls, ~1155 tokens in; TTFT median 7.14 s; after the first token median 159 ms per token
~ small (135M): 13 timed calls, ~1334 tokens in; TTFT median 4.16 s; after the first token median 106 ms per token
~ large, straight-line fit: total ~= 11.23 s + 186 ms x tokens out
with streaming the reader waits the TTFT; without it, the whole total
```

On a laptop CPU, prefill of 1,100–1,300 tokens dominates: 7 s before the first word on the large model, then about
6 tokens a second. The small model is faster at both steps, and it was given more input. The fit's intercept
(11.2 s) is well above the median TTFT, because a few calls ran while the machine was busy (one took 50 s for 15
tokens), and a straight line through noisy points absorbs that. Use medians to describe, and the fit only for its
slope. A hosted API is far faster (VERIFY (as of 2026-12): TTFTs well under a second for prompts this size are common),
but the shape is the same: prompt length sets the TTFT, answer length sets the rest. The local backend also reuses
the cached prefix of the previous prompt (the shared system prompt and examples), as a provider's prompt cache does;
I4.4 measures that.

**Saving 3: a batch API** for the nightly eval run (answers plus judge over the dev set):

```text
== saving 3: batch API for offline jobs ==
one eval run over the 26 dev questions (answers + judge): $0.0761; through a batch API: $0.0380
500-question golden set nightly for a year: $534.01 interactive, $267.00 batched
never for a user waiting on the answer: a batch returns within hours, not seconds
```

Half price for work with no deadline (VERIFY (as of 2026-12) your provider's discount and turnaround window).

**Concurrency.** `FakeProvider` simulates an API that serves 4 requests at once (`LIMIT`), 100 ms each, and answers
429 to anything more. `run_batch(concurrency)` sends 24 requests through an `asyncio.Semaphore(concurrency)`, with
exponential backoff on 429s:

```text
== concurrency: throughput against the semaphore size ==
~ concurrency  1:   9.4 requests/s,   0 rejected with 429
~ concurrency  2:  18.8 requests/s,   0 rejected with 429
~ concurrency  4:  37.5 requests/s,   0 rejected with 429
~ concurrency  8:  26.6 requests/s,  18 rejected with 429
~ concurrency 16:  17.4 requests/s,  50 rejected with 429
the ceiling is LIMIT / service time = 4 / 0.1 s = 40 requests/s; past it, more concurrency only buys 429s
```

Throughput doubles with concurrency up to the limit and then falls. Requests that got a 429 sit in backoff instead of
working. Size the semaphore to the provider's limit, not "as high as possible".

## With your provider's tools

Providers report tokens in every response's `usage`, and most offer a token-counting endpoint, a batch API, prompt
caching (I4.4) and several model tiers (VERIFY (as of 2026-12) names, prices and limits). Their SDKs retry 429s with
backoff for you. What they do not give you is the per-stage, per-user, per-feature cost split; that comes from your
own traces (I4.5), with prices kept in config so a price change is a one-line diff.

## In practice

- **When to use it:**
  - **Trimming** first: it is free to try. Measure quality on the eval set, and read the questions that flip.
  - **Routing** when the small model passes a trustworthy check on most requests, so $e$ is well under
    $1 - C_s/C_\ell$, and when the check catches the small model's mistakes.
  - **Batch APIs** for evals, backfills, re-embedding and nightly reports.
  - **Streaming** for any answer longer than a sentence that a person reads.
- **Failure modes:**
  - *Optimizing the wrong stage:* profile by stage first. Here one illustrative price made rerank look like 55%.
  - *Routing on a signal the small model always fails:* 12 of 13 escalated, and routing cost 20% more.
  - *"Same accuracy" from a tiny eval:* 6/13 against 6/13 can hide two flips, and 7/13 against 6/13 is noise.
  - *Concurrency above the rate limit:* lower throughput, plus 429s in the logs.
  - *Measuring latency on a busy machine:* use medians and repeated runs; report the hardware.
  - *Ignoring output length:* a prompt change that doubles answer length doubles generation time and output cost.
- **Defaults that work:**
  - A price table in config with a VERIFY date; cost on every trace; a weekly cost-by-stage and cost-by-user report.
  - Budgets per request: a max context size and `max_tokens` sized to the answer you want.
  - Streaming on; TTFT and total both on the dashboard.
  - A semaphore at the provider's concurrency limit, backoff with jitter on 429.

## Exercises

Save your work to `my-work/I/i4_3_cost_latency.md` (and `.py`) and ask for a review.

1. **By hand:** (a) A request has 2,000 input and 150 output tokens at \$3.00 and \$15.00 per million. Compute its
   cost and the share that is input. If you trim the input to 1,200 tokens and cap the output at 100, what is the
   saving? (b) A small model costs 20% of the large one. What is the break-even escalation rate? If the small model
   passes the check on 70% of requests, what share of the large-only cost does routing cost? (c) With TTFT 0.6 s and
   20 ms per token, how long does a 250-token answer take, and when does a streaming user see the first word?
   (d) A provider allows 10 requests in flight and each takes 2.5 s. What is the maximum throughput per minute?
2. **Code:** Copy the lab. (a) Run a `max_tokens` sweep: ask the q05 context for a long answer ("Explain in detail
   how VACUUM, autovacuum and VACUUM FULL differ, with examples. Use the context. Write at least five sentences.")
   with `max_tokens` 8, 32 and 96 and `timed=True`, in that order, and print TTFT and total for each. Does total grow
   with output tokens as the formula says? Explain any difference you see between the three TTFTs. (b) Change the
   router's signal to a looser one: escalate only if the small answer is a refusal of an answerable question or cites
   nothing at all. Report the escalation rate, quality and cost next to the lab's four strategies, and say which
   strategy you would ship and why.
3. **Think:** Your RAG assistant's monthly bill went from \$8,000 to \$17,000 with traffic up only 10%. Using what the
   traces record, list the queries you would run in order to find the cause, three plausible causes and what each
   would look like in the data, and two fixes you would try first with how you would check that quality did not drop.

## Takeaways

1. Cost per request is $(T_{\text{in}} c_{\text{in}} + T_{\text{out}} c_{\text{out}})/10^6$; in RAG the input is most of
   the tokens (98% here), so the context is the bill.
2. Profile cost by stage before optimizing: embed, rerank, generate and judge; and check which stage's price is
   real for your setup.
3. Latency is TTFT (prefill, set by prompt length) plus output tokens × time per token; streaming makes the TTFT the
   perceived latency.
4. Routing costs $C_s + eC_\ell$ and only saves when $e < 1 - C_s/C_\ell$; on P7 the small model failed the citation
   check 12 times in 13, so routing cost 20% more than the large model alone.
5. Batch APIs halve the cost of work with no deadline; concurrency raises throughput only up to the limit $L/S$, after
   which it buys 429s.

**What builds on this:** [I4.4](i4_4_caching.md) (caching, the fourth saving); [J1.4](../J/j1_4_prompt_rag_finetune.md)
(prompting, RAG or fine-tuning, with these cost numbers); [J2.1](../J/j2_1_model_serving.md) (serving and batching
your own models); P7 hardening (the cost report for your pipeline) and P12's cost report.
