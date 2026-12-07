# I4.5 Observability: tracing, logging prompts safely, online evals and feedback loops

**Core** · Part I, week I4 (course week 27) · ~2 h · Lab:
[`labs/I/i4_5_observability.py`](../../labs/I/i4_5_observability.py)

## Why it matters

A user says "your assistant told me work_mem defaults to 64 GB". To answer them you need to know what was retrieved,
what prompt version ran, what the model said, how long it took, and what it cost. You need it for that one request,
days later, without having logged anyone's card number. That is **observability** for an LLM system. It is also where
your next eval items come from: the answers users disliked and the ones an automatic judge flagged. The I4.3 cost
report and the I4.4 cache replay in this week both read the traces this lab writes, and J2.2's monitoring builds on
them. Interviewers ask "how do you know your LLM feature works in production?"; the answer is traces, a dashboard,
**online evals** on a sample, and a **feedback loop** into the golden set. This lesson builds each one from scratch,
then with OpenTelemetry.

## Prerequisite check

- The P7 pipeline's stages (retrieve, rerank, assemble, generate) and the `usage` fields of a model response
  (input and output tokens)? If not, revisit [I2.3](i2_3_rag_pipeline.md) and [I1.1](i1_1_llm_apis.md).
- Prompt versions? If not, revisit [I1.2](i1_2_prompting.md).
- The I2.4 faithfulness judge and the human labels on the dev set? If not, revisit [I2.4](i2_4_rag_evals.md).
- PII redaction from [I4.1](i4_1_guardrails.md).
- Percentiles: the median is the middle value of a sorted list. This lesson defines p95 below.
- Python context managers (`with ...:`) and Postgres `jsonb`. You use both at work.

## Intuition

**A trace is a tree of timed steps.** One user request is one **trace**, identified by a **trace id**. Each step
inside it (retrieval, rerank, the model call, the guardrails) is a **span**: a name, a start and end time, a parent
span, and attributes (key–value pairs such as `gen_ai.usage.input_tokens: 1371`). Nesting the spans shows where the
time went. Drawn as a waterfall, one P7 request is mostly one long purple bar: the model call.

**What to record on the model span.** Model name, input and output tokens, cost, latency, **time to first token**,
whether a cache served it, the stop reason, and the prompt version. With those on every span, "cost per user per day"
and "p95 latency of the model call since prompt v2" become SQL queries.

**The payload problem.** In ordinary distributed tracing you record timings and ids, not request bodies. In an LLM
system the payload (the prompt and the completion) is the most useful thing to log, because that is where quality
problems live. It is also the most sensitive: users paste personal data into prompts. So redaction and sampling are
part of the design:

- Store the redacted text for every trace, with a long retention.
- Store the full text for a small sample only, with a short retention.
- Never put an email address in a span attribute; record a pseudonymous user id instead.

**Online evals.** Offline evals (I2.4) score a fixed golden set. Online evals score real traffic. A cheap
deterministic check (is every sentence cited?) can run on 100% of requests inside the request. An expensive LLM judge
runs on a sample, say 10%, after the answer has been sent. The sample is chosen by hashing the trace id, so every
process makes the same decision about the same trace.

**The feedback loop.** Thumbs-down clicks and judge failures point at the requests worth reading. A person reads
them, writes the correct answer and its evidence, and the item joins the golden set. Next time the offline eval
catches that failure before release.

> **Bridge:** this is the distributed tracing you already run: OpenTelemetry spans across NestJS services, a trace id
> in every log line, Grafana panels over p95 latency. The span tree, context propagation and exporters are the same.
> **Where it breaks:** in a web service you log the route and the status code and never the body. Here the body is
> the main signal, it holds the users' own words, and a single prompt can contain someone's medical history. And
> "200 OK" says nothing: a fluent, fast, wrong answer looks perfect on a latency dashboard. You need quality signals
> (judges, feedback, refusal rates) next to the usual ones.

## The math

**Symbols**

| Symbol | Meaning | Shape / unit |
|---|---|---|
| $x_{(1)} \le \dots \le x_{(n)}$ | $n$ latencies sorted from smallest to largest | ms |
| $p$ | the percentile wanted, as a fraction (0.5, 0.95) | in $[0, 1]$ |
| $r$ | the (fractional) rank of the percentile in the sorted list | number in $[1, n]$ |
| $T_{\text{in}}, T_{\text{out}}$ | input and output tokens of one request | tokens |
| $c_{\text{in}}, c_{\text{out}}$ | price per million input and output tokens | US$ |
| $s$ | sampling rate for online evals | in $[0, 1]$ |
| $N$ | traces per day | integer |

**Percentiles.** The p95 latency is the value 95% of requests are faster than. With $n$ sorted values, the linear
rule (numpy's default, and Postgres's `percentile_cont`) puts the percentile at rank

$$r = 1 + p\,(n - 1).$$

If $r$ is a whole number, the percentile is $x_{(r)}$. Otherwise it lies between the neighbours: with $k = \lfloor r
\rfloor$ (the whole part) and $f = r - k$ (the fraction), it is $x_{(k)} + f\,(x_{(k+1)} - x_{(k)})$. The mean is a poor
summary of latency because one 4-second request pulls it far above what most users see. Report p50 for "typical"
and p95 (or p99) for "the bad experiences".

**Cost of one request.** $\text{cost} = (T_{\text{in}} c_{\text{in}} + T_{\text{out}} c_{\text{out}}) / 10^6$.
Summing it per user and per day is a `GROUP BY` over the spans.

**Sampling.** Judging a share $s$ of $N$ traces gives about $sN$ judged traces a day. If a share $\phi$ of answers
fail, about $\phi s N$ failing traces turn up to read. A deterministic sampler keeps trace $t$ if
$\text{hash}(t) \bmod 100 < 100s$. A good hash spreads ids evenly, so the share kept is close to $s$, though not exact
on small $N$.

## Worked example by hand

**Percentiles of 10 latencies** (ms), sorted: 120, 150, 180, 200, 250, 300, 400, 900, 2500, 4000.

- Mean: the sum is 9,000, so 900 ms. Only two requests were that slow; the mean describes nobody.
- p50: $r = 1 + 0.5 \times 9 = 5.5$, between the 5th (250) and 6th (300): $250 + 0.5 \times 50 = 275$ ms.
- p95: $r = 1 + 0.95 \times 9 = 9.55$, between the 9th (2,500) and 10th (4,000): $2500 + 0.55 \times 1500 = 3325$ ms.

**Cost.** 1,500 input and 60 output tokens at \$1.00 and \$5.00 per million:
$(1500 \times 1.00 + 60 \times 5.00)/10^6 = (1500 + 300)/10^6 = \$0.0018$. At 10,000 requests a day, \$18.00.

**Sampling.** 10% of 10,000 traces a day is 1,000 judged. If 5% of answers fail, about 50 failing traces to read.

```text
== worked example by hand ==
10 latencies (ms), sorted: [120, 150, 180, 200, 250, 300, 400, 900, 2500, 4000]
mean 900 ms; p50 = midway between the 5th and 6th = 275 ms; p95 = 9th + 0.55 x (10th - 9th) = 3325 ms
one request, 1,500 input + 60 output tokens at $1.00 / $5.00 per M: (1500 x 1.00 + 60 x 5.00) / 1e6 = $0.001800; 10,000 a day = $18.00
10% sample of 10,000 traces a day = 1,000 judged; a 5% failure rate gives about 50 failing traces to read
```

## Key plot

![Waterfall of one P7 request, q01: rag.request 19,676 ms on top; retrieve 239 ms, rerank 2,268 ms, assemble 18 ms, the model call 17,124 ms with a first-token mark near 16 s, guardrails 3 ms; the title says the model call is 87% of the time](img/i4_5_trace_waterfall.png)

One P7 request on the laptop's CPU: the model call is 87% of the time, and most of that is before the first token
(prefill of about 1,400 input tokens, F2.4). Reranking is the second-biggest bar. Retrieval, assembly and the
guardrails are too thin to matter. Every optimization question starts with this picture.

## From scratch in Python

**The tracer.** About 40 lines. `Span` is a dataclass: trace id, span id, parent id, name, start, end, attributes,
status. `Tracer.span(name, **attrs)` is a context manager. It reads the current span from a `contextvars.ContextVar`
(Python's equivalent of Node's `AsyncLocalStorage`, and the same mechanism OpenTelemetry uses), makes the new span its child, sets itself as current, and on exit records the
end time, and status `ERROR` with the error type if an exception escaped. The clock is simulated, so three days of
traffic replay in a minute. A replayed model call advances the clock by the latency recorded when the answer was
generated, and a parent span adds only its own time outside its children:

```text
== a tracer from scratch ==
retrieve  trace 2913c693 span b9d29a5f parent a28ac2a2    40.0 ms
generate  trace 2913c693 span e24cf79f parent a28ac2a2  1200.0 ms
request   trace 2913c693 span a28ac2a2 parent -         1240.0 ms
children share the root's trace id and point at it as parent: OK
```

**The store.** Four Postgres tables in the schema `obs`, all keyed by trace id: `spans` (attributes as `jsonb`),
`payloads` (prompt and completion text, a `full_text` flag and an `expires_at`), `evals` (judge scores) and `feedback`
(thumbs).

```text
== the obs schema in Postgres ==
tables: obs.spans, obs.payloads, obs.evals, obs.feedback
```

**The traced pipeline.** `traced_answer(g, user)` is P7 with a span per stage. The model span carries the
OpenTelemetry GenAI attribute names (`gen_ai.request.model`, `gen_ai.usage.input_tokens`, …) plus our own
(`llm.cost_usd`, `llm.latency_s`, `llm.ttft_s`, `llm.cache_hit`). The root carries `enduser.id` (a hash of the email,
never the email), `prompt.version` and the question id. Traffic is the 26 dev questions from 4 users over 3 simulated
days, plus one request whose retrieval times out. Six answers are generated live so their latency is real; the other
20 are replayed from I2.3's recordings, which kept no timing:

```text
== tracing the P7 pipeline ==
~ 27 requests traced in 47 s (26 answers replayed)
158 spans in 27 traces; 6 answers carry a measured latency
~ rag.request                                parent -             19676.4 ms {'answer.refused': False, 'answer.grounded': True}
~ retrieve                                   parent rag.request     239.0 ms {}
~ rerank                                     parent rag.request    2268.4 ms {}
~ assemble                                   parent rag.request      18.3 ms {'context.tokens': 1077}
~ chat HuggingFaceTB/SmolLM2-360M-Instruct   parent rag.request   17124.2 ms {'gen_ai.usage.input_tokens': 1371, 'gen_ai.usage.output_tokens': 21, 'gen_ai.usage.cache_read_input_tokens': 0}
~ guardrails.output                          parent rag.request       2.9 ms {'answer.refused': False, 'answer.grounded': True, 'answer.schema_ok': False}
```

The root's 19,676 ms is the sum of its children plus 24 ms of logging: no time is hidden or counted twice. Notice the
last span: `answer.grounded: True` but `answer.schema_ok: False`. This answer cites a chunk that was not in its
context, the q01 case from I4.1. The trace shows it without anyone reading the answer.

**Logging prompts safely.** `log_payload` always stores the I4.1-redacted text with 90 days' retention, and stores
the full text only if the trace is in the 10% sample, with 14 days:

```text
== logging prompts safely ==
redacted: 52 payloads from 26 traces, kept 90 days
full text: 6 payloads from 3 traces, kept 14 days
a redacted prompt starts: 'user=[EMAIL]\n<context>\n[d21:c6] (Resource Consumption > Memo'
redacted payloads that still contain an email address: 0
spans whose attributes contain an '@': 0 (users are recorded as u_520f8680, not by email)
retention job on 2026-12-20 deletes 6 full-text payloads (their 14 days are over); 52 redacted ones remain
```

The two checks after the sample line are tests you should keep in CI: no email in redacted payloads, no `@` in span
attributes. Retention is a `DELETE ... WHERE expires_at < now()` run daily.

**The dashboard in SQL.** Every number on an LLM dashboard is a query over the spans:

```text
== dashboard SQL ==
-- requests, errors and refusals per day
   day | requests | errors | refusals | cost_usd
   2026-12-01 | 9 | 0 | 3 | 0.013301
   2026-12-02 | 10 | 1 | 2 | 0.014106
   2026-12-03 | 8 | 0 | 3 | 0.011352
-- tokens and cost per request
   avg_input | avg_output | max_input | avg_cost_usd
   1347 | 28.8 | 1517 | 0.001491
-- cost per user
   user_ref | requests | cost_usd
   u_520f8680 | 7 | 0.010631
   u_1301411a | 6 | 0.009768
   u_0b538e11 | 8 | 0.009638
   u_2e5ae27e | 6 | 0.008722
-- grounded rate and schema failures
   grounded | schema_fail | answers
   12 | 3 | 26
-- latency per span name (p50 and p95; varies run to run)
~  rag.request                                n=26 p50   1922.3 ms  p95  19730.2 ms
~  chat HuggingFaceTB/SmolLM2-360M-Instruct   n=26 p50      0.1 ms  p95  18155.8 ms
~  rerank                                     n=26 p50   1592.4 ms  p95   2551.8 ms
~  retrieve                                   n=26 p50     38.2 ms  p95    124.8 ms
~  assemble                                   n=26 p50      8.5 ms  p95     18.3 ms
~  guardrails.output                          n=26 p50      0.1 ms  p95      0.1 ms
model spans served from the cassette with no recorded latency (a cache hit): 20/26
```

Input is 1,347 tokens per request against 28.8 output tokens: the prompt, mostly retrieved context, is what you pay
for (I4.3). The model's p50 of 0.1 ms is a trap. 20 of 26 model spans were served instantly from the recording, so
the median is a cache hit. A dashboard that mixes cache hits with real calls shows a latency no real call has. Split
the panel by `llm.cache_hit`, as I4.4 does for real caches. The error request on day 2 is the retrieval timeout; its
root span has status `ERROR` and `error.type: TimeoutError`.

**Online evals.** The sampler picks traces by hash; the I2.4 judge (same prompt and few-shot examples) runs on them and
writes a row to `obs.evals`:

```text
== online evals on a 10% sample ==
q17: judge says 'unsupported' (human label: False)
q27: judge says 'unsupported' (human label: none)
q35: judge says 'unparseable' (human label: True)
sampled 3 of 26 answered traces (12%; the hash decides, so the share is near 10%, not exactly)
```

On q17 the judge agrees with the human label. q27 has no human label, so the judge's verdict is the only signal. On
q35 the 360M judge did not produce "supported" or "unsupported" at all. Count unparseable verdicts as their own
outcome and watch their rate: a judge that silently fails looks like a judge that silently passes.

**Feedback and the loop.** `feedback(trace_id, thumbs, comment)` is what a `POST /feedback` handler does: check that
the trace exists, redact the comment, store the row. Clicks are simulated from the human labels (half of the wrong
answers get a thumbs-down, a third of the right ones a thumbs-up, most get nothing). One SQL query then collects every
trace with a thumbs-down or an "unsupported" verdict, with all its reasons, and writes them to
`golden_candidates.jsonl` with `status: "to review"` and an empty reference answer:

```text
== feedback and the loop back to the golden set ==
feedback rows: {-1: 5, 1: 3}; comment stored as 'wrong answer, email me at [EMAIL]'
6 traces become candidate golden-set items (outputs/i4_5/golden_candidates.jsonl), e.g.:
  q01: 'What is the default value of work_mem?' ['thumbs-down']
  q17: 'How many digits can a numeric value have?' ['thumbs-down', 'judge: unsupported']
  q27: 'How can I force a WITH query to be computed once i' ['judge: unsupported']
  q43: 'What is the maximum size of a single PostgreSQL da' ['thumbs-down', 'not grounded']
a person writes the reference answer and evidence before an item joins the golden set
```

The user's comment contained their email; it was redacted before storage. A candidate never goes into the golden set
automatically. If the model's wrong answer became the reference, the eval would learn to reward it.

## With the OpenTelemetry SDK

The OpenTelemetry Python SDK (`opentelemetry-sdk`, VERIFY (as of 2026-12) version) replaces the tracer. A
`TracerProvider` with a span processor and an exporter (the lab uses the in-memory exporter; in production an OTLP
exporter sends spans to a collector), and `tracer.start_as_current_span(name)` instead of `Tracer.span`. The attribute
names come from the GenAI semantic conventions (VERIFY (as of 2026-12): they were still marked experimental, and the
Python constants live in `opentelemetry.semconv._incubating`, an import path that may change):

```text
== with the OpenTelemetry SDK ==
OpenTelemetry spans (name, parent): assemble <- rag.request; chat HuggingFaceTB/SmolLM2-360M-Instruct <- rag.request; guardrails.output <- rag.request; rag.request <- -; rerank <- rag.request; retrieve <- rag.request
same span names and parent links as the from-scratch tracer: OK
model span attributes: {'gen_ai.operation.name': 'chat', 'gen_ai.request.model': 'HuggingFaceTB/SmolLM2-360M-Instruct', 'gen_ai.usage.input_tokens': 1371, 'gen_ai.usage.output_tokens': 21}
one trace id for all 6 spans: True
```

The same tree, the same names. Hosted and open-source LLM tracing tools (for example Langfuse and Arize Phoenix;
VERIFY (as of 2026-12) names, licences and features) accept OpenTelemetry spans and add prompt views, judge runs and
dataset building on top. Using standard attribute names is what lets you switch between them.

## In practice

- **When to use it:**
  - **Tracing:** from the first deployment, on every request. Spans are cheap; the request you did not trace is the
    one you will be asked about.
  - **Full-text payloads:** a small sample, short retention, access-controlled, after redaction has been checked.
  - **Online judges:** on a sample, asynchronously, never in the request path. Deterministic checks can run on all
    traffic.
  - **Feedback:** a thumbs control on every answer, with optional text, stored against the trace id.
- **Failure modes:**
  - *Raw prompts in logs:* a debug `print(messages)` in production writes users' data into your log system with no
    retention. Grep for it in review.
  - *PII in attributes:* user emails as `user.id`, the question text as a span name. Use pseudonymous ids and fixed
    span names.
  - *Mixed populations on one panel:* cache hits next to real calls, streaming next to non-streaming. Split by the
    attribute that separates them.
  - *Mean latency:* report p50 and p95.
  - *An unmeasured judge:* the online judge needs the same agreement check against human labels as in I2.4, and an
    "unparseable" rate.
  - *Auto-adding failures to the golden set:* the wrong answer becomes the reference. A person writes the reference.
- **Defaults that work:**
  - Root span per request with user ref, prompt version, model and outcome; a child span per stage; GenAI attribute
    names.
  - Redacted payloads 30–90 days, full text 1–10% for 7–14 days (check your privacy policy and regulations).
  - Online judge on 5–10% of traffic, with alerts on the unsupported rate and the refusal rate.
  - A weekly review of thumbs-down and judge failures; a few become golden-set items each week.

## Exercises

Save your work to `my-work/I/i4_5_observability.md` (and `.py`) and ask for a review.

1. **By hand:** (a) For the 12 latencies (ms) 90, 110, 130, 150, 170, 200, 240, 300, 450, 800, 1600, 6000, compute
   the mean, p50, p90 and p95 with the linear rule, and say which one a "most users wait about…" sentence should use.
   (b) A service handles 40,000 requests a day at 1,200 input and 80 output tokens each, at \$0.25 and \$1.25 per
   million. What does it cost per day? A 10% sample is judged by a model at \$1.00 and \$5.00 per million, reading
   the input plus the answer and writing 15 tokens. What does the judging cost per day, as a share of the serving
   cost? (c) If 3% of answers are unfaithful, how many unfaithful answers will the judge see per day, and how many will
   it flag if it catches 80% of them?
2. **Code:** Copy the lab. (a) Add a span around the guardrails of I4.1 (one child span per check, with the decision
   as an attribute) and a dashboard query for each check's block rate. (b) Add `llm.cache_hit` as a filter to the
   latency query and report p50 and p95 of the model span for real calls only. (c) Write a test that fails if any
   span attribute or redacted payload contains an email address, a card number that passes Luhn, or a phone number,
   and run it against your `obs` schema.
3. **Think:** Your legal team says "no user text may be stored anywhere". Your ML lead says "we cannot improve the
   model without reading real conversations". Design the logging policy that you would propose to both: what is
   stored, redacted how, for how long, who can read it, how the sample is chosen, how a user's data is deleted on
   request, and what you lose in debugging ability compared with storing everything.

## Takeaways

1. A trace is a tree of spans (name, start, end, parent, attributes) under one trace id; record model, tokens, cost,
   latency, TTFT, cache hit and prompt version on the model span, using the GenAI attribute names.
2. The payload is the most useful and most sensitive thing you log: redact always, keep full text for a small sample
   with short retention, and keep emails out of attributes.
3. Dashboard numbers are SQL over spans: p50 and p95 (rank $1 + p(n-1)$), tokens and cost per request, user and day,
   error and refusal rates. Split panels when populations mix: here the model's p50 of 0.1 ms was a cache artefact.
4. Online evals run cheap checks on all traffic and a judge on a hashed sample, asynchronously; measure the judge,
   including how often it is unparseable.
5. Thumbs-down and judge failures become candidate golden-set items that a person completes: production failures feed
   the offline eval.

**What builds on this:** [I4.3](i4_3_cost_latency.md) (the cost and latency report from these traces);
[I4.4](i4_4_caching.md) (replaying the traffic through caches); [J2.2](../J/j2_2_monitoring_drift.md) (monitoring and
alerts); [J2.3](../J/j2_3_ci_for_ml.md) (the golden set and its gate); P7 hardening (tracing on your pipeline).
