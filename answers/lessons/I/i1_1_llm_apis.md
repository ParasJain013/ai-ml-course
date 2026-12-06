# Answer key: I1.1 LLM APIs: messages, system prompts, tokens, streaming, rate limits, retries

Lesson: [`lessons/I/i1_1_llm_apis.md`](../../../lessons/I/i1_1_llm_apis.md)

## Exercise 1 (by hand)

**Solution.** Each turn adds the user message (40) and, after it is answered, the answer (150): 190 tokens per finished
turn. Template tokens are ignored, as the exercise allows (state it if you include them).

(a) Turn 1: $900 + 40 = 940$ input tokens. Turn 2 resends turn 1's question and answer: $900 + 40 + 150 + 40 = 1{,}130$.
Turn 3: $900 + 2 \times 190 + 40 = 1{,}320$. Total input $940 + 1{,}130 + 1{,}320 = 3{,}390$; total output
$3 \times 150 = 450$.
Cost $= (3{,}390 \times 1 + 450 \times 5)/10^6 = 0.00339 + 0.00225 = \$0.00564$.

(b) Turn $j$ carries $j - 1$ finished turns: $n_{\text{in}}(j) = 940 + 190\,(j - 1)$. Summing over $j = 1 \dots L$ and using
$\sum_{j=1}^{L}(j-1) = L(L-1)/2$:

$$\sum_{j=1}^{L} n_{\text{in}}(j) = 940\,L + 190\,\frac{L(L-1)}{2} = 940\,L + 95\,L(L-1).$$

For $L = 10$: $9{,}400 + 95 \times 90 = 9{,}400 + 8{,}550 = 17{,}950$ input tokens (output $1{,}500$; cost
$0.01795 + 0.0075 = \$0.02545$). The quadratic term already matches the linear one at 10 turns; at 30 turns it is
three times larger. This is why long chats need history trimming or summarizing (I3.1).

(c) Caps $\min(10, 1 \cdot 2^{k-1})$ for $k = 1..5$: $1, 2, 4, 8, 10$ s. With full jitter the expected wait is half
each cap: $(1 + 2 + 4 + 8 + 10)/2 = 12.5$ s.

(d) Turn 10's input is $940 + 190 \times 9 = 2{,}650$; each request reserves $2{,}650 + 300 = 2{,}950$ tokens. The
bucket starts at $40{,}000$ and refills at $40{,}000/60 = 666.7$ tokens/s. After the 30th reservation the balance is
$40{,}000 - 30 \times 2{,}950 = -48{,}500$, so the 30th request waits $48{,}500 / 666.7 = 72.75$ s. (The first request
to wait is the 14th: $40{,}000/2{,}950 = 13.6$.)

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Three input counts with the earlier turns resent, total cost with separate input and output prices | 4 |
| (b) Correct $n_{\text{in}}(j)$, the sum with $L(L-1)/2$, evaluated at $L = 10$, and the quadratic growth named | 4 |
| (c) Five caps with the cap at 10 applied, expected total as half the sum | 3 |
| (d) Reservation includes `max_tokens`, refill rate per second, correct 72.75 s | 3 |

**Likely mistakes:**

- (a) Forgetting that the system prompt is resent every turn, or that answers become input on the next turn (gives
  $3 \times 940$).
- (b) Writing $190\,j$ instead of $190\,(j - 1)$ (off by one turn), or summing to $L^2/2$ without the $-L$ term.
- (c) Using the cap itself as the wait (that is backoff without jitter: 25 s), or forgetting the cap (16 s for retry 5).
- (d) Reserving only the input tokens (the output also counts against the limit), or dividing by the per-minute rate
  instead of the per-second rate (gives 1.2 instead of 72.75).

## Exercise 2 (code)

**Solution:** [`i1_1_llm_apis_ex2.py`](i1_1_llm_apis_ex2.py). Real output:

```text
== (a) a combined rate limiter ==
estimate per request: 107 tiktoken tokens x 1.3 + 100 max_tokens = 240
10 requests at t=0 (60 rpm, 2,000 tpm): waits [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.8, 12.0] s -> the TOKEN bucket binds
5 tiny requests at once (3 rpm, 1M tpm): waits [0.0, 0.0, 0.0, 20.0, 40.0] s -> the REQUEST bucket binds
PASS combined limiter waits for the slower bucket

== (b) retry logging ==
attempt 1 failed: 529 overloaded_error, waited 0.318 s
attempt 2 failed: 529 overloaded_error, waited 0.270 s
PASS 529 -> 529 -> 200 logs two lines and returns 'fine'

== (c) streaming retries only before the first delta ==
error before any text: retried 1 time(s); user saw ['Hel', 'lo']; final text 'Hello'
PASS an error before the first delta is retried invisibly
error after text: raised overloaded_error after output; HTTP calls 1; user saw ['Hel']
PASS an error after the first delta is raised, not retried (the caller decides what to show)
```

The key ideas:

- (a) `acquire()` reserves from both buckets and returns the **larger** wait. Both reservations are taken even when one
  bucket is the bottleneck; that is correct, because the request will consume both when it is sent. The safety factor
  (1.3 here) comes from a measurement like the lab's (reported/estimated = 1.75 for short prompts, where the template
  dominates; less for long ones).
- (b) One structured log entry per failed attempt (attempt number, status, error type, wait), not a free-text line:
  I4.5 aggregates these.
- (c) The exception carries `after_output`. The retry loop re-raises immediately when it is set, because a retry would
  either show the user a second, different answer after the first half, or silently replace text they already read.

**Rubric (16 pts):**

| Criterion | Points |
|---|---|
| (a) Two buckets, the wait is the maximum, token cost = estimate × safety + `max_tokens`, tested with a fake clock | 5 |
| (b) Structured per-attempt log, a `respx` test of 529 → 529 → 200 asserting two entries and the returned text | 4 |
| (c) Retry before the first delta, raise after it; both cases tested with SSE bodies in `respx` | 5 |
| Tests never sleep or touch the network; readable, typed code | 2 |

**Likely mistakes:**

- Reserving only from the bucket that is short, so the other drifts out of sync.
- Estimating tokens without `max_tokens`, so long answers blow through the tokens-per-minute limit.
- Tests that call `time.sleep` for real (slow suites that people stop running) or hit the network.
- In (c), retrying on any error inside `stream()`, including after text was shown; or swallowing the error and
  returning half an answer with `stop_reason` empty.
- Faking a stream with a list of strings instead of real SSE bytes, so the parser is never tested.

## Exercise 3 (think)

**Strong answer:**

- *429 bursts at 9:00 on Mondays:* a traffic spike (everyone opens the tool at the start of the week) hits the
  account's per-minute limits, and the client probably retries quickly and in lockstep (no jitter, or retries in
  several layers: the SDK's 2 retries times your own loop times a NestJS interceptor), which turns a short overload into
  a few minutes of 429s. Check the logs for the attempt numbers and the intervals between retries.
- *40-second spinners:* no streaming, so users wait for the whole answer; long backoff with a large cap and no overall
  deadline; and possibly answers that are long because `max_tokens` is high and nothing asks for brevity. The fix is
  streaming to the browser (SSE or WebSockets through the backend), a deadline per user request (for example 15 s, then
  an honest error with a retry button), and a shorter answer target.
- *15% more input tokens than your logs:* retries are billed but your logs record one request per user action; the
  chat template and system prompt are counted by the provider but not by your local estimate; tool definitions or
  hidden context added by a library; conversation history growing without trimming. Reconcile by logging `usage` from
  every response, including failed-then-retried ones, and comparing per request ID with the provider's usage export.
- *Client changes:* one place that owns retries (turn off the others), full jitter and `retry-after`, an attempt cap and
  deadline, a client-side token bucket below the account limits with a queue, and a circuit breaker that fails fast for
  a short time after repeated 429/529s instead of piling up retries. Optionally a fallback model or provider for
  overload.
- *Logging and alerts:* per call: model, tokens in/out, `stop_reason`, TTFT, total latency, attempt number, status,
  cost, request ID. Alerts on the 429 rate, p95 latency, retry ratio, and daily cost against budget.
- *Product decisions:* the acceptable wait and what users see while waiting; whether to queue or reject at peak;
  whether to pay for a higher rate tier or reserved capacity; maximum answer length; how much history to keep.

**Weak answer:** "The provider is unreliable on Mondays, so increase the number of retries and the timeout, and ask
for a higher rate limit." It treats the symptoms with the changes that make them worse (more retries add load and
billed tokens; longer timeouts lengthen the spinner), never explains the 15% gap, and proposes no measurement.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Explains the 429 bursts with peak load and synchronized or layered retries | 2 |
| Explains the spinner (no streaming, long waits, no deadline) and proposes streaming and a deadline | 2 |
| Explains the token gap with at least two of: billed retries, template/system tokens, hidden context, history growth | 2 |
| Concrete client changes (one retry owner, jitter, `retry-after`, limiter, breaker or fallback) | 2 |
| Logging and alerting with named fields, plus decisions handed to the product team | 2 |

## Scoring

Total 40 pts. Pass ≥ 70% (28). Topic ids to revisit for each lost criterion: exercise 1 (a)–(b) → I1.1 cost section and
F1.3; (c)–(d) → I1.1 retries and token bucket; exercise 2 → I1.1 lab cells "retries" and "streaming"; exercise 3 →
I1.1 "In practice", then I4.3 and I4.5 when you reach them.
