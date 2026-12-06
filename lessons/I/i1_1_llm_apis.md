# I1.1 LLM APIs: messages, system prompts, tokens, streaming, rate limits, retries

**Core** · Part I, week I1 (course week 24) · ~2.5 h · Lab:
[`labs/I/i1_1_llm_apis.py`](../../labs/I/i1_1_llm_apis.py)

## Why it matters

Almost every LLM application starts with an HTTP call to a model you do not run. That call is slow (seconds, not
milliseconds), priced per token, rate-limited, sometimes overloaded, and not reproducible. A client written like an
ordinary REST client fails in production in predictable ways: it retries a 400 forever, retries a 429 immediately and
makes the overload worse, times out on long answers, shows the user nothing for ten seconds, and nobody can say what a
request cost. This lesson builds the client you will use for the rest of Part I, from raw HTTP, and measures the three
numbers every later lab reports: tokens, latency and cost.

## Prerequisite check

- Can you explain what a token is, and why two tokenizers give different counts for the same text? If not, revisit
  [F1.3](../F/f1_3_bpe_tokenization.md).
- Can you describe how a model generates text one token at a time, and what temperature does to the next-token
  distribution? If not, revisit [F2.4](../F/f2_4_decoding.md).
- Do you know what a chat template is, and that a system message becomes text the model reads? If not, revisit
  [F3.4](../F/f3_4_open_models_cpu.md) and [F3.1](../F/f3_1_instruction_tuning.md).
- Do you know why fixing a seed does not make every computation reproducible across machines? If not, revisit
  [C2.3](../C/c2_3_saving_reproducibility_devices.md).

## Intuition

**An LLM API is a stateless function from a conversation to the next message.** You send a JSON body with a model
name, an optional **system prompt** (the instructions that set the model's role and rules), a list of messages that
alternate between `user` and `assistant`, and `max_tokens`, the most tokens the model may write. The provider applies
the model's chat template to all of it (F3.4), runs the F2.4 decoding loop, and returns the new message, the reason it
stopped, and the **usage**: how many input and output tokens you are billed for. The server remembers nothing between
calls. A chat that looks like memory is the client resending the whole conversation every time, so every turn costs
more input tokens than the last.

**Generation is sequential, so latency has two parts.** The server first reads the whole prompt in one parallel pass
(prefill), then writes one token at a time (decode). The time until the first token arrives, the **time to first token
(TTFT)**, depends on the prompt and the queue. Everything after that grows with the number of tokens you asked for.
**Streaming** does not make the answer faster; it sends each piece as it is generated, as **server-sent events (SSE)**,
so the user starts reading after the TTFT instead of after the whole answer.

**Failures come in two kinds.** Some say "your request is wrong" (400 invalid request, 401 bad key, 404 unknown
model): sending it again gives the same answer, so never retry them. Others say "not now" (429 rate limited, 500/503
server error, 529 overloaded, a timeout, a body cut off in transit): try again, but wait first, wait longer each time,
and add randomness so that a thousand clients that failed together do not all retry in the same millisecond. If the
server says how long to wait (a `retry-after` header), wait at least that long.

**Rate limits are budgets per minute,** on requests and on tokens. You can wait for the server's 429, or keep your own
**token bucket**: a counter that refills at the allowed rate, from which each request takes its share before it is
sent. Then you queue instead of being rejected.

> **Bridge:** this is the client you would write in NestJS for a payment or email provider: one pooled HTTP client, a
> per-attempt timeout and an overall deadline, retries with backoff on 429 and 5xx only, a rate limiter, and a typed
> response. **Where it breaks:** three things have no counterpart in a payment API. The same request does not give the
> same answer. Latency grows with the length of the answer you asked for. And you pay for input and output tokens on
> every call, including the retries of a request that timed out on your side after the server had already done the
> work.

## The math

**Symbols**

| Symbol | Meaning | Shape / unit |
|---|---|---|
| $n_{\text{in}}$, $n_{\text{out}}$ | input and output tokens of one request (from `usage`) | integers |
| $p_{\text{in}}$, $p_{\text{out}}$ | price per million input and output tokens | US$ per $10^6$ tokens |
| $c$ | cost of one request | US$ |
| $t_0$ | time to first token (TTFT) | s |
| $r$ | decode speed, output tokens per second | tokens/s |
| $T$ | total latency of a non-streaming request | s |
| $k$ | retry number: 1 for the first retry | integer |
| $b$, $m$ | backoff base and cap | s |
| $w_k$ | wait before retry $k$ | s |
| $C$, $\rho$ | token bucket capacity and refill rate | units, units/s |

In this lesson $T$ is a latency, not a sequence length, and $C$ is a capacity, not a number of channels.

**Cost.** Input and output tokens have separate prices, and output tokens usually cost several times more:

$$c = \frac{n_{\text{in}}\,p_{\text{in}} + n_{\text{out}}\,p_{\text{out}}}{10^6}.$$

A conversation of $L$ turns resends every earlier turn, so its total input grows roughly with $L^2$: turn $j$ carries
all $j - 1$ earlier exchanges.

**Latency.** After the first token, decoding runs at a roughly constant $r$ tokens per second (each step reads all the
weights once; F2.4), so

$$T \approx t_0 + \frac{n_{\text{out}} - 1}{r} \approx t_0 + \frac{n_{\text{out}}}{r}.$$

Streaming leaves $T$ unchanged and shows the first text at $t_0$. A larger `max_tokens` does not slow a request that
stops early; it only allows a longer answer.

**Exponential backoff with full jitter.** The cap for retry $k$ doubles from the base until it reaches $m$, and the
wait is drawn uniformly below the cap:

$$w_k \sim \operatorname{Uniform}\!\big(0,\ \min(m,\ b \cdot 2^{k-1})\big),\qquad
w_k \leftarrow \max(w_k,\ \texttt{retry-after})\ \text{if the server sent one}.$$

The expected wait is half the cap, $\mathbb{E}[w_k] = \tfrac12 \min(m, b\,2^{k-1})$. Jitter matters because failures are
correlated: when a provider sheds load, many clients fail in the same second, and without randomness they would all
retry together and fail together again. Every retry is bounded twice: by a maximum number of attempts and by an
overall deadline, so a user request cannot hang for minutes.

**Token bucket.** The bucket holds up to $C$ units and gains $\rho$ units per second. A request that costs $u$ units
takes them immediately; if the balance $B$ goes negative, the request must wait until the refill covers the debt:

$$B \leftarrow \min\!\big(C,\ B + \rho\,\Delta t\big) - u,\qquad \text{wait} = \max\!\Big(0,\ \frac{-B}{\rho}\Big),$$

where $\Delta t$ is the time since the last request. For a requests-per-minute limit, $u = 1$; for a tokens-per-minute
limit, $u$ is the estimated input plus `max_tokens`, because you do not know the output length in advance.

## Worked example by hand

**Backoff** with $b = 0.5$ s and $m = 8$ s. The caps for retries 1 to 6 are $0.5 \cdot 2^0 = 0.5$, then $1$, $2$, $4$,
$8$, and $\min(8, 16) = 8$. Over the first four retries the expected total wait is
$(0.5 + 1 + 2 + 4)/2 = 3.75$ s, half of the 7.5 s that fixed doubling without jitter would wait. If the first retry
follows a 429 with `retry-after: 3`, the wait is $\max(w_1, 3) = 3$ s, because $w_1 \le 0.5$.

**Token bucket** with $C = 5$ requests and $\rho = 2$ requests/s, and 8 requests arriving at $t = 0$. The first five
take the bucket from 5 to 0 and go at once. The sixth takes it to $-1$ and waits $1/2 = 0.5$ s; the seventh to $-2$,
waiting $1.0$ s; the eighth to $-3$, waiting $1.5$ s.

**Cost** of a request with $n_{\text{in}} = 1{,}200$ and $n_{\text{out}} = 300$ at illustrative prices
$p_{\text{in}} = \$1$ and $p_{\text{out}} = \$5$ per million (VERIFY (as of 2026-12) your provider's current prices):
$1{,}200 \times 1/10^6 + 300 \times 5/10^6 = 0.0012 + 0.0015 = \$0.0027$. At 10,000 requests a day that is \$27 a day.
Output is a fifth of the tokens but more than half of the cost. If the client times out and retries after the server
already generated the answer, you may pay twice: up to \$0.0054.

**Latency** with $t_0 = 0.4$ s and $r = 50$ tokens/s: a 50-token answer takes $0.4 + 50/50 = 1.4$ s; a 300-token
answer takes $0.4 + 300/50 = 6.4$ s. With streaming, both show their first words at 0.4 s.

The lab prints the same numbers:

```text
== worked example by hand ==
backoff caps for retries 1..6 (base 0.5 s, cap 8.0 s): [0.5, 1.0, 2.0, 4.0, 8.0, 8.0]
full jitter waits uniform(0, cap): expected total over 4 retries = 3.75 s (no jitter: 7.50 s)
429 with retry-after: 3 on retry 1 -> wait max(jitter, 3) = 3.0 s
token bucket, capacity 5, refill 2/s, 8 requests at t=0 -> waits [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.5]
cost of 1,200 input + 300 output tokens at $1.0/M and $5.0/M = $0.0012 + $0.0015 = $0.0027; x 10,000 requests/day = $27.00/day
same request retried once after a 500 that billed nothing: $0.0027; after a timeout the server may have finished and billed: up to $0.0054
latency = TTFT 0.4 s + 50 output tokens / 50 tok/s = 1.4 s
latency = TTFT 0.4 s + 300 output tokens / 50 tok/s = 6.4 s
```

## Key plot

![Left: total latency rises in a straight line from about 1.2 s at 16 output tokens to 8.5 s at 128, while time to first token stays near 0.2 s. Right: the backoff cap doubles from 0.5 s to 8 s over retries 1 to 6, and three clients' jittered waits are scattered below it at different heights](img/i1_1_latency_backoff.png)

Left: on the lab's local server every extra output token added about 65 ms, while the time to first token did not
move; the answer's length, not the question's, sets the wait. Right: with full jitter, three clients that failed at
the same moment retry at different times.

## From scratch in Python

**Where the lab sends its requests.** You may not have an API key yet, and a lab should not cost money to re-run. So the
lab starts a **fake provider**: a real HTTP server on `127.0.0.1`, written with Python's `http.server`, that accepts the
same request as the provider's Messages API (VERIFY (as of 2026-12) against its API reference), applies
SmolLM2-360M-Instruct's chat template, runs the F2.4 decoding loop with a KV cache, and answers in the provider's
response format, including the streaming events and error bodies. Your client cannot tell the difference, and with
`LLM_BACKEND=api` it talks to the real API unchanged. The request body looks like this:

```json
{"model": "...", "max_tokens": 20, "system": "You are a concise assistant.", "temperature": 0.0,
 "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}]}
```

The request carries the key in an `x-api-key` header and an `anthropic-version` header. Other providers differ in the
details (OpenAI sends `Authorization: Bearer <key>` and puts the system prompt in the message list; VERIFY (as of
2026-12)), which is why the lab keeps every provider-specific line in one place.

**`chat()`: one POST, typed errors, a typed reply.** The client builds the body (leaving out optional fields rather
than sending `null`), posts it, and turns the response into a `Reply` with the text, `stop_reason` and usage. Every
failure becomes one of two exception types: `APIError` (never retry) or `RetryableError` (retry after a wait), which
also covers network errors, timeouts and a 200 response whose body does not parse.

```python
r = http.post("/v1/messages", json=request_body(messages, system, max_tokens, temperature, model))
raise_for_api_error(r)            # 429, 5xx, 529 -> RetryableError(retry_after); other 4xx -> APIError
data = r.json()
text = "".join(b["text"] for b in data["content"] if b["type"] == "text")
```

```text
== from scratch: chat() over raw HTTP ==
text 'Paris'
stop_reason end_turn, usage: input 32, output 2
max_tokens=10 -> stop_reason max_tokens, output 10 tokens, text '1, 2, 3, 4'
no API key -> APIError: 401 authentication_error: missing x-api-key header
first message from the assistant -> APIError 400 invalid_request_error
multi-turn: the API is stateless, so the client resends the whole conversation every time
3 messages -> input 61 tokens, text 'Your name is Ada.'
```

Three details to notice. A 12-word question cost 32 input tokens: the chat template's role markers and the system
prompt are input too. `stop_reason` is `max_tokens` when the answer was cut off; code that ignores it shows users
truncated answers as if they were complete. And the model "remembered" Ada only because the client sent the earlier
turns again, which is why the third call cost 61 input tokens.

**Streaming: parsing server-sent events.** An SSE response is plain text: lines of `event: <name>` and `data: <json>`,
with a blank line ending each event, and lines starting with `:` as comments (keep-alives). The parser is a small state
machine over lines:

```python
for line in lines:
    if line == "":                      # end of one event
        if data: yield event, json.loads("\n".join(data))
        event, data = "message", []
    elif line.startswith(":"): continue
    elif line.startswith("event:"): event = line[6:].strip()
    elif line.startswith("data:"): data.append(line[5:].lstrip())
```

The provider's stream sends `message_start` (with the input token count), then one `content_block_delta` per piece of
text, then `message_delta` (with `stop_reason` and the output token count) and `message_stop`. The client records the
time of the first text delta as the TTFT.

```text
== from scratch: streaming with server-sent events ==
parsed 4 events from the sample: ['message_start', 'content_block_delta', 'content_block_delta', 'message_delta']
text = 'Hello'
11 text deltas, first 6: ['1', '.', ' Red', '\n', '2', '.']
joined '1. Red\n2. Blue\n3. Green'; stop_reason end_turn; usage 40 in / 12 out
~ time to first token 0.22 s, total 0.85 s
```

A delta is not always one token: the server holds back a token that ends in the middle of a multi-byte character, and
real providers may batch several tokens per event. Count tokens from `usage`, never by counting deltas. An `error` event
can also arrive in the middle of a stream; by then the user has seen half an answer, so a stream cannot be retried
invisibly.

**Retries, tested without spending anything.** `with_retries(call)` catches only `RetryableError`, draws the
full-jitter wait, honours `retry-after`, and gives up after `max_attempts` or when the next wait would pass the
deadline. `sleep` and `clock` are parameters, so tests can record the waits instead of sleeping. The tests use
`respx`, which replaces `httpx`'s transport with a mock that returns a scripted sequence of responses or exceptions:

```python
with respx.mock(base_url=FAKE) as mock:
    route = mock.post("/v1/messages").mock(side_effect=[err(500, "api_error"), err(500, "api_error"), ok])
    with_retries(lambda: chat(client, ...), sleep=sleeps.append, clock=lambda: sum(sleeps))
```

```text
== from scratch: retries with backoff and jitter ==
PASS 429 with retry-after: 2, then 200        -> ok 'hi'                HTTP calls 2, waits [2.0]
PASS 500, 500, then 200                       -> ok 'hi'                HTTP calls 3, waits [0.32, 0.27]
PASS read timeout, then 200                   -> ok 'hi'                HTTP calls 2, waits [0.32]
PASS 200 with a malformed body, then 200      -> ok 'hi'                HTTP calls 2, waits [0.32]
PASS 400 invalid request: never retried       -> raised APIError        HTTP calls 1, waits []
PASS 401 bad key: never retried               -> raised APIError        HTTP calls 1, waits []
PASS 529 overloaded five times: give up       -> raised RetryableError  HTTP calls 5, waits [0.32, 0.27, 0.08, 0.07]
PASS 429 retry-after 30 with a 20 s deadline  -> raised DeadlineExceeded HTTP calls 1, waits []
waits for 4 retries with full jitter: [0.318, 0.27, 0.082, 0.066] (caps [0.5, 1.0, 2.0, 4.0]), total 0.74 s
```

Each wait is below its cap; the random draws happened to be small here (the expected total is 3.75 s). The deadline
case gives up before waiting, because waiting 30 s would already break a 20 s promise to the caller.

**The rate limiter.** A `TokenBucket` with an injectable clock reproduces the worked example, and a second bucket on
tokens per minute shows why large requests queue sooner:

```text
== from scratch: a token-bucket rate limiter ==
requests bucket (capacity 5, 2/s), 8 requests at t=0: waits [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.5]
after 10 s idle the bucket is full again: next wait 0.0
tokens bucket (10,000/min), 6 requests of ~2,000 input + 500 max output: waits [0.0, 0.0, 0.0, 0.0, 15.0, 30.0] s
```

Four requests of 2,500 tokens empty a 10,000-token bucket; the fifth must wait until 2,500 tokens have refilled at
$10{,}000/60 = 166.7$ per second, which is 15 s. A client that sends requests through both buckets waits for the longer
of the two. Providers publish separate limits for requests, input tokens and output tokens per minute, which differ by
model and account tier (VERIFY (as of 2026-12)).

## With the official SDK

The provider's Python SDK (`anthropic` 1.15.0 here) wraps the same HTTP calls. Pointed at the same server with the same
body, it must report exactly what our client reports:

```text
== with the official SDK: same request, same usage ==
SDK : text 'Paris', stop_reason end_turn, usage in 32 out 2
ours: text 'Paris', stop_reason end_turn, usage in 32 out 2
matches the anthropic SDK: OK
SDK stream: '1. Red\n2. Blue\n3. Green', usage 40 in / 12 out (ours: 40 / 12); same text: True
SDK defaults: max_retries 2, timeout 600 s read (VERIFY (as of 2026-12))
```

The match is also a test of the fake server: the SDK parsed its responses and its event stream without complaint. Two
details of the pinned SDK are worth knowing:

- **It retries by default:** 2 retries on 408, 409, 429 and 5xx, with exponential backoff and jitter, and it reads
  `retry-after`. Wrapping it in your own retry loop multiplies the attempts (3 × 5 = 15 calls for one request). Pass
  `max_retries=0` if you retry yourself, as the lab does.
- **Its default read timeout is 10 minutes,** sized for very long generations. A web request needs a much shorter
  per-attempt timeout and an overall deadline you choose.
- **Its `messages.create()` has no `temperature` argument** in this version, so the lab sends the field through
  `extra_body`, which adds raw JSON to the request. Whether a given model still accepts `temperature` changes between
  model generations: VERIFY (as of 2026-12) in the API reference before relying on it.

When to write your own client: almost never in production; the SDK's retries, types and streaming helpers are
maintained for you. Write it once, as here, so that you know what the SDK does and can debug it.

**Measuring real calls.** Ten streaming calls, each with a two-sentence answer, recording usage, TTFT and speed, and
an estimate of the input tokens with `tiktoken` made before sending:

```text
== measuring 10 calls: latency and token counts ==
in  36 (tiktoken estimate  20)  out  25  end_turn   | What does HTTP status 429 mean?
in  32 (tiktoken estimate  18)  out  20  end_turn   | Why do databases use indexes?
in  32 (tiktoken estimate  18)  out  48  max_tokens | What is a Docker image?
in  33 (tiktoken estimate  19)  out  27  end_turn   | Explain what a foreign key is.
in  37 (tiktoken estimate  22)  out  23  end_turn   | What does idempotent mean for an API?
in  32 (tiktoken estimate  18)  out  31  end_turn   | What is a race condition?
in  34 (tiktoken estimate  19)  out  32  end_turn   | Why is UTF-8 popular?
in  37 (tiktoken estimate  23)  out  28  end_turn   | What is the difference between a process and a thread?
in  32 (tiktoken estimate  18)  out  22  end_turn   | What does TLS protect against?
in  32 (tiktoken estimate  18)  out  48  max_tokens | What is exponential backoff?
input tokens: reported 337, tiktoken estimate of the text alone 193 (ratio 1.75); the difference is the chat template and a different tokenizer
these 10 calls' tokens (337 in, 304 out) at the illustrative small-model price: $0.00186
~ TTFT median 0.17 s, total median 1.84 s, output 16.3 tokens/s
```

- **A token estimate is only an estimate.** `tiktoken`'s `o200k_base` is OpenAI's tokenizer, not SmolLM2's, and it
  cannot see the chat template's tokens, so it undercounted by 43%. For budgeting, multiply a local estimate by a
  safety factor measured like this, or use the provider's token-counting endpoint if it has one (VERIFY (as of
  2026-12)). For billing, trust only `usage`.
- **Two answers hit `max_tokens`:** a limit of 48 cut them off mid-sentence. Set `max_tokens` from the longest answer
  you want, and handle `stop_reason == "max_tokens"` explicitly.
- **This server's speed** (about 16 tokens/s on the laptop CPU) is far below a hosted API's; the shape of the latency
  is what transfers, not the numbers.

**Latency against `max_tokens`.** A prompt that never finishes early ("write a long story; do not stop"), with
`max_tokens` from 16 to 128, after one warm-up call:

```text
== latency against max_tokens ==
max_tokens  16: output  16 tokens, stop_reason max_tokens
~   TTFT 0.22 s, total 1.17 s
max_tokens  32: output  32 tokens, stop_reason max_tokens
~   TTFT 0.20 s, total 2.21 s
max_tokens  64: output  64 tokens, stop_reason max_tokens
~   TTFT 0.21 s, total 4.30 s
max_tokens 128: output 128 tokens, stop_reason max_tokens
~   TTFT 0.19 s, total 8.46 s
~ fit: total = 0.13 s + 65 ms x output tokens; TTFT stays 0.19-0.22 s
```

The fit is the latency formula with $r \approx 1/0.065 = 15$ tokens/s. Timings (`~` lines) differ between runs and
machines.

**Temperature 0 is not a determinism guarantee.** At temperature 0 the server takes the argmax token at every step, so
two identical calls agree only if the logits are computed identically. On one machine with one request at a time they
are:

```text
== temperature 0 and determinism ==
5 identical calls at temperature 0 on this server: 1 distinct output(s)
last-position logits, each prompt alone vs in a left-padded batch of 4: max |difference| = 2.38e-05
smallest top-1 minus top-2 logit gap among these prompts: 0.336
greedy 32-token continuations identical alone vs batched: 4/4
```

The second line shows the mechanism behind non-determinism. The same prompt run alone and run inside a batch of four
gets logits that differ by $2.4 \times 10^{-5}$, because a different batch shape makes the matrix kernels add the same
numbers in a different order, and floating-point addition is not associative. Here that noise is far smaller than the
smallest gap between the best and second-best token (0.336), so no greedy choice flips. A provider batches your
request with other users' requests, so the batch shape changes from call to call; over long answers some step
eventually has a near-tie between two tokens, one flips, and everything after it differs. Treat API outputs as
samples even at temperature 0: cache them if you need them repeatable (the `replay` backend of the next labs), and
evaluate on many examples, not one. (He et al., "Defeating Nondeterminism in LLM Inference", Thinking Machines Lab,
2025, explains this batch dependence in detail; VERIFY link.)

**The local backend.** The fake provider *is* the course's local backend: the F3.4 model behind the API shape. The
syllabus also names `llama-cpp-python` for running 4-bit GGUF models; it is an optional install in this course
(`uv sync --group local-llm`, which needs a C++ build on Windows), and llama.cpp's own server exposes an HTTP API in the
same spirit (VERIFY (as of 2026-12) its endpoints). Any of these works behind the adapter, because the client only sees
HTTP.

## In practice

- **When to use it:**
  - **An API model** when you need strong quality without running GPUs, and the data may leave your network under the
    provider's terms. **A local model** when it may not, when you need it offline, or as a free fallback and test
    double.
  - **Streaming** for anything a person watches; **non-streaming** for batch jobs and for calls whose output you parse
    as a whole (I1.3).
  - **Your own retry loop** only around calls the SDK does not retry, or with the SDK's retries turned off.
- **Failure modes:**
  - *Retrying the wrong errors:* a 400 retried five times is five identical failures. Log the status and error type
    of every failure; a retry count above zero on 4xx responses is a bug.
  - *Retrying without jitter or a cap:* retry storms that keep the provider overloaded. You see bursts of 429s at
    regular intervals in your logs.
  - *Timeouts shorter than the answer:* a 10 s timeout on a 600-token answer at 50 tokens/s fails every time, and each
    retry is billed again. Size timeouts from `max_tokens` and the measured speed.
  - *Ignoring `stop_reason`:* truncated answers shown or parsed as complete. Alert when `max_tokens` stops exceed a few
    percent.
  - *Conversations that grow without limit:* input tokens, cost and latency climb with every turn until the request
    exceeds the context window. Trim or summarize history (I3.1).
  - *Keys in code or logs:* keep keys in environment variables or a secret manager, never in the repository, a prompt
    or a log line.
- **Defaults that work:**
  - Per-attempt timeout: connect 5 s; read from `max_tokens` divided by a pessimistic speed, plus the TTFT you measured.
  - Retries: at most 4–5 attempts, base 0.5–1 s, cap 8–30 s, full jitter, an overall deadline that matches the caller's
    patience; retry 408, 409, 429, 5xx and 529 (VERIFY (as of 2026-12) the provider's list), never other 4xx.
  - A client-side token bucket sized a little below your account's published limits.
  - Log every call with model, input and output tokens, `stop_reason`, TTFT, total latency, attempt number and cost;
    I4.5 turns these logs into traces.
  - Use the smallest model that passes your eval (I1.2) for every default run; model names and prices change often,
    VERIFY (as of 2026-12).

## Exercises

Save your work to `my-work/I/i1_1_llm_apis.md` (and `.py`) and ask for a review.

1. **By hand:** A support bot uses a 900-token system prompt. Each user turn is about 40 tokens and each answer about
   150 tokens, and the whole conversation is resent every turn. Prices: \$1 per million input and \$5 per million output
   tokens. (a) Give the input tokens of turns 1, 2 and 3 and the cost of a 3-turn conversation. (b) Give a formula for
   the input tokens of turn $j$ and the total input over an $L$-turn conversation, and evaluate it for $L = 10$.
   (c) With $b = 1$ s and $m = 10$ s, list the caps for retries 1–5 and the expected total wait if all five happen.
   (d) A token bucket allows 40,000 tokens per minute and starts full. Each request reserves its input tokens plus
   `max_tokens` = 300. Thirty users are each on their tenth turn, and their 30 requests arrive at the same moment.
   Which request is the first that has to wait, and how long does the 30th wait?
2. **Code:** Extend the lab's client. (a) Add a client-side **overall** rate limiter that combines the requests bucket
   and the tokens bucket, estimating input tokens with `tiktoken` times a safety factor, and test it with a fake clock.
   (b) Add retry logging that records, for each failed attempt, the status, the error type, the wait and the attempt
   number, and a test with `respx` showing that a 529 → 529 → 200 sequence logs two lines and returns the 200's text.
   (c) Make `stream()` retry when the failure happens *before* the first text delta, and raise without retrying when it
   happens after. Test both cases with `respx` (a streaming response can be faked with `httpx.Response(200,
   content=<bytes of SSE text>)`).
3. **Think:** Your team's chat feature calls an LLM API from a NestJS backend. At 9:00 every Monday the provider
   returns bursts of 429s for a few minutes, users see spinners for 40 seconds, and the monthly bill shows about 15%
   more input tokens than your own request logs predict. Explain the likely causes of each symptom, and design the
   fixes: what you would change in the client, what you would log and alert on, and what you would ask the product
   team to decide.

## Takeaways

1. A chat API is stateless: every call sends the system prompt and the whole conversation, the provider applies the
   chat template, and `usage` reports the input and output tokens you pay for, including the template's tokens.
2. Latency is time to first token plus output tokens divided by decode speed (about 65 ms per token on the lab's CPU
   server). Streaming shows text at the TTFT; only shorter answers make the total faster.
3. Retry 408/409/429/5xx/529, timeouts and garbled bodies, with exponential backoff, full jitter, `retry-after`, an
   attempt cap and an overall deadline; never retry other 4xx. Test it with mocked HTTP (`respx`), not with real
   failures.
4. Rate limits are per-minute budgets on requests and tokens; a client-side token bucket turns rejections into queueing.
   Token estimates from another tokenizer are rough (43% low here); bill from `usage`.
5. Temperature 0 is argmax over logits whose last digits depend on the batch your request shares; outputs can differ
   between identical calls. Record responses when you need repeatability, and evaluate on sets, not single examples.

**What builds on this:** [I1.2](i1_2_prompting.md) (the client runs prompt experiments, with responses recorded and
replayed); [I1.3](i1_3_structured_output.md) (parsing and validating what comes back); [I1.4](i1_4_tool_use.md) (tool
calls in the same message format); [I4.3](i4_3_cost_latency.md) (cost and latency budgets from these measurements);
[I4.4](i4_4_caching.md) (caching responses and prompt prefixes); [I4.5](i4_5_observability.md) (tracing every call).

**References:** M. Brooker, "Exponential Backoff And Jitter", AWS Architecture Blog, 2015 (VERIFY link). H. He et al.,
"Defeating Nondeterminism in LLM Inference", Thinking Machines Lab, 2025 (VERIFY link). The WHATWG HTML Living Standard,
section "Server-sent events" (the SSE format; VERIFY link). Anthropic API reference, "Messages" and "Streaming
Messages", and the rate-limits and errors pages (VERIFY (as of 2026-12)). `respx` documentation (VERIFY link).
