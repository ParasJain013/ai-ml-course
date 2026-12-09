# Answer key: J2.1 Model serving

Lesson: [`lessons/J/j2_1_model_serving.md`](../../../lessons/J/j2_1_model_serving.md)

## Exercise 1 (by hand)

**Solution:**

(a) One at a time a request costs $o + c = 20 + 0.5 = 20.5$ ms, so throughput is $1 / 0.0205 = 48.8$ requests/s.
A batch of 16 costs $o + 16c = 20 + 8 = 28$ ms, so $16 / 0.028 = 571$ requests/s, about 11.7× more. (The ceiling as
batches grow is $1/c = 2{,}000$ requests/s.)

(b) Alone: the request waits the full window, then is served alone: $w + o + c = 8 + 20 + 0.5 = 28.5$ ms. In a batch
of 16 that filled at once there is no wait, but the call serves 16 rows: $o + 16c = 28$ ms. Batching costs about the
same latency in both cases here, because the per-call overhead dominates.

(c) In 8 ms at 40 requests/s, $40 \times 0.008 = 0.32$ requests arrive, so most batches formed by the *wait window*
have one row: the wait is nearly pure loss. But look at utilization: one at a time the server can do 48.8 requests/s
and receives 40, so it is busy $40 / 48.8 = 82\%$ of the time. At that utilization a queue forms while each call runs
(about $40 \times 0.0205 = 0.8$ requests arrive during one call). So the useful change is a batcher with a *zero* or
tiny wait that takes everything already queued: it never adds latency and it absorbs bursts. A long wait window is
not worth it at this traffic.

(d) Per token: $2 \cdot L \cdot n_{kv} \cdot d_k \cdot s = 2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ bytes
$= 128$ KiB. For 16 sequences of 4,096 tokens: $16 \times 4{,}096 \times 131{,}072 = 8{,}589{,}934{,}592$ bytes
$= 8$ GiB, on top of about 14 GB of fp16 weights.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) 48.8 and 571 requests/s, with the formulas | 2 |
| (b) 28.5 ms alone and 28 ms in a full batch | 2 |
| (c) 0.32 arrivals per window, so the wait alone does not help | 1 |
| (c) notices 82% utilization and that taking the queued requests (zero wait) helps | 2 |
| (d) 131,072 bytes per token and 8 GiB, with the factor 2 for K and V explained | 3 |

**Likely mistakes:**
- Forgetting the factor 2 (keys *and* values), or using the number of query heads instead of key/value heads (32
  instead of 8 here: grouped-query attention, F2.5, is exactly what shrinks the cache).
- Mixing GB ($10^9$) and GiB ($2^{30}$) inside one calculation.
- In (b), adding the wait to the full-batch case: a batch that fills before the deadline is sent immediately.
- In (c), stopping at "0.32 < 1, so batching is useless": the queue that forms at high utilization is the case
  batching still helps.

## Exercise 2 (code)

**Solution:** [`j2_1_model_serving_ex2.py`](j2_1_model_serving_ex2.py). It writes the service as a module, runs it with
`python -m uvicorn` as a separate process, and drives it from the script. Real output:

```text
(a) /predict_batch with 100 rows -> 200, 100 probabilities, match the pipeline: OK
    empty list -> 422; 257 rows -> 422
(b) model call 300 ms, timeout 200 ms: status codes [503, 503, 503]
    model call 50 ms: status codes [503, 200, 200] (the batcher survived the cancelled futures)
~ (c) separate processes, concurrency 32, batching off           :    55 req/s, p95  755.3 ms
~ (c) separate processes, concurrency 32, batching on, wait 2 ms :   412 req/s, p95  121.7 ms
~ (c) separate processes, concurrency 32, batching on, wait 10 ms:   431 req/s, p95   98.1 ms
~ elapsed: 59.3 s
```

What a full-marks solution has:

- **(a)** A `Batch` schema with `rows: list[Row] = Field(min_length=1, max_length=256)`, so an empty list and a
  257-row list are 422s, not crashes or memory spikes. One `predict_proba` call for the whole list, the model version
  in the response, and a check against the in-memory pipeline.
- **(b)** `asyncio.wait_for(fut, 0.2)` around the future, returning 503 with a message on `TimeoutError`.
  `wait_for` *cancels* the future, so the batcher must check `fut.done()` before `set_result` (otherwise
  `InvalidStateError` kills the loop), and should skip already-cancelled requests before calling the model. The demo
  must show the service still answering after timeouts. The first 50 ms request timing out is the cold first call
  (the model's first `predict_proba` is slower); a strong answer notices it and warms the model up at startup, before
  readiness turns 200.
- **(c)** With the server in its own process, batching at concurrency 32 gave about 7.5× the throughput (55 → over
  400 requests/s) and a much lower p95. In the lab the gain at 32 clients was small because the load-test client,
  the server and the model shared one process and one GIL, so requests reached the queue too slowly to fill batches.
  The lesson: measure a service the way it will run, from outside.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) schema with size limits; one model call; correctness check | 2 |
| (b) 503 on timeout with a message; batcher survives (`done()` checks); demonstrated | 3 |
| (c) server and load test in separate processes; numbers for off and on | 2 |
| (c) explains the difference from the in-process numbers (shared GIL, client cost) | 2 |
| Readable code, type hints, no bare `except` | 1 |

**Likely mistakes:**
- `set_result` on a cancelled future, which raises and silently ends the batcher task: every later request hangs.
- No upper bound on the batch list: one request with 100,000 rows takes the service down.
- Starting the server with `subprocess` and never killing it, leaving ports in use.
- Measuring (c) with the server still in-process (a thread) and concluding batching does not help.

## Exercise 3 (think)

**Strong answer:** *Fraud model:* a stateless FastAPI (or gRPC) service with the model loaded once, several replicas
behind a load balancer, autoscaling on CPU and queue length. At 300 requests/s and p99 50 ms, first measure one
call's latency; if it is a few ms, run without a wait window and only take what is already queued (or no batching),
because the latency budget is tight. Schema limits on every field; liveness and readiness checks; the model version,
request id, features hash and score in every log line (no raw PII, J2.5). Before launch: a load test from outside the
service at 1.5–2× peak, p99 by replica count, cold-start time, and an ONNX or tree-runtime version if the CPU cost is
too high. The worry: tail latency under bursts (GC pauses, a slow feature lookup), so set a timeout and a fallback
decision (rules, or "send to manual review") when the model does not answer in time. *LLM assistant:* use an inference
server (vLLM on a GPU or a hosted API), not a hand-written loop; 200 employees is low traffic, so a hosted API may be
cheaper than a GPU idle most of the day (J1.4). Streaming on; limits on prompt and output tokens; continuous batching
if self-hosted. Measure time to first token, tokens per second at the expected peak concurrency, and KV-cache
headroom. Log prompts only with redaction and a retention limit. The worry: memory (long prompts filling the KV
cache) and prompt-injection risks through any tools it gets (I4.2).

**Weak answer:** "Put both models in Docker behind FastAPI, add batching to improve performance, and scale up if it is
slow."

**Why the weak one fails:** it treats two very different workloads the same, adds batching without checking the
latency budget, names nothing to measure before launch, and has no plan for the failure case (timeouts and fallbacks
for fraud, memory for the LLM).

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Fraud: process model, replicas, batching decision tied to the 50 ms budget | 2 |
| Fraud: measurements before launch (load test from outside, p99) and a fallback on timeout | 2 |
| LLM: inference server or API choice with a reason (traffic, cost) | 2 |
| LLM: TTFT, tokens/s, KV-cache memory; streaming and token limits | 2 |
| Logging and privacy for both; the main failure named for each | 2 |

## Scoring

Total 30 pts. Pass ≥ 70% (21). Topic ids to revisit for each lost criterion: batching and latency arithmetic → J2.1,
I4.3; KV-cache memory → F2.4, F2.5; schemas and validation → I1.3; service design and fallbacks → J2.1, J2.4; prompt
logging and retention → I4.5, J2.5.
