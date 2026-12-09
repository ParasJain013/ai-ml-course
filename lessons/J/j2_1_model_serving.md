# J2.1 Model serving

**Core** · Part J, week J2 (course week 29) · ~2.5 h · Lab:
[`labs/J/j2_1_model_serving.py`](../../labs/J/j2_1_model_serving.py)

## Why it matters

A model is only useful once something can call it. Usually that means an HTTP service that loads the model once,
checks every request against a schema, answers fast enough, and tells you which model version produced each answer.
Without those pieces you get services that take traffic before the model has loaded, stack traces in place of 422s,
predictions nobody can trace to a version, and a machine that does a tenth of the work it could, because it runs a
vectorized model one row at a time. LLMs add their own problems: memory for the KV cache, time to first token, and
batching across requests that finish at different times. This lesson builds a prediction service, adds
**micro-batching**, makes a model smaller and faster with **ONNX** and int8 **quantization**, and builds a tiny
OpenAI-compatible LLM server so you can see what real **inference servers** (vLLM, llama.cpp) do better.

## Prerequisite check

- Can you load a registered model by alias (`models:/adult-income@champion`) and explain why serving code should
  reference the alias and not a version number? If not, revisit [J1.2](j1_2_data_model_versioning.md).
- Can you write a Pydantic model with field limits and read its validation errors? If not, revisit
  [I1.3](../I/i1_3_structured_output.md).
- Do you know what p50 and p95 latency are, and why the mean hides tail latency? If not, revisit
  [I4.3](../I/i4_3_cost_latency.md).
- Can you explain what the KV cache stores and why it makes decoding faster? If not, revisit
  [F2.4](../F/f2_4_decoding.md).
- Do you know what int8 quantization does to a weight matrix? If not, revisit [F3.4](../F/f3_4_open_models_cpu.md)
  and [D1.4](../D/d1_4_efficient_architectures.md).

## Intuition

**A model service is a normal stateless HTTP service with one heavy dependency.** It loads the model once, at
startup, and keeps it in memory. Every request is validated, predicted and logged. Two health endpoints tell the
orchestrator (Kubernetes, Cloud Run, a load balancer) two different things. **Liveness** (`/healthz`): the process is
up, so do not restart it. **Readiness** (`/readyz`): the model is loaded, so send it traffic. A big model can take
tens of seconds to load. If readiness returned 200 straight away, the first requests would fail; if liveness waited
for the model, the orchestrator could kill the process mid-load and loop forever.

**Batching.** A model call has a fixed cost (Python overhead, building a DataFrame, launching a kernel) plus a small
cost per row. A vectorized model scores 32 rows in barely more time than one. A web service gets requests one at a
time, though. **Micro-batching** puts requests in a queue and lets a background worker take whatever is waiting: up to
`max_batch` rows, or whatever has arrived `max_wait_ms` after the first. It then makes one model call and hands each
request its own answer. Under load, throughput goes up. Under light load, a lone request waits up to `max_wait_ms` for
company that never comes, so its latency goes up.

> **Bridge:** micro-batching is the DataLoader pattern (a GraphQL DataLoader collects all `load(id)` calls made in
> one tick and sends one `WHERE id IN (...)` query), or Nagle's algorithm in TCP. **Where it breaks:** a DataLoader
> batches to cut round trips to a database; here the reason is that the *computation itself* is far cheaper per item
> in a batch, which an ordinary web service never cares about. And memory, not threads, decides scaling: one model
> can fill the machine, so you scale by replicas of a large process, not by more workers inside one.

**ONNX** is a file format for a model's computation graph: operators like `Gemm` and `Relu` plus the weights. You
export from PyTorch once, then run the file with **ONNX Runtime**, a C++ engine that needs no PyTorch at serving time
(smaller images, faster start) and fuses and optimizes the graph. **Dynamic int8 quantization** stores each weight
matrix as 8-bit integers with a scale (4× smaller than fp32) and quantizes activations on the fly, batch by batch.
You must re-check accuracy afterwards, because quantization is lossy.

**LLM inference servers** do what the micro-batcher does, in a harder setting. Requests produce different numbers of
tokens, so a static batch waits for its longest member. **Continuous batching** adds new requests to the running batch
and removes finished ones at every decoding step. Each sequence needs a KV cache that grows by one entry per token, so
memory runs out before compute does. A **paged KV cache** (vLLM's PagedAttention) allocates that memory in fixed-size
blocks, the way an operating system pages memory, so it is not reserved for the longest possible sequence. Most
servers expose an **OpenAI-compatible API**, so the client code you wrote in Part I works unchanged against them.

## The math

**Symbols**

| Symbol | Meaning | Unit |
|---|---|---|
| $o$ | fixed overhead of one model call | ms |
| $c$ | extra cost per row in a call | ms |
| $b$ | rows (requests) in one batch | int |
| $w$ | `max_wait_ms`: the longest the batcher waits after the first request | ms |
| $\lambda$ | arrival rate of requests | requests/s |
| $L$, $n_{kv}$, $d_k$ | layers, key/value heads, head dimension of an LLM | int |
| $s$ | bytes per number (4 for fp32, 2 for fp16/bf16) | bytes |

**Time and throughput.** One call with $b$ rows takes $o + bc$. Calling once per request takes $b(o + c)$ for the
same $b$ requests. Throughput is requests divided by time:

$$\text{one by one: } \frac{b}{b(o + c)} = \frac{1}{o + c}, \qquad \text{batched: } \frac{b}{o + bc}.$$

When $o \gg c$, the batched throughput is about $b$ times higher. As $b$ grows, it tends to $1/c$: the fixed cost has
been spread so thin that only the per-row cost is left.

**What waiting costs.** A request that arrives alone waits until the deadline, then is served alone:

$$\text{latency}_{\text{alone}} = w + o + c.$$

Under heavy load the batch fills before the deadline, so the wait is shorter. The batcher only pays off when, within
$w$ ms, enough requests arrive: about $\lambda w / 1000$ of them. At $\lambda = 50$ requests/s and $w = 10$ ms that is
0.5 requests, so most batches have one row and the wait is pure loss.

**KV cache memory.** Each token stores a key and a value vector (the factor 2) of $n_{kv} \times d_k$ numbers in each
of $L$ layers:

$$\text{bytes per token} = 2 \cdot L \cdot n_{kv} \cdot d_k \cdot s.$$

Multiply by the tokens per sequence and the number of sequences being served at once. That product, not the weights,
is what limits how many conversations one GPU serves.

## Worked example by hand

**Batching.** Take $o = 5$ ms and $c = 0.05$ ms.

- 8 requests one by one: $8 \times (5 + 0.05) = 40.4$ ms, so $8 / 0.0404 \approx 198$ requests/s.
- 8 requests in one call: $5 + 8 \times 0.05 = 5.4$ ms, so $8 / 0.0054 \approx 1{,}481$ requests/s.
- 32 in one call: $5 + 32 \times 0.05 = 6.6$ ms, so about $4{,}848$ requests/s, against $198$ one by one.
- A lone request with $w = 10$ ms: latency goes from $5.05$ ms to $10 + 5.05 = 15.05$ ms.

```text
== worked example by hand ==
 1 requests: one call each 1 x (5.0 + 0.05) =   5.05 ms; one batched call 5.0 + 1 x 0.05 =  5.05 ms; throughput   198 vs   198 requests/s
 8 requests: one call each 8 x (5.0 + 0.05) =  40.40 ms; one batched call 5.0 + 8 x 0.05 =  5.40 ms; throughput   198 vs  1481 requests/s
32 requests: one call each 32 x (5.0 + 0.05) = 161.60 ms; one batched call 5.0 + 32 x 0.05 =  6.60 ms; throughput   198 vs  4848 requests/s
a lone request with max_wait 10.0 ms: latency 5.05 ms -> 15.05 ms (it waits for company that never comes)
```

**KV cache.** SmolLM2-135M has $L = 30$ layers, $n_{kv} = 3$ key/value heads and $d_k = 64$. In fp32 ($s = 4$):
$2 \times 30 \times 3 \times 64 \times 4 = 46{,}080$ bytes per token. Thirty-two conversations of 2,048 tokens:
$32 \times 2{,}048 \times 46{,}080 = 3.02 \times 10^9$ bytes, which is $3.02 \times 10^9 / 2^{30} = 2.81$ GiB. The
model's own weights are about $135 \times 10^6 \times 4 = 0.54 \times 10^9$ bytes. The cache is $3.02 / 0.54 \approx
5.6$ times the size of the model.

## Key plot

![Two panels against concurrent clients 1, 8 and 32. Left: throughput; with batching off it falls from about 79 to 55 requests per second, with batching on it reaches about 165 at 8 clients and 80 to 100 at 32. Right: p95 latency on a log scale; batching is slower at 1 client (about 33 ms against 15 ms) and faster at 8 and 32](img/j2_1_batching_throughput_latency.png)

At 8 clients, micro-batching gave about 2.5× the throughput and cut p95 latency from about 140 ms to under 60 ms. At
1 client it made things worse: each request waited for a batch that never filled. At 32 clients the gain shrinks;
the "From scratch" section explains why. Your numbers will differ, but the shape should not.

## From scratch in Python

**The model and the registry.** The lab trains the J1.2 gradient-boosting pipeline on an 8,000-row sample of UCI
Adult, registers it, and points `champion` at it. The service never sees a file path, only the alias:

```text
== registry: the champion the service loads ==
registered adult-income v1 (val AUC 0.9264); alias champion -> v1
the service will load 'models:/adult-income@champion' at startup
```

**The service.** `create_app(model_uri, max_wait_ms, ...)` builds a FastAPI app. Four pieces matter:

1. **A request schema.** `AdultFeatures` is a Pydantic model with limits on every field (`age` from 17 to 100,
   `hours_per_week` from 1 to 99, strings of at most 40 characters). FastAPI validates before your code runs, so a bad
   request gets a 422 listing each problem, never a 500 with a stack trace. The limits are the contract: they are
   also roughly the range the model was trained on.
2. **Loading in the background.** The `lifespan` hook starts the model load in a worker thread and returns at once,
   so `/healthz` answers immediately while `/readyz` returns 503 until the model is in memory. The lab adds a 1 s
   delay to make this visible.
3. **The version in every answer.** The response carries `model_version`, and each prediction writes one JSON log
   line (request id, model name and version, probability, latency). When a bad prediction is reported, those fields
   tell you which model made it.
4. **The model call off the event loop.** `predict_proba` is ordinary blocking code. Called directly inside an
   `async` endpoint, it would freeze the event loop and every other request with it, so the service runs it with
   `asyncio.to_thread`.

```text
== the service: schemas, health checks, errors ==
right after start: /healthz 200, /readyz 503 {'status': 'loading'}
after loading:     /healthz 200, /readyz 200 {'status': 'ready', 'model_version': '1'}
POST /predict valid row -> 200 {'probability': 0.04937676511672292, 'model_version': '1', 'request_id': 'demo-001'}
POST /predict bad row   -> 422; errors: [('age', 'less_than_equal'), ('hours_per_week', 'int_parsing'), ('occupation', 'missing')]
log line: {"event": "prediction", "request_id": "demo-001", "model": "adult-income", "model_version": "1", "probability": 0.0494, "latency_ms": "<varies>"}
the service returns the in-memory pipeline's probability 0.0494: matches: OK
```

One bad request produced three errors at once (out of range, not an integer, missing), each naming its field.

**The micro-batcher.** `MicroBatcher` holds an `asyncio.Queue` of `(row, future)` pairs. `submit(row)` puts a pair on
the queue and awaits the future. A background task, `run()`, loops forever:

1. wait for the first item (the task sleeps while there is no traffic);
2. set a deadline `max_wait_ms` from now, and keep taking items until the batch has `max_batch` rows or the
   deadline passes (`asyncio.wait_for(queue.get(), remaining)`);
3. run one prediction for the whole batch in a worker thread;
4. give each future its own probability. If the model call raises, every future in that batch gets the exception, so
   one bad batch fails its own requests and the loop keeps running.

**The load test.** `serve(app)` runs uvicorn in a background thread on a free port on `127.0.0.1`. `load_test` sends
240 validation rows with at most 1, 8 or 32 requests in flight (an `asyncio.Semaphore`) and records each latency. The
lab tries three settings: batching off, and batching on with a 2 ms and a 10 ms wait. Every one of the nine runs must
return exactly the probabilities of the in-memory pipeline. Batching must change the speed, never the answer.

```text
== load test: micro-batching off and on ==
~ batching off            concurrency  1:     79 req/s, p50   12.1 ms, p95   14.7 ms, mean batch   1.0
~ batching off            concurrency  8:     66 req/s, p50  120.5 ms, p95  142.1 ms, mean batch   1.0
~ batching off            concurrency 32:     55 req/s, p50  429.5 ms, p95 1309.6 ms, mean batch   1.0
~ batching on, wait 2 ms  concurrency  1:     51 req/s, p50   16.1 ms, p95   32.5 ms, mean batch   1.0
~ batching on, wait 2 ms  concurrency  8:    168 req/s, p50   44.7 ms, p95   56.7 ms, mean batch   4.0
~ batching on, wait 2 ms  concurrency 32:     82 req/s, p50  271.3 ms, p95  970.5 ms, mean batch   2.3
~ batching on, wait 10 ms concurrency  1:     32 req/s, p50   31.5 ms, p95   34.4 ms, mean batch   1.0
~ batching on, wait 10 ms concurrency  8:    164 req/s, p50   45.5 ms, p95   58.9 ms, mean batch   4.0
~ batching on, wait 10 ms concurrency 32:    102 req/s, p50  231.3 ms, p95  695.9 ms, mean batch   2.8
all 9 runs returned exactly the in-memory pipeline's probabilities: OK
```

Lines starting with `~` are timings and change from run to run. How to read them:

- **Batching off:** one call costs about 12 ms (most of it the pipeline's fixed overhead: building a DataFrame, the
  column transformer). Throughput stays near $1/o \approx 80$ requests/s whatever the load; adding clients only
  lengthens the queue, so p95 grows from 15 ms to 1.3 s.
- **Batching on, 1 client:** batches of one row, plus the wait. The 10 ms setting has the worst p50 (31.5 ms), just
  as $w + o + c$ predicts.
- **Batching on, 8 clients:** batches of about 4 rows, about 2.5× the throughput, p95 down from 142 ms to 57 ms.
- **Batching on, 32 clients:** the gain shrinks and batches stay small. This is a measurement artefact worth
  understanding. The load-test client, the uvicorn server and the model's worker thread all run in **one Python
  process**, so they take turns holding one lock (the GIL). With 32 clients, the client and the HTTP parsing take so
  much of the process that requests reach the queue slowly, and batches cannot fill. A real deployment runs the load
  generator on another machine, and the server's model call releases the GIL inside native code. To measure honestly,
  run the server as its own process (`uvicorn module:app`) and the load test from another terminal or a tool like
  `hey` or `k6`.

## With ONNX Runtime

The lab trains a small MLP (784-256-128-10, the Part C kind) on 12,000 Fashion-MNIST images for 2 epochs, then
exports it:

```python
torch.onnx.export(mlp, (X_te[:4],), "mlp_fp32.onnx", dynamo=True, external_data=False,
                  input_names=["x"], output_names=["logits"],
                  dynamic_shapes=({0: torch.export.Dim("batch")},))
```

`dynamo=True` traces the model with `torch.export`, the default exporter in recent PyTorch. `dynamic_shapes` says that
dimension 0 of the first input can vary, so one file accepts any batch size. Without it, the graph is fixed to the
example's batch of 4. `external_data=False` keeps the weights inside the `.onnx` file. The exporter's arguments have
changed across PyTorch releases: VERIFY (as of 2026-12) against your version's docs.

`quantize_dynamic(..., weight_type=QuantType.QInt8)` then writes an int8 copy. One wrinkle, version-specific: the
quantizer re-checks shapes after transposing weights, and the shapes the exporter stored in the file then disagree
with it. Deleting the stored intermediate shapes (`graph.value_info`) first fixes it; ONNX Runtime infers them again.
VERIFY (as of 2026-12).

```text
== ONNX: export, check, quantize ==
MLP 784-256-128-10 (235,146 parameters) trained on 12,000 Fashion-MNIST images for 2 epochs: PyTorch test accuracy 0.8136
exported mlp_fp32.onnx: input x ['batch', 1, 28, 28], output logits ['batch', 10]
ONNX Runtime vs PyTorch on 10,000 images: max |difference| 6.7e-06 (< 1e-5): matches onnxruntime: OK
file size: fp32 926 KiB, int8 237 KiB (3.9x smaller)
test accuracy: fp32 0.8136, int8 0.8145 (change +0.0009); the two agree on 99.79% of predictions
~ batch   1: PyTorch 8.521 ms, ONNX Runtime fp32 0.112 ms, int8 0.040 ms
~ batch 256: PyTorch 11.996 ms, ONNX Runtime fp32 1.155 ms, int8 0.714 ms
```

- **The check:** the ONNX logits match PyTorch's to within $10^{-5}$ on all 10,000 test images. The differences
  ($6.7 \times 10^{-6}$) come from the order of floating-point additions, not from a bug. Always run this check after
  an export; a silent export bug (a wrong axis, a dropped layer) shows up here and nowhere else.
- **Size:** 235,146 parameters × 4 bytes ≈ 919 KiB, plus the graph, gives 926 KiB. int8 stores 1 byte per weight
  plus a scale per matrix: $926 / 237 = 3.9×$, close to the ideal 4×.
- **Accuracy:** int8 moved test accuracy by +0.0009 and changed 0.21% of predictions. Here quantization was harmless.
  That is a measurement, not a rule; small or depthwise layers can lose much more (D1.4).
- **Speed:** for one image, PyTorch's per-call overhead (about 8.5 ms in eager mode here) dwarfs the arithmetic, and
  ONNX Runtime is far faster. At batch 256 the arithmetic matters and int8 is faster again. The overhead story is the
  same one batching solved: fixed cost per call versus cost per row.

## With an LLM inference server

The last part builds a toy **OpenAI-compatible** server: FastAPI with `POST /v1/chat/completions`, backed by
SmolLM2-135M-Instruct and the greedy decoding loop with a KV cache from F2.4. It supports `stream: true` by sending
**server-sent events**: one `data: {chunk}` line per token and a final `data: [DONE]`. The official `openai` Python
SDK, pointed at `base_url="http://127.0.0.1:<port>/v1"`, then talks to it as if it were the hosted API:

```text
== LLM inference server: an OpenAI-compatible endpoint on the CPU ==
HuggingFaceTB/SmolLM2-135M-Instruct: 135M parameters, 30 layers, 3 KV heads x 64 dims
KV cache per token = 2 x 30 x 3 x 64 x 4 bytes = 46,080 bytes; 32 conversations x 2,048 tokens = 2.81 GiB
openai SDK, non-streaming: 'A load balancer distributes incoming requests across multiple servers to ensure that all requests are served by the most suitable server, reducing latency and improving overall performance.'
usage: 42 prompt + 30 completion tokens, finish_reason 'stop'
streaming gives the same text in 30 chunks: OK
~ streaming: time to first token 94 ms, then 28.9 tokens/s
~ decode 30 tokens with    the KV cache: 0.96 s (31.3 tokens/s)
~ decode 30 tokens without the KV cache: 3.13 s (9.6 tokens/s)
with and without the KV cache the tokens are identical: OK (the cache saves work, not changes answers)
4 prompts, greedy, up to 32 new tokens each: batched output equals one-at-a-time output: True
~ one at a time 4.11 s (30.6 tokens/s); one padded batch 1.54 s (82.0 tokens/s)
```

What the numbers show:

- **Time to first token** (about 0.1 s) is the prefill of the 42-token prompt. After that, tokens arrive at about 30
  per second. Streaming does not make the answer faster; it makes the first words appear sooner.
- **The KV cache** made decoding about 3× faster here, with identical tokens, and the gap grows with length: without
  the cache, step $t$ recomputes all $t$ earlier positions.
- **Static batching:** four prompts in one left-padded batch produced the same text as one at a time and about 2.7×
  the tokens per second. The weights are read once per step for four sequences instead of one.

What this toy server lacks, and what vLLM, llama.cpp's server, TGI or Ollama add (VERIFY (as of 2026-12): features
and names change):

- **Continuous batching:** it serves one request at a time (`GEN_LOCK`). A real server joins new requests to the
  running batch at each decoding step and drops finished ones, so short answers never wait for long ones.
- **A paged KV cache:** it allocates cache memory in blocks as sequences grow, instead of reserving the maximum length
  per request; vLLM's PagedAttention is the best-known version. The 2.81 GiB figure above is why this matters.
- **Quantized weights and fused kernels** (GGUF 4-bit in llama.cpp, F3.4), prefix caching for shared system prompts
  (I4.4), and speculative decoding.
- **Operational endpoints:** metrics (tokens per second, queue length, cache use), limits on prompt and output length,
  and cancellation when a client disconnects.

The optional path: `uv sync --group local-llm`, download a small GGUF model, run llama.cpp's server, and point the
same `OpenAI(base_url=...)` client at it. vLLM needs a CUDA GPU; on a free Colab or Kaggle T4, run it and measure
throughput with 8 or 32 concurrent requests from inside the notebook (see PART_J.md).

## In practice

- **When to use it:** a FastAPI (or similar) service with schemas and two health checks is the default way to put a
  scikit-learn or small PyTorch model behind an API. Add micro-batching when traffic is steady, the model is
  vectorized, and the latency budget has room for a few ms of wait. Export to ONNX when you want a smaller image, no
  PyTorch at serving time, or CPU speed. For LLMs, use a real inference server, not a hand-written loop.
- **Failure modes:**
  - *Traffic before the model is loaded:* 500s right after each deploy. Notice it in errors that cluster at deploy
    times; fix with a readiness check the orchestrator uses.
  - *Blocking the event loop:* a synchronous `predict` inside `async def` makes every request wait for every other.
    Notice it when p95 grows linearly with concurrency at low CPU use; use `to_thread` or a sync endpoint.
  - *Batching with no traffic to batch:* latency rises by `max_wait_ms` and throughput does not move. Watch the mean
    batch size; if it is near 1, turn batching off or shorten the wait.
  - *Train/serve skew in the schema:* the service accepts values or categories the model never saw (B1.3). Notice it
    in prediction distributions (J2.2); the schema's limits are the first defence.
  - *An export that silently differs:* a wrong dynamic axis or an unsupported op. Always compare outputs after
    export, on real inputs, at more than one batch size.
  - *Quantization that hurts a slice:* overall accuracy holds, one class drops. Compare per-class or per-slice metrics
    before and after.
  - *KV cache out of memory:* an LLM server that accepts too many long requests at once. Cap context length and
    concurrent sequences; watch cache use.
- **Defaults that work:**
  - Load once at startup, in the background; `/healthz` for liveness, `/readyz` for readiness.
  - Schema limits on every field; the model version and a request id in every response and log line.
  - Micro-batching: `max_batch` 16–64, `max_wait_ms` 1–10, tuned with a load test at your real traffic, by p95, not
    mean.
  - ONNX: export with a dynamic batch axis, compare to within 1e-5, quantize, re-check accuracy per class.
  - LLMs: an OpenAI-compatible server (vLLM on GPU, llama.cpp on CPU; VERIFY (as of 2026-12)), streaming on, limits
    on prompt and output tokens.

## Exercises

Save your work to `my-work/J/j2_1_model_serving.md` (and `.py`) and ask for a review.

1. **By hand:** A model call costs $o = 20$ ms plus $c = 0.5$ ms per row. (a) What is the throughput one request
   at a time, and with batches of 16? (b) With `max_wait_ms` $= 8$, what is the latency of a request that arrives
   alone, and of a request in a full batch of 16 that filled immediately? (c) Traffic is a steady 40 requests per
   second. About how many requests arrive within one 8 ms window, and is batching worth it at this traffic? (d) A
   7B-parameter LLM has 32 layers, 8 key/value heads and head dimension 128, served in fp16. What is the KV cache size
   per token, and for 16 sequences of 4,096 tokens?
2. **Code:** Copy the lab's service. (a) Add `POST /predict_batch`, which takes a list of 1 to 256 rows and returns one
   probability per row, with the model version. (b) Add a per-request timeout: if a micro-batched request has not
   been answered in 200 ms, return 503 with a clear message, and make sure the batcher does not crash when it tries
   to answer a request that has given up. (c) Run the server as its own process (`uvicorn` from a terminal, with the
   app in a module) and your load test from a second process, and re-measure batching off and on at concurrency 32.
   Report what changed compared with the in-process numbers, and why.
3. **Think:** You are asked to serve a fraud model with a p99 budget of 50 ms at 300 requests per second, and in the
   same quarter an internal LLM assistant for 200 employees. For each, say how you would serve it (process model,
   batching, hardware, health checks, what you log), what you would measure before launch, and the one failure you
   would most worry about.

## Takeaways

1. A model service loads the model once, validates every request with a schema (422, not 500), and puts the model
   version and a request id in every response and log line.
2. Liveness and readiness are different questions: "is the process up?" and "is the model loaded?". Getting this wrong
   means failed requests after every deploy, or restart loops.
3. Micro-batching trades a short wait for one vectorized call: here about 2.5× the throughput at 8 clients and a worse
   p50 at 1 client. Measure it at your real traffic, and watch the mean batch size.
4. ONNX export plus int8 quantization gave a 3.9× smaller file with no accuracy loss on this model, but only a check
   (outputs to within 1e-5, accuracy per class) tells you that for yours.
5. LLM serving is limited by KV-cache memory and decoding steps; inference servers add continuous batching, paged KV
   caches and an OpenAI-compatible API, so the client code from Part I works unchanged.

**What builds on this:** [J2.2](j2_2_monitoring_drift.md) (monitoring this service's inputs and predictions);
[J2.3](j2_3_ci_for_ml.md) (tests that run before a new model reaches the service); [J2.4](j2_4_deployment.md) (a Docker
image of this service, canary and shadow rollouts); [J2.5](j2_5_documentation_governance.md) (what the service may log
and for how long); P12 (the capstone's serving layer).
