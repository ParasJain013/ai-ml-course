# Answer key: F2.5 Efficient attention and long context

Lesson: [`lessons/F/f2_5_efficient_attention.md`](../../../lessons/F/f2_5_efficient_attention.md)

## Exercise 1 (by hand)

**Solution.** (Numbers checked in code.)

(a) Scores $[2, 0, 4, 1]$, values $[1, 2, 3, 4]$.

- **Tile 1** $[2, 0]$: $m = 2$. $\ell = e^{0} + e^{-2} = 1 + 0.1353 = $ **1.1353**.
  $a = 1 \times 1 + 0.1353 \times 2 = $ **1.2707**. No rescale was needed: nothing was accumulated before (formally
  the factor is $e^{-\infty} = 0$).
- **Tile 2** $[4, 1]$: the new maximum is $m' = 4$, so the old sums are multiplied by $e^{2 - 4} = $ **0.1353**. They
  were computed relative to 2 and must now be relative to 4.
  - $\ell' = 1.1353 \times 0.1353 + e^{0} + e^{-3} = 0.1537 + 1 + 0.0498 = $ **1.2034**.
  - $a' = 1.2707 \times 0.1353 + 1 \times 3 + 0.0498 \times 4 = 0.1720 + 3 + 0.1991 = $ **3.3711**.
- Output $a'/\ell' = $ **2.8012**.
- **Directly:** $e^{\mathbf{s} - 4} = [0.1353, 0.0183, 1, 0.0498]$, weights $[0.1125, 0.0152, 0.8310, 0.0414]$, output
  $0.1125 + 0.0304 + 2.4930 + 0.1656 = $ **2.8012**. The same.

(b) Per token: $2 \times 80 \times g \times 128 \times 2$ bytes. Per 8,192-token request:

| | KV heads $g$ | Bytes per token | Cache per request | Requests in 40 GB |
|---|---|---|---|---|
| MHA | 64 | 2,621,440 | **20.0 GiB** | **1** |
| GQA | 8 | 327,680 | **2.5 GiB** | **14** |
| MQA | 1 | 40,960 | **0.31 GiB** | **119** |

(40 GB = 37.25 GiB.) GQA turns a model that serves one long request at a time into one that serves 14.

(c) Full scores: $16{,}384^2 \times 32 \times 2$ bytes = **16 GiB** for one layer of one sequence. One $128 \times 128$
tile per head: $128^2 \times 32 \times 2 = $ **1 MiB**. That is 16,384× less, and it fits in on-chip memory.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) $m$, $\ell$, $a$ after each tile, the rescale factor and why, the direct check | 5 |
| (b) Three cache sizes and three request counts | 4 |
| (c) Both memory figures | 3 |

**Likely mistakes:**

- (a) Rescaling only $\ell$ and not $a$ (or the reverse). Both sums were computed relative to the old maximum.
- (a) Rescaling the *new* tile's terms instead of the old sums.
- (b) Using the query-head count for MHA but forgetting that GQA divides only the key/value side, or forgetting the
  factor 2 for keys and values.
- (c) Forgetting the heads, or using fp32 (4 bytes) when the question says fp16.

## Exercise 2 (code)

**Solution:** [`f2_5_efficient_attention_ex2.py`](f2_5_efficient_attention_ex2.py). Real output (timing lines vary
by machine):

```text
== (a) attend to each half of the keys separately, then merge with the log-sum-exp ==
causal=False: max |merged - naive| = 2.5e-16; max |lse - direct| = 1.8e-15; queries that see no key on device 2: 0
causal=True: max |merged - naive| = 8.3e-16; max |lse - direct| = 1.8e-15; queries that see no key on device 2: 512
for contrast, averaging the two halves' outputs (causal): max error 1.23

== (b) timing: manual with/without the mask; SDPA with is_causal, a boolean mask, or no mask ==
~ T  1024: manual, no mask 24.2 ms; manual, causal mask 33.1 ms; SDPA, no mask 20.0 ms; SDPA, is_causal=True 13.1 ms; SDPA, boolean attn_mask 19.5 ms
~ T  4096: manual, no mask 555.7 ms; manual, causal mask 682.3 ms; SDPA, no mask 275.8 ms; SDPA, is_causal=True 174.8 ms; SDPA, boolean attn_mask 361.6 ms
aten ops for SDPA with is_causal=True: ['aten::_scaled_dot_product_flash_attention_for_cpu', 'aten::scaled_dot_product_attention']
aten ops for SDPA with boolean attn_mask: ['aten::_scaled_dot_product_flash_attention_for_cpu', 'aten::scaled_dot_product_attention']
```

(a) Each half returns its output $\mathbf{o}_i$ (normalized over its own keys) and its log-sum-exp
$\text{lse}_i = m_i + \log \ell_i$. The full softmax's denominator is $e^{\text{lse}_1} + e^{\text{lse}_2}$, so
$\text{lse} = \text{logaddexp}(\text{lse}_1, \text{lse}_2)$ and
$\mathbf{o} = e^{\text{lse}_1 - \text{lse}}\,\mathbf{o}_1 + e^{\text{lse}_2 - \text{lse}}\,\mathbf{o}_2$. Each weight is
the share of the probability mass that lies in that half. It matches naive attention to $10^{-16}$. Under the causal
mask, the first 512 queries see no key in the second half: their lse is $-\infty$, and they must get weight 0, not
NaN. Simply averaging the halves is wrong by up to 1.23. This merge is how attention is split across devices
(ring attention, and FlashAttention's split-KV decoding, VERIFY the names), and it is the same algebra as the
tile-by-tile update.

(b) Three findings, on this CPU:

1. **The fused kernel runs in all three SDPA cases.** The profiler shows the CPU flash kernel even with a boolean
   mask, so on this PyTorch build a custom mask does *not* fall back to the math path. On GPUs, some backends do
   fall back, which is why the lesson says to check with the profiler.
2. **`is_causal=True` is the fastest.** From 1,024 tokens up it is about 1.5–1.6× faster than no mask and
   1.5–2.1× faster than the same pattern as a boolean mask (at 512 tokens the differences are small). With `is_causal`, the kernel knows the pattern, so it skips the key tiles above the diagonal,
   about half the work. With a boolean mask it must compute every tile and read the $T \times T$ mask from memory.
3. **The manual version gets *slower* with the mask** (`masked_fill` is another pass over a $T \times T$ tensor).
   Its cost is dominated by building, masking and softmaxing the score matrix: 1.8× slower than SDPA with
   `is_causal` at 512 tokens and 3.9× at 4,096.

A strong answer concludes: pass `is_causal=True` whenever the mask is the plain causal one, and keep custom masks for
cases that need them (padding, sliding windows, prefix-LM).

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| Tiled attention returns lse; the two halves computed separately with correct key positions | 3 |
| Exact merge with logaddexp; checked against naive attention | 3 |
| Rows with no visible keys handled (no NaN) | 2 |
| Timing table for the five variants and 4 lengths | 2 |
| Explanation: tile skipping with `is_causal`, mask memory traffic, the fused kernel in every SDPA case (checked) | 4 |

**Likely mistakes:**

- Merging with weights $\ell_1/(\ell_1 + \ell_2)$ when the two $\ell$ values were computed with *different* maxima.
  They must be brought to a common maximum first, which is what the log-sum-exp does.
- Using `np.exp(lse1) + np.exp(lse2)` directly, which overflows for large scores.
- Timing a single call (the first call pays for allocation and thread start-up). Warm up and average.
- Concluding "boolean masks disable the fast kernel" without checking the profiler on the machine at hand.

## Exercise 3 (think)

**Strong answer:** "Thirty chunks hurt in three ways.

1. **Cost and prefill:** every prompt token is paid for (per-token pricing) and must be processed before the first
   output token. At ~24k tokens against ~4k with 5 chunks, prefill takes about 6× longer, and attention's quadratic
   part grows even faster. Time to first token and the bill both rise.
2. **KV cache and concurrency:** the cache scales with prompt length. Each request now holds about 6× more cache for
   its whole lifetime, so fewer requests fit on a GPU at once. The server queues them, and latency rises for everyone,
   not just this request.
3. **Lost in the middle:** models use the start and end of a long context better than the middle. With 30 chunks the
   relevant one is often in the middle and gets less attention. The extra chunks also add distracting, partly
   relevant text. So quality does not improve, and can drop.

The experiment: take a labelled set of 200+ real questions with known answers (or supporting passages, I2.4).

- Vary the number of chunks $k \in \{1, 3, 5, 10, 20, 30\}$ and the ordering: by retrieval score descending, best
  first and last, or reversed.
- Measure answer correctness (exact match or a validated LLM judge), faithfulness to the chunks, and the retrieval
  hit rate at $k$ (is the right chunk present at all?), plus prompt tokens, latency and cost per question.
- Plot quality against $k$ and choose the smallest $k$ past which quality stops improving. If the hit rate is low at
  small $k$, improve retrieval (reranking) rather than adding chunks."

**Weak answer:** "The model has a 32k context, so 24k tokens is fine. Quality is not better because the model is not
good enough; try a bigger model."

**Why the weak one fails:** "fits in the context" is not "is used well", it ignores cost, latency and concurrency, and
it proposes an expensive change without an experiment that would show what the problem is.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Cost and prefill latency explained | 2 |
| KV cache and concurrency explained | 2 |
| Lost in the middle (and distraction) explained | 2 |
| Experiment varying number and order, with a labelled set | 2 |
| Metrics: correctness, retrieval hit rate, and cost/latency, with a decision rule | 2 |

## Scoring

Total 36 pts. Pass ≥ 70% (26 pts). Topic ids to revisit for each lost criterion: efficient attention and long context
(F2.5); the KV cache (F2.4); stable softmax (C1.4); RAG context assembly (I2.3); RAG evals (I2.4).
