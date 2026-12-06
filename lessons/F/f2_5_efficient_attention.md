# F2.5 Efficient attention and long context: the FlashAttention idea, multi-query and grouped-query attention

**Depth** · Part F, week F2 (course week 22) · ~1 h · Lab:
[`labs/F/f2_5_efficient_attention.py`](../../labs/F/f2_5_efficient_attention.py)

## Why it matters

Attention has two costs that grow with context length. Training and prefill build a $T \times T$ score matrix per
head, which is quadratic in memory and time. Decoding keeps a KV cache that grows with every token of every request
(F2.4). The two ideas in this lesson attack one each, and every modern LLM uses both. **FlashAttention** computes exact
attention without ever storing the $T \times T$ matrix. **Grouped-query attention** shares key and value heads across
query heads, so the cache shrinks several times over. Knowing them explains model cards ("GQA, 8 KV heads"), serving
capacity, and why long contexts are possible at all. The long-context section covers what still goes wrong with a
long prompt, which matters directly for how you assemble RAG context in I2.3.

## Prerequisite check

- Can you write scaled dot-product attention and say the shape of the score matrix? If not, revisit
  [F1.1](f1_1_self_attention.md).
- Can you compute a KV cache's size from layers, heads, head size and length? If not, revisit [F2.4](f2_4_decoding.md).
- Can you compute softmax stably by subtracting the maximum? If not, revisit
  [C1.4](../C/c1_4_stable_softmax_cross_entropy.md).
- Do you know what RoPE does to queries and keys? If not, revisit [F1.2](f1_2_transformer_block.md).

## Intuition

**FlashAttention: attention without the big matrix.** Naive attention computes all scores
$\mathbf{S} = \mathbf{Q}\mathbf{K}^\top$ (shape `(T, T)` per head), writes them to memory, softmaxes them row by row,
writes the weights, then multiplies by $\mathbf{V}$. At $T = 4{,}096$ with 8 heads that is 537 MB of fp32 scores for
one layer of one sequence. On a GPU the arithmetic is fast; moving that matrix between the large, slow memory (HBM)
and the small, fast on-chip memory (SRAM) is what costs time. FlashAttention (Dao et al., 2022) processes keys and
values in **tiles** that fit on-chip. It keeps, for each query, a running result that it corrects as each new tile
arrives. The full matrix never exists. The result is *exact*: the same numbers up to rounding, computed in a different
order.

The trick that makes tiling possible is the **online softmax**. Softmax needs the maximum score and the sum of
exponentials over the *whole* row, but you see the row one tile at a time. So keep a running maximum and a running
sum. When a new tile brings a larger maximum, multiply everything accumulated so far by $e^{m_{\text{old}} -
m_{\text{new}}}$: the old terms were computed as $e^{s - m_{\text{old}}}$, and this converts them to
$e^{s - m_{\text{new}}}$. At the end, divide by the sum.

> **Bridge:** this is a streaming aggregate. To compute an average over a table too large for memory you scan it in
> pages and keep `sum` and `count`, never materializing the rows. Online softmax is the same pattern with one twist:
> the "unit" of the running sum changes when the maximum changes, so the accumulator is rescaled. **Where it breaks:**
> a streaming `SUM` is cheap and simple. FlashAttention only pays off as a fused GPU kernel that keeps the tiles in
> on-chip memory. Written in Python or NumPy, as in the lab, it saves memory but not time.

**Multi-query and grouped-query attention: smaller caches.** In multi-head attention (MHA) each of the $h$ heads has
its own query, key and value projections. The KV cache stores keys and values for all $h$ heads. **Multi-query
attention** (MQA; Shazeer, 2019) keeps $h$ query heads but only *one* key/value head shared by all of them, which
shrinks the cache $h$ times. Quality can drop, because every head must look through the same keys. **Grouped-query
attention** (GQA; Ainslie et al., 2023) is the middle ground: $g$ key/value heads, each shared by $h/g$ query heads.
With $g = 8$ for 32 query heads, the cache is 4× smaller than MHA, and quality stays close to MHA in the paper's
experiments. Since decoding is limited by memory reads (F2.4), a smaller cache also means faster decoding and room for
more concurrent requests.

**Long context.** Beyond memory, three problems appear as $T$ grows:

- **Positions the model never trained on.** A model trained with RoPE at 4k tokens has never seen rotation angles
  beyond 4k. **RoPE scaling** methods (position interpolation, Chen et al., 2023; YaRN, Peng et al., 2023) rescale the
  positions or frequencies so a longer context maps into the trained range. They are followed by a short fine-tune at
  the longer length.
- **Quadratic cost.** **Sliding-window attention** (Longformer, Beltagy et al., 2020; also used in Mistral 7B, VERIFY)
  lets each token attend only to the last $W$ tokens. Cost and cache become $O(TW)$ and $O(W)$. Information from
  further back can still flow through the stacked layers, each one a window further.
- **Using the context.** Models use the start and end of a long prompt better than the middle. Liu et al. (2024),
  "Lost in the Middle", found accuracy on multi-document question answering was highest when the relevant document
  was first or last and dropped when it was in the middle. For RAG this is practical advice: put the best evidence
  first (or last), and do not pad the prompt with marginal documents (I2.3).

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ | queries, keys, values of one head | `(T, d)` |
| $\mathbf{s}$ | one query's scores against all keys, $\mathbf{K}\mathbf{q}/\sqrt{d}$ | `(T,)` |
| $m$ | running maximum of the scores seen so far | scalar per query |
| $\ell$ | running sum $\sum e^{s_j - m}$ | scalar per query |
| $\mathbf{a}$ | running sum $\sum e^{s_j - m}\,\mathbf{v}_j$ | `(d,)` per query |
| $B_c$ | tile size (keys per tile) | integer |
| $h$, $g$ | query heads, key/value heads ($g$ divides $h$) | integers |
| $W$ | sliding-window width | integer |

**Attention for one query** is $\mathbf{o} = \sum_j \frac{e^{s_j - M}}{\sum_k e^{s_k - M}}\mathbf{v}_j$ with
$M = \max_j s_j$ (subtracting $M$ changes nothing mathematically and prevents overflow, C1.4).

**Online update.** Start with $m = -\infty$, $\ell = 0$, $\mathbf{a} = \mathbf{0}$. For each tile of keys with scores
$s_j$ and values $\mathbf{v}_j$:

$$m' = \max\big(m, \max_{j \in \text{tile}} s_j\big),\qquad
\ell' = \ell\,e^{m - m'} + \sum_{j \in \text{tile}} e^{s_j - m'},\qquad
\mathbf{a}' = \mathbf{a}\,e^{m - m'} + \sum_{j \in \text{tile}} e^{s_j - m'}\mathbf{v}_j.$$

**Why it is exact.** After any number of tiles, $\ell = \sum_{\text{seen}} e^{s_j - m}$ and
$\mathbf{a} = \sum_{\text{seen}} e^{s_j - m}\mathbf{v}_j$, with $m$ the current maximum. The rescaling keeps that true,
because $e^{s_j - m}\,e^{m - m'} = e^{s_j - m'}$. When all tiles are seen, $m = M$, and
$\mathbf{a}/\ell = \sum_j e^{s_j - M}\mathbf{v}_j / \sum_k e^{s_k - M} = \mathbf{o}$.

**Memory.** Naive attention stores $T^2$ scores per head. Tiled attention stores one block of $B_r \times B_c$ scores
(query tile × key tile) plus $m$, $\ell$ and $\mathbf{a}$ for each query: $O(T)$ beyond the inputs. The FLOPs are the
same, $O(T^2 d)$. FlashAttention even recomputes scores in the backward pass rather than store them, and is still
faster on a GPU because memory traffic, not arithmetic, was the bottleneck. **Causal skipping:** a key tile that lies
entirely after a query tile contributes nothing, so it is skipped, which halves the work.

**GQA.** Query head $i$ (counting from 0) uses key/value head $\lfloor i / (h/g) \rfloor$. The KV-cache formula from
F2.4 has $g$ in it: $2 \times L \times g \times d_{\text{head}} \times S \times b$. With $g = h$ this is MHA, with $g = 1$
MQA. The key and value projections shrink from `(d, d)` each to `(d, g d_head)` each.

**Sliding window.** $M_{ij} = [\,0 \le i - j < W\,]$: a causal band of width $W$. Each row has at most $W$ ones, so the
cost per token is $O(W)$ instead of $O(T)$, and the cache can drop tokens older than $W$.

## Worked example by hand

**Online softmax.** One query has scores $\mathbf{s} = [1, 3, 2]$ against three keys with 1-dimensional values
$[10, 20, 30]$.

*Directly:* $e^{\mathbf{s} - 3} = [e^{-2}, 1, e^{-1}] = [0.1353, 1, 0.3679]$, sum $1.5032$, weights
$[0.0900, 0.6652, 0.2447]$, output $(1.353 + 20 + 11.036)/1.5032 = 21.547$.

*In two tiles, $[1]$ then $[3, 2]$:*

- Tile 1: $m = 1$, $\ell = e^{0} = 1$, $a = 1 \times 10 = 10$. The partial answer $a/\ell = 10$ is wrong only because
  the other keys have not been seen.
- Tile 2: the new maximum is $m' = 3$, so the old terms are rescaled by $e^{1 - 3} = 0.1353$. Then
  $\ell' = 1 \times 0.1353 + e^{0} + e^{-1} = 0.1353 + 1 + 0.3679 = 1.5032$, and
  $a' = 10 \times 0.1353 + 1 \times 20 + 0.3679 \times 30 = 1.353 + 20 + 11.036 = 32.39$.
- Output: $32.39/1.5032 = 21.547$, the same as the direct answer.

**Cache per token** for 32 layers and 32 query heads of size 128 in fp16:

- MHA (32 KV heads): $2 \times 32 \times 32 \times 128 \times 2 = 524{,}288$ bytes, so 0.5 MiB per token and 16 GiB at
  32k tokens.
- GQA with 8 KV heads: 131,072 bytes per token.
- MQA (1 KV head): 16,384 bytes per token.

```text
== worked example by hand: online softmax over two tiles ([1] then [3, 2]) ==
direct: weights softmax(s) = [0.09, 0.6652, 0.2447], output = 21.5470
after tile [1.0]: m = 1.0, rescale old by 0.0000, l = 1.0000, acc = 10.0000, acc / l = 10.0000
after tile [3.0, 2.0]: m = 3.0, rescale old by 0.1353, l = 1.5032, acc = 32.3897, acc / l = 21.5470
the last acc / l equals the direct output: nothing was approximated, only reordered
MHA vs GQA vs MQA cache for one token, 32 layers, 32 query heads of 128, fp16: 32 KV heads 524,288 bytes, 8 KV heads 131,072, 1 KV head 16,384
```

(The first tile's "rescale old by 0" is $e^{-\infty}$: there was nothing accumulated yet.)

## Key plot

![Left: milliseconds per attention call on the CPU against sequence length, log-log; the manual version that builds the 8 x T x T score matrix is 1.6x slower at 512 tokens and 4.1x slower at 4,096, where its scores take 537 MB. Right: KV cache after 768 tokens: 6.3 MB for multi-head attention with 8 KV heads, 1.6 MB for grouped-query with 2, 0.8 MB for multi-query with 1](img/f2_5_efficient_attention.png)

Left: on this CPU, PyTorch's fused kernel is 1.6× faster at 512 tokens and 4.1× at 4,096. The gap grows with $T$
because the manual version moves an ever larger score matrix through memory. Right: the cache scales exactly with the
number of KV heads.

## From scratch in NumPy

The tiled version for one head. Queries go in tiles of 128, and for each, keys and values in tiles of 128. Only one
`(128, 128)` score block exists at a time:

```python
for qs in range(0, T, tile):
    q = Q[qs : qs + tile]                                   # (tq, d)
    m, l_, acc = np.full(len(q), -np.inf), np.zeros(len(q)), np.zeros((len(q), d))
    for ks in range(0, T, tile):
        if causal and ks > qs + len(q) - 1:
            break                                           # the whole key tile is in the future: skip it
        s_ = q @ K[ks : ks + tile].T / math.sqrt(d)        # (tq, tk): the only score block ever held
        ...                                                 # causal mask inside the diagonal tile
        m_new = np.maximum(m, s_.max(axis=1))
        scale = np.exp(m - m_new)                           # rescale the old sums to the new maximum
        p = np.exp(s_ - m_new[:, None])
        l_ = l_ * scale + p.sum(axis=1)
        acc = acc * scale[:, None] + p @ V[ks : ks + tile]
        m = m_new
    O[qs : qs + tile] = acc / l_[:, None]
```

```text
== tiled attention with an online softmax, T = 1024, tiles of 128 ==
causal=False: max |tiled - naive| = 2.2e-16; largest score block 16,384 numbers vs 1,048,576 for the full matrix (64x less)
causal=True: max |tiled - naive| = 8.3e-16; largest score block 16,384 numbers vs 1,048,576 for the full matrix (64x less)
tiled attention matches naive attention to within 1e-6: OK
```

The difference is at float64 rounding level ($10^{-16}$), far inside the $10^{-6}$ the syllabus asks for. The memory
for scores fell 64×. In NumPy the loops take about as long as the naive version; the speed only comes from a fused
kernel.

## With PyTorch

`F.scaled_dot_product_attention` (SDPA) picks a fused kernel for the hardware. The PyTorch profiler shows which one
ran on this CPU:

```text
== with PyTorch: which SDPA kernel runs, and what it saves ==
CUDA available: False; flash backend enabled flag: True (the flags describe CUDA kernels; on a CPU, PyTorch has its own fused path)
aten ops recorded for one SDPA call on the CPU: ['aten::_scaled_dot_product_flash_attention_for_cpu', 'aten::scaled_dot_product_attention']
T   512: max |manual - SDPA| 7.2e-07; the manual version holds 8 MB of fp32 scores (8 heads)
T  1024: max |manual - SDPA| 7.7e-07; the manual version holds 34 MB of fp32 scores (8 heads)
T  2048: max |manual - SDPA| 5.4e-07; the manual version holds 134 MB of fp32 scores (8 heads)
T  4096: max |manual - SDPA| 6.0e-07; the manual version holds 537 MB of fp32 scores (8 heads)
```

On the CPU, PyTorch runs a flash-attention-style kernel (`_scaled_dot_product_flash_attention_for_cpu`). Its results
agree with the manual version to fp32 rounding ($\sim 10^{-7}$). On a GPU, SDPA chooses among FlashAttention, a
memory-efficient kernel and the plain math path, depending on the GPU, dtype and mask. FlashAttention kernels need a
recent architecture, so on a T4 expect the memory-efficient kernel (VERIFY (as of 2026-12) with the profiler on your
session; the lab's "Try this" cell does it).

**One flag for MHA, GQA and MQA.** The attention module takes `n_kv_heads`. The key/value projection outputs
`2 × n_kv_heads × d_head` numbers instead of `2 × d`. Before attention, each KV head is repeated for its group of query
heads, and the cache stores the *unrepeated* `(B, g, T, d_k)` tensors, which is the whole point:

```python
k, v = self.kv(x).view(B, T, 2, self.g, self.dk).permute(2, 0, 3, 1, 4)   # each (B, g, T, d_k)
rep = self.h // self.g
a = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=...)
return self.proj(...), (k, v)                                              # cache (B, g, T, d_k)
```

```text
== multi-head, grouped-query and multi-query attention: one n_kv_heads flag ==
8 query heads, 2 KV heads: max |mine - SDPA(enable_gqa=True)| = 0.0e+00
MHA: 8 query heads, 8 KV head(s): attention parameters 1,052,672; KV cache after 768 tokens 6.29 MB (1.000 of MHA)
GQA: 8 query heads, 2 KV head(s): attention parameters 657,920; KV cache after 768 tokens 1.57 MB (0.250 of MHA)
MQA: 8 query heads, 1 KV head(s): attention parameters 592,128; KV cache after 768 tokens 0.79 MB (0.125 of MHA)
(untrained models: only memory and speed are compared here; quality needs training, see the lesson)
```

The repeat-then-attend version matches PyTorch's built-in grouped path (`enable_gqa=True`, VERIFY (as of 2026-12) in
your PyTorch version) exactly. The cache falls to 1/4 and 1/8. Attention parameters fall too, because the key and value
projections are smaller.

Generation on the CPU was 354, 402 and 406 tokens per second (timing lines, which vary by machine): a modest gain at
this tiny size. On a GPU serving long contexts, decoding is bound by memory reads, and reading 4× less cache per step
is a large part of the step.

**What these lines cannot show is quality.** These are untrained models. GQA's paper reports quality close to MHA, and
MQA's somewhat lower, when models are trained or "uptrained" that way (Ainslie et al., 2023: they convert an MHA
checkpoint by averaging each group's key and value heads, then continue pretraining briefly; VERIFY the details).

**Sliding window**, as a mask:

```text
== sliding-window attention: the mask ==
  query 1: [1, 0, 0, 0, 0, 0, 0, 0]
  query 2: [1, 1, 0, 0, 0, 0, 0, 0]
  query 3: [1, 1, 1, 0, 0, 0, 0, 0]
  query 4: [0, 1, 1, 1, 0, 0, 0, 0]
  query 5: [0, 0, 1, 1, 1, 0, 0, 0]
  query 6: [0, 0, 0, 1, 1, 1, 0, 0]
  query 7: [0, 0, 0, 0, 1, 1, 1, 0]
  query 8: [0, 0, 0, 0, 0, 1, 1, 1]
each row has at most 3 ones; after 8 tokens a causal mask has 36 ones, the window 21
```

## In practice

- **When to use it:**
  - Always use the framework's fused attention (`scaled_dot_product_attention`, or `attn_implementation="sdpa"` or
    `"flash_attention_2"` in Hugging Face; VERIFY (as of 2026-12) the option names). Never write the softmax by hand
    in production code.
  - Prefer GQA models when serving long contexts or many users.
  - Use sliding-window or RoPE-scaled models only when the task needs the length.
- **Failure modes:**
  - *A custom mask silently disables the fast kernel:* some backends accept only `is_causal=True` or no mask, and fall
    back to the slow math path for others. You notice it in the profiler (the lab shows how) or as memory that grows
    with $T^2$.
  - *Running past the trained context:* quality collapses beyond the length a model was trained or extended to, even
    when the API accepts the tokens. Check the model card.
  - *Lost in the middle:* relevant facts buried mid-prompt are missed more often. You notice it by moving the evidence
    and re-running the evaluation. Order RAG context by relevance and keep it short.
  - *Assuming GQA is free:* converting an MHA model to GQA without further training degrades it.
- **Defaults that work:**
  - SDPA with `is_causal=True`.
  - GQA with 8 KV heads is common in recent open models (VERIFY (as of 2026-12) in their `config.json`:
    `num_key_value_heads`).
  - For RAG, a few highly relevant chunks beat many marginal ones (I2.3).

## Exercises

Save your work to `my-work/F/f2_5_efficient_attention.md` (and `.py`) and ask for a review.

1. **By hand:** (a) Run the online softmax on scores $[2, 0, 4, 1]$ with values $[1, 2, 3, 4]$, in tiles $[2, 0]$ then
   $[4, 1]$. Show $m$, $\ell$ and $a$ after each tile, check against the direct computation, and say which rescale
   factor was applied and why. (b) A model has 80 layers, 64 query heads of size 128, and serves 8k-token requests in
   fp16. Compute the KV cache per request for MHA, GQA with 8 KV heads, and MQA. With 40 GB of memory left for caches,
   how many concurrent requests fit in each case? (c) For $T = 16{,}384$, 32 heads and fp16, how much memory would one
   layer's full score matrices take, and how much does one $128 \times 128$ tile per head take?
2. **Code:** (a) Extend `tiled_attention` to return the log-sum-exp $m + \log \ell$ per query, and use it to combine
   two halves of the keys computed *separately* (as if on two devices): attend to the first and second halves on their
   own, then merge the two outputs exactly using their log-sum-exps. Check against naive attention. (b) Measure where
   the CPU kernel's advantage comes from: for $T$ in 512–4,096, time the manual version with and without the explicit
   mask (`is_causal` against no mask), and SDPA with `is_causal=True` against a boolean `attn_mask` with the same
   pattern. Report which combinations are slow and explain.
3. **Think:** Your RAG assistant stuffs the top 30 retrieved chunks (about 24k tokens) into a model with a 32k context
   "to be safe". Answers are slower, cost more, and quality is no better than with 5 chunks. Explain the three effects
   (cost per token and prefill, the KV cache and concurrency, lost in the middle), and propose an experiment that
   would tell you how many chunks to use and in what order, including the metric.

## Takeaways

1. FlashAttention computes exact attention in tiles with an online softmax (running max, running sum, rescaling by
   $e^{m - m'}$). It never stores the $T \times T$ scores: the lab matched naive attention to $10^{-16}$ with 64× less
   score memory.
2. Its speed comes from memory traffic, not fewer FLOPs, so it needs a fused kernel. PyTorch's SDPA runs one on the
   CPU too (`_scaled_dot_product_flash_attention_for_cpu`), 4× faster than the manual version at 4,096 tokens.
3. GQA shares each key/value head among $h/g$ query heads. The cache scales with $g$ (1/4 and 1/8 of MHA in the lab),
   which is what lets long contexts and many users fit on one GPU. MQA ($g = 1$) is the extreme.
4. Long context needs position handling beyond training (RoPE scaling), cheaper attention (sliding windows), and care
   in how the context is used: models miss information in the middle.
5. In production, use the framework's attention with `is_causal=True`, check which kernel runs, and read
   `num_key_value_heads` in a model's config before estimating serving memory.

**What builds on this:** [I2.3](../I/i2_3_rag_pipeline.md) (context assembly and lost in the middle);
[I4.3](../I/i4_3_cost_latency.md) (long prompts and cost); [J2.1](../J/j2_1_model_serving.md) (KV-cache memory,
batching, paged attention); [F3.4](f3_4_open_models_cpu.md) (reading model configs).

**References:** T. Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", NeurIPS
2022, arXiv:2205.14135 (VERIFY link). M. Milakov, N. Gimelshein, "Online normalizer calculation for softmax", 2018,
arXiv:1805.02867 (VERIFY link). N. Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need", 2019,
arXiv:1911.02150 (VERIFY link). J. Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from
Multi-Head Checkpoints", EMNLP 2023, arXiv:2305.13245 (VERIFY link). I. Beltagy et al., "Longformer: The
Long-Document Transformer", 2020, arXiv:2004.05150 (VERIFY link). S. Chen et al., "Extending Context Window of Large
Language Models via Positional Interpolation", 2023, arXiv:2306.15595 (VERIFY link). B. Peng et al., "YaRN: Efficient
Context Window Extension of Large Language Models", 2023, arXiv:2309.00071 (VERIFY link). N. F. Liu et al., "Lost in
the Middle: How Language Models Use Long Contexts", TACL 2024, arXiv:2307.03172 (VERIFY link).
