# Answer key: F2.4 Decoding: greedy, beam search, temperature, top-k, top-p, the KV cache

Lesson: [`lessons/F/f2_4_decoding.md`](../../../lessons/F/f2_4_decoding.md)

## Exercise 1 (by hand)

**Solution.** (Numbers checked in code.)

(a) $\tau = 1$: $e^{z - 3} = [1, 0.3679, 0.3679, 0.0498]$, sum 1.7856, so $\mathbf{p} =$ **[0.5601, 0.2060, 0.2060,
0.0279]**. $\tau = 2$: logits $[1.5, 1, 1, 0]$, $e^{z-1.5} = [1, 0.6065, 0.6065, 0.2231]$, sum 2.4362, so
$\mathbf{p} =$ **[0.4105, 0.2490, 0.2490, 0.0916]**.

(b) Keep the smallest set of the most likely tokens whose probabilities reach $p = 0.7$.

- $\tau = 1$: cumulative 0.5601, then 0.7661. **Keep token 0 and one of the tied tokens 1 and 2.** Renormalized:
  $0.5601/0.7661 = $ **0.7311** and $0.2060/0.7661 = $ **0.2689**. Which tied token is kept depends on the sort's tie
  order: an implementation detail, and a real (if tiny) source of difference between libraries.
- $\tau = 2$: cumulative 0.4105, 0.6594, 0.9084. **Keep tokens 0, 1, 2**, renormalized
  **[0.4519, 0.2741, 0.2741]**. Higher temperature flattens the distribution, so the nucleus grows.

(c) Token 1's logit is positive, so it is divided by 2: $[3, 1, 2, 0]$. Softmax: **[0.6439, 0.0871, 0.2369, 0.0321]**.
Token 1's probability fell from 0.206 to 0.087, and the others gained.

(d) Per token: $2 \times 40 \times 8 \times 128 \times 2$ bytes = 163,840 bytes. One 128k-token sequence (131,072
tokens): $163{,}840 \times 131{,}072 = 21{,}474{,}836{,}480$ bytes = **20.0 GiB**. Free memory: 80 GiB − 30 GB =
80 − 27.94 = 52.06 GiB, so **2 full-context sequences** fit (2.6, rounded down, and in practice fewer, because
activations and fragmentation also need room).

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Both softmaxes | 3 |
| (b) Both nuclei, renormalized, with the tie noted | 3 |
| (c) Penalty applied as division (positive logit), new softmax | 2 |
| (d) Cache per sequence in GiB, the count, and why the real number is lower | 4 |

**Likely mistakes:**

- (b) Stopping *before* the cumulative mass reaches $p$ (keeping only token 0 at $\tau = 1$), or forgetting to
  renormalize.
- (c) Subtracting the penalty, or applying it to the probability instead of the logit.
- (d) Using 32 query heads instead of 8 KV heads (4× too big), forgetting the factor 2 for keys and values, or mixing
  GB and GiB.

## Exercise 2 (code)

**Solution:** [`f2_4_decoding_ex2.py`](f2_4_decoding_ex2.py). Real output (in (b) each line also prints the opening words of its first sample; they are cut here):

```text
== (a) min-p sampling, checked against Hugging Face's min_p ==
hand check, logits [3, 2, 2, 0]: probabilities [0.5601, 0.206, 0.206, 0.0279]; min-p 0.3 keeps tokens with p >= 0.1680: [1, 1, 1, 0]
T 1.0, min-p 0.1: identical to Hugging Face: OK; ' a complex and complicated thing, and the question is: What are we to make of the fact that our lives have been so changed by this experience?'
T 1.5, min-p 0.05: identical to Hugging Face: OK; ' a fundamental mystery. We\'ve taken the "tree" out of nature; the true and inseparable creation of its own creature. This, a change'

== (b) diversity (distinct 2-grams) against fluency (GPT-2 log-prob per token, T = 1) ==
T 0.5, top-p 1.0: distinct-2 0.472, log-prob/token  -1.423 (ppl    4.2)
T 0.8, top-p 1.0: distinct-2 0.718, log-prob/token  -2.154 (ppl    8.6)
T 1.0, top-p 1.0: distinct-2 0.912, log-prob/token  -3.487 (ppl   32.7)
T 1.3, top-p 1.0: distinct-2 0.990, log-prob/token  -6.315 (ppl  552.6)
T 0.5, top-p 0.9: distinct-2 0.358, log-prob/token  -1.177 (ppl    3.2)
T 0.8, top-p 0.9: distinct-2 0.667, log-prob/token  -1.822 (ppl    6.2)
T 1.0, top-p 0.9: distinct-2 0.872, log-prob/token  -2.864 (ppl   17.5)
T 1.3, top-p 0.9: distinct-2 0.981, log-prob/token  -5.226 (ppl  186.1)
```

(a) min-p: `probs < p_min * probs.max()` → `-inf`, applied *after* temperature, which is the order Hugging Face uses.
Both seeds give identical token ids. The important property: the cut is relative to the top token, so on a confident
step (top token 0.9) almost everything is cut, and on a flat step many tokens survive. Top-p behaves similarly, but
it is driven by the cumulative mass instead.

(b) Every setting trades diversity against fluency, and top-p 0.9 moves each temperature towards fluency at a small
cost in diversity. It removes the long tail of unlikely tokens that produces the incoherent samples. At $\tau = 1.3$
the text is nearly random (perplexity 552 under GPT-2 itself), and top-p cannot rescue it. For a **chat assistant**:
$\tau \approx 0.7$–0.8 with top-p 0.9 (or greedy for factual or extraction tasks). It keeps fluency high with enough
variety that responses are not stuck in loops. For brainstorming, $\tau = 1.0$ with top-p 0.9.

Caveats a strong answer states:

- This is one prompt and one seed, and GPT-2's own log-probability rewards bland text. It is a fluency proxy, not a
  quality measure, which is why low temperature always "wins" on it.
- Distinct-2 over 20 samples mixes within-sample repetition with between-sample variety.
- The script forced exactly 40 new tokens (`min_new_tokens`, which bans the end-of-text token until then), so the
  lengths are equal. That slightly changes the distribution, and it should be said.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| min-p implemented on logits after temperature | 2 |
| Exact match with Hugging Face for a fixed seed (or a clear explanation of a mismatch) | 3 |
| All 8 settings, 20 samples each, both metrics computed correctly (log-prob of the generated tokens only) | 3 |
| Plot of diversity against fluency | 2 |
| A recommendation for a chat assistant with a reason | 2 |
| Caveats: one prompt, the proxy metric, equal lengths | 2 |

**Likely mistakes:**

- Scoring the prompt tokens too, or scoring with the sampling temperature instead of $\tau = 1$.
- Applying min-p before temperature (Hugging Face applies temperature first; the result differs).
- Leaving Hugging Face's default `top_k=50` on when comparing "no top-k" settings. Its generation config adds it
  silently unless `top_k=0` is passed (VERIFY (as of 2026-12) the defaults in your version).
- Comparing settings with different random seeds and reading noise as an effect.

## Exercise 3 (think)

**Strong answer:** "High memory with low compute during serving points to the KV cache. Decoding is memory-bound: every
step reads all the weights and every request's cache to produce one token per request, so compute sits idle. At 10
users the caches fit. At 60 users the caches of all active requests no longer fit: the server either queues new
requests until memory frees up (timeouts), or, with a naive allocator, reserves the maximum context per request and
wastes most of it. Long prompts make it worse, because each prefill is a burst of compute that blocks the decode steps
of everyone else. Changes, in order:

1. **A serving engine with paged KV-cache allocation and continuous batching** (vLLM or TGI, VERIFY (as of 2026-12)).
   It stops reserving full-length caches, packs requests into each step, and typically multiplies capacity. Trade:
   a new component to run and monitor, and possibly different numerics from the current stack.
2. **Cap the context and output length** per request (shorter system prompts, a `max_tokens` limit, trimmed
   retrieval context). The cache shrinks in proportion. Trade: product limits on long inputs or long answers.
3. **Make the cache smaller**: quantize the KV cache to 8 bits, or choose a model with fewer KV heads (GQA, F2.5).
   Trade: a small quality risk that must be evaluated. A model change also means re-evaluating everything.

Only then would I add GPUs (or replicas behind a load balancer), which trades money for capacity."

**Weak answer:** "The GPU is too small for 60 users, so buy a bigger GPU or add more GPUs."

**Why the weak one fails:** it does not explain the symptom (high memory with low compute), does not mention the KV
cache or the prefill/decode split, and skips the cheaper fixes that usually multiply capacity on the same hardware.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Identifies the KV cache as the memory consumer, growing with users × context | 3 |
| Explains why compute is idle (decode is memory-bound) and prefill bursts | 2 |
| Three changes in a sensible order | 3 |
| What each trades away | 2 |

## Scoring

Total 36 pts. Pass ≥ 70% (26 pts). Topic ids to revisit for each lost criterion: decoding strategies and the KV cache
(F2.4); grouped-query attention (F2.5); softmax and temperature (C1.4); serving (J2.1).
