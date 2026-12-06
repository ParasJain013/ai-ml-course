# F2.4 Decoding: greedy, beam search, temperature, top-k, top-p, and the KV cache

**Core** · Part F, week F2 (course week 22) · ~2.5 h · Lab:
[`labs/F/f2_4_decoding.py`](../../labs/F/f2_4_decoding.py)

## Why it matters

A language model only outputs a probability for every possible next token. Turning that into text takes a
**decoding strategy**, and the strategy changes the output as much as the model does: the same GPT-2 writes a
repetitive loop under greedy decoding and readable text under nucleus sampling. Every LLM API call you make in Part I
sets `temperature`, `top_p` or `max_tokens`, so you need to know what each does to the distribution. The **KV cache**
is why generation is fast enough to serve at all, and its memory, not the weights, often decides how many users one
GPU can handle. Interviews ask both: "what does temperature do?" and "why is the KV cache the bottleneck?"

## Prerequisite check

- Can you sample from a categorical distribution and explain softmax? If not, revisit
  [A5.2](../A/a5_2_common_distributions.md) and [C1.4](../C/c1_4_stable_softmax_cross_entropy.md).
- Do you remember greedy decoding and beam search from the seq2seq model? If not, revisit
  [E2.3](../E/e2_3_seq2seq.md).
- Can you write causal multi-head attention with shapes `(B, h, T, d_k)`? If not, revisit
  [F1.1](f1_1_self_attention.md).
- Do you know how F1.4's `generate` feeds the model its own output? If not, revisit [F1.4](f1_4_small_gpt.md).

## Intuition

**Decoding is a loop around one function.** At each step the model returns logits $\mathbf{z}$, shape `(V,)`, for the
next token. A decoding strategy is a rule that turns $\mathbf{z}$ into one chosen token, which is appended before the
loop repeats. Everything in this lesson is either a transform of $\mathbf{z}$ before choosing, or a different way of
choosing.

- **Greedy:** take the argmax. Deterministic, and prone to loops: once "the meaning of life is not the same as the
  meaning of death" is likely, repeating it stays likely.
- **Beam search:** keep the $k$ best *partial sequences* instead of one, extend each by every token, and keep the $k$
  best by total log-probability. It finds sequences with higher total probability than greedy does. For open-ended
  text that is often the problem, because the most probable continuation is bland and repetitive (Holtzman et al.,
  2020). It works best when there is one right answer: translation, summarization, structured output.
- **Temperature** $\tau$: divide the logits by $\tau$ before the softmax. $\tau < 1$ sharpens the distribution
  (towards greedy), $\tau > 1$ flattens it (towards uniform: more variety, more nonsense).
- **Top-k:** keep only the $k$ most likely tokens and renormalize. It removes the long tail of unlikely tokens, where
  nonsense comes from. But $k$ is fixed: when the model is sure, 50 candidates are too many; when it is unsure, 50 may
  be too few.
- **Top-p (nucleus):** keep the smallest set of most likely tokens whose probabilities add up to at least $p$. Then
  renormalize. The set adapts: one or two tokens when the model is confident, hundreds when it is not.
- **Repetition penalty:** make tokens that already appeared less likely (Keskar et al., 2019). It is a crude fix for
  loops.

**The KV cache.** Without one, generating token $t+1$ runs the whole sequence of $t$ tokens through the model again,
even though nothing about the first $t$ tokens has changed. With causal attention, the keys and values of past tokens
never change: token 5's key depends only on tokens 1–5. So store each layer's keys and values, and at each step feed
only the newest token. Its query attends to the stored keys, and its own key and value are appended. Each step now
costs one token's worth of work instead of $t$ tokens.

> **Bridge:** the KV cache is memoization, or a materialized view. Past keys and values are pure functions of an
> immutable prefix, so you compute them once and append. **Where it breaks:** a normal cache evicts entries without
> changing the result. Evicting entries from a KV cache (as sliding-window or "drop old tokens" schemes do) *changes
> what the model sees*, so it changes the output. Its memory also grows with every token of every concurrent request,
> which is why it, not the weights, often fills the GPU.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{z}$ | logits for the next token | `(V,)` |
| $\tau$ | temperature | scalar $> 0$ |
| $\mathbf{p} = \operatorname{softmax}(\mathbf{z}/\tau)$ | next-token probabilities | `(V,)` |
| $k$ | top-k size, or beam width | integer |
| $p$ | top-p threshold | scalar in $(0, 1]$ |
| $\theta$ | repetition penalty | scalar $\ge 1$ |
| $y_1, \dots, y_m$ | a generated continuation of length $m$ | token ids |
| $\alpha$ | length-normalization exponent | scalar $\ge 0$ |
| $L$, $g$, $d_{\text{head}}$, $S$, $b$ | layers, KV heads, head size, sequence length, bytes per number | integers |

**Temperature.** $p_i = e^{z_i/\tau} / \sum_j e^{z_j/\tau}$. The ratio of two probabilities is
$p_i/p_j = e^{(z_i - z_j)/\tau}$: a logit gap of 1 is a factor $e = 2.72$ at $\tau = 1$, $e^2 = 7.39$ at $\tau = 0.5$,
and $e^{0.5} = 1.65$ at $\tau = 2$. As $\tau \to 0$ the largest logit takes all the probability (greedy). As
$\tau \to \infty$ all ratios go to 1 (uniform).

**Top-k.** Let $z_{(k)}$ be the $k$-th largest logit. Set $z_i \leftarrow -\infty$ for every $z_i < z_{(k)}$, then
softmax. Tokens set to $-\infty$ get $e^{-\infty} = 0$ probability.

**Top-p.** Sort the probabilities in decreasing order, $p_{(1)} \ge p_{(2)} \ge \dots$, and compute the cumulative sums
$c_j = p_{(1)} + \dots + p_{(j)}$. Keep token $(j)$ if the mass *before* it is still below $p$, that is
$c_j - p_{(j)} < p$. This keeps the smallest prefix whose sum reaches $p$, and always keeps the top token. In code, sort
once, take a cumulative sum, build a mask, and scatter it back to vocabulary order.

**Order matters.** Temperature first, then top-k, then top-p (Hugging Face's order, which the lab matches exactly).
Top-p after a high temperature keeps more tokens, because the flattened distribution needs more of them to reach $p$.

**Repetition penalty** (as in CTRL and Hugging Face). For every token $i$ already in the sequence:
$z_i \leftarrow z_i/\theta$ if $z_i > 0$, else $z_i \leftarrow z_i\,\theta$. Both moves make the token less likely,
because dividing a positive logit or multiplying a negative one by $\theta > 1$ lowers it.

**Beam search.** A partial sequence's score is its total log-probability $\sum_{t} \log p(y_t \mid y_{<t})$. Every
term is negative, so longer sequences always score lower. When beams can end (at an end-of-sequence token), that
favours short endings. **Length normalization** divides the score by $m^\alpha$ when comparing finished sequences:
$\alpha = 0$ is the raw sum, $\alpha = 1$ is the mean log-probability per token. Hugging Face's `length_penalty` is
this $\alpha$, default 1.0 (VERIFY (as of 2026-12)).

**KV-cache memory** for one sequence:

$$\text{bytes} = 2 \times L \times g \times d_{\text{head}} \times S \times b.$$

The 2 counts K and V. Each layer stores, for each of the $g$ key/value heads, one vector of $d_{\text{head}}$ numbers
per token. It grows linearly in $S$ and in the batch size, because every sequence has its own cache.

**Cost per step.** Without a cache, step $t$ runs $t$ tokens through every layer: about $2Nt$ FLOPs, so generating $S$
tokens costs about $2N \cdot S^2/2$. With a cache, each step costs about $2N$ FLOPs for the weights, plus attention over
the $t$ cached keys (about $4 L d t$ FLOPs, small until $t$ is large). Generation becomes linear in $S$ instead of
quadratic. But each step reads all the weights and the whole cache from memory to do a little arithmetic, so it is
*memory-bandwidth bound*: decoding speed is set by how fast the GPU can read memory, not by its FLOP/s.

## Worked example by hand

Take logits over 5 tokens, $\mathbf{z} = [2.0, 1.0, 0.5, 0.0, -1.0]$.

**Softmax.** $e^{\mathbf{z}} = [7.389, 2.718, 1.649, 1.000, 0.368]$, sum 13.124, so
$\mathbf{p} = [0.563, 0.207, 0.126, 0.076, 0.028]$.

**Temperature 0.5.** Logits become $[4, 2, 1, 0, -2]$; $e^{\cdot} = [54.60, 7.39, 2.72, 1.00, 0.14]$, sum 65.84, so
$[0.829, 0.112, 0.041, 0.015, 0.002]$. At $\tau = 2$: $[1, 0.5, 0.25, 0, -0.5]$ gives
$[0.375, 0.227, 0.177, 0.138, 0.084]$.

**Top-k, $k = 2$.** Keep $[2.0, 1.0]$: $e^2/(e^2 + e^1) = 7.389/10.107 = 0.731$ and $0.269$.

**Top-p, $p = 0.8$.** The sorted probabilities are already $[0.563, 0.207, 0.126, 0.076, 0.028]$ with cumulative sums
$[0.563, 0.770, 0.896, 0.972, 1.0]$. The mass before token 3 is $0.770 < 0.8$, so it stays. The mass before token 4 is
$0.896 \ge 0.8$, so it goes. Keep 3 tokens and renormalize by 0.896: $[0.6285, 0.2312, 0.1402, 0, 0]$.

**Repetition penalty $\theta = 1.3$** on tokens 1 and 5 (already used): $2.0/1.3 = 1.538$ and $-1.0 \times 1.3 = -1.3$.

**Beam search beats greedy.** Step 1 gives A 0.6, B 0.4. After A, the next token is x 0.35, y 0.35 or z 0.3. After B,
it is x 0.9 (and y, z 0.05 each). Greedy takes A, then x: $0.6 \times 0.35 = 0.21$. The best two-token sequence is Bx:
$0.4 \times 0.9 = 0.36$. Beam search with width 2 keeps both A and B after step 1, so it finds Bx.

**KV cache** of this lab's GPT (4 layers, 4 heads of 32, fp32) for 128 tokens:
$2 \times 4 \times 4 \times 32 \times 128 \times 4 = 524{,}288$ bytes.

```text
== worked example by hand ==
logits [2.0, 1.0, 0.5, 0.0, -1.0]
softmax:          [0.563, 0.2071, 0.1256, 0.0762, 0.028]
temperature 0.5:  [0.8292, 0.1122, 0.0413, 0.0152, 0.0021]
temperature 2.0:  [0.3745, 0.2272, 0.1769, 0.1378, 0.0836]
top-k (k=2):      [0.7311, 0.2689, 0.0, 0.0, 0.0]
sorted probabilities [0.563, 0.2071, 0.1256, 0.0762, 0.028], cumulative [0.563, 0.7701, 0.8958, 0.972, 1.0]
top-p (p=0.8): keep the first 3 sorted tokens -> [0.6285, 0.2312, 0.1402, 0.0, 0.0]
greedy picks Ax with probability 0.21; the best 2-token sequence is Bx with 0.36 (beam width 2 finds it)
KV cache of this lab's GPT (4 layers, 4 heads x 32, fp32) for 128 tokens: 2 x 4 x 4 x 32 x 128 x 4 = 524,288 bytes
```

## Key plot

![Left: GPT-2's probabilities for its 20 most likely next tokens after 'My favourite food is', under five transforms; temperature 0.5 puts 0.70 on ' the', top-k 5 puts 0.54 on it and zero outside five tokens, temperature 1.5 flattens every bar below 0.02. Right: tokens per second against sequence length, log-log; without a cache speed falls from about 470 at 64 tokens to about 27 at 1,024, with the cache it stays near 600](img/f2_4_decoding_and_cache.png)

Left: every strategy starts from the same logits and reshapes them; nothing here changes which token is most likely.
Right: without a cache the cost of each step grows with the sequence, so the speed falls roughly as $1/T$; with the
cache it stays almost flat.

## From scratch in PyTorch

The lab trains F1.4's GPT on tiny Shakespeare for 500 steps (a short P6 run), with a KV cache built in (shown below).
Each transform is a small function on a logits vector:

```python
def apply_top_p(logits, p):                                    # (V,) -> (V,)
    sorted_logits, order = torch.sort(logits, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    remove = probs.cumsum(dim=-1) - probs >= p                 # mass BEFORE this token already reaches p
    remove_orig = torch.zeros_like(remove).scatter(0, order, remove)   # back to vocabulary order
    return logits.masked_fill(remove_orig, -math.inf)
```

The decoding loop applies the penalty, then temperature, top-k and top-p, then samples with `torch.multinomial`. Beam
search keeps `width` partial sequences by total log-probability. For each, it takes the top `2 × width` next tokens,
so that `width` unfinished beams remain even if some candidates end the sequence.

```text
== from scratch: transforms on a logits vector ==
toy logits through the torch functions: top-k 2 [0.7311, 0.2689, 0.0, 0.0, 0.0]
                                         top-p 0.8 [0.6285, 0.2312, 0.1402, 0.0, 0.0]
repetition penalty 1.3 on tokens 0 and 4: [1.5385, 1.0, 0.5, 0.0, -1.3]
prompt 'ROMEO:\nWhat light is' = 6 tokens; 40 new tokens from our GPT under each strategy:
--- greedy (distinct tokens 17/40):
ROMEO: | What light is a man. |  | KING RICHARD III: | I'll be a man, | And, and I have not, and I have not. |  | KING RICHARD III: | I'll not,
--- greedy + repetition penalty 1.3 (distinct tokens 34/40):
ROMEO: | What light is a man. |  | KING RICHARD III: | I'll be not, and I have been | And in the king'sting; | The pours of my lord, | To make
--- temperature 0.7 (distinct tokens 33/40):
ROMEO: | What light is a laws of the love, | And dangerch him is aence and fy with those | For an wand the Duke of your state. |  | First Citizen: | Away
--- temperature 1.2 (distinct tokens 36/40):
ROMEO: | What light is strong law by joy: | Take thee Coriol three dangerch him withoutterence and | When with those tears will not wroke toged. |  | Wury! her one first thy last to
--- top-k 20 (T = 1) (distinct tokens 30/40):
ROMEO: | What light is a | That's pain, or the musted, I may know | For I am not be | Or with a man is. Met. |  |  | LUCIO: | Away
--- top-p 0.9 (T = 1) (distinct tokens 33/40):
ROMEO: | What light is strong 'tis joy: | Take the faith, as you am noence and | When with those tears will not wroke to win me. |  |  | NORTHUMBERLAND: | With thy last to
--- beam search, width 4 (distinct tokens 14/40):
ROMEO: | What light is my lord. |  | KING RICHARD III: | I'll have not. |  | KING RICHARD III: | I'll have not, | I'll have not, sir. |  | KING RICHARD III
```

(Line breaks are shown as `|`.) The pattern is the textbook one:

- **Greedy and beam search loop.** Beam search loops worst here: 14 distinct tokens out of 40, repeating "KING RICHARD
  III: I'll have not". The highest-probability continuation is the repetitive one.
- **The repetition penalty breaks the loop** (34 distinct tokens), at the price of odd word choices ("king'sting").
- **Sampling is varied.** Its quality drops as the tail grows: temperature 1.2 invents words ("Wury", "toged").
  Top-k 20 and top-p 0.9 cut the tail and stay closer to real words. This 1M-parameter model makes nonsense under every
  strategy; the strategies change the kind of nonsense.

The temperature 1.2 and top-p 0.9 samples share phrases ("joy: | Take", "tears will not wroke"). Both use the same
seed, so they draw the same random numbers. Where the two filtered distributions are similar, the same draw picks the
same token. Use different seeds when you want independent samples.

## With Hugging Face

GPT-2 small, with our functions driving the decoding loop, against `model.generate()`. Greedy and beam search are
deterministic, so the token ids must match exactly. Sampling also matches when both draw with `torch.multinomial` from
the same seed and apply temperature, then top-k, then top-p, as Hugging Face does (VERIFY (as of 2026-12): this
depends on the library's internal order).

```text
== with Hugging Face: GPT-2 small, generate() against ours ==
greedy: 'The meaning of life is not the same as the meaning of death.\n\nThe meaning of life is not the same as'
greedy + repetition penalty 1.3: 'The meaning of life is not the same as that which we have been taught.\nI am a Christian, and I believe'
beam 4: 'The meaning of life is not the same as the meaning of death. The meaning of life is not the same as the meaning'
sampled: 'The meaning of life is a fundamental mystery. We are not free from the mystery of the nature of the universe and its relationship'
token ids identical to Hugging Face, greedy: OK
token ids identical to Hugging Face, greedy + repetition penalty 1.3: OK
token ids identical to Hugging Face, beam search, width 4: OK
token ids identical to Hugging Face, sampling, T 0.8, top-k 50, top-p 0.9, seed 0: OK
beam 4, stop at '.', alpha 0.0: 9 new tokens, total log-prob -11.795: ' not the same as the meaning of death.'
beam 4, stop at '.', alpha 0.5: 9 new tokens, total log-prob -11.795: ' not the same as the meaning of death.'
beam 4, stop at '.', alpha 1.0: 30 new tokens, total log-prob -25.902: ' not the same as the meaning of death, but the meaning of life is not the same as the meaning of death, but the meaning of life is'
```

The last three lines show length normalization at work. The beams end at the first full stop, so finished sequences
have different lengths:

- With $\alpha = 0$ (and 0.5), the short sentence wins. Its total is $-11.8$ over 9 tokens.
- With $\alpha = 1$, the score is the mean per token. The unfinished 30-token beam scores $-25.9/30 = -0.86$, which
  beats $-11.8/9 = -1.31$, so the long rambling beam wins.

Length normalization fixes beam search's bias towards short outputs, but $\alpha = 1$ over-corrects here: a long,
repetitive beam has a good average.

**The next-token distribution** after "My favourite food is", summarized:

```text
== next-token distribution after 'My favourite food is' (GPT-2) ==
softmax (T = 1)  top token ' the' p=0.092; tokens with p > 0: 50,257; mass in top 20: 0.283; entropy 6.648 nats
temperature 0.5  top token ' the' p=0.705; tokens with p > 0: 50,257; mass in top 20: 0.924; entropy 1.670 nats
temperature 1.5  top token ' the' p=0.015; tokens with p > 0: 50,257; mass in top 20: 0.078; entropy 8.723 nats
top-k 5          top token ' the' p=0.540; tokens with p > 0: 5; mass in top 20: 1.000; entropy 1.302 nats
top-p 0.5        top token ' the' p=0.183; tokens with p > 0: 97; mass in top 20: 0.566; entropy 3.975 nats
```

At $\tau = 1$ the top 20 tokens hold only 28% of the probability. The other 72% is spread over 50,000 tokens, which is
where sampling at $\tau = 1$ without top-k or top-p picks rare, odd tokens. Top-p 0.5 needs 97 tokens to reach half
the mass. Top-k 5 would have kept only 5, whatever the shape of the distribution.

**The KV cache.** Each attention layer returns its keys and values and accepts the previous ones. The position
embedding continues after the cached length, and with one new token no mask is needed, because the newest token may
see everything before it:

```python
if past is not None:                                   # keys/values of earlier tokens: reuse them
    k = torch.cat([past[0], k], dim=2)                  # (B, h, T_past + T, d_k)
    v = torch.cat([past[1], v], dim=2)
a = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
```

Generation does one **prefill** pass over the prompt, then one **decode** step per new token. The two behave very
differently on a GPU. Prefill pushes all the prompt tokens through each weight matrix at once: large matrix
multiplications, so it is *compute-bound* and fast per token. Decode pushes one token per sequence through the same
weights and reads the whole cache: *memory-bound* (see the math above). Serving systems therefore batch the decode
steps of many sequences together, so that one read of the weights serves many tokens. The test of the cache: the same
greedy tokens and the same logits as recomputing everything:

```text
== KV cache: identical outputs, then speed ==
our trained GPT, 122 greedy tokens: ids identical True; max |logit difference| 7.6e-06
cache after 127 tokens: 4 layers x (K, V), each (1, 4, 127, 32) = 520,192 bytes in fp32
```

The logits differ by $7.6\times10^{-6}$, not 0: the cached path adds up the same float32 numbers in a different order.
That is rounding. The token ids are identical. The speed test uses an untrained copy with a 1,024-token block, since
speed does not depend on the weights. Without a cache, speed falls from about 470 to about 27 tokens per second as the
sequence grows from 64 to 1,024 tokens. With the cache it stays near 600: about 20× faster at 1,024 tokens (timings
vary by machine, see the plot).

**At production scale**, apply the memory formula to 7B-class models at a 32k-token context in fp16 (architecture
numbers: VERIFY (as of 2026-12) against each model's `config.json`):

```text
== KV-cache memory: 7B-class models at 32k tokens ==
32 layers, 32 KV heads x 128 (Llama-2-7B-like): 16.0 GiB per 32k-token sequence; on an 80 GiB GPU after 13.0 GiB of fp16 weights: 4 sequences fit
32 layers, 8 KV heads x 128 (Mistral-7B-like, GQA): 4.0 GiB per 32k-token sequence; on an 80 GiB GPU after 13.0 GiB of fp16 weights: 16 sequences fit
```

One 32k-token conversation's cache (16 GiB) is larger than the model's weights (13 GiB). Only 4 such sequences fit on
an 80 GiB GPU. That is why serving systems page the cache in blocks (vLLM's PagedAttention, J2.1), and why newer
models share key/value heads across query heads (grouped-query attention, F2.5): 8 KV heads instead of 32 cuts the
cache by 4×.

## In practice

- **When to use it:**
  - **Greedy or $\tau \approx 0$** for extraction, classification, SQL and JSON: one right answer, reproducibility
    matters.
  - **Beam search** for translation and summarization with encoder–decoder models (it rarely helps open-ended chat).
  - **$\tau$ 0.7–1.0 with top-p 0.9–0.95** for chat and writing.
  - **Higher temperature** for brainstorming, followed by a filter.
  - Change temperature *or* top-p, not both at once, so you can tell which change mattered.
- **Failure modes:**
  - *Loops and repetition:* greedy and beam search on open-ended text. You notice repeated n-grams; sample instead, or
    add a mild penalty (1.1–1.3).
  - *Gibberish:* temperature too high, or no tail cut-off. You notice invented words; lower $\tau$ or add top-p.
  - *"Temperature 0 is deterministic":* not on every API or GPU. Batching and floating-point order can change the
    argmax when two tokens are nearly tied. Do not promise bit-identical outputs (VERIFY (as of 2026-12) your
    provider's documentation).
  - *Cache bugs:* wrong positions after the cache (position $t$ fed as 0), or a causal mask applied to a one-token
    query (harmless) or omitted in the prefill (wrong). The test is the lab's: cached logits equal uncached ones.
  - *Out of memory under load:* the cache grows with batch × context. You notice OOM at high concurrency with long
    prompts; cap the context, use GQA models, or quantize the cache.
- **Defaults that work:**
  - Hugging Face `generate` defaults to greedy unless the model's `generation_config` says otherwise. Always pass
    `do_sample`, `temperature`, `top_p` and `max_new_tokens` explicitly (VERIFY (as of 2026-12)).
  - `repetition_penalty` 1.0–1.3.
  - Beam width 4–5 with `length_penalty` near 1 for translation.

## Exercises

Save your work to `my-work/F/f2_4_decoding.md` (and `.py`) and ask for a review.

1. **By hand:** Logits over 4 tokens are $[3.0, 2.0, 2.0, 0.0]$. (a) Compute the softmax at $\tau = 1$ and $\tau = 2$.
   (b) Which tokens does top-p with $p = 0.7$ keep at $\tau = 1$, and what are their renormalized probabilities? And
   at $\tau = 2$? (c) Apply a repetition penalty $\theta = 2$ to token 1 only and recompute the softmax at $\tau = 1$.
   (d) A model has 40 layers, 8 KV heads of size 128, and a 128k-token context in bf16. What is the KV cache of one
   full-context sequence in GiB? How many fit next to 30 GB of weights on an 80 GiB GPU?
2. **Code:** (a) Add **min-p sampling** to the lab: keep tokens whose probability is at least $p_{\min}$ times the top
   token's probability. Check it against Hugging Face's `min_p` argument on GPT-2 for the same seed (VERIFY (as of
   2026-12) that your version has it). (b) Measure **diversity against quality**: for temperatures 0.5, 0.8, 1.0 and
   1.3, with and without top-p 0.9, generate 20 continuations of 40 tokens from GPT-2 for one prompt. For each
   setting, report distinct 2-grams over all samples (diversity) and the mean log-probability GPT-2 itself gives the
   samples at $\tau = 1$ (a rough fluency score). Plot one against the other and say which settings you would use for
   a chat assistant and why.
3. **Think:** A team serves a 7B model to an internal tool. They report: "p95 latency is fine at 10 users, but at 60
   users requests time out, and the GPU shows 95% memory use while compute is 30% busy". Explain what is most likely
   happening, using the KV cache and the difference between prefill and decode, and list three changes, in the order
   you would try them, with what each trades away.

## Takeaways

1. Decoding turns logits `(V,)` into one token per step. Temperature reshapes the distribution; top-k and top-p cut
   its tail (fixed count against adaptive mass); the repetition penalty lowers used tokens; greedy and beam search pick
   instead of sampling.
2. The highest-probability text is often repetitive. Beam search looped worst on open-ended text (14 distinct tokens
   out of 40); sampling with top-p is the usual choice for chat, greedy for extraction.
3. Length normalization ($\alpha$) fixes beam search's preference for short outputs, but can over-correct towards
   long, repetitive beams.
4. Our greedy, beam search, repetition penalty and sampling reproduce Hugging Face's `generate` token for token. The
   order of the transforms is part of the definition.
5. The KV cache stores each layer's past keys and values, so each step processes one token; it gave the same tokens
   about 20× faster at 1,024 tokens. Its size, $2 L g d_{\text{head}} S b$ per sequence, is 16 GiB for a
   Llama-2-7B-like model at 32k tokens, more than the weights.

**What builds on this:** [F2.5](f2_5_efficient_attention.md) (grouped-query attention to shrink the cache);
[F3.4](f3_4_open_models_cpu.md) (generation settings on open models); [I1.1](../I/i1_1_llm_apis.md) and
[I4.3](../I/i4_3_cost_latency.md) (temperature, top-p, latency and cost in API calls);
[J2.1](../J/j2_1_model_serving.md) (inference servers, paged KV caches, batching); P6 (decoding samples and KV-cache
speed).

**References:** A. Holtzman et al., "The Curious Case of Neural Text Degeneration", ICLR 2020, arXiv:1904.09751
(nucleus sampling; VERIFY link). N. S. Keskar et al., "CTRL: A Conditional Transformer Language Model for Controllable
Generation", 2019, arXiv:1909.05858 (repetition penalty; VERIFY link). Y. Wu et al., "Google's Neural Machine
Translation System", 2016, arXiv:1609.08144 (length normalization in beam search; VERIFY link). W. Kwon et al.,
"Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023, arXiv:2309.06180
(VERIFY link). Hugging Face blog, "How to generate text" (VERIFY link).
