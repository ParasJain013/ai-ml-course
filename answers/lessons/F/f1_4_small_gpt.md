# Answer key: F1.4 Training a small GPT: tiny on CPU, scaled up on a free GPU

Lesson: [`lessons/F/f1_4_small_gpt.md`](../../../lessons/F/f1_4_small_gpt.md)

## Exercise 1 (by hand)

**Solution.** (Numbers checked in code.)

(a) $L = 6$, $d = 384$, $V = 2000$, block 256, tied. Blocks $6(12 \cdot 147{,}456 + 13 \cdot 384) = 6(1{,}769{,}472 + 4{,}992) =
10{,}646{,}784$; token embedding $2000 \cdot 384 = 768{,}000$; positions $256 \cdot 384 = 98{,}304$; final LayerNorm 768. Total
**11,513,856**. Untied: add another $Vd = 768{,}000$: **12,281,856**. (This matches the F1.2 lab's `count_params` line.)

(b) $\ln 50{,}257 = $ **10.825** nats per token.

(c) $\eta_{\max} = 10^{-3}$, $S_w = 200$, $S = 5000$. Step 99: $10^{-3} \cdot 100/200 = $ **$5.0\times10^{-4}$**. Step 199:
$10^{-3} \cdot 200/200 = $ **$1.0\times10^{-3}$** (the peak; warmup counts steps from 0, so step 199 is the 200th). Step 2,600:
$p = 2400/4800 = 0.5$, $\cos(\pi/2) = 0$, $\eta = 10^{-3}(0.1 + 0.45) = $ **$5.5\times10^{-4}$**. Step 4,999: $p = 4799/4800$,
$\cos(\pi p) \approx -1$, $\eta \approx $ **$1.0\times10^{-4}$**.

(d) Bits per character $1.45/\ln 2 = $ **2.092** (and on ASCII text one character is one byte, so 2.092 bits per byte).
Nats per token $= 1.45/0.30 = 4.833$; perplexity per token $e^{4.833} = $ **125.6**.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Tied count, untied count, with the parts shown | 4 |
| (b) $\ln V$ | 1 |
| (c) Four learning rates, warmup counted from step 0 | 4 |
| (d) Bits per character, then the per-token conversion in the right direction and the perplexity | 3 |

**Likely mistakes:**

- (a) Counting the tied matrix twice, or forgetting the position table.
- (c) Using $s/S_w$ instead of $(s + 1)/S_w$ (gives 0 at step 0 and the peak one step late); decaying to 0 instead of 10%.
- (d) Multiplying by tokens per character instead of dividing (nats per token = nats per character ÷ tokens per
  character), which gives a perplexity of 1.5.

## Exercise 2 (code)

**Solution:** [`f1_4_small_gpt_ex2.py`](f1_4_small_gpt_ex2.py). RoPE for `(B, h, T, d_k)` tensors rotates the even and
odd dimensions and re-interleaves them with `torch.stack([...], -1).flatten(-2)`; it is applied to `q` and `k` after the
head split and before `scaled_dot_product_attention`, and `self.pos` is removed. Both models use the lab's settings and
seed (the learned-position run reproduces the lab's 1.6591 exactly).

```text
== (a) learned positions vs RoPE, lab settings (800 steps) ==
learned positions: parameters 1,065,728; validation 1.6591 nats/char (~ 165 s)
RoPE             : parameters 1,049,344; validation 1.5636 nats/char (~ 185 s)

== (b) validation nats/char against context length (non-overlapping windows) ==
learned positions: 8: 1.7035  16: 1.6823  32: 1.6688  64: 1.6618  128: 1.6591
RoPE             : 8: 1.6523  16: 1.6134  32: 1.5859  64: 1.5706  128: 1.5636
```

(a) RoPE is 0.096 nats per character better with 16,384 fewer parameters (no position table). One seed and one short
run cannot rank the methods on their own (the seed-to-seed spread was not measured here), but the direction matches
the general experience: in a short run the learned table must learn 128 position vectors from scratch, while
RoPE gives relative position for free. A strong answer notes the run is short and that a second seed would be the
next check. It is also slower here (185 s against 165 s): the rotation is extra work per layer that a fused kernel
would hide.

(b) With non-overlapping windows of $w$ tokens, the first token of each window is predicted with no context, the second
with one token, and so on: the average context is about $w/2$. Most of the gain comes early: from 8 to 32 tokens
(about 20 to 80 characters) the RoPE model improves by 0.066, from 32 to 128 by only 0.022. The model mostly uses the
last few words: spelling, word endings, local grammar and the speaker-name format. Longer context helps a little
(names of characters in the current scene), but a 1M-parameter model trained for 3 minutes has not learned much
long-range structure. A strong answer also notes the evaluation design: an honest "context = $w$" measurement would
slide the window and score only the last position (or use a strided evaluation), since non-overlapping windows mix
all context lengths from 0 to $w - 1$.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| RoPE implemented for `(B, h, T, d_k)`, on q and k only, position table removed | 3 |
| A check that RoPE is right (relative-offset test or comparison with a reference implementation) | 2 |
| Same seed, data and steps for both runs; parameter counts and nats per character reported | 2 |
| Honest interpretation (single seed, short run) | 2 |
| Context sweep in nats per character, plotted | 2 |
| Interpretation of where the gain comes from, and of the average-context caveat | 3 |

**Likely mistakes:**

- Applying the rotation before splitting heads with the full $d_{\text{model}}$ frequencies, so each head gets a different
  frequency range than a per-head RoPE would (it still works, but it is not the standard form, and it breaks loading
  any reference weights).
- Concatenating `[even_rotated, odd_rotated]` instead of re-interleaving, then using the result as if interleaved: no
  error, subtly different model (and the F1.2 relative test, if run, would still pass, because it is a consistent
  permutation of dimensions in both q and k; only a comparison with a reference catches it).
- Comparing the context sweep in nats per token across window sizes and calling the differences tokenization effects
  (the tokenizer is the same; per-token and per-character curves have the same shape here).

## Exercise 3 (think)

**Strong answer:** "0.9 nats per character on tiny Shakespeare would be far better than anything a 10M-parameter model
trained for 30 minutes should reach, so I would look for a measurement problem first, in this order. (1) **The split**:
is validation still the last 10% of the file, contiguous? A random split of lines or blocks puts neighbouring text in
training and inflates the score. (2) **The tokenizer**: was it trained on the training split only, and is it the same
tokenizer for train and validation? (3) **The unit**: is 0.9 really nats per character, i.e. total nats over the
validation tokens divided by the characters they cover? Loss per token divided by characters per token in the wrong
direction, or per-token loss times a tokens-per-character ratio measured on other text, would give a wrong number.
Bits versus nats is a factor of 0.69. (4) **The mask**: run the change-a-future-token test on the GPU code, which may
take a different attention path (for example a fused kernel called without `is_causal=True`). If the mask were missing,
validation would be fooled too. (5) **The validation procedure**: same blocks as before, `model.eval()` (dropout off),
no overlap between the training sample and validation text, evaluated with the same block size. The extra number I
would ask for: the training loss at the same step, in the same unit; a training loss far below validation means
overfitting (more likely with 11.5M parameters on 1 MB of text), a training loss also around 0.9 with a correct
mask and split would be the surprising one. Samples help too: if they are fluent Shakespeare-like text the number may
be real, if they are repetitive nonsense the number is not."

**Weak answer:** "The GPU model is bigger and trained longer, so 0.9 is plausible; maybe check for overfitting by looking
at the validation loss."

**Why the weak one fails:** accepts a surprising number without checking the measurement, does not list the specific
ways the number could be wrong (split, tokenizer, unit, mask, eval mode), and asks for the validation loss, which is the
number already in question.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Treats the number as suspicious with a reason (what this size and budget should reach) | 1 |
| Checks split and tokenizer fitting | 2 |
| Checks the unit conversion | 2 |
| Checks the causal mask on the GPU code path | 2 |
| Checks the validation procedure (eval mode, same blocks) | 1 |
| Asks for the training loss in the same unit, and says how to read it | 2 |

## Scoring

Total 36 pts. Pass ≥ 70% (26 pts). Topic ids to revisit for each lost criterion: the GPT and its training recipe
(F1.4); parameter counting and RoPE (F1.2); the causal mask (F1.1); tokenization and units (F1.3, E2.1); schedules
(C3.2); splits and leakage (B1.4).
