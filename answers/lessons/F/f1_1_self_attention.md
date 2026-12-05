# Answer key: F1.1 Scaled dot-product self-attention, multi-head attention and causal masking, from scratch

Lesson: [`lessons/F/f1_1_self_attention.md`](../../../lessons/F/f1_1_self_attention.md)

## Exercise 1 (by hand)

**Solution.** $\mathbf{Q} = \mathbf{K} = \mathbf{V} = \mathbf{X}$ with rows $\mathbf{x}_1 = (1, 1)$, $\mathbf{x}_2 = (2, 0)$,
$\mathbf{x}_3 = (0, 1)$. (Numbers checked in code.)

(a) Dot products $\mathbf{x}_i\cdot\mathbf{x}_j$: row 1 $(2, 2, 1)$, row 2 $(2, 4, 0)$, row 3 $(1, 0, 1)$. Divided by
$\sqrt{2}$: **row 1 (1.4142, 1.4142, 0.7071), row 2 (1.4142, 2.8284, 0), row 3 (0.7071, 0, 0.7071)**. The matrix is
symmetric because $\mathbf{Q} = \mathbf{K}$; with different projections it would not be.

(b) Causal weights and outputs:

- Row 1 sees only key 1: weights **(1, 0, 0)**, output $\mathbf{v}_1$ = **(1, 1)**.
- Row 2 sees keys 1–2, scores $(1.4142, 2.8284)$: $e^{1.4142} = 4.113$, $e^{2.8284} = 16.919$, sum 21.032; weights
  **(0.1956, 0.8044, 0)**; output $0.1956(1, 1) + 0.8044(2, 0)$ = **(1.8044, 0.1956)**.
- Row 3 sees all, scores $(0.7071, 0, 0.7071)$: $e^{0.7071} = 2.028$ twice and $e^0 = 1$, sum 5.056; weights
  **(0.4011, 0.1978, 0.4011)**; output $0.4011(1, 1) + 0.1978(2, 0) + 0.4011(0, 1)$ = **(0.7967, 0.8022)**.

(c) Row 2 without the mask: scores $(1.4142, 2.8284, 0)$, $e^0 = 1$ added to the sum (22.032): weights **(0.1867, 0.7679,
0.0454)**, output **(1.7225, 0.2321)**. Position 2 takes 4.5% of its output from token 3, a token a language model has not
seen yet when predicting it: the information it is supposed to predict leaks in.

(d) $d_k = 512/8 = $ **64**. Parameters: four `(512, 512)` matrices, $4 \cdot 512^2 = $ **1,048,576**, whatever the number
of heads. Scores tensor: $B \cdot n_h \cdot T^2 = 8 \cdot 8 \cdot 1024^2 = 67{,}108{,}864$ entries × 4 bytes = **268,435,456 bytes =
256 MiB** per layer (and the softmax output is another tensor of the same size if it is stored for backward).

(e) Variance of the sum of 64 independent unit-variance products is 64: standard deviation **8**. Scaled by $1/8$: **1**.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) All nine scaled scores | 2 |
| (b) Masked weights renormalized over visible keys, all three outputs | 4 |
| (c) Unmasked row 2 and a correct sentence on the leak | 2 |
| (d) $d_k$, $4d^2$ independent of $n_h$, the bytes computed from $B n_h T^2$ | 3 |
| (e) Standard deviation 8, then 1 | 1 |

**Likely mistakes:**

- Masking after the softmax: row 2 weights (0.1867, 0.7679, 0) that sum to 0.954.
- Masking the lower triangle instead of the upper (row 1 sees all three keys, row 3 sees only itself).
- Forgetting the $\sqrt{2}$, or dividing by $d_k = 2$.
- (d) Thinking more heads means more parameters, or giving the scores size as $B \cdot T^2$ without the head axis.
- (e) Giving the variance (64) as the standard deviation.

## Exercise 2 (code)

**Solution:** [`f1_1_self_attention_ex2.py`](f1_1_self_attention_ex2.py). The combined mask is a boolean "allowed"
array: `tril(ones(T, T))[None, None] & pad[:, None, None, :]`, shape `(B, 1, T, T)`, broadcast over heads. The key
padding mask goes on the **last** axis (keys); masking queries instead would not stop real tokens attending to
padding. `F.scaled_dot_product_attention` takes a boolean `attn_mask` in which `True` means *allowed*, the opposite of
`nn.MultiheadAttention`'s convention (VERIFY (as of 2026-12) in the docs).

```text
== (a) padding + causal mask ==
padding mask (True = real):
[[1 1 1 1 1]
 [1 1 1 0 0]]
matches F.scaled_dot_product_attention(attn_mask=causal & padding): OK
change the padding vectors of sequence 2: max change at real positions 0.0e+00
no fully masked row: every query i sees key 0, which is real whenever padding is on the right

== (b) timing against T ==
~ T    64:    12.82 ms
~ T   128:     3.90 ms
~ T   256:    15.74 ms
~ T   512:    50.08 ms
~ T  1024:   179.43 ms
~ T  2048:   608.91 ms
~ slope of log(time) vs log(T): all points 1.32, T >= 512 1.80
scores tensor at T = 2048, h = 4, fp64: 128 MiB per sequence
```

(Timings vary by machine; the slope is what matters.) Why no row is fully masked: with right padding, key 0 is always
a real token and every query $i \ge 0$ is allowed to see key 0 by the causal mask. Padding *queries* still produce
outputs (they attend to the real tokens before them); those outputs are garbage that the loss must ignore (a target of
`-100`, E1.1). With *left* padding, the first query of a short sequence would see only padding: a fully masked row and a
`nan`.

Timing: the score and weighting steps cost about $T^2 d$ multiply-adds, the projections $4Td^2$. With $d = 256$, the
quadratic part dominates only once $T^2 d > 4Td^2$, i.e. $T > 4d = 1024$; below that
the linear projections are a large share, so the slope is between 1 and 2 (1.80 measured for $T \ge 512$). The $T = 64$
point is slower than $T = 128$ because it ran first (NumPy and BLAS warm-up): time the first call separately, or
discard it.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| Mask built from lengths, broadcast to `(B, 1, T, T)` on the key axis, combined with causal by AND | 3 |
| Matches SDPA with the right boolean convention; tolerance 1e-6 in float64 | 2 |
| Padding-invariance test at real positions (exactly 0) | 2 |
| Correct explanation of why right padding never gives a fully masked row (and what left padding would do) | 2 |
| Timing loop with warm-up handled or explained; log-log slope reported | 2 |
| Explains a slope below 2 (linear projection term, overhead at small $T$) | 1 |

**Likely mistakes:**

- Masking the query axis (`pad[:, None, :, None]`) instead of the key axis.
- Using `True = blocked` with SDPA (the outputs then attend *only* to padding and the future).
- Expecting exactly 2.0 and calling a slope of 1.8 "wrong" instead of explaining it.

## Exercise 3 (think)

**Strong answer:** "A loss of 0.04 on a corpus where we plateaued at 3.8 is not an improvement, it is a leak, and the
repeated-character samples say the same. Most likely cause: the refactor dropped or broke the causal mask (`is_causal`
not passed, `tril`/`triu` swapped, or a boolean mask with the wrong convention, since SDPA and `nn.MultiheadAttention`
use opposite ones), so each position can read the token it is predicting. Two quick checks: (1) change the last token
of an input window and see whether the logits at earlier positions change; with a correct mask they change by exactly
0. (2) Compute the loss at the last position only, where there is no future to copy: if it is far worse than the
average, the model is copying. The validation set did not catch it because validation windows contain their future
tokens too, so the same cheat works there; any metric computed with teacher forcing on full windows is fooled.
Generation-time behaviour (samples, or a last-position or free-running metric) is the honest check. For CI: a unit test
that perturbs future tokens and asserts earlier outputs are unchanged, plus a smoke test that trains 200 steps on a small
corpus and fails if the training loss drops below a sanity floor (for example below the known 1-layer model's loss)
while the last-position loss does not."

**Weak answer:** "Great result, but maybe it is overfitting; check the validation loss and add dropout."

**Why the weak one fails:** validation loss is also near 0, so "overfitting" is the wrong diagnosis; it never mentions
the mask, the copying mechanism, or a test that would catch the bug.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Identifies the missing or broken causal mask as the cause, with the mechanism (copying the target) | 3 |
| Two concrete checks (future-perturbation test, last-position loss, or samples) | 3 |
| Explains why validation with teacher forcing is fooled | 2 |
| A CI test that would fail on this bug | 2 |

## Scoring

Total 34 pts. Pass ≥ 70% (24 pts). Topic ids to revisit for each lost criterion: masks, scaling and shapes (F1.1);
softmax (C1.4); variance of sums (A5.1); padding masks and ignored targets (E1.1); teacher forcing (E2.3); loss curves
and smoke tests (C4.3).
