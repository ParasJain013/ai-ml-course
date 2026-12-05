# Answer key: F1.2 The transformer block: residuals, LayerNorm, MLP, positional encodings (sinusoidal, RoPE)

Lesson: [`lessons/F/f1_2_transformer_block.md`](../../../lessons/F/f1_2_transformer_block.md)

## Exercise 1 (by hand)

**Solution.** (Numbers checked in code.)

(a) $\mathbf{x} = (2, 4, 4, 6)$: $\mu = 16/4 = 4$; deviations $(-2, 0, 0, 2)$; $\sigma^2 = (4 + 0 + 0 + 4)/4 = 2$; $\sigma =
1.4142$. Normalized: **(−1.4142, 0, 0, 1.4142)**. Times $\boldsymbol{\gamma} = (1, 1, 2, 2)$: $(-1.4142, 0, 0, 2.8284)$; plus
$\boldsymbol{\beta} = (0, 0, 0, 1)$: **(−1.4142, 0, 0, 3.8284)**. After $\boldsymbol{\gamma}$ and $\boldsymbol{\beta}$ the output is
no longer mean 0, variance 1, and that is intended: the model learns the scale and shift it wants.

(b) $d = 4$, frequencies 1 and 1/100. $\operatorname{PE}(3) = (\sin 3, \cos 3, \sin 0.03, \cos 0.03) = $ **(0.1411, −0.9900,
0.0300, 0.9996)**. $\operatorname{PE}(1) = (0.8415, 0.5403, 0.0100, 1.0000)$. Dot product **0.5837**, equal to
$\cos(2) + \cos(0.02) = -0.4161 + 0.9998 = 0.5837$ because each pair contributes $\sin a\sin b + \cos a\cos b = \cos(a -
b)$ with $a - b = 2\omega_i$: the result depends on the offset 2 only.

(c) $\theta = 60°$. $\mathbf{q} = (2, 0)$ at position 2 is rotated $120°$: $(2\cos 120°, 2\sin 120°) = $ **(−1, 1.7321)**.
$\mathbf{k} = (1, 1)$ at position 1 is rotated $60°$: $(\cos 60° - \sin 60°, \sin 60° + \cos 60°) = $ **(−0.3660, 1.3660)**. Score
$0.3660 + 2.3660 = $ **2.7321**. Positions 5 and 4: $\mathbf{q}$ rotated $300°$ = **(1, −1.7321)**, $\mathbf{k}$ rotated $240°$ =
**(0.3660, −1.3660)**, score **2.7321** again. Check with the formula: $\mathbf{q}^\top\mathbf{R}((n - m)\theta)\mathbf{k}$ with $n
- m = -1$: $\mathbf{R}(-60°)\mathbf{k} = (1.3660, -0.3660)$, dot with $(2, 0)$ = 2.7321.

(d) $L = 32$, $d = 4096$, $V = 32{,}000$, untied, no position table.

- Rule of thumb $12Ld^2 + Vd$: $12 \cdot 32 \cdot 16{,}777{,}216 = 6{,}442{,}450{,}944$, plus $131{,}072{,}000$ = **≈ 6.57B**. (With
  the untied head counted, $+ Vd$ again: 6.70B.)
- Exact: blocks $32(12d^2 + 13d) = 6{,}444{,}154{,}880$; embedding and head $2Vd = 262{,}144{,}000$; final LayerNorm $2d =
  8{,}192$; total **6,706,307,072 ≈ 6.7B**.

This is the shape of the 7B models of 2023 (for example LLaMA-7B, reported as 6.7B). Those models use a gated MLP
(SwiGLU), RMSNorm and no biases, so their exact count differs slightly; the point is that $d$ and $L$ predict the size
(VERIFY (as of 2026-12) the published configuration before quoting it).

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Mean, population variance, normalized vector, then $\boldsymbol{\gamma}$ and $\boldsymbol{\beta}$ applied | 3 |
| (b) PE(3), the dot product, and the $\cos(a - b)$ reason | 3 |
| (c) Both rotations, both scores equal, and why (only the offset enters) | 3 |
| (d) Rule of thumb and exact count, untied head counted, the 7B connection | 3 |

**Likely mistakes:**

- (a) Dividing by $d - 1$ (sample variance): $\sigma^2 = 8/3$, giving ±1.2247. LayerNorm uses the population variance.
- (a) Applying $\boldsymbol{\gamma}$ before normalizing.
- (b) Working in degrees: the sinusoids use radians ($\sin 3$ means 3 radians).
- (c) Rotating clockwise, or rotating $\mathbf{q}$ by $2 \times 60°$ but $\mathbf{k}$ by $60°$ in the other direction; the
  equal scores survive the first error but not the second.
- (d) Forgetting the untied head, or adding a position table that a RoPE model does not have.

## Exercise 2 (code)

**Solution:** [`f1_2_transformer_block_ex2.py`](f1_2_transformer_block_ex2.py).

```text
== (a) RMSNorm from scratch vs torch.nn.RMSNorm ==
rms_norm matches torch.nn.RMSNorm: OK
mean of a token after RMSNorm (gamma = 1): [0.2571, 0.5562, 0.7596] (not 0: the mean is kept); root mean square: [1.0, 1.0, 1.0]

== (b) shift the positions by 100: RoPE vs sinusoidal ==
RoPE      : max |out(positions 0..9) - out(positions 100..109)| = 2.7e-15
sinusoidal: max |out(positions 0..9) - out(positions 100..109)| = 2.3e+00
```

(a) RMSNorm drops the mean subtraction and the shift $\boldsymbol{\beta}$: it only rescales each token to unit root mean
square. Cheaper (one reduction instead of two) and, empirically, about as good, which is why many recent models use it.
The test uses inputs with a nonzero mean on purpose: with zero-mean inputs LayerNorm and RMSNorm nearly agree and a
bug that subtracts the mean would pass.

(b) With RoPE, every score depends only on $i - j$, and the values carry no position at all, so shifting all positions
by 100 leaves the attention output unchanged (to $10^{-15}$). With sinusoidal encodings added to the input, the token
vectors themselves change, so everything changes. Why it matters: a model that reads a long document in chunks, or a
KV-cached generation that continues at position 5,000, sees the same relative patterns wherever the chunk sits;
behaviour learned on short windows transfers to the same local structure later in a document (it does not make
*longer* distances than trained on work; that is a separate problem, F2.5).

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| RMSNorm correct, checked against the library at 1e-6 | 2 |
| Says what it drops (mean subtraction, $\boldsymbol{\beta}$), and tests with nonzero-mean input | 2 |
| RoPE applied to q and k only, after projection, inside causal attention | 2 |
| Shift test: RoPE unchanged, sinusoidal changed, with numbers | 2 |
| Explanation of why it matters for chunked reading or cached generation, and its limit | 2 |

**Likely mistakes:**

- Applying RoPE to the values, or to the input $\mathbf{X}$ before the projections (then $\mathbf{W}_q$ and $\mathbf{W}_k$ break
  the relative property).
- Using a different `eps` from the library and loosening the tolerance instead of matching it.
- Concluding "RoPE generalizes to any length": the shift test is about *where* a window sits, not about offsets
  longer than training.

## Exercise 3 (think)

**Strong answer:** "Prediction: without warmup, a 24-layer post-LN model will diverge or stall early (loss stuck near
the unigram level or `nan`), because at initialization post-LN gradients are largest near the output and Adam's first
steps, taken with poorly estimated second moments, are too large for it; F1.2's 12-layer run stalled at 3.29 nats/char
without warmup at a learning rate where it trained with warmup. Options instead of simply deleting it: (1) convert to
pre-LN (move each LayerNorm to the sub-layer input and add a final LayerNorm), which tolerates short or no warmup and
needs retraining from scratch; (2) keep post-LN but shorten warmup gradually (4,000 → 1,000 → 500) with a lower peak
learning rate, and measure; (3) other options: a residual scaling or initialization scheme designed for deep post-LN,
or simply accept that warmup is a few percent of the run and is not where the time goes. I would watch, in the first
few hundred steps: the training loss (it should fall below the unigram entropy quickly), the global gradient norm
before clipping (spikes and a rising trend are early warnings), how often clipping fires, and per-layer gradient norms
near the output. I would also check the arithmetic: 4,000 warmup steps out of how many? If the run is 200,000 steps,
warmup is 2% of it and removing it saves almost nothing."

**Weak answer:** "Remove the warmup and use a smaller learning rate; it should be fine."

**Why the weak one fails:** no prediction grounded in why post-LN needs warmup, no alternative that addresses the cause
(pre-LN), nothing to monitor, and no check of whether warmup is actually costly.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Correct prediction with the mechanism (post-LN gradients at init, early large steps) | 3 |
| Two sensible alternatives, one being pre-LN | 3 |
| Concrete early signals to monitor (loss vs unigram, gradient norm, clipping rate) | 3 |
| Questions whether warmup is a meaningful share of training time | 1 |

## Scoring

Total 32 pts. Pass ≥ 70% (23 pts). Topic ids to revisit for each lost criterion: LayerNorm and RMSNorm (C3.4, F1.2);
positional encodings and RoPE (F1.2); parameter counting (F1.2, F2.3); warmup (C3.2); gradient monitoring (C4.3).
