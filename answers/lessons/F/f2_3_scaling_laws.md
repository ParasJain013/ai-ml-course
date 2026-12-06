# Answer key: F2.3 Scaling laws: Kaplan, Chinchilla, compute-optimal training

Lesson: [`lessons/F/f2_3_scaling_laws.md`](../../../lessons/F/f2_3_scaling_laws.md)

## Exercise 1 (by hand)

**Solution.** (Numbers checked in code.)

(a) $L(10N)/L(N) = 10^{-0.076} = $ **0.839**: the loss falls by about 16% for every 10× in parameters. To halve the
loss, solve $k^{-0.076} = 0.5$: $k = 2^{1/0.076} = $ **about 9,100×** larger. Halving the loss through model size
alone is out of reach, which is why the curve is described in decades of compute.

(b) $E = 1.69$, $A/N^\alpha = 406.4/(7\times10^9)^{0.34} = 0.1827$ for both runs.

- $D = 140$B: $B/D^\beta = 410.7/(1.4\times10^{11})^{0.28} = 0.3109$, so $L = $ **2.1835**.
- $D = 2$T: $B/D^\beta = 0.1477$, so $L = $ **2.0203**.

The gain is 0.163, and **all of it comes from the data term** (the model term does not depend on $D$). The predicted
loss is still 0.33 above $E$, and the model term (0.18) is now larger than the data term: more data keeps helping,
but less each time.

(c) $a = \beta/(\alpha + \beta) = 0.3/0.6 = $ **0.5**, $b = \alpha/(\alpha+\beta) = $ **0.5**. With 100× more compute,
$N_{\text{opt}}$ and $D_{\text{opt}}$ each grow by $100^{0.5} = $ **10×**. Equal exponents mean "scale both equally",
which is what Chinchilla found ($a \approx b \approx 0.5$).

(d) $C = 6ND$ with $D = 20N$: $C = 120N^2$, so $N = \sqrt{10^{22}/120} = $ **9.1 billion** parameters and
$D = 20N = $ **183 billion** tokens.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) The factor per 10×, and the ~9,100× to halve | 3 |
| (b) Both losses with the terms shown; the gain attributed to the data term | 3 |
| (c) Both exponents and the 10× growth | 3 |
| (d) N and D from $C = 120N^2$ | 3 |

**Likely mistakes:**

- (a) Reading 0.076 as "the loss falls 7.6% per 10×" (that confuses the exponent with the ratio).
- (b) Forgetting $E$, or computing $D^{\beta}$ with $D$ in billions.
- (c) Swapping $a$ and $b$: $N_{\text{opt}}$'s exponent has $\beta$ on top, because a fast-falling data term
  (large $\beta$) favours putting compute into the model.
- (d) Solving $C = 6N \cdot 20$ (forgetting that $D$ grows with $N$).

## Exercise 2 (code)

**Solution:** [`f2_3_scaling_laws_ex2.py`](f2_3_scaling_laws_ex2.py). Real output:

```text
== (a) bootstrap of the size-sweep fit, 1,000 resamples ==
straight-line slope k on all 7 points: 0.0377
bootstrap k: median 0.0376, 90% interval [0.0331, 0.0403]
resamples with all 7 points distinct: 0.6%; median distinct points 5
three-parameter fit: E at a bound (0 or 5) in 771 of 1000 resamples (77%); 0 did not converge

== (b) constant-LR checkpoints against cosine runs matched to each D ==
1 layer(s), d 24:
  D   819,200: constant-LR checkpoint 2.2747, cosine ending here 2.3870, gap -0.1124
  D 1,638,400: constant-LR checkpoint 2.1453, cosine ending here 2.1098, gap +0.0354
  D 3,276,800: constant-LR checkpoint 2.1062, cosine ending here 2.0054, gap +0.1007
2 layer(s), d 48:
  D   819,200: constant-LR checkpoint 2.1282, cosine ending here 2.1203, gap +0.0079
  D 1,638,400: constant-LR checkpoint 2.0023, cosine ending here 1.9084, gap +0.0939
  D 3,276,800: constant-LR checkpoint 1.8670, cosine ending here 1.7392, gap +0.1278
```

(a) The **slope** is well determined: 0.033–0.040 (90%). The **three-parameter fit** is not: $E$ ends at a bound in
77% of resamples. Seven points spanning two decades of $N$, with a loss curve that is nearly straight in log-log,
cannot separate "an irreducible floor plus a steeper power law" from "no floor and a shallow one". This is the
quantitative version of the lab's warning (standard error of $E$ 5.9). A strong answer adds that bootstrapping 7
points is itself crude: a typical resample has only 5 distinct points, so the interval is rough. It concludes that
the data supports the slope, not $E$ and $\alpha$ separately. More sizes over a wider range, or a fixed $E$ from a
separate estimate, would be needed.

(b) Ending the cosine at the token count is **better** than reading a constant-rate checkpoint at the same $D$, and
the gap **grows with $D$**: from about 0 to 0.10–0.13 nats per character. The exception is the smallest model at the
smallest $D$ (−0.11), where a cosine that ends after 400 steps cuts the learning rate before the tiny model has
learned much. What this means for the scaling study: constant-rate checkpoints understate how much more data helps,
and they understate it more at large $D$. The isoFLOP curves are therefore biased toward "more parameters, fewer
tokens", which is the bias Hoffmann et al. identified in earlier work. Their footnote recommends a cosine cycle
matched to each run's token count. A strong answer states that the lab's toy optimum (345 tokens per parameter)
would move with matched schedules, and names one seed and two sizes as the limits of this check.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| Bootstrap with replacement, slope refit, 90% interval | 3 |
| Three-parameter refits; fraction at the bound; interpretation (E unidentifiable) | 3 |
| Cosine runs that end at each D, same data order and seed as the constant run | 3 |
| Gap reported per size and D, with the trend | 2 |
| Consequence for the isoFLOP optimum and the link to Chinchilla's schedule argument | 3 |

**Likely mistakes:**

- Resampling the *residuals* of one fit and then reading the slope's interval as if the points were independent
  draws: fine as a method, but say which bootstrap it is.
- Reusing one cosine run and reading its intermediate checkpoints. That is exactly the mismatch the exercise tests.
- A different seed or batch order between the constant and cosine runs, so the gap includes seed noise.
- Concluding "cosine is always better" from the small-$D$ case without noticing the reversal for the tiniest model.

## Exercise 3 (think)

**Strong answer:** "Both options cost the same to train: $6ND$ is $2.03\times10^{22}$ for P and $2.02\times10^{22}$ for
Q. Serving is the larger cost. 50 million requests a day for 730 days is $3.65\times10^{10}$ requests. If each
generates about 500 tokens (my assumption, to be measured), that is $1.8\times10^{13}$ tokens. At $2N$ FLOPs per
token, P needs $4.7\times10^{23}$ FLOPs and Q $2.6\times10^{23}$, which is **12–23× the training compute**. Prompt
tokens add more, also in proportion to $N$. Q saves about $2.2\times10^{23}$ FLOPs over two years, roughly 10
training runs' worth. Q also needs about half the memory per replica, so it fits more requests per GPU and on cheaper
GPUs.

The question is the quality gap. Chinchilla's own parametric fit predicts losses of 2.099 for P and 2.093 for Q. At
this budget, the fit's optimum is itself about 7B parameters on 476B tokens, so the '20 tokens per parameter' rule
and the fitted law disagree, and Q may lose nothing at all. A loss difference is not a task difference, so I would
want:

1. The quality gap on our own evaluation set (task accuracy, not loss).
2. Average prompt and output tokens per request.
3. Latency targets, since a smaller model is also faster per token.
4. Hardware cost per GPU-hour for each model size.

'Chinchilla-optimal' minimizes training loss for a fixed *training* budget. It ignores inference, so for any model
that will be served heavily it is the wrong objective. That is why recent open models are trained far past 20 tokens
per parameter."

**Weak answer:** "P is compute-optimal according to Chinchilla, so it will be the better model for the same budget;
choose P."

**Why the weak one fails:** it optimizes the wrong cost (training only), ignores the serving volume given in the
question, and treats a 20-tokens-per-parameter rule of thumb as a law, which the Chinchilla fit itself does not support
at this budget.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Training compute of both options computed and found equal | 1 |
| Serving compute estimated with a stated assumption, compared with training | 3 |
| The quality gap identified as the deciding unknown; a way to measure it | 2 |
| Lists the extra numbers needed (tokens per request, latency, hardware cost) | 2 |
| Explains why compute-optimal ignores inference | 2 |

## Scoring

Total 36 pts. Pass ≥ 70% (26 pts). Topic ids to revisit for each lost criterion: scaling laws and compute-optimal
training (F2.3); compute estimates (F2.2); serving cost (I4.3); learning-rate schedules (C3.2); bootstrap intervals
(A6.2).
