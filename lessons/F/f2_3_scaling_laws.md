# F2.3 Scaling laws: loss versus parameters, data and compute; the compute-optimal trade-off

**Depth** · Part F, week F2 (course week 22) · ~1.5 h (with the Chinchilla reading guide) · Lab:
[`labs/F/f2_3_scaling_laws.py`](../../labs/F/f2_3_scaling_laws.py)

## Why it matters

Training runs are too expensive to tune by trial and error at full size. Scaling laws are the tool labs use instead:
train a series of small models, fit how loss falls with model size, data and compute, and extrapolate to choose the
size and token count of the big run. The same reasoning answers everyday questions: should we train a bigger model or
train longer, is a 7B model trained on 2T tokens over- or under-trained, and why do recent small models train on far
more tokens than "compute-optimal" suggests. You will meet "Chinchilla-optimal" and "tokens per parameter" in papers,
model cards and interviews (the paper's reading guide is [`papers/2022_chinchilla.md`](../../papers/2022_chinchilla.md)).

## Prerequisite check

- Can you read a log-log plot, and say why a power law $y = a x^{-k}$ is a straight line on one? It is explained
  below if not; the logarithm rules are in [A6.4](../A/a6_4_entropy_cross_entropy_kl.md).
- Can you derive the training compute $C \approx 6ND$? If not, revisit [F2.2](f2_2_pretraining.md).
- Can you set a derivative to zero to find a minimum? If not, revisit the calculus lessons in Part A (the derivative
  rules are restated below).
- Do you know what a learning-rate schedule does to the end of a run? If not, revisit
  [C3.2](../C/c3_2_lr_schedules.md).

## Intuition

**Three resources, one loss.** For a fixed architecture family and data, final loss depends mostly on three numbers:
parameters $N$, training tokens $D$, and compute $C \approx 6ND$. Other choices (depth against width, number of heads)
matter much less within a wide range (Kaplan et al., 2020).

**Power laws with a floor.** Doubling $N$ lowers the loss by a roughly constant *fraction* of what is left, not by a
constant amount. Two things stop it from reaching zero. Text has irreducible uncertainty: even a perfect model cannot
predict a coin flip in a story. And the other resource runs out: a huge model trained on few tokens is limited by $D$.
Chinchilla's form writes those pieces as a sum:

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}.$$

$E$ is the floor (the entropy of the text). $A/N^\alpha$ is what a model of size $N$ cannot represent even with
unlimited data. $B/D^\beta$ is what $D$ tokens cannot teach even a huge model.

**The compute-optimal trade-off.** With a fixed budget $C$, a bigger model means fewer tokens ($D = C/6N$). Too small,
and the model cannot hold what the data offers. Too big, and it sees too little data. Plot final loss against $N$ for
one fixed $C$ and you get a U: an **isoFLOP curve**, and its bottom is the compute-optimal size. Kaplan et al. (2020)
concluded that $N$ should grow much faster than $D$ as compute grows ($N_{\text{opt}} \propto C^{0.73}$). Hoffmann et
al. (2022) found that part of that came from a learning-rate schedule not matched to each run's length. With matched
schedules, all three of their methods gave $N$ and $D$ growing about equally ($\approx C^{0.5}$ each). Their 70B
**Chinchilla**, trained on 1.4T tokens (20 tokens per parameter), beat the 280B Gopher trained on 300B tokens with
about the same compute.

**Why today's models ignore "compute-optimal".** Chinchilla optimizes *training* compute. A model is trained once
and then served billions of times, and serving cost grows with $N$. If you will serve a lot, a smaller model trained
on many more tokens than 20 per parameter costs more to train but less to serve. Its loss is a little worse than the
compute-optimal model at that budget, and still better than a model of the same small size trained to the optimum.
Many recent open models are trained far past 20 tokens per parameter for this reason (VERIFY (as of 2026-12) the
reported token counts of current open models).

> **Bridge:** this is capacity planning from a load test. You do not provision production by guessing; you load-test
> at 1×, 2×, 4× and 8× and fit how latency grows, then extrapolate. **Where it breaks:** a load test extrapolates a
> few times beyond what you measured. Scaling laws are fitted on runs that cost 1/1,000 of the target and extrapolated
> by orders of magnitude, so a small error in an exponent becomes a large error in the prediction. A tiny lab study
> like this one also sits in a regime the published laws do not describe.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $N$ | non-embedding parameters (Kaplan's and Chinchilla's convention) | scalar |
| $D$ | training tokens | scalar |
| $C$ | training compute in FLOPs, $C \approx 6ND$ | scalar |
| $L$ | validation loss in nats per token | scalar |
| $E, A, B, \alpha, \beta$ | the fitted constants of $L(N, D)$ | scalars, $\alpha, \beta > 0$ |
| $a, b$ | exponents in $N_{\text{opt}} \propto C^a$, $D_{\text{opt}} \propto C^b$ | scalars |

**Why a power law is a straight line on log-log axes.** If $L = cN^{-k}$, take logs: $\log L = \log c - k\log N$. In
$(\log N, \log L)$ coordinates that is a line with slope $-k$. With a floor, $L - E = cN^{-k}$ is the straight line, so
a curve that bends towards a horizontal line on log-log axes is a sign of a floor.

**Kaplan's forms** (no floor): $L(N) = (N_c/N)^{\alpha_N}$ with $\alpha_N \approx 0.076$ and $N_c \approx 8.8\times10^{13}$
non-embedding parameters, for models trained to convergence on enough data (Kaplan et al., 2020, eq. 1.1). An
exponent of 0.076 means doubling $N$ multiplies the loss by $2^{-0.076} = 0.949$: about 5% lower.

**Chinchilla's parametric fit** (Hoffmann et al., 2022, eq. 10): $E = 1.69$, $A = 406.4$, $B = 410.7$, $\alpha = 0.34$,
$\beta = 0.28$ (losses in nats per token on their data and tokenizer). The two exponents cannot be compared with
Kaplan's directly, because the forms differ: one has a floor and one does not.

**Deriving the compute-optimal split.** Fix $C$, substitute $D = C/(6N)$, and minimize over $N$:

$$f(N) = \frac{A}{N^\alpha} + B\left(\frac{C}{6N}\right)^{-\beta} = A N^{-\alpha} + B\left(\tfrac{C}{6}\right)^{-\beta} N^{\beta}.$$

The derivative uses only the power rule $\frac{d}{dN}N^k = kN^{k-1}$:

$$f'(N) = -\alpha A N^{-\alpha - 1} + \beta B\left(\tfrac{C}{6}\right)^{-\beta} N^{\beta - 1}.$$

Set it to zero and move one term across:

$$\alpha A N^{-\alpha - 1} = \beta B\left(\tfrac{C}{6}\right)^{-\beta} N^{\beta - 1}.$$

Multiply both sides by $N^{\alpha + 1}$ and by $(C/6)^{\beta}$, then divide by $\beta B$:

$$N^{\alpha + \beta} = \frac{\alpha A}{\beta B}\left(\frac{C}{6}\right)^{\beta}
\quad\Rightarrow\quad
N_{\text{opt}} = G\left(\frac{C}{6}\right)^{\frac{\beta}{\alpha+\beta}},\qquad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha+\beta}},$$

and $D_{\text{opt}} = C/(6N_{\text{opt}}) = G^{-1}(C/6)^{\alpha/(\alpha+\beta)}$. So $a = \beta/(\alpha+\beta)$ and
$b = \alpha/(\alpha+\beta)$, with $a + b = 1$. Equal exponents ($\alpha = \beta$) give $a = b = 0.5$: double the
compute, and both $N$ and $D$ grow by $\sqrt{2}$.

**The three Chinchilla approaches** (their Table 2):

| Approach | $a$ | $b$ |
|---|---|---|
| 1. Minimum over training curves (fix sizes, vary tokens) | 0.50 | 0.50 |
| 2. IsoFLOP profiles (fix compute, vary size) | 0.49 | 0.51 |
| 3. Parametric fit of $L(N, D)$ | 0.46 | 0.54 |
| Kaplan et al. (2020) | 0.73 | 0.27 |

"About 20 tokens per parameter" is Approach 1's projection (their Table 3: 1B parameters with 20.2B tokens, 10B with
205.1B). Approach 3 projects more tokens per parameter at large budgets (their Table A3: 67B with 4.1T tokens). The
rule of thumb is a rounded summary, not a constant of nature.

**Fitting in practice.** `scipy.optimize.curve_fit` minimizes the squared error of $L(N) = E + A N^{-\alpha}$ over the
measured points. Three parameters from a handful of points over one or two decades of $N$ is a fragile fit: the floor
$E$ and the exponent $\alpha$ trade off against each other, which the standard errors show. Hoffmann et al. fitted
the log of the loss with a Huber loss over 400+ runs and a grid of starting points, for that reason.

## Worked example by hand

**Gopher against Chinchilla** with the Chinchilla fit:

- *Gopher*, $N = 2.8\times10^{11}$, $D = 3\times10^{11}$: $\ln N = 26.36$, $0.34 \times 26.36 = 8.96$,
  $e^{8.96} = 7{,}800$, so $A/N^\alpha = 406.4/7{,}800 = 0.0521$. And $\ln D = 26.43$, $0.28 \times 26.43 = 7.40$,
  $e^{7.40} = 1{,}636$, so $B/D^\beta = 0.2511$. $L = 1.69 + 0.0521 + 0.2511 = 1.993$.
- *Chinchilla*, $N = 7\times10^{10}$, $D = 1.4\times10^{12}$: $A/N^\alpha = 0.0835$ and $B/D^\beta = 0.1632$, so
  $L = 1.937$.

Chinchilla is predicted lower by 0.057 nats per token. Its parameter term is larger, but its data term is much smaller.
The compute is similar: $6ND = 5.04\times10^{23}$ for Gopher, $5.88\times10^{23}$ for Chinchilla.

**The optimal split at Chinchilla's budget**, $C = 5.88\times10^{23}$:

- $\alpha A/(\beta B) = 138.18/115.0 = 1.2017$, and $1/(\alpha + \beta) = 1.613$, so $G = 1.2017^{1.613} = 1.345$.
- The exponent is $\beta/(\alpha+\beta) = 0.452$, and $C/6 = 9.8\times10^{22}$.
- $N_{\text{opt}} = 1.345 \times (9.8\times10^{22})^{0.452} = 3.25\times10^{10}$, and $D_{\text{opt}} = 3.0\times10^{12}$:
  93 tokens per parameter.

The paper's own Approach 3 gives a similar picture (more tokens per parameter than Approach 1). Its exact numbers
differ a little from these, because the published constants are rounded to two decimals.

```text
== worked example by hand: the Chinchilla fit ==
Gopher    : N 3e+11, D 3.0e+11: 6 N D = 5.04e+23 FLOPs; A/N^a = 0.0521, B/D^b = 0.2511, predicted loss 1.9933
Chinchilla: N 7e+10, D 1.4e+12: 6 N D = 5.88e+23 FLOPs; A/N^a = 0.0835, B/D^b = 0.1632, predicted loss 1.9366
compute-optimal at C = 5.88e+23: N_opt = G (C/6)^(b/(a+b)) with G = (aA / bB)^(1/(a+b)) = 1.3447: N_opt = 3.249e+10, D_opt = C / (6 N_opt) = 3.016e+12, 92.8 tokens per parameter
exponent b/(a+b) = 0.452 (N_opt grows as C to this power), a/(a+b) = 0.548 (D_opt)
numerical check: the grid minimum is at N = 3.249e+10
```

## Key plot

![Left: validation loss against training tokens for seven character-level GPTs from 3,312 to 335,712 non-embedding parameters; bigger models are lower at the same token count, and all curves are still falling. Middle: loss at 1.64M tokens against N on log-log axes, close to a straight line with slope -0.038. Right: three isoFLOP curves; at 1e11 FLOPs the loss has a minimum near 7,000 parameters, at 3e10 and 3e11 the lowest point is the smallest model tried](img/f2_3_scaling.png)

Left: at any fixed number of tokens, a bigger model has lower loss, and every curve is still falling: these runs are
far from converged. Middle: at a fixed $D$, loss against $N$ is close to a straight line on log-log axes. Right: one
budget shows the U, with its minimum inside the range; the others have their best point at the edge.

## From scratch in PyTorch

The lab trains seven character-level GPTs (F1.4's model with $V = 65$, block 64), from 3,312 to 335,712 non-embedding
parameters. Character tokens keep the embedding table small, so $N$ is mostly the blocks:

```text
== the model family ==
1 layers, d  16: non-embedding N     3,312 (12 L d^2 =     3,072); embeddings  2,064
1 layers, d  24: non-embedding N     7,272 (12 L d^2 =     6,912); embeddings  3,096
1 layers, d  32: non-embedding N    12,768 (12 L d^2 =    12,288); embeddings  4,128
2 layers, d  32: non-embedding N    25,472 (12 L d^2 =    24,576); embeddings  4,128
2 layers, d  48: non-embedding N    56,640 (12 L d^2 =    55,296); embeddings  6,192
2 layers, d  64: non-embedding N   100,096 (12 L d^2 =    98,304); embeddings  8,256
3 layers, d  96: non-embedding N   335,712 (12 L d^2 =   331,776); embeddings 12,384
```

**One run per size, many token counts.** Training a separate model for every $(N, D)$ pair would blow the 5-minute
budget. Instead, each size is trained once with a *constant* learning rate after warmup, and validation loss is
recorded at checkpoints. Each checkpoint is a "trained for $D$ tokens" point. This is a toy version of Chinchilla's
Approach 1. The cost: with a constant rate, a checkpoint is a little worse than a run whose schedule decayed to that
exact length, which is the very effect Hoffmann et al. corrected in Kaplan's study.

```text
== training 7 sizes once each (2,048 tokens per step, constant LR 0.01 after warmup) ==
N     3,312 (1 layers, d 16): 102k: 3.139, 204k: 2.735, 409k: 2.551, 614k: 2.499, 819k: 2.418, 1228k: 2.280, 1638k: 2.233, 2457k: 2.224, 3276k: 2.209, 4915k: 2.195, 6553k: 2.196
N     7,272 (1 layers, d 24): 102k: 3.164, 204k: 2.712, 409k: 2.505, 614k: 2.387, 819k: 2.275, 1228k: 2.170, 1638k: 2.145, 2457k: 2.099, 3276k: 2.106, 4915k: 2.053, 6553k: 2.052
N    12,768 (1 layers, d 32): 102k: 3.185, 204k: 2.881, 409k: 2.593, 614k: 2.515, 819k: 2.428, 1228k: 2.182, 1638k: 2.107, 2457k: 2.041, 3276k: 2.034, 4915k: 1.972
N    25,472 (2 layers, d 32): 102k: 2.767, 204k: 2.559, 409k: 2.419, 614k: 2.283, 819k: 2.201, 1228k: 2.142, 1638k: 2.102, 2457k: 2.048, 3276k: 2.011
N    56,640 (2 layers, d 48): 102k: 2.657, 204k: 2.525, 409k: 2.370, 614k: 2.238, 819k: 2.128, 1228k: 2.023, 1638k: 2.002, 2457k: 1.919
N   100,096 (2 layers, d 64): 102k: 2.605, 204k: 2.506, 409k: 2.308, 614k: 2.178, 819k: 2.085, 1228k: 1.991, 1638k: 1.967, 2457k: 1.856
N   335,712 (3 layers, d 96): 102k: 2.606, 204k: 2.492, 409k: 2.223, 614k: 2.082, 819k: 1.990, 1228k: 1.859, 1638k: 1.861
(the training text is 1,003,854 characters: past that, a run repeats data, so 'D' is no longer all fresh tokens)
```

Two things to see. The smallest model flattens at about 2.20 after 3M tokens: it has reached its capacity, the
$A/N^\alpha$ term. The larger models are still falling steeply. And past 1M tokens every run repeats the training
text, so "D" here mixes fresh and repeated tokens. Published scaling laws assume fresh data.

## With SciPy

**The size sweep** reads every model at the same $D$ (1.64M tokens) and fits $L(N) = E + A/N^\alpha$ with
`curve_fit`:

```text
== size sweep: every model at D = 1,638,400 tokens; fit L(N) = E + A / N^alpha ==
N     3,312: validation loss 2.2328 nats/char
N     7,272: validation loss 2.1453 nats/char
N    12,768: validation loss 2.1065 nats/char
N    25,472: validation loss 2.1017 nats/char
N    56,640: validation loss 2.0023 nats/char
N   100,096: validation loss 1.9672 nats/char
N   335,712: validation loss 1.8611 nats/char
fit: L(N) = 0.000 + 3.02 / N^0.037   (standard errors: E 5.933, A 5.37, alpha 0.109)
residuals: +0.0038, -0.0189, -0.0125, +0.0369, -0.0015, +0.0056, -0.0134
a straight line through log L against log N (no E) has slope -0.038: the form Kaplan et al. used, L = (N_c / N)^alpha_N with alpha_N = 0.076
```

The three-parameter fit failed in an instructive way:

- $E$ went to its lower bound of 0, with a standard error of 5.9, larger than every loss measured. Over two decades of
  $N$ the points are nearly a straight line on log-log axes, with no visible bend towards a floor, so the data cannot
  separate a floor from a shallower exponent. The fit is not wrong; it is *unidentified*.
- What the data does support is the floorless form: a slope of $-0.038$, half of Kaplan's 0.076.

The exponent differs for reasons you can name:

- the models are tiny (Kaplan's ranged from 768 to 1.5 billion non-embedding parameters);
- the runs are far from converged (left panel), while Kaplan's $\alpha_N$ is for models trained to convergence;
- the units are characters on one 1 MB corpus, not BPE tokens on web text;
- the data repeats;
- one seed: the 25,472-parameter model sits above the line (+0.037) for no reason other than run-to-run noise.

**IsoFLOP curves** come from the same runs: for each budget $C$ and each size $N$, interpolate the learning curve at
$D = C/(6N)$, in $\log D$:

```text
== isoFLOP curves: fixed compute C = 6 N D, size against tokens ==
C 3e+10: N 3,312 (456 tok/param): 2.246, N 7,272 (95 tok/param): 2.343, N 12,768 (31 tok/param): 2.612, N 25,472 (8 tok/param): 2.572
   lowest loss at the smallest size tried (N 3,312): no minimum inside the range, so no N_opt from this budget
C 1e+11: N 3,312 (1519 tok/param): 2.195, N 7,272 (315 tok/param): 2.107, N 12,768 (102 tok/param): 2.166, N 25,472 (26 tok/param): 2.265, N 56,640 (5 tok/param): 2.444, N 100,096 (2 tok/param): 2.536
   parabola minimum: N_opt ~ 6,947, D_opt ~ 2,399,257 (345 tokens per parameter)
C 3e+11: N 12,768 (307 tok/param): 2.007, N 25,472 (77 tok/param): 2.078, N 56,640 (16 tok/param): 2.109, N 100,096 (5 tok/param): 2.244, N 335,712 (0 tok/param): 2.544
   lowest loss at the smallest size tried (N 12,768): no minimum inside the range, so no N_opt from this budget
```

At $10^{11}$ FLOPs the U is there: 3,312 parameters are too few (2.195), 7,272 are best (2.107), and every larger model
is worse because it got too few tokens. A parabola in $\log N$ through the minimum and its two neighbours puts the
optimum at about 6,900 parameters and **345 tokens per parameter**, not 20. At the other two budgets the minimum lies
outside the sizes this run could afford. The lab refuses to extrapolate a parabola beyond the data and says so.

Why 345 and not 20? At this scale a step's cost is dominated by overhead rather than FLOPs, models need thousands of
steps just to get past the early plateau (the 2.4–2.5 nats region of every learning curve, where the model behaves
like a bigram), and repeated data is cheap to fit. A tiny model trained for many steps wins. The *shape* of the
result (a U at fixed compute) carries over to real scale. The *numbers* do not. This is the general caution about
scaling studies: they are only as good as the regime they were measured in.

## In practice

- **When to use it:**
  - Before a large run: train 5–10 models over at least two decades of compute, fit, and choose $N$ and $D$ for the
    target budget.
  - When reading model cards: compare tokens per parameter with about 20 (compute-optimal for training) and expect
    much higher for models meant to be served cheaply.
  - When choosing between a bigger model and more data for fine-tuning: J1.4.
- **Failure modes:**
  - *Unmatched learning-rate schedules:* every run's cosine must end at that run's own length. Otherwise short runs
    look worse than they are, which biases the optimum towards big models (Hoffmann et al.'s correction of Kaplan).
  - *Too narrow a range:* fewer than two decades of $N$ or $C$ cannot separate the floor from the exponent, as the
    lab's $E = 0 \pm 5.9$ showed.
  - *Extrapolating across regimes:* small, overhead-bound or multi-epoch runs follow different curves.
  - *Counting embedding parameters in $N$:* in small models they dominate and bend the curve. Kaplan and Chinchilla
    exclude them.
  - *Repeated data counted as fresh:* past about 4 epochs, repeated tokens are worth much less than new ones
    (Muennighoff et al., 2023, VERIFY).
- **Defaults that work:**
  - Fit $\log L$ against $\log N$ first and look for curvature before adding a floor.
  - Report the exponents with uncertainties (bootstrap the runs, A6.2).
  - Treat "20 tokens per parameter" as the compute-optimal rule of thumb for training only.

## Exercises

Save your work to `my-work/F/f2_3_scaling_laws.md` (and `.py`) and ask for a review.

1. **By hand:** (a) Kaplan's $L(N) = (N_c/N)^{0.076}$: by what factor does the loss fall when $N$ grows 10×? How many
   times larger must $N$ be to halve the loss? (b) With the Chinchilla fit, compute the predicted loss of a 7B model
   trained on 140B tokens (20 per parameter) and on 2T tokens. How much of the gain comes from the data term? (c)
   Suppose $\alpha = 0.3$ and $\beta = 0.3$. Using the derivation, what are $a$ and $b$, and by how much do $N_{\text{opt}}$
   and $D_{\text{opt}}$ grow when $C$ grows 100×? (d) A team has $10^{22}$ FLOPs. Using $C = 6ND$ and 20 tokens per
   parameter, what $N$ and $D$ do they choose?
2. **Code:** (a) Bootstrap the size-sweep fit: resample the 7 (N, L) points with replacement 1,000 times, refit the
   straight line $\log L = c - k\log N$, and report a 90% interval for $k$. Then refit the three-parameter form on each
   resample and report the fraction of resamples where $E$ ends at its bound. (b) Run the lab with the learning-rate
   schedule matched to each checkpoint: train each size separately for 3 token counts with cosine decay ending at that
   count (choose sizes and counts that fit in about 10 minutes). Compare those losses with the constant-rate
   checkpoints at the same $D$, and say whether the gap changes with $D$.
3. **Think:** Your company will serve a model to 50 million requests a day for two years. Two options have the same
   training budget: model P (compute-optimal, 13B parameters, 260B tokens) and model Q (7B parameters, about 480B
   tokens). Using $6ND$ for training and $2N$ FLOPs per generated token for serving, explain how you would choose, what
   extra numbers you would need (average tokens per request, quality gap, hardware cost), and why "Chinchilla-optimal"
   alone does not answer the question.

## Takeaways

1. Loss falls as a power law in $N$, $D$ and $C$ towards a floor: $L = E + A/N^\alpha + B/D^\beta$. A straight line on
   log-log axes is a power law; bending towards a horizontal line is the floor.
2. Minimizing $L$ at fixed $C = 6ND$ gives $N_{\text{opt}} \propto C^{\beta/(\alpha+\beta)}$ and
   $D_{\text{opt}} \propto C^{\alpha/(\alpha+\beta)}$. Chinchilla's three methods found both exponents near 0.5,
   against Kaplan's 0.73 and 0.27.
3. Chinchilla (70B, 1.4T tokens, 20 per parameter) beat Gopher (280B, 300B tokens) at similar compute; "20 tokens per
   parameter" is a rounded Approach 1 result, not a law.
4. Models meant for heavy serving are trained far past compute-optimal, because inference cost scales with $N$.
5. The toy study showed the shape (a power-law slope of $-0.038$; one U-shaped isoFLOP curve) and the limits: an
   unidentified floor, 345 tokens per parameter in an overhead-bound, multi-epoch regime. Scaling numbers do not
   transfer across regimes.

**What builds on this:** [J1.4](../J/j1_4_prompt_rag_finetune.md) (bigger model or more data, fine-tune economics);
[I4.3](../I/i4_3_cost_latency.md) (serving cost per token, which motivates small, over-trained models);
[F2.5](f2_5_efficient_attention.md) (where the compute goes at long context); the Chinchilla reading guide in
[`papers/2022_chinchilla.md`](../../papers/2022_chinchilla.md).

**References:** J. Kaplan et al., "Scaling Laws for Neural Language Models", 2020, arXiv:2001.08361 (eq. 1.1–1.3;
VERIFY link). J. Hoffmann et al., "Training Compute-Optimal Large Language Models", 2022, arXiv:2203.15556 (Tables 2, 3
and A3, eq. 10; VERIFY link). N. Muennighoff et al., "Scaling Data-Constrained Language Models", NeurIPS 2023,
arXiv:2305.16264 (repeated data; VERIFY link).
