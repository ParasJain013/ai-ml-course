# Answer key: G1.3 GANs: the generator/discriminator game, mode collapse, DCGAN

Lesson: [`lessons/G/g1_3_gans.md`](../../../lessons/G/g1_3_gans.md)

## Exercise 1 (by hand)

**Solution.**

(a) $\mathcal{L}_D = -[\log 0.9 + \log(1 - 0.6)] = 0.1054 + 0.9163 = $ **1.0217**. Minimax generator loss
$\log(1 - 0.6) = \log 0.4 = $ **−0.9163** (the generator minimizes it, so it wants this more negative). Non-saturating
loss $-\log 0.6 = $ **0.5108**. Gradients with respect to the logit $a$ ($D = \sigma(a)$): minimax $-D = $ **−0.6**;
non-saturating $-(1 - D) = $ **−0.4**. Both are negative, so a gradient-descent step on either *raises* the logit
(the generator moves its fake towards "real"). Here the fake already fools $D$ somewhat ($D = 0.6 > 0.5$), which is the
region where the minimax gradient is the larger of the two.

(b) $D^* = p_{\text{data}}/(p_{\text{data}} + p_g)$: points 1 and 2 give $0.25/0.75 = $ **1/3**; points 3 and 4 give
$0.25/0.25 = $ **1**. So $D^* = (1/3, 1/3, 1, 1)$: on the modes the generator covers, the generator has *too much* mass, so
a real-looking point there is more likely fake; where it puts nothing, anything seen is real.

$V(D^*, G) = \sum p_{\text{data}}\log D^* + \sum p_g \log(1 - D^*) = 0.25(2\log\tfrac13) + 0.5(2\log\tfrac23)$
$= 0.5(-1.0986) + (-0.4055) = -0.5493 - 0.4055 = $ **−0.9548**. (Points 3 and 4 contribute nothing to the second sum because
$p_g = 0$ there, and $\log 1 = 0$ in the first.)

$\mathrm{JSD} = (V + \log 4)/2 = (-0.9548 + 1.3863)/2 = $ **0.2158**. Directly: $m = (0.375, 0.375, 0.125, 0.125)$;
$D_{\mathrm{KL}}(p_{\text{data}} \,\|\, m) = 0.5\log\frac{0.25}{0.375} + 0.5\log\frac{0.25}{0.125} = -0.2027 + 0.3466 = 0.1438$;
$D_{\mathrm{KL}}(p_g \,\|\, m) = \log\frac{0.5}{0.375} = 0.2877$; $\mathrm{JSD} = \frac12(0.1438 + 0.2877) = 0.2158$. ✓ For comparison, the
3-point example in the lesson (JSD 0.3466) had no overlap on two of its three points; covering half the modes with the
right shape still costs 62% as much.

(c) $D^* = p/(p + p) = 0.5$ everywhere, so $V = \mathbb{E}_{p_{\text{data}}}[\log 0.5] + \mathbb{E}_{p_g}[\log 0.5] = 2\log 0.5 =
-\log 4 = $ **−1.3863**, and JSD $= 0$. This is the global optimum of the game: the discriminator can do no better than a coin.

(d) A linear layer from 64 to $128 \times 7 \times 7 = 6{,}272$ without bias has $64 \times 6{,}272 = $ **401,408** parameters,
$401{,}408 / 546{,}177 = $ **73.5%** of the generator. (Its BatchNorm adds another $2 \times 6{,}272 = 12{,}544$.) The two
transposed convolutions together have $131{,}072 + 1{,}025 = 132{,}097$ (plus 128 for the BatchNorm between them): most of a small DCGAN generator's parameters are in projecting the
noise to the first feature map, not in the convolutions.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) $\mathcal{L}_D$, both generator losses, both gradients with the right signs | 3 |
| (b) $D^*$ at all four points with the "too much mass here" interpretation | 2 |
| (b) $V(D^*, G)$ and JSD, cross-checked two ways | 3 |
| (c) $D^* = 0.5$, $V = -\log 4$, JSD = 0 | 2 |
| (d) 401,408 and 73.5% | 2 |

**Likely mistakes:**

- Writing the minimax gradient as $-(1 - D)$ and the non-saturating one as $-D$ (swapped). Check with the extreme: at
  $D \approx 0$ the minimax loss $\log(1 - D)$ is flat.
- Including the points where $p_g = 0$ in the fake term with $\log(1 - 1) = -\infty$: those terms are multiplied by
  $p_g = 0$ and contribute 0.
- Computing the JSD with $\log_2$ in one place and $\ln$ in another. The lesson uses natural logs throughout ($\log 2 =
  0.6931$ is the JSD's maximum).
- (d): forgetting `bias=False` (adding 6,272), or counting BatchNorm's running mean and variance as parameters (they
  are buffers, not counted by `parameters()`).

## Exercise 2 (code)

**Solution.** [`g1_3_gans_ex2.py`](g1_3_gans_ex2.py) trains the lab's toy GAN with equal learning rates ($10^{-3}$) for
both generator losses and 3 seeds, records coverage and mean $D(G(\mathbf{z}))$ on a fixed noise batch every 250 steps,
then repeats with a 512-wide discriminator. Real output (run 2026-12):

```text
D width 128, non-saturating
  seed 0: modes  0 1 7 7 8 8 8 8 8 8 8 8
          D(G(z)) 0.48 0.40 0.46 0.39 0.44 0.46 0.46 0.47 0.47 0.54 0.50 0.48
  seed 1: modes  0 8 8 7 6 6 6 6 6 6 6 6
          D(G(z)) 0.46 0.46 0.42 0.42 0.43 0.47 0.45 0.44 0.42 0.45 0.42 0.44
  seed 2: modes  0 3 5 8 8 8 8 8 8 8 8 8
          D(G(z)) 0.47 0.46 0.39 0.48 0.43 0.49 0.46 0.46 0.49 0.50 0.50 0.50
D width 128, minimax
  seed 0: modes  0 6 8 8 8 8 8 8 8 8 8 8
          D(G(z)) 0.48 0.45 0.45 0.44 0.47 0.46 0.47 0.47 0.47 0.46 0.43 0.47
  seed 1: modes  0 7 8 7 7 8 8 8 8 8 8 8
          D(G(z)) 0.44 0.44 0.42 0.42 0.38 0.48 0.44 0.41 0.48 0.47 0.49 0.47
  seed 2: modes  0 8 7 7 8 8 8 8 8 8 8 8
          D(G(z)) 0.48 0.45 0.36 0.42 0.41 0.38 0.41 0.48 0.46 0.47 0.47 0.49
D width 512, non-saturating
  seed 0: modes  4 6 8 8 8 7 7 7 7 7 6 7
          D(G(z)) 0.39 0.49 0.37 0.35 0.40 0.36 0.41 0.44 0.42 0.43 0.56 0.49
  seed 1: modes  6 7 8 8 8 8 8 8 8 8 8 8
          D(G(z)) 0.43 0.49 0.41 0.41 0.47 0.52 0.48 0.47 0.50 0.46 0.49 0.48
  seed 2: modes  8 8 8 8 8 8 8 8 8 8 8 8
          D(G(z)) 0.60 0.37 0.32 0.44 0.43 0.44 0.47 0.48 0.48 0.48 0.49 0.48
D width 512, minimax
  seed 0: modes  3 7 7 7 8 8 8 8 8 8 8 8
          D(G(z)) 0.50 0.23 0.47 0.25 0.45 0.44 0.45 0.48 0.51 0.48 0.50 0.42
  seed 1: modes  0 7 7 8 8 8 8 8 8 4 8 8
          D(G(z)) 0.39 0.25 0.35 0.43 0.47 0.50 0.43 0.47 0.47 0.31 0.50 0.46
  seed 2: modes  6 8 8 8 8 8 8 8 4 8 8 8
          D(G(z)) 0.37 0.35 0.30 0.46 0.43 0.48 0.47 0.46 0.30 0.40 0.46 0.47
```

**Reading it.**

- **The minimax generator does not get stuck here.** Mean $D(G(\mathbf{z}))$ never falls below 0.23 in any run; with
  balanced learning rates the discriminator never becomes confident about the fakes. The minimax gradient is $-D$, so at
  $D \approx 0.4$ it is about 0.4, close to the non-saturating $-(1 - D) \approx 0.6$: both losses give a usable signal, and
  the minimax runs covered 8 modes at the end in all six runs (non-saturating: 8, 6, 8 and 7, 8, 8). The textbook
  saturation needs a discriminator that wins early, which this 2-D toy with equal rates does not produce. An honest
  "no, and here is why" earns full marks; inventing a stuck period does not.
- **A wider discriminator did not open a gap either.** With width 512 the minimax runs dip lower ($D(G(\mathbf{z}))$ 0.23–0.25
  at some checkpoints) and briefly lose modes (4 of 8 at single checkpoints), but recover; nothing systematic separates
  the losses in 3 seeds.
- **Coverage is noisy near the threshold.** The lab measured the same equal-rate non-saturating runs as 7, 8, 8 modes on
  a different noise batch; here seed 1 reads 6. Modes just above or below the 2% threshold flip with the evaluation
  noise, one more reason to average over seeds and checkpoints.
- **The prediction (pretraining $D$ for 500 steps).** A pretrained discriminator starts confident: $D(G(\mathbf{z})) \approx 0$
  for the untrained generator's fakes. The minimax gradient $-D$ is then near 0, so the generator barely moves and can
  stay stuck for a long time (or for good, if $D$ keeps improving); the non-saturating gradient $-(1 - D) \approx -1$ is at
  its largest, so that generator starts learning at once. That is the situation the non-saturating loss was designed
  for, and it is common early in real image GAN training, where telling bad fakes from real images is easy.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| Minimax loss implemented correctly (minimize $\log(1 - D(G(\mathbf{z})))$, e.g. `-bce(logits, zeros)`), non-saturating unchanged | 3 |
| Coverage and mean $D(G(\mathbf{z}))$ every 250 steps on a fixed noise batch, 3 seeds, both losses, and the plot | 3 |
| Answers "stuck?" from the measured $D(G(\mathbf{z}))$ and the gradients $-D$ and $-(1 - D)$ (here: not stuck, because $D$ stays near 0.4) | 3 |
| Runs the 512-wide discriminator and reports honestly whether the gap grows | 1 |
| Correct prediction for a pretrained discriminator, with the reason | 2 |

**Likely mistakes:**

- Implementing the minimax loss as `bce(logits, zeros)` (positive BCE with label 0). That *minimizes*
  $-\log(1 - D)$, which trains the generator to be *more* obviously fake. The sign matters: minimax minimizes
  $\log(1 - D)$, which is $-\text{BCE}(\text{logits}, 0)$.
- Computing $\log(1 - \sigma(a))$ directly with `torch.log(1 - torch.sigmoid(a))`: when $D \to 1$ it is $\log 0$. Use the
  BCE-with-logits form, which is stable (C1.4).
- Measuring coverage on fresh noise each time, so the curves jitter from sampling alone. Fix one noise batch.
- One seed and a strong conclusion. The lab already showed that seeds disagree.

## Exercise 3 (think)

**Solution.**

*How collapse hurts even with a "good" dashboard.* Converging GAN losses say the game is balanced, not that the
generator covers the defect types; FID is one number that mixes quality and variety, is computed with ImageNet features
that may not resolve fine defect differences, and improves when the common defect types look better even if rare ones
vanish. If the generator collapses onto the two most common defect types, the augmented training set gets *more*
imbalanced: the classifier sees thousands of synthetic scratches and no synthetic cracks, its recall on cracks does not
improve (or falls, if the class balance or the decision threshold shifts), and the overall accuracy may even rise,
hiding it. Worse, near-duplicate synthetic images can teach the classifier GAN artifacts (a texture, a border) rather
than the defect.

*Detecting it.*
- Per-type coverage: label a random sample of a few hundred synthetic images by defect type (a human or a trusted
  classifier trained on real data only) and compare the histogram with the real distribution, especially the rare types.
- Diversity within a type: nearest-neighbour distances between synthetic images and to the training set (near-copies
  mean memorization; tight clusters mean collapse), or precision and recall for generative models in a domain feature
  space.
- Look at samples over checkpoints and seeds, not one grid.

*Deciding whether synthetic images help at all.* The question is about the downstream classifier, so measure it there:
train the classifier on real data only and on real plus synthetic, with everything else fixed, and evaluate both on the
**same held-out set of real images** that the GAN never saw (split by part or by production batch, so near-identical
images do not cross). Report per-class recall (above all on the rare defects the augmentation was meant to help) and a
cost-weighted metric, with a confidence interval over several seeds (or a paired bootstrap, A6.2). Also try the cheap
alternatives at the same budget (class re-weighting, classical augmentation) as baselines. The synthetic images earn
their place only if the rare-class recall on real held-out images improves beyond the noise.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Explains why losses and one FID number do not reveal collapse, and how collapse makes the training set more imbalanced | 2 |
| At least two concrete detection methods (per-type histogram, nearest-neighbour or precision/recall, checkpoints and seeds) | 2 |
| The real-only vs real+synthetic experiment on a held-out set of real images, split to avoid leakage | 3 |
| A per-class (rare-class) metric with uncertainty, and a cheap baseline | 1 |

**Likely mistakes:**

- Evaluating the classifier on a test set that contains synthetic images, or on real images the GAN was trained on:
  both measure the GAN's memory, not the classifier's generalization.
- Trusting FID as the decision metric. It is a proxy for image realism, not for the downstream task.
- Ignoring the baseline: if class weights give the same recall gain, the GAN is complexity for nothing.

## Scoring

Total 32 pts. Pass ≥ 70% (23 pts). Topic ids to revisit for each lost criterion: Exercise 1 (a), (c) →
[C1.4](../../../lessons/C/c1_4_stable_softmax_cross_entropy.md), [G1.3](../../../lessons/G/g1_3_gans.md); (b) →
[A6.4](../../../lessons/A/a6_4_entropy_cross_entropy_kl.md); (d) → [D2.4](../../../lessons/D/d2_4_segmentation.md).
Exercise 2 → [G1.3](../../../lessons/G/g1_3_gans.md), [C4.3](../../../lessons/C/c4_3_debugging_training.md).
Exercise 3 → [B4.1](../../../lessons/B/b4_1_classification_metrics.md), [A6.2](../../../lessons/A/a6_2_confidence_intervals_bootstrap.md).
