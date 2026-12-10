# Answer key: G1.2 Variational autoencoders: the ELBO and the reparameterization trick

Lesson: [`lessons/G/g1_2_vae.md`](../../../lessons/G/g1_2_vae.md)

## Exercise 1 (by hand)

**Solution.**

(a) $\boldsymbol\sigma^2 = (1, 4, 0.25)$, so $\log\boldsymbol\sigma^2 = (0, 1.3863, -1.3863)$. Per dimension,
$\frac12(\mu^2 + \sigma^2 - \log\sigma^2 - 1)$:

| Dimension | $\mu^2$ | $\sigma^2$ | $-\log\sigma^2$ | KL |
|---|---|---|---|---|
| 1 | 0 | 1 | 0 | $\frac12(0 + 1 - 0 - 1) = $ **0** |
| 2 | 4 | 4 | $-1.3863$ | $\frac12(4 + 4 - 1.3863 - 1) = $ **2.8069** |
| 3 | 0.25 | 0.25 | $+1.3863$ | $\frac12(0.25 + 0.25 + 1.3863 - 1) = $ **0.4431** |

Total **3.2500** nats (the two log terms cancel, so the total is $\frac12(0 + 4 + 0.25 + 1 + 4 + 0.25 - 3) = 3.25$).
Dimension 1 equals the prior exactly for this image: it carries no information about it. It is "switched off" only if
that holds for *every* image (its $\mu_1$ does not vary across images, the active-unit test); one image cannot tell
you that. Dimension 2 pays for both an off-centre mean and a too-wide spread; dimension 3 mostly for being too narrow.

(b) $\boldsymbol\sigma = (1, 2, 0.5)$; $\mathbf{z} = (0 + 1 \cdot 1,\ 2 + 2 \cdot (-0.5),\ -0.5 + 0.5 \cdot 2) = $ **(1, 1, 0.5)**.

(c) $\log p(\mathbf{x} \mid \mathbf{z}) = \log(1 - 0.3) + \log 0.8 = -0.3567 - 0.2231 = -0.5798$. ELBO $= -0.5798 - 3.25 = $
**−3.8298** nats; the loss is **3.8298**.

(d) True gradient: $\frac{d}{d\mu}\mathbb{E}[z] = \frac{d}{d\mu}\mu = 1$.
**Pathwise:** $z = \mu + \sigma\epsilon$, $\frac{d}{d\mu}f(z) = f'(z) = 1$ for every sample: the estimate is exactly 1, with
**variance 0**, even from one sample. **Score function:** $f(z)\frac{z - \mu}{\sigma^2} = \frac{z(z - \mu)}{\sigma^2}$. With
$z = \mu + \sigma\epsilon$ this is $\frac{(\mu + \sigma\epsilon)\epsilon}{\sigma} = \frac{\mu}{\sigma}\epsilon + \epsilon^2$: mean
$0 + 1 = 1$ (unbiased), second moment $\frac{\mu^2}{\sigma^2}\mathbb{E}[\epsilon^2] + 2\frac{\mu}{\sigma}\mathbb{E}[\epsilon^3] +
\mathbb{E}[\epsilon^4] = \frac{\mu^2}{\sigma^2} + 3$, so **variance $\frac{\mu^2}{\sigma^2} + 2$** per sample (3 at $\mu = \sigma = 1$). The
pathwise estimator is exact here because $f$ is linear.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) All three per-dimension KLs and the total | 3 |
| (a) Says a single image cannot show a dimension is switched off (it must hold across images) | 1 |
| (b) Correct $\boldsymbol\sigma$ from $\log\boldsymbol\sigma^2$, then $\mathbf{z}$ | 2 |
| (c) Correct Bernoulli log-likelihood (uses $1 - p$ for the 0 pixel), ELBO and loss with signs | 2 |
| (d) Both estimators written; pathwise variance 0; score-function mean 1 and variance $\mu^2/\sigma^2 + 2$ | 4 |

**Likely mistakes:**

- (a) Treating $\log\boldsymbol\sigma^2$ as $\boldsymbol\sigma$ (using $\sigma = \log 4$), or forgetting the $\frac12$.
- (b) Using $\sigma^2$ instead of $\sigma$ in $\mathbf{z} = \boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\epsilon$ (giving $(1, 0, 0)$): the
  noise is scaled by the standard deviation.
- (c) Writing $\log 0.3$ for the pixel that is 0, or adding the KL instead of subtracting it.
- (d) Claiming the score-function estimator is biased because it is noisy; it is unbiased, just high-variance.

## Exercise 2 (code)

**Solution:** [`g1_2_vae_ex2.py`](g1_2_vae_ex2.py), using the lab's data split, model with the 14×14 shortcut, seed and
12 epochs (1,884 optimizer steps). Its first row reproduces the lab's collapse run exactly (rec 59.40, KL 0.80, 1 active
unit), which checks that only the KL treatment changed.

```text
steps per epoch 157, total steps 1884
no fix (the lab's collapse run)    rec  59.40  KL  0.80  -ELBO  60.20  active units  1 of 16  | largest per-dimension KLs 0.79 0.00 0.00 0.00 0.00 0.00
KL annealing, 1000 warm-up steps   rec  59.69  KL  0.52  -ELBO  60.20  active units  2 of 16  | largest per-dimension KLs 0.48 0.02 0.00 0.00 0.00 0.00
free bits, 0.5 nats per dimension  rec  58.85  KL  7.29  -ELBO  66.14  active units 16 of 16  | largest per-dimension KLs 0.49 0.48 0.48 0.47 0.47 0.46
annealing + free bits              rec  59.07  KL  7.27  -ELBO  66.33  active units 16 of 16  | largest per-dimension KLs 0.51 0.50 0.49 0.49 0.48 0.46
```

**What the numbers say.**

- **KL annealing did not help here.** During warm-up the code is cheap, but once β reaches 1 the optimizer finds that the
  code is not worth its price and switches it off again: 2 active units, KL 0.5. Annealing helps when the collapse is
  an *optimization* trap (the decoder learns to ignore $\mathbf{z}$ before the encoder has learned anything useful,
  common in text VAEs). Here it is not a trap: with a 14×14 copy of the image available, ignoring $\mathbf{z}$ is close to
  the true optimum of the ELBO ($-$ELBO 60.20 either way).
- **Free bits keeps all 16 units "active", and costs about 6 nats of $-$ELBO** (66.1 against 60.2). The first 0.5 nats per
  dimension are free, so the encoder spends them, but the reconstruction improves by only 0.55 nats (59.40 → 58.85):
  the decoder barely uses the extra information. Active units measure whether $\mu_j$ moves with the input, not whether
  the decoder needs it.
- **The honest conclusion:** both fixes treat a symptom. When the decoder can model the data without the code, a
  collapsed latent is the *correct* answer to the objective you wrote down. If you need a useful code, change the model
  (weaken or remove the shortcut, restrict the decoder's receptive field), or change the objective deliberately and
  report the ELBO cost, as free bits does.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| Annealing implemented on optimizer steps, reaching β = 1 before training ends | 2 |
| Free bits applied per dimension to the batch-averaged KL, then summed | 3 |
| Test $-$ELBO evaluated at β = 1 with the true KL (no free bits, no annealing) for every run | 3 |
| Active units and per-dimension KL reported for every run; baseline reproduces the lab | 2 |
| Explains why annealing fails here (not an optimization trap) | 2 |
| Notes that free bits buys active units at an ELBO cost with little reconstruction gain | 2 |

**Likely mistakes:**

- Evaluating with the training objective (β < 1, or free bits), which makes the fixes look free. The comparison must
  use the true ELBO.
- Applying free bits per example instead of to the batch average: every example then gets 0.5 nats per dimension for
  free, and the KL term stops acting on most of the batch.
- Counting `warm_steps` in epochs while incrementing per batch (or the reverse), so β never reaches 1 or reaches it
  after one batch.
- Concluding "free bits fixed collapse" from the active-unit count alone.

## Exercise 3 (think)

**Strong answer:** "Good" has three parts that pull against each other. **Fidelity:** per-column distributions
(KS or PSI per feature, J2.2), pairwise correlations and conditional patterns (lab values by diagnosis) match the
real data on a held-out set. **Utility:** the analysts' actual questions give the same answers: train on synthetic,
test on real (TSTR) for the models they would build, and compare the key statistics and effect sizes they report, with
intervals. **Privacy:** synthetic rows must not be copies or near-copies of real patients. A VAE can leak: with a small
dataset, a high-capacity decoder and β < 1 it can memorize, and samples near a training code decode to near-copies of
that patient, rare patients most of all (a unique combination of age, diagnosis and lab values identifies a person).
Test it: for each synthetic record, the distance to its nearest real *training* record compared with the distance from
real *held-out* records to the training set (synthetic records much closer than held-out ones are suspicious); count
exact and near-exact matches on quasi-identifiers; run a membership-inference attack (can an attacker tell whether a
given patient was in the training set from the generator's outputs or likelihoods better than chance?). The VAE's
weaknesses matter for tables too: blurriness becomes averaged-out values and lost tails (extreme lab values, rare
diagnoses smoothed away), poor mode coverage under-represents small subgroups (a fairness issue if analysts study
them), and the prior hole produces implausible combinations (a pregnant 80-year-old male) that have to be caught by
validity rules. To the manager: synthetic data is not automatically anonymous; it is a model of the real data, and a
model can memorize. Only a formal guarantee such as training with differential privacy (DP-SGD, J2.5) bounds what any
one patient can change, at a measurable cost in fidelity; without it, treat the generator and its outputs as derived
from personal data, run the leakage tests above, and get a privacy review before release.

**Weak answer:** "The VAE learns the distribution, not the records, so the synthetic data is anonymous. Measure quality
by checking that the means and standard deviations of each column match." It ignores memorization and rare-patient
leakage, offers no privacy test, checks only marginals (missing correlations and subgroup structure) and does not
measure usefulness for the analysts' questions.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Fidelity beyond marginals, and utility on the analysts' questions (TSTR or equivalent) | 2 |
| Explains how a VAE can leak (memorization, rare records) and names concrete tests (nearest-neighbour distances vs held-out, membership inference) | 3 |
| Connects blur, mode coverage and the prior hole to tabular failures (lost tails, missing subgroups, invalid combinations) | 2 |
| A correct answer to "is it anonymous?" mentioning DP as the formal option and its cost | 1 |

## Scoring

Total 34 pts. Pass ≥ 70% (24 pts). Topic ids to revisit for each lost criterion: Exercise 1 (a), (c) →
[A6.4](../../../lessons/A/a6_4_entropy_cross_entropy_kl.md), [A5.5](../../../lessons/A/a5_5_mle_map.md); (b), (d) →
[G1.2](../../../lessons/G/g1_2_vae.md), [A5.4](../../../lessons/A/a5_4_lln_clt_monte_carlo.md). Exercise 2 →
[G1.2](../../../lessons/G/g1_2_vae.md). Exercise 3 → [J2.5](../../../lessons/J/j2_5_documentation_governance.md),
[J2.2](../../../lessons/J/j2_2_monitoring_drift.md), [B1.2](../../../lessons/B/b1_2_data_cleaning.md).
