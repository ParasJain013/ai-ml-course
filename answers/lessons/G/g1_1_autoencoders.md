# Answer key: G1.1 Autoencoders: bottlenecks, denoising, learned representations

Lesson: [`lessons/G/g1_1_autoencoders.md`](../../../lessons/G/g1_1_autoencoders.md)

## Exercise 1 (by hand)

**Solution.**

(a) $n = 5$ points, already centred (the coordinates sum to 0 in both columns).
$\mathbf{X}^\top\mathbf{X}$: first diagonal entry $3^2 + (-3)^2 = 18$, second $1^2 + (-1)^2 = 2$, off-diagonal
$\sum x_{i1}x_{i2} = 0$ (every point has a zero in one coordinate). Covariance
$\frac15\mathbf{X}^\top\mathbf{X} = \begin{pmatrix}3.6 & 0\\ 0 & 0.4\end{pmatrix}$. It is diagonal, so the eigenvalues are
**3.6** (eigenvector $(1, 0)$) and **0.4** (eigenvector $(0, 1)$). The best $k = 1$ linear autoencoder keeps the
**horizontal direction** $(1, 0)$, and its error is the dropped eigenvalue, **0.4** per point. Check directly: projecting
onto the $x$-axis rebuilds the first three points exactly and loses the $y$-coordinate of the last two:
$(0 + 0 + 0 + 1 + 1)/5 = 0.4$.

(b) $z = \mathbf{x}\mathbf{W}_e = 1 + 3 = 4$. $\hat{\mathbf{x}} = z\mathbf{W}_d = (4, 0)$. $\mathbf{r} = \hat{\mathbf{x}} - \mathbf{x} = (3, -3)$;
loss $9 + 9 = $ **18**. $\partial\ell/\partial\mathbf{W}_d = 2z\mathbf{r} = $ **(24, −24)**.
$\mathbf{r}\mathbf{W}_d^\top = 3 \cdot 1 + (-3) \cdot 0 = 3$, so $\partial\ell/\partial\mathbf{W}_e = 2\mathbf{x}^\top \cdot 3 =$ **(6, 18)ᵀ**.
A gradient step subtracts $\eta$ times these. The decoder's first entry *falls* (it rebuilt the first pixel as 4 when it
should be 1) and its second entry *rises* from 0 (the second pixel should be 3, not 0). Both encoder entries fall
(the code, 4, was too large for this decoder), the second faster because the second pixel contributed more (3 against 1)
to the oversized code.

(c) Any $\mathbf{W}_e = (a, 0)^\top$, $\mathbf{W}_d = (1/a, 0)$ with $a \ne 0$, for example $\mathbf{W}_e = (2, 0)^\top$,
$\mathbf{W}_d = (0.5, 0)$: the product $\mathbf{W}_e\mathbf{W}_d = \begin{pmatrix}1 & 0\\0 & 0\end{pmatrix}$ is the same projection,
so the error is again 0.4. Codes are twice PCA's ($6, -6, 0, 0, 0$). $a = -1$ (sign flip) also works.

(d) Each 4×4, stride 2, padding 1 convolution halves the size: $\lfloor(32 + 2 - 4)/2\rfloor + 1 = 16$, then 8, then 4.
Shapes: `(B, 3, 32, 32)` → `(B, 32, 16, 16)` → `(B, 64, 8, 8)` → `(B, 128, 4, 4)` → flatten `(B, 2048)` → `(B, 64)`.
Linear layer: $2048 \times 64 + 64 = $ **131,136** parameters.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) Covariance, both eigenvalues, kept direction and error 0.4 | 3 |
| (b) $z$, $\hat{\mathbf{x}}$, loss, both gradients with correct shapes | 3 |
| (b) Correct direction of movement for both weights, explained | 1 |
| (c) A valid pair, with the reason (same product, same projection) | 2 |
| (d) Every shape, 2,048 and 131,136 | 3 |

**Likely mistakes:**

- (a) Dividing by $n - 1 = 4$ (the lab and the math use $\frac1n$; the eigenvectors are the same, the error is per
  point only with $\frac1n$), or reporting the *kept* eigenvalue 3.6 as the error.
- (b) Forgetting the factor 2 from the square, or computing $\mathbf{r}$ as $\mathbf{x} - \hat{\mathbf{x}}$ (which flips both
  gradients' signs and so the direction of the step). Getting $\partial\ell/\partial\mathbf{W}_e$ as a `(1, 2)` row
  instead of a `(2, 1)` column: the gradient always has the weight's shape.
- (c) Proposing a different *direction* (say $(1, 1)/\sqrt2$); that is a different subspace and a larger error (here
  $(4.5 + 4.5 + 0 + 0.5 + 0.5)/5 = 2.0$).
- (d) Using the transposed-convolution formula, or forgetting the bias in the parameter count.

## Exercise 2 (code)

**Solution:** [`g1_1_autoencoders_ex2.py`](g1_1_autoencoders_ex2.py), using the lab's split, model and recipe (20
epochs, Adam $10^{-3}$) with only $k$ changed. Its $k = 16$ row reproduces the lab's numbers exactly (11.3570, 0.8415),
which is the check that nothing else changed.

```text
== 2(a) bottleneck sweep: conv autoencoder vs PCA ==
k =  2: test error AE 29.2724  PCA 36.0223  (AE / PCA 0.813)  | 5-NN on codes: AE 0.5720  PCA 0.5190
k =  4: test error AE 19.8684  PCA 28.4593  (AE / PCA 0.698)  | 5-NN on codes: AE 0.7295  PCA 0.6965
k =  8: test error AE 14.9158  PCA 20.6124  (AE / PCA 0.724)  | 5-NN on codes: AE 0.8045  PCA 0.7560
k = 16: test error AE 11.3570  PCA 15.9372  (AE / PCA 0.713)  | 5-NN on codes: AE 0.8415  PCA 0.8175
k = 32: test error AE  8.9043  PCA 11.8530  (AE / PCA 0.751)  | 5-NN on codes: AE 0.8505  PCA 0.8305
k = 64: test error AE  7.4555  PCA  8.1613  (AE / PCA 0.914)  | 5-NN on codes: AE 0.8520  PCA 0.8440
5-NN on raw pixels (reference, from the lab): 0.8305

== 2(b) decoding random codes with k = 2 ==
real codes: mean [-12.3, 10.66], std [6.17, 7.24], min [-25.67, -4.3], max [1.44, 34.41]
distance to the nearest training code: real test codes median 0.084, random codes median 0.139; random codes farther than the 99th percentile of real ones: 23.2%
decoded real codes    : classifier confidence mean 0.710, share above 0.9 35.4%
decoded random codes  : classifier confidence mean 0.748, share above 0.9 42.6%
random codes outside the data cloud (464): confidence mean 0.915; inside (1536): 0.697
```

**(a) Where the advantage grows and shrinks.** The autoencoder beats PCA at every $k$, but the ratio is not constant:
it is largest (error 30% lower) for $k$ from 4 to 16 and fades at $k = 64$ (9% lower). At very small $k$ both models
are starved and the shared limit is the bottleneck itself (with 2 numbers, neither can describe a garment). At large
$k$, PCA's flat 64-dimensional subspace already holds most of the variance (its error falls from 15.9 to 8.2), so a
curved surface has less left to add, while the autoencoder's *fixed* 20-epoch budget and its small decoder start to
limit it (its curve flattens: 8.9 → 7.5). The k-NN accuracy tells a similar story from the other side: autoencoder codes
match raw pixels (0.8305) at about $k = 16$ and PCA codes at $k = 32$; beyond that both saturate around 0.85. For
*features*, 16 learned numbers do the work of 784 pixels.

**(b) Random codes at $k = 2$: the honest result is subtler than the lesson's $k = 16$ result.** Two things to see:

- **The real codes are not Gaussian.** They sit in arms (one per group of classes, see `outputs/g1_1_ex2/codes_k2.png`),
  with a mean far from the origin ($(-12.3, 10.7)$) and a skewed range. A Gaussian with the same mean and spread puts
  23% of its samples outside the data cloud (farther from any training code than 99% of real test codes are).
- **But in 2-D the decoder still draws something garment-like almost everywhere.** The classifier is about as
  confident on decoded random codes (0.748) as on decoded real codes (0.710), and *more* confident on codes outside the
  data cloud (0.915). Those codes extrapolate the decoder's trends to extremes (a brighter, more exaggerated trouser or
  bag), which looks confidently like *something* to a linear classifier. With only 2 dimensions there is little empty
  space to fall into. The lab's $k = 16$ result (random codes 4× farther from real codes, confidence 0.741 against
  0.840, visible blobs) is where the holes matter: the empty space grows quickly with the number of dimensions.

The second point is also a lesson about evaluation: classifier confidence rewards exaggerated, prototype-like images and
cannot see whether samples are *varied* or *realistic*. A strong answer notices that the number contradicts the
pictures and says which to believe. P10 builds a better metric (a Fréchet distance between feature distributions).

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| Same split, recipe and seed for every $k$; the $k = 16$ row reproduces the lab | 2 |
| Test error for AE and PCA at all six $k$, same units (summed per image) | 2 |
| Plot with a log $k$ axis, labelled, with a takeaway title | 2 |
| Explains where the AE's advantage is largest and why it shrinks at both ends | 3 |
| 5-NN on codes vs raw pixels, with the size of the noise acknowledged | 1 |
| (b) Random codes drawn to match the real codes' spread (not $\mathcal{N}(0, 1)$, which misses the data entirely) | 1 |
| (b) Shows decoded real and random codes side by side and describes what goes wrong, with a measurement | 2 |
| (b) Notices that the code distribution is not Gaussian, or that a confidence score can contradict the images | 1 |

**Likely mistakes:**

- Changing the epochs or learning rate with $k$, so the sweep compares training budgets, not bottlenecks.
- Comparing the AE's MSE per pixel (from `mse_loss`) with PCA's summed error per image: a factor of 784 apart.
- Drawing the random codes from $\mathcal{N}(\mathbf{0}, \mathbf{I})$: the real codes are centred near $(-12, 11)$ with spreads
  of 6–7, so standard normal codes all land in one small region and decode to near-identical images. That shows a
  mismatch, but not the one the exercise asks about.
- Reporting the classifier's confidence as "sample quality" without looking at the images.

## Exercise 3 (think)

**Strong answer:** Treat it as anomaly detection with almost no anomalies, and keep the 40 defects for *final*
evaluation only. Split the good images into train, validation and test (by production batch or day, not at random, so
that near-identical frames from one run do not land on both sides). Choose $k$ and the architecture on the validation
set of *good* parts only: the smallest $k$ whose reconstruction error on good parts stops improving much, checked
visually, because a too-large $k$ lets the network reconstruct defects too (it learns the identity). Set the threshold
from normal data alone, as a quantile of the validation errors that matches the false-alarm rate the line can afford
(for example, the 99.5th percentile if an inspector can check 1 part in 200), and only then score the 40 defects:
report recall on them with a confidence interval (with 40 defects, a 95% interval on 0.8 is roughly ±0.12, A6.2), the
false-alarm rate on held-out good parts, and AUROC, next to a PCA baseline. Report recall per defect type if they are
labelled. Use per-pixel error maps, not only the total: a small scratch adds little to a summed error over a whole
image but stands out locally, so a score like "maximum error over 8×8 patches" often works better. It will miss
defects that are *easy to reconstruct*: a missing small part on a plain background (the decoder fills in the most
common appearance, but if the defect is "less" rather than "more", the error can be small), subtle colour or texture
shifts the bottleneck throws away anyway, and defects the model generalizes to because they look like normal variation.
It will over-flag normal parts that are rare: new suppliers, lighting changes, a new product variant. In production,
monitor the distribution of scores on parts that passed (drift, J2.2), the alert rate per shift, inspector feedback on
false alarms (and a sample of passed parts checked by hand to estimate misses), camera and lighting changes, and retrain
on recent good parts with a fixed evaluation set of known defects as a regression gate (J2.3).

**Weak answer:** "Train the autoencoder on good parts, tune $k$ and the threshold to get the best F1 on the 40 defects,
and deploy it. Defects reconstruct badly, so it will catch them." It tunes on the test anomalies (so the reported F1 is
optimistic), assumes every defect reconstructs badly, ignores the false-alarm budget and says nothing about monitoring
or about rare-but-normal parts.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Threshold and $k$ chosen from normal data only; the 40 defects held out for final evaluation | 2 |
| Reports recall with an interval, false-alarm rate, AUROC and a baseline; split by batch or time | 2 |
| Names defects it will miss (easy to reconstruct, subtle, small in a summed score) and suggests local error maps | 2 |
| Production monitoring: score drift, alert rate, feedback loop, retraining with a fixed regression set | 2 |

## Scoring

Total 34 pts. Pass ≥ 70% (24 pts). Topic ids to revisit for each lost criterion: Exercise 1 (a)–(c) →
[B5.4](../../../lessons/B/b5_4_pca.md), [A4.3](../../../lessons/A/a4_3_chain_rule_graphs.md); (d) →
[D1.2](../../../lessons/D/d1_2_pooling_cnn_pytorch.md). Exercise 2 → [G1.1](../../../lessons/G/g1_1_autoencoders.md),
[B2.3](../../../lessons/B/b2_3_knn.md). Exercise 3 → [B5.6](../../../lessons/B/b5_6_anomaly_detection.md),
[J2.2](../../../lessons/J/j2_2_monitoring_drift.md), [A6.2](../../../lessons/A/a6_2_confidence_intervals_bootstrap.md).
