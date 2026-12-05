# Answer key: D2.1 Transfer learning: feature extraction versus fine-tuning with pretrained weights

Lesson: [`lessons/D/d2_1_transfer_learning.md`](../../../lessons/D/d2_1_transfer_learning.md)

## Exercise 1 (by hand)

**Solution.**

(a) $\tilde{x}_c = (x_c - \mu_c)/s_c$:

$$\tilde{x}_R = \frac{0.20 - 0.485}{0.229} = \frac{-0.285}{0.229} = -1.2445,\quad \tilde{x}_G = \frac{0.50 - 0.456}{0.224} = \frac{0.044}{0.224} = 0.1964,\quad \tilde{x}_B = \frac{0.80 - 0.406}{0.225} = \frac{0.394}{0.225} = 1.7511.$$

(b) Head: $512 \times 37 + 37 = 18{,}981$ parameters. The backbone without `fc` has $11{,}689{,}512 - 513{,}000 = 11{,}176{,}512$, so the new network has $11{,}195{,}493$ and the head is
$18{,}981 / 11{,}195{,}493 = 0.17\%$ of it. First epoch of (c): `layer4` + head $= 8{,}393{,}728 + 18{,}981 = 8{,}412{,}709$.

(c) Each batch: $r \leftarrow 0.9r + 0.1 \times (-0.3)$. The gap to $-0.3$ shrinks by a factor 0.9 per batch, so
$r_t = -0.3 + (0.2 - (-0.3)) \times 0.9^t = -0.3 + 0.5 \times 0.9^t$.

| Batches $t$ | $0.9^t$ | $r_t$ |
|---|---|---|
| 1 | 0.9 | $-0.3 + 0.45 = 0.15$ |
| 5 | 0.5905 | $-0.3 + 0.2952 = -0.0048$ |
| 20 | 0.1216 | $-0.3 + 0.0608 = -0.2392$ |

Within 0.05 of $-0.3$: $0.5 \times 0.9^t \le 0.05 \iff 0.9^t \le 0.1 \iff t \ge \ln 0.1 / \ln 0.9 = 21.85$, so **22 batches**. Less than one epoch of a
small dataset is enough to replace most of ImageNet's statistics.

(d) Cached embeddings: one forward pass per image to embed the training (and validation) images, about 2,000 units plus the
validation set, *once*; the 20 logistic regressions cost seconds of CPU and no network passes. Fine-tuning grid:
$20 \times 10 \times 2{,}000 \times 3 = 1{,}200{,}000$ units, plus a validation pass per epoch per setting. About **600× more**, which is why you tune
the cheap model first and fine-tune with known-good defaults.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) All three channels correct to 3 decimals | 2 |
| (b) Head 18,981, fraction ≈ 0.17%, first-epoch count 8,412,709 | 3 |
| (c) The closed form or the step-by-step recursion, the three values | 2 |
| (c) 22 batches, with the reasoning (logs, or iteration) | 1 |
| (d) Both costs and the ratio, noting the embeddings are reused across settings | 2 |

**Likely mistakes:**

- (a) Dividing by the variance, or subtracting the standard deviation; or using 0–255 pixel values with the 0–1 means.
- (b) Adding the head to the original 11,689,512 without removing the old `fc` (513,000), or forgetting the 37 biases.
- (c) Moving the running mean all the way to $-0.3$ after one batch (forgetting the 0.9 weight on the old value), or using
  $m = 0.9$ for the new value. PyTorch's `momentum=0.1` is the weight on the *new* batch statistic (C3.4).
- (d) Counting the embedding cost 20 times: the point of caching is that it is paid once.

## Exercise 2 (code)

**Solution:** [`d2_1_transfer_learning_ex2.py`](d2_1_transfer_learning_ex2.py). It rebuilds the lab's split from the same lists and
seed, reuses the lab's image cache, trains (c) and (e) with identical batches, and measures
$\lVert\boldsymbol{\phi} - \boldsymbol{\phi}_0\rVert/\lVert\boldsymbol{\phi}_0\rVert$ over the convolution weights of `conv1` and of `layer4`.

```text
== 2(e) one learning rate for everything versus (c) ==
(c) 1e-4 body / 1e-3 head, layer4 first    train loss 0.913 0.266 0.103  val acc 0.750 0.780 0.795
                                           relative change: conv1 0.0020, layer4 0.0395
(e) 1e-3 everywhere, all from step 1       train loss 0.946 0.398 0.135  val acc 0.585 0.670 0.790
                                           relative change: conv1 0.0308, layer4 0.3157

== 2 (a) at 128 x 128 (centre crop) and 144 x 144 (whole stored image) ==
input 128x128: embeddings + logistic regression val acc 0.8250
input 144x144: embeddings + logistic regression val acc 0.8050
```

**What the numbers say.**

- **(e) damages the pretrained features first and recovers later.** After epoch 1 it is 16.5 points behind (c) (58.5% against 75%),
  after epoch 2 still 11 behind; only the cosine schedule's small final learning rates let it catch up to 79% by epoch 3.
  With a flat learning rate, or a harder dataset, it often does not catch up. This is the dip described in the lesson's
  failure modes.
- **Fine-tuning mostly changes the top.** Under (c), `layer4` moves 4% and `conv1` 0.2%: the edge detectors are essentially
  untouched, as the "early layers are general" story predicts. Under (e), `layer4` moves 32% (its features are largely
  rewritten) and `conv1` 3%, fifteen times more than under (c).
- **Input size:** 144×144 scored 2 points *lower* than 128×128, i.e. 4 images, inside the 2.8-point standard error. The honest
  conclusion is "no detectable difference between these two sizes", not "smaller is better". Both are far below the
  224×224 the weights were trained at; a fair size test would compare 128 with 224 (GPU_SCALE), where gains of several
  points are common for fine-grained classes.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (e) implemented correctly: one lr for all, nothing frozen, same batches, schedule and epochs as (c) | 3 |
| Per-epoch train loss and val accuracy printed for both | 2 |
| Relative weight change computed correctly (norm of difference over norm of the pretrained weights) for `conv1` and `layer4` | 3 |
| (a) repeated at two input sizes with standardization fitted on train only | 2 |
| Interpretation: the epoch-1 damage, top-versus-bottom change, and the size result treated as noise | 3 |
| Readable, typed, shapes stated | 1 |

**Likely mistakes:**

- Computing the relative change on the model after `.to(DEVICE)` against a reference that was also moved and then
  trained (the reference must be a *copy* taken before training: `p.detach().clone()`).
- Letting (e) reuse (c)'s optimizer groups so the backbone still gets $10^{-4}$.
- Comparing (c) and (e) with different shuffles (a new `Generator` per run, seeded the same, is what makes them comparable).
- Declaring "144 px is worse" from a 4-image difference.

## Exercise 3 (think)

**Strong answer:** Start with feature extraction from an ImageNet backbone plus logistic regression, because it takes
minutes and tells you how much the generic features already separate the four lesion types. Expect it to plateau lower
than for pets: dermatoscope images are close-ups of skin with colour and texture cues unlike ImageNet's objects, so
the top stage's features are a poor fit. Next, fine-tune: head-only warm-up, then `layer3`–`layer4` (or the whole network) with a
10× lower backbone learning rate; 1,200 images is enough for partial fine-tuning, with strong augmentation (D2.2).
Freeze the stem and early stages at first, since edge and colour-blob detectors transfer. Checks before trusting the
validation score: (1) split by *patient* (and by lesion), never by image, because several photos of one lesion in two
splits inflate the score (B1.4); (2) the score is for one clinic's device only: hold out by time, and as soon as possible
get a labelled sample from each of the three deployment clinics and report per-site accuracy; colour calibration
differs between dermatoscopes, so check whether colour jitter or per-device normalization helps. Also report per-class
recall (a rare malignant class matters more than accuracy, B4.4) and per-skin-tone performance if the labels allow
(D2.5, B4.6). ImageNet may transfer worse because its photos rarely show skin at this scale, the class differences are
subtle colour and border patterns rather than object shapes, and ImageNet's own skin-tone and colour distribution is
skewed.

**Weak answer:** "Fine-tune a ResNet-50 on all 1,200 images, use a random 80/20 split, and report the accuracy." It skips the
cheap baseline, splits by image (leakage between photos of the same lesion), measures on the training clinic only, and
uses accuracy on what is probably an imbalanced problem. It would look strong and fail at the other clinics.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Starts with feature extraction and justifies it; next step is (partial) fine-tuning with a lower backbone lr | 2 |
| Says what to freeze (early stages) and why | 1 |
| Patient/lesion-level split | 2 |
| Device/site shift: per-site evaluation, a labelled sample from the new clinics | 2 |
| A credible reason ImageNet features transfer worse here | 1 |

## Scoring

Total 32 pts. Pass ≥ 70% (23 pts). Topic ids to revisit for each lost criterion: normalization and the contract (D2.1);
BatchNorm running statistics (C3.4); costs and parameter counts (D2.1, D1.3); learning rates and schedules (C3.1, C3.2);
splits and leakage (B1.4); imbalance and per-group metrics (B4.4, B4.6); confidence intervals for accuracy (A6.2).
