# Answer key: D2.2 Data augmentation: geometric and colour transforms, Mixup and CutMix

Lesson: [`lessons/D/d2_2_data_augmentation.md`](../../../lessons/D/d2_2_data_augmentation.md)

## Exercise 1 (by hand)

**Solution.**

(a) $HW = 224^2 = 50{,}176$, crop area $sHW = 12{,}544$.
$w = \sqrt{12544 \times 3/4} = \sqrt{9408} = 97.0 \to 97$, $h = \sqrt{12544 / (3/4)} = \sqrt{16725.3} = 129.3 \to 129$ (taller than wide, since $r < 1$). Check: $97 \times 129 = 12{,}513 \approx 12{,}544$.
Top-left corner: row from 0 to $224 - 129 = 95$, column from 0 to $224 - 97 = 127$.

(b) Brightness $b = 0.8$: $(0.08, 0.24, 0.40, 0.72)$. Grey mean after brightness: $g = (0.08 + 0.24 + 0.40 + 0.72)/4 = 1.44/4 = 0.36$ (for grey pixels the
luminance weights sum to 1, so $g$ is the plain mean). Contrast $c = 1.5$: $0.36 + 1.5(x - 0.36)$:

| $x$ | $x - 0.36$ | $\times 1.5$ | $+ 0.36$ | clipped |
|---|---|---|---|---|
| 0.08 | −0.28 | −0.42 | −0.06 | **0** |
| 0.24 | −0.12 | −0.18 | 0.18 | 0.18 |
| 0.40 | 0.04 | 0.06 | 0.42 | 0.42 |
| 0.72 | 0.36 | 0.54 | 0.90 | 0.90 |

(c) Classes (dog = 0, cat = 1). $\tilde{\mathbf{y}} = 0.25 \times (0, 1) + 0.75 \times (1, 0) = (0.75, 0.25)$: 75% dog, because $\lambda$ weights the *cat*.
Loss with the soft label: $-(0.75\log 0.4 + 0.25\log 0.6) = 0.75 \times 0.9163 + 0.25 \times 0.5108 = 0.6872 + 0.1277 = 0.8149$.
The other way: $\lambda\,\ell(\text{cat}) + (1 - \lambda)\,\ell(\text{dog}) = 0.25 \times (-\log 0.6) + 0.75 \times (-\log 0.4) = 0.1277 + 0.6872 = 0.8149$.
Lowest possible loss: at $\mathbf{p} = \tilde{\mathbf{y}}$, the entropy $-(0.75\log 0.75 + 0.25\log 0.25) = 0.75 \times 0.2877 + 0.25 \times 1.3863 = 0.2158 + 0.3466 = 0.5623$.

(d) $\tfrac12\sqrt{1 - 0.64} = \tfrac12 \times 0.6 = 0.3$; half-sides $\lfloor 0.3 \times 10\rfloor = 3$.
Centre $(5, 5)$: columns $2$–$8$, rows $2$–$8$ (end excluded), area $6 \times 6 = 36$, $\lambda_{\text{adj}} = 1 - 36/100 = 0.64$.
Centre $(x = 9, y = 2)$: columns $\max(6, 0) = 6$ to $\min(12, 10) = 10$, rows $\max(-1, 0) = 0$ to $\min(5, 10) = 5$; area $4 \times 5 = 20$, $\lambda_{\text{adj}} = 0.80$.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) $w = 97$, $h = 129$ (orientation right) and the corner ranges | 2 |
| (b) $g$ recomputed after brightness; the clip to 0 | 2 |
| (c) Soft label in the right order; loss both ways (0.8149) | 2 |
| (c) Minimum = entropy of the target, 0.5623 | 1 |
| (d) Half-sides, both boxes with clipping, both $\lambda_{\text{adj}}$ | 3 |

**Likely mistakes:**

- (a) Swapping $w$ and $h$: $r$ is width / height, so $r = 3/4$ gives a tall box.
- (b) Using the mean of the original pixels (0.45) instead of the brightened ones, or forgetting to clip −0.06.
- (c) Giving the cat 0.75 because "λ = 0.25 is the other image's weight": $\lambda$ multiplies the first image *and its label*.
  Saying the minimum loss is 0.
- (d) Using $\lambda$ instead of $\lambda_{\text{adj}}$ for the clipped box; including the end index (a 7×7 box).

## Exercise 2 (code: find the bugs)

**(a) The bugs.**

1. **`val_tf = train_tf`.** Validation images are randomly cropped, flipped and jittered every time they are evaluated. The
   validation accuracy becomes a random number (noise) and measures performance on distorted images (bias, usually
   downwards), so model selection and early stopping follow noise.
2. **Augmenting before splitting.** Five augmented copies of each photo are made, *then* split at random, so almost every
   validation photo has sibling copies in the training set. The validation score measures recognition of photos the
   model was trained on: leakage (B1.4). It also freezes the augmentation: the model sees the same 5 views in every
   epoch instead of a fresh view each time, which is weaker regularization. And the validation set is augmented too (bug 1
   again, in a second form).
3. **Mixup without mixing the labels.** The images are blended, but the loss uses the hard label `y` of the first image. With
   $\operatorname{Beta}(0.4, 0.4)$, about a quarter of the draws have $\lambda < 0.1$, so the image is mostly the partner while the label insists on the
   original class: systematic label noise. The fix is `Y = lam * one_hot(y) + (1 - lam) * one_hot(y)[perm]` with the *same* `perm`
   as the images, and `F.cross_entropy(model(X), Y)`.

(A strong answer also notes that `randperm` is drawn inline, so if someone "fixes" bug 3 by calling `randperm` again for the
labels, the images and labels are paired with different partners: a fourth bug waiting to happen.)

**(b) The numbers:** [`d2_2_data_augmentation_ex2.py`](d2_2_data_augmentation_ex2.py), using frozen ResNet-18 embeddings and the lab's
logistic regression ($\lambda = 0.1$).

```text
== bug A: 5 augmented copies of every image, then split ==
random split of the copies: 3996 train, 999 val; 659 of 661 validation photos also have copies in train
group split by photo: 3995 train, 1000 val; shared photos 0
validation accuracy, copies split at random: 0.9009
validation accuracy, split by photo first:   0.8490  (same copies, same classifier)

== bug B: the validation set goes through train_tf ==
same classifier, deterministic eval transform: 0.8250 (every time)
same classifier, val through train_tf, 5 evaluations: 0.825 0.795 0.805 0.830 0.805
  mean 0.8120, range 0.795-0.830
```

Bug A inflates validation accuracy by 5 points with identical data and model: the only change is whether copies of one
photo can sit on both sides of the split (659 of 661 validation photos do). Bug B turns one model's score into a number
that moves over a 3.5-point range between evaluations, more than the differences an ablation is trying to detect, and is
lower on average (81.2% against 82.5%).

**(c) The corrected pipeline:**

```python
train_tf = v2.Compose([v2.RandomResizedCrop(128, scale=(0.35, 1.0)), v2.RandomHorizontalFlip(),
                       v2.ColorJitter(0.3, 0.3), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])
eval_tf = v2.Compose([v2.Resize(144), v2.CenterCrop(128), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])
# split the PHOTOS first (stratified, fixed seed), then apply train_tf on the fly in the training Dataset only
for X, y in train_loader:
    lam = float(torch.distributions.Beta(0.4, 0.4).sample())
    perm = torch.randperm(len(X))
    X = lam * X + (1 - lam) * X[perm]
    Y = F.one_hot(y, K).float()
    Y = lam * Y + (1 - lam) * Y[perm]          # same perm as the images
    loss = F.cross_entropy(model(X), Y)
```

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| Bug 1 named, with both effects (noise and bias) | 2 |
| Bug 2 named as leakage, with the mechanism (copies of one photo on both sides) | 3 |
| Bug 3 named, and why it is harmful when $\lambda$ is small | 2 |
| Leakage demonstrated: random vs group split on the same copies, with the shared-photo count | 3 |
| Random-validation demonstrated: several evaluations of one model vs the deterministic one | 2 |
| Corrected pipeline: split first, on-the-fly training transform, deterministic eval transform, same `perm` for labels | 2 |

**Likely mistakes:**

- Calling bug 2 "just wasteful" and missing the leakage.
- Demonstrating bug B with *retrained* models, which mixes training noise with evaluation noise; the point is one fixed
  model evaluated several times.
- Comparing the leaky split against the lab's 82.5% instead of a group split on the same augmented copies (different
  validation distributions; the comparison would not isolate the leak).

## Exercise 3 (think)

**Strong answer:** Use mild random resized crops (the checkbox should stay in frame: scale ≥ 0.6), small rotations (±10°,
phones are not held level), perspective warps, brightness/contrast jitter, blur and noise (warehouse light and cheap phone
cameras), and possibly simulated shadows. Avoid horizontal flips only if the box's position relative to printed text
matters (for a crop of the box alone, flips preserve the label and are fine; a tick mirrored is still a tick). Avoid
heavy colour shifts if the ink colour carries meaning, and avoid crops that cut the mark off: an "empty" box with the tick
cropped out is the dangerous label-changing case. CutMix is a poor fit (pasting half a cross into an empty box produces
an image whose true label is not 50/50 anything). To the manager: "Not shown yet: 1.5 points on 300 images is 4–5
images, inside the noise of one run." Within a day: 3–5 seeds for each of none / basic / basic + Mixup, report mean ±
standard deviation, ideally on a larger validation set or with cross-validation, and also compare calibration (Mixup's
main benefit may be better probabilities, which matters if a human reviews low-confidence forms).

**Weak answer:** "Use all of torchvision's default augmentations, and yes, Mixup helps, it was 1.5 points better." Defaults
include transforms that can change the label (aggressive crops), and a single-seed 1.5-point gap is not evidence.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Augmentations matched to the real variations (lighting, angle, blur) | 2 |
| Identifies a label-changing transform to avoid, with the reason | 2 |
| One-line answer: not established, with the noise argument (≈ 1 SE) | 2 |
| A concrete plan: several seeds, mean ± spread, bigger or cross-validated evaluation | 2 |

## Scoring

Total 32 pts. Pass ≥ 70% (23 pts). Topic ids to revisit for each lost criterion: the transforms and mixing formulas
(D2.2); soft cross-entropy and entropy (C1.4, A6.4); leakage and splits (B1.4); noise in accuracy and ablations (A6.2).
