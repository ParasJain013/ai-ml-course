# D2.2 Data augmentation: geometric and colour transforms, Mixup and CutMix

**Core** · Part D, week D2 (course week 18) · ~2 h · Lab:
[`labs/D/d2_2_data_augmentation.py`](../../labs/D/d2_2_data_augmentation.py)

## Why it matters

A 600-image training set shows each beagle in one pose, one light and one framing. Your users will photograph beagles
from the left, in dim kitchens, half out of frame. **Augmentation** creates those variations from the images you already
have, so the model learns that they do not change the label. It is the cheapest regularizer in vision and part of every
production training recipe. It also produces some of the most common bugs in vision code: augmenting the validation
set (your metric turns noisy and pessimistic), mixing images without mixing their labels, or using a transform that
changes the label (a mirrored "b" is a "d"). And it is easy to fool yourself about: one run with augmentation scoring 2
points higher proves nothing. This lesson builds each transform from scratch and shows how to measure whether it helps.

## Prerequisite check

- Can you say why a validation set must look like the data you will see in production, and what leakage is? If not,
  revisit [B1.4](../B/b1_4_data_leakage.md).
- Can you explain why regularization trades a higher training loss for a lower validation loss? If not, revisit
  [C3.5](../C/c3_5_regularization.md) and [B4.5](../B/b4_5_bias_variance.md).
- Can you compute a cross-entropy $-\sum_k y_k\log p_k$ for a one-hot $\mathbf{y}$? If not, revisit [C1.4](../C/c1_4_stable_softmax_cross_entropy.md) and [A6.4](../A/a6_4_entropy_cross_entropy_kl.md).
- Can you fine-tune a pretrained ResNet with a frozen-in-eval-mode backbone? If not, revisit [D2.1](d2_1_transfer_learning.md).
- Can you compute the standard error of an accuracy on $n$ examples? If not, revisit [A6.2](../A/a6_2_confidence_intervals_bootstrap.md).

## Intuition

**Augmentation encodes what you know about invariances.** You know that a beagle flipped left-to-right is still a beagle,
that a beagle in a slightly darker photo is still a beagle, and that a beagle photographed from a step further back is
still a beagle. A CNN does not know any of this (D1.2 showed that even a 3-pixel shift breaks a flatten-head model). Each
**label-preserving transform** you apply at random during training is a statement: "the label does not depend on this".
The model sees a slightly different version of every image in every epoch, so it cannot memorize the exact pixels.

Two families:

- **Geometric:** random resized crop (a random sub-rectangle, resized back to the input size; it varies position, scale
  and aspect ratio at once), horizontal flip, small rotations.
- **Photometric (colour):** brightness, contrast, saturation and hue jitter; blur; noise.

**Which transforms are valid is a domain question, not a library default.** A horizontal flip is fine for pets and
wrong for text, digits (a mirrored 2 is not a 2) and anything with left-right meaning (a chest X-ray where the heart is on
the left). Vertical flips are fine for satellite and microscope images and wrong for pets. Colour jitter is wrong when
colour is the label (ripe versus unripe fruit). A transform that can change the label teaches the model the wrong thing.

**Mixup and CutMix go further: they change the label on purpose.** **Mixup** blends two images pixel by pixel,
$0.7 \times$ beagle $+ 0.3 \times$ Siamese, and trains on the label "70% beagle, 30% Siamese". **CutMix** pastes a rectangle from one image into
another and sets the label by area: if the pasted patch covers 30% of the image, the label is 70/30. Neither produces
realistic images. Why do they help? They stop the network from becoming extremely confident: it is never shown a
target of exactly 1.0 for the mixed examples, so it learns smoother decision boundaries and better-calibrated
probabilities (the same goal as label smoothing in C3.5). CutMix also forces the network to use more than one region of
the object, because any region can be covered.

**Training set only.** The validation and test sets estimate performance on real images. Real images are not randomly
cropped, jittered or blended, so you evaluate on the deterministic transform: resize and centre crop, nothing random.
Augment the validation set and two things go wrong: the metric changes every time you compute it (noise), and it
measures performance on distorted images (bias, usually pessimistic). Test-time augmentation (averaging predictions over a
few flips and crops of each test image) is a different, deliberate technique, applied the same way every time.

> **Bridge:** augmentation is property-based testing for your model's training data. Instead of one fixed input per
> case, you generate many variations from rules you believe hold ("the output must not change when the input is
> flipped"). **Where it breaks:** a property-based test *checks* the property; augmentation *teaches* it, and if the
> property is false for your domain (flipping a digit), the model learns a falsehood without any test failing.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{x}_i$ | one image, values in $[0, 1]$ | `(3, H, W)` |
| $\mathbf{y}_i$ | its one-hot label | `(K,)` |
| $s$, $r$ | the crop's area fraction and aspect ratio (width/height) | scalars |
| $w$, $h$ | crop width and height, in pixels | ints |
| $b$, $c$ | brightness and contrast factors | scalars, near 1 |
| $g$ | the image's mean grey level, $\operatorname{mean}(0.299R + 0.587G + 0.114B)$ | scalar |
| $\lambda$ | mixing weight, drawn from $\operatorname{Beta}(\alpha, \alpha)$ | scalar in $[0, 1]$ |
| $\alpha$ | the Beta distribution's parameter (0.4 in the lab) | scalar |
| $\mathbf{M}$ | CutMix mask: 0 inside the pasted box, 1 outside | `(H, W)` |
| $\tilde{\mathbf{x}}$, $\tilde{\mathbf{y}}$ | the augmented image and its (soft) label | `(3, H, W)`, `(K,)` |

**Random resized crop.** Draw $s$ uniformly from a range (the lab: 0.35 to 1; torchvision's default is 0.08 to 1, VERIFY (as of
2026-12)), and $r$ log-uniformly from $[3/4, 4/3]$ (log-uniform so that 3/4 and 4/3 are equally likely). A crop of area $sHW$ with
width/height $= r$ has

$$w = \sqrt{sHW\,r}, \qquad h = \sqrt{sHW / r},$$

because $w \cdot h = sHW$ and $w / h = r$. Pick a random top-left corner where the box fits, cut it out and resize it to the network's input
size. If the box does not fit (a large $s$ with an extreme $r$), draw again.

**Brightness and contrast.** Brightness scales every pixel: $\tilde{x} = \operatorname{clip}(b\,x)$. Contrast pulls every pixel towards (or pushes it away
from) the image's grey mean: $\tilde{x} = \operatorname{clip}(g + c\,(x - g))$. $c < 1$ flattens the image, $c > 1$ sharpens the differences. $\operatorname{clip}$ keeps values in $[0, 1]$.

**Mixup.** Pick a partner $j$ for each image $i$ (a random permutation of the batch), draw $\lambda \sim \operatorname{Beta}(\alpha, \alpha)$, and set

$$\tilde{\mathbf{x}} = \lambda\mathbf{x}_i + (1 - \lambda)\mathbf{x}_j, \qquad \tilde{\mathbf{y}} = \lambda\mathbf{y}_i + (1 - \lambda)\mathbf{y}_j.$$

$\operatorname{Beta}(\alpha, \alpha)$ is a distribution on $[0, 1]$, symmetric around 0.5. With $\alpha = 1$ it is uniform; with $\alpha < 1$ it is U-shaped, so most $\lambda$ are near 0
or 1 (one image dominates) and strong blends are rarer. The lab measures it for $\alpha = 0.4$: about 24% of draws below 0.1,
24% above 0.9, 22% between 0.3 and 0.7.

**The loss for a soft label** is the same cross-entropy, now with a target that is not one-hot:
$\ell = -\sum_{k=1}^{K}\tilde{y}_k\log p_k$. Because $\tilde{\mathbf{y}}$ is a weighted sum and the sum over $k$ is linear,

$$\ell = -\sum_k\big(\lambda y_{i,k} + (1 - \lambda)y_{j,k}\big)\log p_k = \lambda\Big(-\sum_k y_{i,k}\log p_k\Big) + (1 - \lambda)\Big(-\sum_k y_{j,k}\log p_k\Big) = \lambda\,\ell(\mathbf{y}_i) + (1 - \lambda)\,\ell(\mathbf{y}_j).$$

So "cross-entropy with the mixed label" and "$\lambda$ times the loss against label $i$ plus $(1 - \lambda)$ times the loss against label $j$" are the same
number. `F.cross_entropy(logits, Y)` accepts a probability target `Y` of shape `(B, K)` directly.

The smallest possible value of this loss is not 0. It is reached when $\mathbf{p} = \tilde{\mathbf{y}}$, and then equals the entropy of the target,
$H(\tilde{\mathbf{y}}) = -\sum_k\tilde{y}_k\log\tilde{y}_k$ (A6.4). For a 0.6/0.4 label that is $-(0.6\log 0.6 + 0.4\log 0.4) = 0.673$. A Mixup run's training loss therefore stays well
above a plain run's, and that is expected, not a sign of underfitting.

**CutMix.** Draw $\lambda$ the same way and a box centre $(c_x, c_y)$ uniformly over the image. The box's half-width is
$\lfloor\tfrac12\sqrt{1 - \lambda}\,W\rfloor$ and its half-height $\lfloor\tfrac12\sqrt{1 - \lambda}\,H\rfloor$, so its area is about $(1 - \lambda)HW$. Clip the box to the image. Then

$$\tilde{\mathbf{x}} = \mathbf{M}\odot\mathbf{x}_i + (1 - \mathbf{M})\odot\mathbf{x}_j, \qquad \tilde{\mathbf{y}} = \lambda_{\text{adj}}\mathbf{y}_i + (1 - \lambda_{\text{adj}})\mathbf{y}_j, \qquad \lambda_{\text{adj}} = 1 - \frac{\text{box area}}{HW},$$

with $\mathbf{M}$ broadcast over the 3 channels. The label uses the *actual* box area after clipping, not $\lambda$: a box centred near a corner
loses most of its area, and the label must say how much of image $j$ is really there.

## Worked example by hand

**1. Random resized crop** of a 144×144 image ($HW = 20{,}736$) with $s = 0.5$, $r = 4/3$:
$w = \sqrt{20736 \times 0.5 \times 4/3} = \sqrt{13824} = 117.6 \to 118$, $h = \sqrt{20736 \times 0.5 / (4/3)} = \sqrt{7776} = 88.2 \to 88$. Check: $118 \times 88 = 10{,}384 \approx 0.5 \times 20{,}736$, and $118/88 = 1.34 \approx 4/3$. The top-left corner is
drawn from rows 0 to $144 - 88 = 56$ and columns 0 to $144 - 118 = 26$.

**2. Brightness and contrast** on one row of grey pixels $(0.2, 0.4, 0.6, 0.8)$, mean $g = 0.5$. Brightness $b = 1.2$: $(0.24, 0.48, 0.72, 0.96)$. Contrast
$c = 0.5$ on the original: $0.5 + 0.5 \times (-0.3, -0.1, 0.1, 0.3) = (0.35, 0.45, 0.55, 0.65)$, the same mean with half the spread.

**3. Mixup** of two 2×2 grey images $\mathbf{A} = \begin{pmatrix}1 & 1\\ 0 & 0\end{pmatrix}$ (class 0) and $\mathbf{B} = \begin{pmatrix}0 & 0.5\\ 1 & 0.5\end{pmatrix}$ (class 2), $K = 3$, $\lambda = 0.7$:

$$0.7\mathbf{A} + 0.3\mathbf{B} = \begin{pmatrix}0.7 + 0 & 0.7 + 0.15\\ 0 + 0.3 & 0 + 0.15\end{pmatrix} = \begin{pmatrix}0.7 & 0.85\\ 0.3 & 0.15\end{pmatrix}, \qquad \tilde{\mathbf{y}} = 0.7(1, 0, 0) + 0.3(0, 0, 1) = (0.7, 0, 0.3).$$

Suppose the network outputs logits $(2, 0, 1)$. Softmax: $e^2 = 7.389$, $e^0 = 1$, $e^1 = 2.718$, sum $11.107$, so $\mathbf{p} = (0.6652, 0.0900, 0.2447)$. Loss:
$-(0.7\log 0.6652 + 0 + 0.3\log 0.2447) = -(0.7 \times (-0.4076) + 0.3 \times (-1.4076)) = 0.2853 + 0.4223 = 0.7076$. The other way: $\ell(\text{class 0}) = 0.4076$, $\ell(\text{class 2}) = 1.4076$, and $0.7 \times 0.4076 + 0.3 \times 1.4076 = 0.7076$.

**4. CutMix** on 4×4 images with $\lambda = 0.75$: $\tfrac12\sqrt{0.25} = 0.25$, half-sides $\lfloor 0.25 \times 4\rfloor = 1$. Centre $(c_x, c_y) = (2, 1)$: the box spans columns 1 to 3 and rows 0 to 2
(end excluded), area 4, $\lambda_{\text{adj}} = 1 - 4/16 = 0.75$. Centre $(0, 0)$: clipped to columns 0–1 and rows 0–1, area 1, $\lambda_{\text{adj}} = 1 - 1/16 = 0.9375$. Using $\lambda = 0.75$ in the second case
would claim 25% of image $j$ when only 6% is there.

```text
== worked example by hand ==
random resized crop of a 144x144 image, scale 0.5, ratio 4/3: w = round(sqrt(20736 x 0.5 x 4/3)) = 118, h = round(sqrt(20736 x 0.5 / (4/3))) = 88
brightness x1.2 on [0.2, 0.4, 0.6, 0.8]: [0.24, 0.48, 0.72, 0.96]
contrast  x0.5 on [0.2, 0.4, 0.6, 0.8] (image mean 0.5): [0.35, 0.45, 0.55, 0.65]
mixup, lambda 0.7: 0.7 A + 0.3 B = [[0.7, 0.85], [0.3, 0.15]]
mixed label [0.7, 0.0, 0.3]; logits [2, 0, 1] -> p = [0.6652, 0.09, 0.2447]
soft-target CE = 0.7076; 0.7 CE(class 0) + 0.3 CE(class 2) = 0.7076
cutmix on 4x4, lambda 0.75, centre (x=2, y=1): box x 1-3, y 0-2, area 4, adjusted lambda 0.7500
cutmix on 4x4, lambda 0.75, centre (x=0, y=0): box x 0-1, y 0-1, area 1, adjusted lambda 0.9375
```

## Key plot

![Left: a grid of twelve training images. Row 1, basic augmentation: cropped, flipped and colour-jittered pets with labels like Birman 1.00. Row 2, Mixup with lambda 0.6: two pets blended, labelled Birman 0.60 and beagle 0.40; the fourth pairs a Birman with another Birman and keeps the label Birman 1.00. Row 3, CutMix: a rectangle from another pet pasted in the middle, labelled 0.61 and 0.39. Right: validation accuracy over 5 epochs for no augmentation, basic, basic plus Mixup and basic plus CutMix, all between 0.75 and 0.86, with CutMix lowest at the end](img/d2_2_augmentations_ablation.png)

Left: what the network trains on. Mixing two images of the same class (last column) leaves the label unchanged. Right:
the ablation. The curves cross each other several times; the final spread between none, basic and Mixup is 2.5 points,
one standard error. Only CutMix is clearly lower after 5 epochs, for reasons discussed below.

## From scratch in NumPy

The transforms work on PyTorch tensors (the arithmetic is the same as in NumPy; tensors avoid a conversion per batch).
Images are stored as `uint8` at 144×144; every training batch gets a fresh random draw, and evaluation uses a fixed centre
crop:

```python
def basic_augment(X, gen):                  # uint8 (B, 3, 144, 144) -> float (B, 3, 128, 128)
    return color_jitter(hflip(random_resized_crop(X, 128, gen), gen), gen)

def center(X):                              # the only transform validation and test ever see
    o = (144 - 128) // 2
    return X[:, :, o:o + 128, o:o + 128].float() / 255
```

```text
== basic transforms from scratch ==
basic_augment: (8, 3, 144, 144) uint8 -> (8, 3, 128, 128) float, range [0.000, 1.000]
same 8 images, second draw: mean |difference| 0.2157 (a new random view every epoch)
flip, brightness and contrast match torchvision.transforms.v2.functional: OK
```

**Mixup and CutMix** take the batch, a permutation that picks each image's partner, and $\lambda$ (or the box), and return the
mixed images and soft labels `(B, K)`:

```python
def mixup(X, y, lam, perm):
    Y = F.one_hot(y, K).float()
    return lam * X + (1 - lam) * X[perm], lam * Y + (1 - lam) * Y[perm]

def cutmix(X, y, box, perm):
    x1, y1, x2, y2 = box
    Xm = X.clone()
    Xm[:, :, y1:y2, x1:x2] = X[perm][:, :, y1:y2, x1:x2]
    lam_adj = 1 - (x2 - x1) * (y2 - y1) / (X.shape[2] * X.shape[3])
    Y = F.one_hot(y, K).float()
    return Xm, lam_adj * Y + (1 - lam_adj) * Y[perm]
```

## With PyTorch

**The check against torchvision.** `torchvision.transforms.v2.MixUp` and `CutMix` (VERIFY (as of 2026-12): the API) pair image $i$ with image $i - 1$
(a roll of the batch by one, so the batch must already be shuffled) and draw $\lambda$, then the box centre, from PyTorch's global
random generator. The lab's sampler draws in the same order; with the same seed, both must produce identical images
and labels:

```text
== Mixup and CutMix from scratch, checked against torchvision.transforms.v2 ==
trial 0: mixup lambda 0.0635 | cutmix lambda 0.9962, box x 86-92 y 8-14, label weight kept 0.9978
trial 1: mixup lambda 0.5353 | cutmix lambda 0.9983, box x 58-62 y 93-97, label weight kept 0.9990
trial 2: mixup lambda 0.0302 | cutmix lambda 0.9932, box x 43-53 y 87-97, label weight kept 0.9939
Mixup and CutMix (images and soft labels) match torchvision.transforms.v2: OK
soft-target cross-entropy matches F.cross_entropy with probability targets: OK
Beta(0.4, 0.4) lambdas: 23.9% below 0.1, 23.9% above 0.9, 22.3% in 0.3-0.7
```

The three CutMix draws all landed near $\lambda = 1$ (tiny boxes): that is the U-shaped $\operatorname{Beta}(0.4, 0.4)$ at work. With $\alpha = 1$ boxes are larger on average.

**The ablation.** Four settings, everything else identical: the D2.1 split, pretrained ResNet-18 with `conv1`–`layer3` frozen (in eval
mode) and `layer4` + a new head training (backbone $10^{-4}$, head $10^{-3}$, cosine), the same batch order, 5 epochs, one seed. Validation uses
the centre crop in every setting. Mixed images are normalized *after* mixing, so both images in a blend are on the same
scale.

```text
== ablation: none, basic, basic + Mixup, basic + CutMix ==
none            seed 0  train loss 0.828 0.150 0.062 0.036 0.028
                        val acc    0.795 0.840 0.840 0.835 0.830
basic           seed 0  train loss 0.904 0.362 0.296 0.232 0.250
                        val acc    0.805 0.835 0.810 0.850 0.855
basic + Mixup   seed 0  train loss 1.275 0.864 0.704 0.856 0.829
                        val acc    0.805 0.825 0.820 0.855 0.850
basic + CutMix  seed 0  train loss 1.361 1.101 0.989 0.980 1.064
                        val acc    0.755 0.830 0.815 0.800 0.795
one validation image = 0.5 points; standard error near 0.8 = 2.8 points; seeds per setting: 1
final val acc  none            0.830 (1 seed, no spread)
final val acc  basic           0.855 (1 seed, no spread)
final val acc  basic + Mixup   0.850 (1 seed, no spread)
final val acc  basic + CutMix  0.795 (1 seed, no spread)
```

How to read it honestly:

- **Without augmentation the model memorizes the training set**: training loss 0.028 by epoch 5. Augmentation keeps it higher
  (0.25 with basic): the model is never shown the same pixels twice. That is the regularization effect, clearly visible.
- **Whether that turns into better validation accuracy is not settled by this run.** Basic beats none by 2.5 points: 5 images
  out of 200, under one standard error. A different seed could flip the order. To make the claim you need several seeds
  (P5 asks for 3 with a GPU) and a larger validation set. Report "basic 0.855, none 0.830, 1 seed, difference within
  noise", not "augmentation gives +2.5 points".
- **The Mixup training loss stays near 0.8**, far above the plain runs, and it is supposed to. Its floor is the entropy of
  the soft targets (0.673 for a 0.6/0.4 label), so comparing training losses across these settings means nothing.
- **CutMix is 6 points behind after 5 epochs.** Two plausible reasons, which the lab does not separate: CutMix is a strong
  regularizer that typically needs many more epochs to pay off (published recipes train for hundreds), and with
  128-pixel pet photos the pasted box often covers the face, which is most of the evidence for a breed, while the label
  still claims ~70% of the original class. A GPU run with 30+ epochs and 3 seeds is how you would find out.

## In practice

- **When to use it:** always, on the training set of any vision model, with transforms you can argue preserve the label.
  Start with random resized crop + horizontal flip (if valid) + mild colour jitter. Add Mixup or CutMix when you train
  long enough to overfit (many epochs, a large model) or when calibrated probabilities matter. For small data and short
  fine-tuning, basic augmentation is usually enough.
- **Failure modes:**
  - *Augmenting validation or test:* the metric changes between evaluations of the same model. Notice it by evaluating
    the same model twice; fix it with separate train and eval transforms (the eval one has nothing random).
  - *Label-changing transforms:* a flipped digit, a rotated "6", colour jitter on colour-defined classes. Notice it by
    looking at a grid of augmented images with their labels (the key plot's left panel) before training.
  - *Mixing images but not labels* (or with a different permutation for each): the loss trains towards the wrong
    answer. Notice it by printing a few rows of the soft label matrix; each row should sum to 1 with two non-zero entries.
  - *Augmenting before splitting* (making five augmented copies of each image, then splitting): copies of the same photo
    land in train and validation, which is leakage (B1.4). Split first, augment the training split on the fly.
  - *Too strong:* crops so small the object is gone, colour shifts beyond anything real. Training loss stays high and
    validation suffers. Weaken the ranges.
  - *Concluding from one run:* see the ablation above.
- **Defaults that work:** `v2.RandomResizedCrop(size, scale=(0.35, 1.0))` (the 0.08 default is aggressive for small datasets),
  `v2.RandomHorizontalFlip()`, `v2.ColorJitter(0.3, 0.3, 0.3)`, then `v2.ToDtype(torch.float32, scale=True)` and `v2.Normalize(mean, std)`; for evaluation `v2.Resize`
  + `v2.CenterCrop` + the same `ToDtype` and `Normalize`. Mixup $\alpha = 0.2$–$0.4$ or CutMix $\alpha = 1.0$, applied per batch after the DataLoader (`v2.RandomChoice([v2.MixUp(...), v2.CutMix(...)])`, VERIFY (as of 2026-12)).
  Stronger policies (RandAugment, TrivialAugment) exist in torchvision for long training runs.

## Exercises

Save your work to `my-work/D/d2_2_data_augmentation.md` (or `.py`) and ask for a review.

1. **By hand:** (a) A random resized crop of a 224×224 image draws $s = 0.25$ and $r = 3/4$. Give $w$, $h$ and the range of valid top-left corners.
   (b) Apply brightness $b = 0.8$ then contrast $c = 1.5$ to the grey pixels $(0.1, 0.3, 0.5, 0.9)$ (compute $g$ after the brightness step; remember the clip).
   (c) Mixup with $\lambda = 0.25$ of a "cat" (class 1) and a "dog" (class 0), $K = 2$: give the soft label; for predicted probabilities $\mathbf{p} = (0.4, 0.6)$, compute
   the loss both ways, and the lowest loss any prediction could achieve. (d) CutMix on 10×10 images with $\lambda = 0.64$: give the
   half-sides, the box and $\lambda_{\text{adj}}$ for centres $(5, 5)$ and $(9, 2)$.
2. **Code (find the bugs):** A colleague's training script contains:

   ```python
   train_tf = v2.Compose([v2.RandomResizedCrop(128, scale=(0.35, 1.0)), v2.RandomHorizontalFlip(),
                          v2.ColorJitter(0.3, 0.3), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])
   val_tf = train_tf  # same preprocessing everywhere, for consistency

   # "more data": 5 augmented copies of every image, then the usual split
   X_big = torch.stack([train_tf(x) for x in X_all for _ in range(5)])
   y_big = torch.tensor(y_all).repeat_interleave(5)
   X_tr, X_va, y_tr, y_va = train_test_split(X_big, y_big, test_size=0.2, random_state=0)

   for X, y in loader:  # inside the epoch loop
       lam = float(torch.distributions.Beta(0.4, 0.4).sample())
       X = lam * X + (1 - lam) * X[torch.randperm(len(X))]
       loss = F.cross_entropy(model(X), y)
   ```

   (a) Name every bug and what it does to the training or to the reported numbers. (b) Demonstrate two of them with numbers
   on the lab's data, cheaply: using frozen ResNet-18 embeddings and logistic regression (D2.1), show what the
   "5 copies, then split" protocol does to validation accuracy compared with a correct split; and evaluate one trained
   classifier on a validation set passed through `train_tf` five times, reporting the five accuracies next to the
   deterministic one. (c) Write the corrected pipeline.
3. **Think:** You are building a classifier for photos of handwritten forms' checkboxes (ticked, crossed, empty), taken by
   phone in warehouses. Which augmentations would you use and which would you avoid, and why? Your manager asks for a
   one-line answer to "does Mixup help us?" after you ran one seed of each setting and Mixup scored 1.5 points higher on 300
   validation images. What do you answer, and what would you run to give a real answer within a day of GPU time?

## Takeaways

1. Augmentation applies random, label-preserving transforms to the training images in every epoch, so the model learns
   invariances you know hold and cannot memorize pixels; which transforms are valid depends on the domain.
2. Mixup blends two images and their labels with $\lambda \sim \operatorname{Beta}(\alpha, \alpha)$; CutMix pastes a box and weights the labels by the box's real area.
   The loss with a soft label equals $\lambda\ell(\mathbf{y}_i) + (1 - \lambda)\ell(\mathbf{y}_j)$, and its minimum is the target's entropy, not 0.
3. Augment the training set only, on the fly, after splitting. Validation and test get one deterministic transform.
4. Augmentation clearly raises the training loss (0.028 → 0.25 here); whether it raises validation accuracy has to be measured
   with an ablation over several seeds, and small gaps (2–3 points on 200 images) are noise.
5. Strong mixing (CutMix) needs long training to pay off; on a 5-epoch fine-tune it can hurt.

**What builds on this:** [D2.5](d2_5_vision_error_analysis.md) (augmentation as one fix for a background shortcut); P5 (the
augmentation ablation with 3 seeds); [D2.3](d2_3_object_detection.md) (geometric augmentation must move the boxes too);
G1.4 (diffusion models are trained on augmented images too, and flips are the usual choice); J1.3 (data augmentation
for text is much harder, because few transforms preserve meaning).

**References:** H. Zhang, M. Cisse, Y. N. Dauphin, D. Lopez-Paz, "mixup: Beyond Empirical Risk Minimization", ICLR 2018,
arXiv:1710.09412 (VERIFY link). S. Yun, D. Han, S. J. Oh, S. Chun, J. Choe, Y. Yoo, "CutMix: Regularization Strategy to
Train Strong Classifiers with Localizable Features", ICCV 2019, arXiv:1905.04899 (VERIFY link). C. Shorten, T. M.
Khoshgoftaar, "A survey on Image Data Augmentation for Deep Learning", Journal of Big Data, 2019 (VERIFY link). torchvision
documentation, "How to use CutMix and MixUp" (VERIFY link: https://pytorch.org/vision/stable/auto_examples/transforms/plot_cutmix_mixup.html).
