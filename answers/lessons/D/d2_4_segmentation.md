# Answer key: D2.4 Segmentation: semantic versus instance, U-Net, Dice and IoU

Lesson: [`lessons/D/d2_4_segmentation.md`](../../../lessons/D/d2_4_segmentation.md)

## Exercise 1 (by hand)

**Solution.**

(a) The true 3×3 block occupies columns 1–3, the prediction columns 2–4 (rows 1–3 in both). Overlap: columns 2–3, 3 rows,
so **TP = 6**. Predicted but not true: column 4, **FP = 3**. True but not predicted: column 1, **FN = 3**.
**TN** $= 25 - 6 - 3 - 3 = 13$.
Pixel accuracy $(6 + 13)/25 = $ **0.76**. IoU $6/(6 + 3 + 3) = $ **0.5**. Dice $12/(12 + 3 + 3) = 2/3 = $ **0.667**.
A one-pixel shift of a small object halves its IoU; on a 3-pixel-wide object, one pixel is a third of the width.

(b) Dice $= 2\,\text{IoU}/(1 + \text{IoU}) = 1/1.5 = $ **0.667** (it matches (a)). Inverting, $\text{IoU} = \text{Dice}/(2 - \text{Dice})$,
so Dice 0.9 gives IoU $0.9/1.1 = $ **0.818**. Dice is always ≥ IoU (equal only at 0 and 1), so a paper reporting Dice
and one reporting IoU cannot be compared without converting.

(c) $(7 - 1) \cdot 2 - 2 \cdot 1 + 3 = $ **13**. To get 14 you need `output_padding=1`, which adds one row and one column
on one side. The parameter exists because the forward convolution is many-to-one in size: a stride-2 conv with
$k = 3$, $p = 1$ maps both 13×13 and 14×14 inputs to 7×7 ($\lfloor (n + 2 - 3)/2 \rfloor + 1 = 7$ for both), so its
"inverse" cannot know which size you want and you have to say.

(d) With $c = 16$, `dec3` produces $4c = 64$ channels. With skips its input is the upsampled 64 channels concatenated
with `enc3`'s 64, so 128.

| Layer | With skips | Without skips |
|---|---|---|
| conv 1 ($c_\text{in} \cdot c_\text{out} \cdot 9$) | $128 \cdot 64 \cdot 9 = 73{,}728$ | $64 \cdot 64 \cdot 9 = 36{,}864$ |
| BatchNorm 1 ($2 \cdot 64$) | 128 | 128 |
| conv 2 | $64 \cdot 64 \cdot 9 = 36{,}864$ | 36,864 |
| BatchNorm 2 | 128 | 128 |
| **Total** | **110,848** | **73,984** |

Check against the lab: the whole-network difference is $482{,}737 - 434{,}353 = 48{,}384$, which is the first-conv
difference summed over the three decoder blocks: $64 \cdot 64 \cdot 9 + 32 \cdot 32 \cdot 9 + 16 \cdot 16 \cdot 9 = 36{,}864 + 9{,}216 + 2{,}304 = 48{,}384$.
Only the first conv of each block sees the concatenation; the second conv and the BatchNorms are the same size.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) TP, FP, FN, TN all correct | 2 |
| (a) Accuracy, IoU, Dice correct | 2 |
| (b) Both conversions, using Dice $= 2\,\text{IoU}/(1 + \text{IoU})$ and its inverse | 2 |
| (c) 13, output_padding = 1, and the many-to-one reason | 3 |
| (d) 110,848 and 73,984, with only the first conv changing | 3 |

**Likely mistakes:**

- (a) Counting TN as $25 - 6 = 19$ (forgetting to remove FP and FN), or computing Dice as $6/9$ (that is the
  precision, not Dice).
- (b) Assuming Dice and IoU are linearly related (e.g. "Dice is 1.2× IoU").
- (c) Using the conv formula $\lfloor (n + 2p - k)/s \rfloor + 1$ instead of the transposed one, or answering
  "output_padding pads with zeros around the output" (it only resolves the size; the extra row is computed, not zero).
- (d) Giving the second conv 128 input channels too, adding a bias to each conv (the lab uses `bias=False` because
  BatchNorm's shift makes it redundant), or forgetting the BatchNorm parameters.

## Exercise 2 (code)

**Solution:** [`d2_4_segmentation_ex2.py`](d2_4_segmentation_ex2.py), using the lab's cached data, split, U-Net, seed and recipe.
The BCE row reproduces the lab's numbers exactly, which is the check that nothing else changed.

```text
== 2(a) BCE against BCE + soft Dice (same U-Net, data, seed, 10 epochs) ==
BCE         val pixel acc 0.8596  IoU 0.7148  Dice 0.8337  boundary-band acc 0.6977  predicted fg fraction 0.413 (true 0.431)
BCE + Dice  val pixel acc 0.8582  IoU 0.7056  Dice 0.8274  boundary-band acc 0.6998  predicted fg fraction 0.391 (true 0.431)

== 2(b) per-image IoU and Dice against foreground fraction ==
BCE         dataset-level IoU 0.7148  | per-image IoU mean 0.7078, median 0.7433, 10th percentile 0.4953, images with IoU < 0.5: 22 of 200  | per-image Dice mean 0.8168
BCE + Dice  dataset-level IoU 0.7056  | per-image IoU mean 0.7055, median 0.7430, 10th percentile 0.4833, images with IoU < 0.5: 22 of 200  | per-image Dice mean 0.8158
mean per-image IoU by foreground fraction:
  fg 0.00-0.20 ( 20 images): BCE 0.5155  BCE + Dice 0.5583
  fg 0.20-0.35 ( 48 images): BCE 0.6710  BCE + Dice 0.7010
  fg 0.35-0.50 ( 64 images): BCE 0.7351  BCE + Dice 0.7259
  fg 0.50-1.00 ( 68 images): BCE 0.7648  BCE + Dice 0.7326
BCE         correlation of per-image IoU with foreground fraction: 0.352
BCE + Dice  correlation of per-image IoU with foreground fraction: 0.202
5 worst images for BCE (val index, fg fraction, IoU BCE, IoU BCE + Dice): 124 0.000 0.000 0.000; 84 0.197 0.214 0.392; 101 0.124 0.272 0.324; 97 0.114 0.282 0.341; 31 0.880 0.300 0.444
```

**(a) The result.** On this dataset, adding Dice did *not* improve the headline numbers: dataset-level IoU 0.706 against
0.715, boundary accuracy 0.700 against 0.698. Both gaps are within what a different seed would move (one seed, 200
images). That is the honest answer: Dice loss is not a free upgrade. It helps when the foreground is a small fraction of
the pixels, because BCE averages over all pixels and is dominated by the easy background, while Dice is a ratio over
the foreground. Here the pets cover 43% of each image, so the classes are nearly balanced and BCE already gets enough
signal.

**(b) Where it does matter.** Split by foreground fraction, the picture changes. For the 20 images where the pet is
under 20% of the frame, BCE + Dice gets mean IoU 0.558 against 0.516; for the 68 images where it is over half the frame,
BCE wins, 0.765 against 0.733. The per-image Dice loss gives every image equal weight whatever the pet's size, so it
trades accuracy on big pets for accuracy on small ones. The correlation of IoU with foreground fraction drops from
0.35 to 0.20. The dataset-level IoU hides this twice: it pools pixels, so big pets dominate it, and a single number
cannot show that the 10% worst images (IoU < 0.5) are mostly the small ones. Image 124 has (almost) no foreground in
its mask; the model predicted some pet pixels, so its IoU is 0 under either loss. Check how your metric treats such
images (the lab's convention: empty prediction and empty mask = 1; anything predicted on an empty mask = 0) because
one such image moves a per-image mean by half a point. Image 31 is the opposite failure: a pet filling 88% of the frame
that the model mostly misses; look at it before blaming the loss (a close-up crop with no background context, or a
mislabelled trimap).

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) A correct soft Dice: sigmoid probabilities, not thresholded masks; a smoothing term or an empty-mask guard | 3 |
| (a) Same data, split, seed and epochs as the lab; BCE run reproduces the lab's numbers | 2 |
| (a) Reports IoU, Dice and boundary accuracy for both, and says honestly whether the gap exceeds noise | 2 |
| (b) Per-image IoU and Dice, with a stated convention for empty masks | 2 |
| (b) Plot or binned table of per-image IoU against foreground fraction for both losses | 2 |
| (b) Explains the trade (small pets better, large pets worse) and why the pooled IoU hides it | 3 |

**Likely mistakes:**

- Thresholding the prediction before the Dice loss (`(logits > 0).float()`): the gradient is zero almost everywhere
  and the Dice term does nothing.
- Computing the Dice loss over the whole batch as one big mask, then claiming it equalizes images; it then
  weights big pets more, like BCE. Per image or per batch is a real design choice; say which you used.
- Concluding "Dice is better" or "Dice is worse" from the pooled IoU of a single seed.
- Averaging per-image IoU and calling it "the IoU" without saying it differs from the pooled one (0.708 against
  0.715 here).

## Exercise 3 (think)

**Strong answer:** Pixel accuracy 99.2% says almost nothing: if the tumour is under 1% of the slice, predicting
"no tumour" everywhere already scores over 99%. Ask for the accuracy of a predict-nothing baseline on the same slices.
For "mean IoU 0.81", ask: mean over which classes (if background is one of two classes, its IoU near 0.99 lifts the
mean; the tumour IoU alone could be 0.63); averaged how (pooled pixels over the test set, per slice, or per patient:
pooled favours large tumours, per slice is dominated by many easy slices); and what happens on slices with no tumour
(scored as 1, which inflates the mean if most slices are empty, excluded, or 0 on a false alarm). Also ask whether the
test patients were separate from the training patients (slices of one patient are not independent; a slice-level split
leaks), and which scanners and sites they came from. For volume measurement, the decision quantity is the volume, so
report the volume error per patient: the absolute and relative error of the predicted volume against the
annotated one, with a Bland–Altman plot (bias and limits of agreement), plus per-patient Dice to show the
segmentation is in the right place. A model with lower Dice can be better for volume if its errors cancel: a mask
that is shifted by a pixel or has a slightly wrong boundary but the right total size gives a nearly exact volume with a
mediocre Dice, while a model that is accurate on most of the tumour but systematically under-segments the rim gets a
good Dice and a biased volume. Bias matters more than scatter when the volume is compared across visits to judge
growth.

**Weak answer:** "99.2% accuracy and IoU 0.81 are both high, so the model is good; I would report Dice because it is
the standard metric in medical imaging." It accepts pixel accuracy on a 1% foreground, does not ask how IoU was
averaged or how empty slices were scored, and picks the metric by convention instead of by the decision (volume).

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Pixel accuracy meaningless at < 1% foreground; asks for the trivial baseline | 1 |
| Mean IoU: which classes, how averaged (pooled / per slice / per patient), empty-slice convention | 3 |
| Patient-level split and site/scanner shift | 1 |
| Reports volume error per patient (bias and spread, e.g. Bland–Altman), with Dice as a secondary check | 2 |
| Explains how lower Dice can coexist with a better volume (errors that cancel vs systematic under-segmentation) | 1 |

## Scoring

Total 34 pts. Pass ≥ 70% (24 pts). Topic ids to revisit for each lost criterion: segmentation metrics and the U-Net
(D2.4); precision, recall and F1 (B4.1); class imbalance and per-group metrics (B4.6); transposed convolutions and
convolution arithmetic (D1.1).
