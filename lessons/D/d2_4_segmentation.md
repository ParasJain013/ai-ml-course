# D2.4 Segmentation: semantic versus instance, U-Net, Dice and IoU

**Core** · Part D, week D2 (course week 18) · ~2.5 h · Lab:
[`labs/D/d2_4_segmentation.py`](../../labs/D/d2_4_segmentation.py)

## Why it matters

A box says "there is a tumour roughly here". A surgeon planning a cut, a robot grasping a part, or a photo app removing a
background needs the exact outline: which pixels belong to the object. That is **segmentation**: a label for every
pixel. It powers medical imaging (organ and lesion outlines), autonomous driving (road, pavement, pedestrian), satellite
analysis (buildings, fields), and the "cut out the subject" button on your phone. It also has its own metric traps: on
an image that is 95% background, a model that predicts "background" everywhere is 95% accurate and completely useless.
This lesson builds the metrics, the U-Net (the standard segmentation architecture, and later the core of diffusion
models in G1.4), and shows what its skip connections are for.

## Prerequisite check

- Can you explain why accuracy misleads on imbalanced classes, and what precision, recall and F1 measure? If not, revisit
  [B4.4](../B/b4_4_class_imbalance.md) and [B4.1](../B/b4_1_classification_metrics.md).
- Can you compute the output size of a convolution and a pooling layer? If not, revisit [D1.1](d1_1_convolution.md) and
  [D1.2](d1_2_pooling_cnn_pytorch.md).
- Can you say what a residual (skip) connection adds to a network? If not, revisit [D1.3](d1_3_lenet_to_resnet.md).
- Can you write a training loop with `binary_cross_entropy_with_logits`? If not, revisit [C2.2](../C/c2_2_dataset_dataloader_training_loop.md)
  and [C1.4](../C/c1_4_stable_softmax_cross_entropy.md).
- Can you compute IoU of two boxes? If not, revisit [D2.3](d2_3_object_detection.md).

## Intuition

**Three levels of "where".** Classification: one label per image. Detection: a box per object. Segmentation: a label per
pixel, in two flavours:

- **Semantic segmentation** labels each pixel with a class ("person", "road", "sky"). Two people standing side by side
  become one "person" region; it does not count them.
- **Instance segmentation** gives each object its own mask: person 1, person 2. It is detection plus a mask per box.
  (**Panoptic segmentation** combines both: instances for countable things, classes for stuff like road and sky.)

**Semantic segmentation is classification at every pixel.** The network outputs a score map the same height and width as
the image, one channel per class (one channel for foreground versus background, as in the lab), and the loss is the
average per-pixel cross-entropy. The difficulty is architectural: a classification CNN shrinks the image (D1.2) to get
large receptive fields and abstract features, and you need a full-resolution answer.

**The encoder–decoder.** An *encoder* (an ordinary CNN) shrinks a 64×64 image to an 8×8 grid of rich features: each cell
"knows" there is a cat around here. A *decoder* grows it back to 64×64 with **transposed convolutions** (learned
upsampling). But an 8×8 grid cannot remember where exactly the ear's edge was: the decoder has to guess fine detail from
coarse features, and it produces smooth blobs.

**The U-Net's skip connections** fix that. At each resolution, the decoder concatenates the encoder's feature map of the
same size (before it was pooled away) to its own upsampled map. The encoder map carries the "where exactly" (edges at
pixel precision); the upsampled map carries the "what" (this region is cat). Drawn with the encoder going down on the
left and the decoder coming up on the right, the network looks like a U, hence the name.

**Metrics.** **Pixel accuracy** counts correct pixels and inherits accuracy's imbalance problem. **IoU** (intersection over
union, exactly D2.3's formula applied to pixel sets instead of rectangles) and the **Dice coefficient** look only at the
foreground: how much do the predicted and true object regions overlap? Predicting "background everywhere" gives IoU and
Dice of 0, whatever the pixel accuracy.

> **Bridge:** a U-Net decoder with skip connections is like a summary report that links back to the raw logs. The
> summary (the bottleneck) says "the outage was in the payments service around 14:00"; the links (the skips) let you
> recover the exact timestamps. Without the links, you would have to reconstruct the timestamps from the summary,
> and you would get them roughly right at best. **Where it breaks:** report links are exact lookups; a U-Net learns how
> much to trust each skip, and nothing forces it to use them well.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{X}$ | one image | `(3, H, W)` |
| $\mathbf{Y}$ | true mask, 1 = foreground | `(H, W)`, values in $\{0, 1\}$ |
| $\hat{\mathbf{Y}}$ | predicted mask | `(H, W)`, values in $\{0, 1\}$ |
| $\mathbf{Z}$ | predicted logits, one per pixel | `(H, W)` |
| $\text{TP}, \text{FP}, \text{FN}, \text{TN}$ | pixel counts: predicted and true foreground, predicted only, true only, neither | ints |
| $n$, $k$, $s$, $p$ | input size, kernel size, stride, padding of a (transposed) convolution | ints |

**Pixel metrics.** Count over all $HW$ pixels (and over all images of a set, in the lab: one big confusion matrix):

$$\text{pixel accuracy} = \frac{\text{TP} + \text{TN}}{HW}, \qquad \text{IoU} = \frac{\text{TP}}{\text{TP} + \text{FP} + \text{FN}} = \frac{|\hat{\mathbf{Y}} \cap \mathbf{Y}|}{|\hat{\mathbf{Y}} \cup \mathbf{Y}|}, \qquad \text{Dice} = \frac{2\,\text{TP}}{2\,\text{TP} + \text{FP} + \text{FN}} = \frac{2|\hat{\mathbf{Y}} \cap \mathbf{Y}|}{|\hat{\mathbf{Y}}| + |\mathbf{Y}|}.$$

TN appears only in pixel accuracy. That is the whole difference: background pixels that both agree on inflate accuracy and
are ignored by IoU and Dice.

**Dice is the F1 score of the pixels.** With precision $P = \text{TP}/(\text{TP} + \text{FP})$ and recall $R = \text{TP}/(\text{TP} + \text{FN})$ (B4.1), $F_1 = 2PR/(P + R)$. Write
$D_P = \text{TP} + \text{FP}$ and $D_R = \text{TP} + \text{FN}$. Then $2PR = 2\,\text{TP}^2/(D_P D_R)$ and $P + R = \text{TP}(D_R + D_P)/(D_P D_R)$, so the $D_P D_R$ cancels and
$F_1 = 2\,\text{TP}/(D_R + D_P) = 2\,\text{TP}/(2\,\text{TP} + \text{FP} + \text{FN})$, which is Dice. And IoU is the **Jaccard index**. So scikit-learn's `f1_score` and `jaccard_score` on flattened masks
compute them, which the lab uses as its check.

**Dice and IoU are tied together.** Write $a = \text{TP}$ and $b = \text{FP} + \text{FN}$. Then $\text{IoU} = a/(a + b)$ and $\text{Dice} = 2a/(2a + b)$. Solve the first for $b = a(1 - \text{IoU})/\text{IoU}$ and substitute:

$$\text{Dice} = \frac{2a}{2a + a(1 - \text{IoU})/\text{IoU}} = \frac{2\,\text{IoU}}{2\,\text{IoU} + 1 - \text{IoU}} = \frac{2\,\text{IoU}}{1 + \text{IoU}}.$$

Dice is always $\ge$ IoU (equal only at 0 and 1), and both rank models the same way on a single image; report one consistently.
(Averaged per image, the two rankings can differ slightly.)

**The loss.** Per pixel, binary cross-entropy on the logit $Z_{ij}$ (C1.4), averaged over all pixels:
$\mathcal{L} = -\frac{1}{HW}\sum_{i,j}\big[Y_{ij}\log\sigma(Z_{ij}) + (1 - Y_{ij})\log(1 - \sigma(Z_{ij}))\big]$. It has the same imbalance weakness as accuracy (background pixels dominate the sum),
so for small objects people add a **soft Dice loss**, $1 - \frac{2\sum p_{ij}Y_{ij}}{\sum p_{ij} + \sum Y_{ij}}$ with $p_{ij} = \sigma(Z_{ij})$, which is differentiable because it uses probabilities
instead of hard predictions. At test time, the predicted mask is $\hat{Y}_{ij} = [Z_{ij} > 0]$ (logit above 0 means probability above 0.5).

**Transposed convolution.** An ordinary convolution with stride 2 maps each output pixel to a window of inputs. A
transposed convolution does the reverse: each *input* pixel stamps a copy of the kernel, scaled by its value, onto the
output, at positions $s$ apart, and overlapping stamps add. Output size:

$$n_{\text{out}} = (n - 1)s - 2p + k.$$

Why: the $n$ stamps start at positions $0, s, 2s, \dots, (n - 1)s$, and the last one is $k$ wide, so together they cover
$(n - 1)s + k$ pixels; padding $p$ in a transposed convolution *removes* $p$ pixels from each side of that (the reverse of
an ordinary convolution, where it adds them).

It is the gradient of a strided convolution with respect to its input (D1.1's backward pass), which is where the name comes
from. With $k = s = 2$, $p = 0$ the stamps tile without overlap and the size exactly doubles: $(n - 1) \cdot 2 + 2 = 2n$.

**The U-Net shapes** in the lab, for a 64×64 input and base width $c = 16$: each encoder level runs two 3×3 convolutions (padding 1, size kept)
and then a 2×2 max pool (size halved); channels double at each level. Each decoder level runs a 2×2 stride-2 transposed
convolution (size doubled, channels halved), concatenates the encoder map of the same size (channels double again), and
runs two 3×3 convolutions back down to the level's width. A final 1×1 convolution maps $c$ channels to one logit per pixel.

## Worked example by hand

**Metrics on a 4×4 mask.** True foreground: the central 2×2 block, 4 pixels. Predicted: three of those four plus one pixel to the
right of the block.

$$\mathbf{Y} = \begin{pmatrix}0&0&0&0\\0&1&1&0\\0&1&1&0\\0&0&0&0\end{pmatrix}, \qquad \hat{\mathbf{Y}} = \begin{pmatrix}0&0&0&0\\0&1&1&1\\0&1&0&0\\0&0&0&0\end{pmatrix}.$$

TP = 3 (both 1), FP = 1 (the extra pixel at row 1, column 3), FN = 1 (the missed pixel at row 2, column 2), TN = $16 - 3 - 1 - 1 = 11$.
Pixel accuracy $= 14/16 = 0.875$. IoU $= 3/(3 + 1 + 1) = 0.6$. Dice $= 6/(6 + 1 + 1) = 0.75$. Check: $2 \times 0.6/1.6 = 0.75$.

**The useless 95% model.** A 100×100 image whose object is a 10×50 strip: 500 foreground pixels, 5%. Predict background everywhere: TP = 0,
FP = 0, FN = 500, TN = 9,500. Pixel accuracy 0.95; IoU $= 0/500 = 0$; Dice 0.

**A transposed convolution** of $\begin{pmatrix}1 & 2\\ 3 & 4\end{pmatrix}$ with kernel $\begin{pmatrix}1 & 0\\ 1 & 1\end{pmatrix}$, stride 2: each input value stamps value × kernel into its own 2×2 block of a 4×4 output (no overlap with $k = s$):
the 1 stamps $\begin{pmatrix}1 & 0\\ 1 & 1\end{pmatrix}$ top-left, the 2 stamps $\begin{pmatrix}2 & 0\\ 2 & 2\end{pmatrix}$ top-right, and so on. Output size $(2 - 1) \times 2 - 0 + 2 = 4$.

```text
== worked example by hand ==
4x4: TP 3 FP 1 FN 1 TN 11 -> pixel acc 0.8750, IoU 0.6000, Dice 0.7500; 2 IoU / (1 + IoU) = 0.7500
object = 5% of pixels, model predicts 'background' everywhere: pixel acc 0.9500, IoU 0.0000, Dice 0.0000
transposed conv, 2x2 input [[1, 2], [3, 4]], kernel [[1, 0], [1, 1]], stride 2 -> (4, 4):
[[1 0 2 0]
 [1 1 2 2]
 [3 0 4 0]
 [3 3 4 4]]
  output size (n - 1) s - 2p + k with n=2, k=2, s=2, p=0: 4, PyTorch 4
  output size (n - 1) s - 2p + k with n=8, k=2, s=2, p=0: 16, PyTorch 16
  output size (n - 1) s - 2p + k with n=8, k=4, s=2, p=1: 16, PyTorch 16
  output size (n - 1) s - 2p + k with n=8, k=3, s=1, p=1: 8, PyTorch 8
```

The last line: a stride-1 transposed convolution with padding 1 keeps the size, just like an ordinary 3×3 convolution with
padding 1.

## Key plot

![Left, four rows of 64 by 64 validation images: a black dog on grass, a grey Persian cat, a grey cat close up, a white dog. For each, the true mask, the U-Net prediction and the no-skip prediction. The U-Net masks follow ears and edges and include small details; the no-skip masks are smooth rounded blobs without ears. Right: a street photo with two walking people, each covered by a differently coloured Mask R-CNN mask](img/d2_4_unet_skips_maskrcnn.png)

Without skips the masks are blobs: the decoder rebuilds shape from an 8×8 grid and smooths away ears and corners. With skips
the edges follow the animal, including some spurious specks. Right: instance segmentation keeps the two people as two
masks.

## From scratch in NumPy

**The metrics** are counts of the four pixel categories:

```python
tp = np.sum(pred & true);   fp = np.sum(pred & ~true)
fn = np.sum(~pred & true);  tn = np.sum(~pred & ~true)
acc  = (tp + tn) / pred.size
iou  = tp / (tp + fp + fn)
dice = 2 * tp / (2 * tp + fp + fn)
```

with one decision to make explicit: when both masks are empty ($\text{TP} + \text{FP} + \text{FN} = 0$), the lab returns 1 (perfect agreement on "nothing here").
Libraries differ on this case (some return 0, some skip the image); say which convention you use when an evaluation set
has images without the class. The check against scikit-learn on random masks:

```text
== metrics from scratch, checked against scikit-learn ==
trial 0: pixel acc 0.8525, IoU 0.6234, Dice 0.7680
trial 1: pixel acc 0.8662, IoU 0.6532, Dice 0.7902
trial 2: pixel acc 0.8594, IoU 0.6513, Dice 0.7889
pixel accuracy = accuracy_score, IoU = jaccard_score, Dice = f1_score on the flattened pixels: OK
```

## With PyTorch

**The data.** 1,000 Oxford-IIIT Pet photos (all 37 breeds) with their trimaps: 1 = pet, 2 = background, 3 = an uncertain border
around the pet. Foreground is "not background" (pet + border). Images are resized bilinearly to 64×64; masks are resized with
**nearest-neighbour** interpolation, so that every mask pixel stays exactly 0 or 1 instead of being blurred into fractions at the
edges. The pet covers about 43% of each image: not an imbalanced problem, so pixel accuracy is not absurd here, but the
"everything is pet" baseline already shows why IoU and Dice need a baseline to be read.

```text
== data: Oxford-IIIT Pet foreground masks ==
images (1000, 3, 64, 64) uint8, masks (1000, 1, 64, 64) bool; train 800, val 200
foreground fraction: train 0.421, val 0.431
baseline 'everything is pet' on val: pixel acc 0.4309, IoU 0.4309, Dice 0.6022
```

A Dice of 0.60 for a model that does nothing: report segmentation metrics next to this baseline.

**The U-Net**, the forward pass in full:

```python
e1 = self.enc1(x)                       # (B, 16, 64, 64)
e2 = self.enc2(self.pool(e1))           # (B, 32, 32, 32)
e3 = self.enc3(self.pool(e2))           # (B, 64, 16, 16)
b  = self.bottleneck(self.pool(e3))     # (B, 128, 8, 8)
d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))    # up to 16x16, concat -> 128 channels, convs -> 64
d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))   # 32x32
d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))   # 64x64
return self.head(d1)                    # (B, 1, 64, 64): one logit per pixel
```

The "no skips" model is identical except that each `torch.cat` is removed (so its decoder convolutions take half as many input
channels: 434,353 parameters against 482,737). Both train for 10 epochs with Adam ($10^{-3}$), per-pixel BCE, and a random horizontal flip
applied to the image *and* its mask together.

```text
== a small U-Net, with and without skip connections ==
shape trace: enc1 (16, 64, 64), enc2 (32, 32, 32), enc3 (64, 16, 16), bottleneck (128, 8, 8), up3 (64, 16, 16), dec3 (64, 16, 16), up2 (32, 32, 32), dec2 (32, 32, 32), up1 (16, 64, 64), dec1 (16, 64, 64), head (1, 64, 64)
parameters: U-Net 482,737; without skips 434,353
U-Net (skips)  train loss by epoch 0.599 0.481 0.424 0.397 0.369 0.331 0.322 0.306 0.298 0.275  | val pixel acc 0.8596, IoU 0.7148, Dice 0.8337
no skips       train loss by epoch 0.538 0.446 0.402 0.363 0.349 0.319 0.308 0.292 0.282 0.261  | val pixel acc 0.8550, IoU 0.7066, Dice 0.8281
U-Net (skips)  pixel accuracy inside the 2-pixel boundary band (19.9% of pixels): 0.6977
no skips       pixel accuracy inside the 2-pixel boundary band (19.9% of pixels): 0.6619
```

How to read this honestly:

- **On the whole image, skips help less than the folklore says here:** IoU 0.715 against 0.707, under one point. At 64×64, with the pet
  filling 43% of the frame, most pixels are deep inside the pet or deep in the background, and both models get those
  right. (The no-skip model even has the lower *training* loss: it fits smooth blobs well, and blobs are a good guess for
  most pixels.)
- **At the edges, where the skips are supposed to matter, the gap is 3.6 points**: 69.8% against 66.2% correct in a band 2 pixels either side
  of the true boundary. Measure where the difference should be, not only the average. The key plot shows the same thing
  qualitatively: ears, gaps between legs, straight edges.
- **The gap grows with resolution and with thin structures.** At 512×512 a cat's whiskers, a road's lane markings or a blood
  vessel are a few pixels wide; an 8×8 or 16×16 bottleneck cannot represent them at all, and skips become essential. The
  `GPU_SCALE` settings (128×128, all 7,349 images, 20 epochs) are where to see it.
- **Both are far from the state of the art**: 10 epochs, 800 images, no pretrained encoder. A U-Net with a pretrained ResNet
  encoder (D2.1's idea applied to segmentation) is the standard practical choice.

**Instance segmentation with Mask R-CNN.** Mask R-CNN is D2.3's Faster R-CNN plus a third head that predicts a 28×28 mask
inside each detected box, resized to the box. Its output adds `masks`, shape `(n, 1, H, W)`, with values in $[0, 1]$ to threshold at 0.5. The lab
runs the COCO-pretrained model (VERIFY (as of 2026-12): `maskrcnn_resnet50_fpn` and its weights enum) on three Penn-Fudan photos, keeps
"person" detections with score > 0.7, and compares the union of their masks with the dataset's pedestrian pixels:

```text
== instance segmentation: pretrained Mask R-CNN, inference only ==
FudanPed00014.png: 2 people found (ground truth 1), mask tensor (15, 1, 383, 456); union of the masks vs the true pedestrian pixels: IoU 0.5446
PennPed00016.png: 8 people found (ground truth 3), mask tensor (58, 1, 399, 683); union of the masks vs the true pedestrian pixels: IoU 0.8226
PennPed00072.png: 2 people found (ground truth 2), mask tensor (30, 1, 348, 473); union of the masks vs the true pedestrian pixels: IoU 0.8180
```

"Found more people than the ground truth" is mostly the dataset, not the model: Penn-Fudan labels only the main
pedestrians and leaves out people who are far away or partly hidden (its readme says so). On the first image, the second
person (the orange mask in the key plot) is real but unlabelled, which is why the IoU of the union is only 0.54: half the predicted
pixels belong to a person the labels do not contain. As in D2.3, read the "errors" before trusting the metric.

## In practice

- **When to use it:** semantic segmentation when you need area or shape and do not need to count (land cover, road
  surface, tissue type); instance segmentation when you need each object's own outline (counting cells, picking
  parts, measuring each pedestrian). Both cost far more to label than boxes (an outline per object), so check that boxes
  are not enough first.
- **Failure modes:**
  - *Reporting pixel accuracy on small objects:* 95% for a useless model. Report IoU or Dice per class, with a trivial
    baseline next to it.
  - *Bilinear resizing of masks:* creates fractional labels at edges, or new classes in multi-class masks (halfway between
    class 2 and class 4 is class 3). Always resize masks with nearest-neighbour.
  - *Geometric augmentation applied to the image only:* the mask no longer lines up. Apply the same flip, crop or rotation to
    both (torchvision `v2` transforms do this for `tv_tensors.Mask`; VERIFY (as of 2026-12)).
  - *Averaging over the wrong unit:* IoU over all pixels of the set (the lab) is dominated by large objects; IoU averaged
    per image weighs every image equally; mean IoU over classes weighs every class equally. They can rank models
    differently. Say which one you report.
  - *Ignoring the boundary:* most errors are on edges, and an average hides them. Look at a boundary metric or at masks.
  - *Empty masks:* an image without the class makes IoU 0/0. Decide the convention and report it.
- **Defaults that work:** a U-Net with a pretrained encoder (ResNet-34 or EfficientNet), BCE + Dice loss for binary tasks and
  cross-entropy (+ Dice) for multi-class, Adam $10^{-3}$–$10^{-4}$, flips and crops applied jointly to image and mask, report mean IoU per class
  and per image. For instance segmentation, start from torchvision's COCO-pretrained Mask R-CNN and fine-tune the box and
  mask heads, as in D2.3. Foundation segmentation models that take a click or a box as a prompt exist and change quickly:
  VERIFY (as of 2026-12) what is current before choosing.

## Exercises

Save your work to `my-work/D/d2_4_segmentation.md` (or `.py`) and ask for a review.

1. **By hand:** (a) For the 5×5 masks
   $\mathbf{Y} = \begin{pmatrix}0&0&0&0&0\\0&1&1&1&0\\0&1&1&1&0\\0&1&1&1&0\\0&0&0&0&0\end{pmatrix}$ and $\hat{\mathbf{Y}} = \begin{pmatrix}0&0&0&0&0\\0&0&1&1&1\\0&0&1&1&1\\0&0&1&1&1\\0&0&0&0&0\end{pmatrix}$ (the prediction shifted right by one pixel), give TP, FP, FN, TN, pixel
   accuracy, IoU and Dice. (b) If IoU = 0.5, what is Dice? If Dice = 0.9, what is IoU? (c) A transposed convolution with $k = 3$, $s = 2$, $p = 1$ takes a 7×7 map;
   what is the output size? Which `output_padding` would you need to get 14×14, and why does that parameter exist? (d) In the lab's U-Net with
   $c = 16$, how many parameters does `dec3` have with skips and without (two 3×3 convs, no bias, each followed by BatchNorm with 2 parameters
   per channel)?
2. **Code:** (a) Add a soft Dice loss and train the lab's U-Net with BCE + Dice; compare val IoU, Dice and the boundary accuracy with
   BCE alone. (b) Make the problem imbalanced: for the validation set, report IoU and Dice *per image*, and plot per-image
   IoU against the image's foreground fraction for both losses. Which images does each loss get wrong, and does the
   dataset-level IoU hide anything?
3. **Think:** A hospital wants to measure a tumour's volume from MRI slices; the tumour is often under 1% of the slice. A vendor
   reports "99.2% pixel accuracy and mean IoU 0.81". What would you ask about each number before believing it (which pixels,
   which classes, averaged how, which empty-slice convention)? Which metric would you report instead for the volume
   use case, and why might a model with lower Dice be better for measuring volume?

## Takeaways

1. Semantic segmentation labels every pixel with a class; instance segmentation also separates objects (Mask R-CNN =
   Faster R-CNN + a mask head).
2. Pixel accuracy counts background agreement and misleads on small objects (95% for a model that predicts nothing);
   IoU = TP/(TP + FP + FN) and Dice = 2TP/(2TP + FP + FN) ignore true negatives, and Dice = 2 IoU/(1 + IoU) (Dice is pixel F1, IoU is Jaccard).
3. A U-Net is an encoder–decoder with transposed-convolution upsampling, $n_{\text{out}} = (n - 1)s - 2p + k$, and skip connections that concatenate
   encoder maps into the decoder to restore detail.
4. Removing the skips barely changed whole-image IoU at 64×64 (0.715 → 0.707) but cost 3.6 points at the boundaries and produced
   blob-shaped masks; measure where the difference should show.
5. Resize masks with nearest-neighbour, augment image and mask together, report against a trivial baseline, and audit
   "errors" against the labels' known gaps.

**What builds on this:** [D2.5](d2_5_vision_error_analysis.md) (Grad-CAM is a cheap, unsupervised cousin of a segmentation map);
[G1.4](../G/g1_4_diffusion_ddpm.md) (the denoising network inside a diffusion model is a U-Net); P12 (a vision capstone option).

**References:** O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation",
MICCAI 2015, arXiv:1505.04597 (VERIFY link). J. Long, E. Shelhamer, T. Darrell, "Fully Convolutional Networks for
Semantic Segmentation", CVPR 2015, arXiv:1411.4038 (VERIFY link). K. He, G. Gkioxari, P. Dollár, R. Girshick, "Mask
R-CNN", ICCV 2017, arXiv:1703.06870 (VERIFY link). V. Dumoulin, F. Visin, "A guide to convolution arithmetic for deep
learning", 2016, arXiv:1603.07285 (transposed convolutions; VERIFY link). O. M. Parkhi et al., "Cats and Dogs", CVPR 2012
(the trimaps).
