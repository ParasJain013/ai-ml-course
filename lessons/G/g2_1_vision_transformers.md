# G2.1 Vision Transformers: images as patch tokens

**Core** · Part G, week G2 (course week 31) · ~2.5 h · Lab:
[`labs/G/g2_1_vision_transformers.py`](../../labs/G/g2_1_vision_transformers.py)

## Why it matters

The transformer you built in F1 reads a sequence of tokens. A **Vision Transformer (ViT)** makes an image into such a
sequence: cut it into square patches, turn each patch into a vector, and run an ordinary transformer encoder over the
vectors. That one move is why images and text now share architectures: CLIP's image encoder (G2.2), the vision encoder
inside every vision-language model (G2.3) and the transformer denoisers in recent image generators are all ViTs. On the
job you will mostly *use* pretrained ViTs: as frozen feature extractors, fine-tuned on your images, or as the vision half
of a multimodal model. To do that well you need to know what a patch token is, how many of them an image costs, and why a
ViT trained from scratch on a few thousand images loses to a plain CNN while the same architecture pretrained on hundreds
of millions of images wins.

## Prerequisite check

- Can you write scaled dot-product attention and say what the causal mask does? If not, revisit
  [F1.1](../F/f1_1_self_attention.md).
- Can you sketch a pre-LN transformer block (LayerNorm, attention, residual, MLP, residual)? If not, revisit
  [F1.2](../F/f1_2_transformer_block.md).
- Can you compute a convolution's output size from kernel size, stride and padding? If not, revisit
  [D1.1](../D/d1_1_convolution.md).
- Do you know what a linear probe on frozen features is, and why it is the cheapest form of transfer learning? If not,
  revisit [D2.1](../D/d2_1_transfer_learning.md) and [B2.1](../B/b2_1_logistic_regression.md).
- Can you say what `reshape` and `transpose` do to the memory order of an array? If not, revisit
  [A1.2](../A/a1_2_numpy_arrays.md).

## Intuition

**An image as a sentence of patches.** A 224×224 photo has 50,176 pixels. Making every pixel a token would give an
attention matrix of 50,176² ≈ 2.5 billion entries per head per layer, which no one can afford. Instead, cut the image
into a 14×14 grid of 16×16-pixel squares. Each square is a **patch**: 16·16·3 = 768 numbers. Flatten it into a vector,
multiply by a learned matrix, and you have a token of width $d$. The image is now a "sentence" of 196 tokens, a length
any transformer handles.

**Everything else is the F1 transformer.** Add a learned vector for each position, so the model can tell the top-left
patch from the bottom-right one. Prepend one extra learned token, the **class token**, whose only job is to collect a
summary of the image through attention. Run the encoder blocks, the same blocks you built in F1.2 but *without* the
causal mask: in a sentence you must not peek at future words, but an image has no future, so every patch attends to
every other patch. Read the class token's output and put a linear layer on it for the labels.

**What a ViT gives up.** A convolution knows two things before it sees any data: nearby pixels matter together
(*locality*: a 3×3 kernel looks only at neighbours), and a cat's ear is the same thing wherever it appears (*weight
sharing* and translation equivariance, D1.1). These built-in assumptions are the CNN's **inductive bias**. A ViT keeps
almost none of them. Its only locality is inside a patch; from the first layer, every patch can attend to every other
patch with no preference for neighbours; and it does not even know the patches form a 2-D grid, because its position
vectors start out random. It has to *learn* from data that neighbouring patches are related. The key plot shows it
learning exactly that: after training, the position vectors of neighbouring patches come out similar, although nothing
told the model which patches are neighbours.

**Bias versus data.** With little data, assumptions that happen to be true are worth a lot, so a CNN wins. With a lot of
data, the assumptions become a ceiling: the ViT can learn its own, sometimes better, ways of mixing information across the
image (for example, relating two distant parts of an object in the very first layer). The original ViT paper (Dosovitskiy
et al., 2020) found exactly this crossover: trained on ImageNet's 1.3M images alone it trailed comparable ResNets, and
pretrained on far larger datasets (ImageNet-21k, JFT-300M) it matched or beat them at lower pretraining cost. Strong
augmentation and regularization narrow the gap at small scale (DeiT, Touvron et al., 2021), but the lesson stands: a
ViT is the architecture you *use pretrained*, and rarely the one you train from scratch on a small dataset.

> **Bridge:** patchifying an image is like chunking a large file for a content-addressed store: fixed-size blocks, each
> processed independently by the same function (the patch embedding), with the block's offset kept as metadata (the
> position embedding) so the whole can be reassembled. **Where it breaks:** a chunk store's blocks never look at each
> other; in a ViT, every block attends to every other block in every layer, and that interaction is where all the
> understanding happens. Also, the offset in a ViT is not exact metadata but a *learned* vector that the model is free to
> use or ignore.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{X}$ | a batch of images | `(B, C, H, W)` |
| $P$ | patch side in pixels; $H$ and $W$ must be multiples of $P$ | int |
| $N$ | number of patches per image, $N = (H/P)(W/P)$ | int |
| $\mathbf{p}_i$ | patch $i$ flattened, in (channel, row, column) order | `(C·P·P,)` |
| $\mathbf{W}_E$, $\mathbf{b}_E$ | patch-embedding weights and bias | `(C·P·P, d)`, `(d,)` |
| $d$ | model width ($d_{\text{model}}$ in F1) | int |
| $\mathbf{x}_{\text{cls}}$ | the learned class token | `(d,)` |
| $\mathbf{E}_{\text{pos}}$ | learned position embeddings, one row per position (class token first) | `(N + 1, d)` |
| $\mathbf{Z}^{[l]}$ | token states after block $l$ ($l = 0$ is the input sequence) | `(N + 1, d)` per image |
| $L$ | number of encoder blocks | int |

**Patchify.** Reshape each spatial axis into (which patch, where inside the patch): $H \to (H/P, P)$ and $W \to (W/P, P)$,
so one image becomes an array of shape `(C, H/P, P, W/P, P)`. Move the two "which patch" axes to the front, giving
`(H/P, W/P, C, P, P)`, and flatten: the first two axes become the patch index $i = 1, \dots, N$ (row by row), the last three
become the patch vector of length $C \cdot P^2$. For a batch: `(B, C, H, W)` → `(B, N, C·P·P)`. No arithmetic happens; it is
a pure rearrangement, so it can be undone exactly ("unpatchify").

**Patch embedding.** One shared linear map for every patch:

$$\mathbf{z}_i = \mathbf{W}_E^\top\mathbf{p}_i + \mathbf{b}_E, \qquad \mathbf{z}_i \text{ of shape } (d,).$$

**The same thing is a convolution.** A `Conv2d(C, d, kernel_size=P, stride=P)` has $d$ kernels of shape `(C, P, P)`. With
stride $P$ the kernel windows do not overlap and tile the image exactly, so output position $i$ is the dot product of
each kernel with patch $i$, plus a bias. Flatten kernel $j$ in (channel, row, column) order and it is column $j$ of
$\mathbf{W}_E$. That is why libraries implement the patch embedding as a strided convolution: it is the same function,
computed without materializing the patches.

**The input sequence.**

$$\mathbf{Z}^{[0]} = \big[\mathbf{x}_{\text{cls}};\ \mathbf{z}_1;\ \dots;\ \mathbf{z}_N\big] + \mathbf{E}_{\text{pos}}, \qquad \text{shape } (N + 1, d).$$

The semicolons stack rows. $\mathbf{E}_{\text{pos}}$ is a learned parameter matrix, as in GPT-2, rather than F1.2's fixed
sinusoids; the original ViT tried 2-D-aware variants and found they made little difference, because the model learns the
2-D structure anyway.

**The encoder.** $\mathbf{Z}^{[l]} = \operatorname{Block}(\mathbf{Z}^{[l-1]})$ for $l = 1, \dots, L$, with F1.2's pre-LN block and no
mask: the attention score matrix of each head is `(N + 1, N + 1)` and fully filled in. The cost of attention per head per
layer grows as $(N+1)^2$, and $N$ grows as $1/P^2$: halving the patch size quadruples the tokens and multiplies the
attention cost by 16.

**The head.** $\hat{\mathbf{y}} = \operatorname{softmax}\big(\mathbf{W}_{\text{head}}^\top\operatorname{LN}(\mathbf{z}^{[L]}_{\text{cls}})\big)$: only the class token's
final state is read. (Averaging all patch outputs instead, global average pooling as in D1.3, works as well and many
later ViTs do it.)

**Parameter count.** Patch embedding $C P^2 d + d$; class token $d$; position embeddings $(N + 1)d$; each block about
$12d^2$ (F1.2: $4d^2$ for Q, K, V and the output projection, $8d^2$ for the 4× MLP) plus biases and LayerNorms. For ViT-B/16
($d = 768$, $L = 12$): $12 \times 12 \times 768^2 \approx 85\text{M}$, nearly all of the 86M total. The "/16" in the name is the patch
size.

**Linear probe.** Freeze a pretrained ViT, run each image through it, keep the class token's final state (a 768-vector
for ViT-B), and fit a logistic regression (B2.1) on those vectors. Only the regression is trained. It measures how
linearly separable the classes are in the frozen features, and it is the cheapest way to use a pretrained model.

## Worked example by hand

**Patchify a 4×4 image with $P = 2$.** One channel, pixels numbered 1 to 16 row by row:

```text
 1  2  3  4
 5  6  7  8
 9 10 11 12
13 14 15 16
```

$N = (4/2)^2 = 4$ patches of $1 \cdot 2 \cdot 2 = 4$ values, taken row by row: $\mathbf{p}_1 = (1, 2, 5, 6)$ (top-left), $\mathbf{p}_2 = (3, 4, 7, 8)$
(top-right), $\mathbf{p}_3 = (9, 10, 13, 14)$, $\mathbf{p}_4 = (11, 12, 15, 16)$.

**Embed with $d = 2$.** Pick $\mathbf{W}_E$ of shape `(4, 2)` by hand: column 1 is $(0.25, 0.25, 0.25, 0.25)$, the patch mean; column 2
is $(1, 0, 0, -1)$, top-left minus bottom-right. No bias. Then

- $\mathbf{z}_1 = ((1 + 2 + 5 + 6)/4,\ 1 - 6) = (3.5, -5)$
- $\mathbf{z}_2 = ((3 + 4 + 7 + 8)/4,\ 3 - 8) = (5.5, -5)$
- $\mathbf{z}_3 = (11.5, -5)$, $\mathbf{z}_4 = (13.5, -5)$.

Column 2 is a tiny diagonal-edge detector, and as a convolution it is the 2×2 kernel $\begin{pmatrix}1 & 0\\ 0 & -1\end{pmatrix}$ applied
with stride 2: same numbers. This image is a smooth ramp, so every patch has the same "edge" value, $-5$.

**Counting tokens.** $N = (H/P)(W/P)$:

- 224×224 with $P = 16$: $14 \times 14 = 196$ patches, 197 tokens with the class token.
- 28×28 with $P = 4$ (the lab's tiny ViT): $7 \times 7 = 49$, 50 tokens.
- 384×384 with $P = 16$: $24 \times 24 = 576$. Fine-tuning at a higher resolution than pretraining means more positions than
  the model has position embeddings for; the standard fix is to resize the $14 \times 14$ grid of learned position vectors to
  $24 \times 24$ by 2-D interpolation.

**Parameters and attention.** ViT-B/16's patch embedding has $16 \cdot 16 \cdot 3 \cdot 768 + 768 = 590{,}592$ parameters. Its attention
matrix has $197^2 = 38{,}809$ entries per head per layer. One token per pixel of a mere 28×28 image would already need
$784^2 = 614{,}656$.

```text
== worked example by hand ==
image:
  1   2   3   4
  5   6   7   8
  9  10  11  12
 13  14  15  16
patch 1: [1, 2, 5, 6] -> embedding [3.5, -5.0]
patch 2: [3, 4, 7, 8] -> embedding [5.5, -5.0]
patch 3: [9, 10, 13, 14] -> embedding [11.5, -5.0]
patch 4: [11, 12, 15, 16] -> embedding [13.5, -5.0]
224x224 image, patch 16: N = (224/16)^2 = 196 patch tokens (+1 class token = 197)
28x28 image, patch 4: N = (28/4)^2 = 49 patch tokens (+1 class token = 50)
32x32 image, patch 4: N = (32/4)^2 = 64 patch tokens (+1 class token = 65)
384x384 image, patch 16: N = (384/16)^2 = 576 patch tokens (+1 class token = 577)
ViT-B/16 patch embedding parameters: P*P*C*d + d = 16*16*3*768 + 768 = 590,592
attention score entries per head: 197^2 = 38,809 (patch tokens) vs 784^2 = 614,656 (one token per pixel of a 28x28 image)
```

## Key plot

![Left: test accuracy against epoch for a tiny ViT (205,066 parameters, solid line with circles) and a small CNN (220,234 parameters, dashed line with squares) trained on 10,000 Fashion-MNIST images. The CNN starts at 0.74 and reaches 0.87; the ViT starts at 0.49 and climbs to 0.83, still below. Right: a 7 by 7 grid of small heat maps, one per patch position, each showing the cosine similarity of that patch's learned position embedding to all 49 positions; the bright areas sit around each patch's own position and along its column](img/g2_1_learning_curves_pos_embed.png)

Two things to see. Left: with 10,000 images and the same training recipe, the CNN is ahead at every epoch; the ViT is
still climbing at the end. Right: each small map is one patch's position vector compared with all others. The maps are
noisy after 6 epochs, but each is brightest at and around its own position and along its own column (Fashion-MNIST
garments are tall, so the column is informative). Nobody told the model the patches form a 7×7 grid; it learned it from
the data. The ViT paper's Figure 7 shows the same pattern, much sharper, for a model trained on far more data.

## From scratch in NumPy

Patchify is one `reshape`, one `transpose` and one more `reshape`:

```python
def patchify(X, P):                       # (B, C, H, W) -> (B, N, C*P*P)
    B, C, H, W = X.shape
    X = X.reshape(B, C, H // P, P, W // P, P)        # split each spatial axis
    X = X.transpose(0, 2, 4, 1, 3, 5)                # (B, H/P, W/P, C, P, P)
    return X.reshape(B, (H // P) * (W // P), C * P * P)
```

The lab checks three things: `unpatchify` undoes it exactly; it produces the same features in the same order as PyTorch's
`F.unfold(kernel_size=P, stride=P)` (the "im2col" operation from D1.1, transposed); and a `Linear(C·P·P, d)` on the patches
equals a `Conv2d(C, d, kernel_size=P, stride=P)` once you copy the flattened kernels into the linear layer's weight.

```text
== patchify from scratch, checked against torch ==
patchify (2, 3, 32, 32) -> (2, 64, 48); unpatchify round-trips exactly: OK
matches F.unfold(kernel_size=4, stride=4).transpose(1, 2), same feature order (C, then P rows, then P cols): OK
Linear(48, 8) on patches == Conv2d(3, 8, kernel_size=4, stride=4) after copying weights: OK, output (2, 64, 8)
```

A common bug is to transpose to `(B, H/P, W/P, P, P, C)` (channels last) in your patchify while the convolution's kernels
are flattened channels first. Both are valid patch vectors, but they are different permutations of the same numbers, so
copying weights between them silently gives garbage. The `F.unfold` check catches it.

## With PyTorch and Hugging Face

**A tiny ViT on Fashion-MNIST.** Patch size 4 (49 patches plus the class token), $d = 64$, 4 heads, 4 blocks. The block is
F1.2's, with one change: `is_causal=False`. The forward pass is the math above, line by line:

```python
h = self.patch_embed(x).flatten(2).transpose(1, 2)           # (B, 64, 7, 7) -> (B, 49, 64)
h = torch.cat([self.cls.expand(len(x), -1, -1), h], dim=1)   # (B, 50, 64)
h = self.blocks(h + self.pos)                                # learned position embeddings, (1, 50, 64)
return self.head(self.ln(h[:, 0]))                           # class token only -> (B, 10)
```

The comparison is a D1.2-style CNN whose head was widened to match the parameter count. Both get the same data (10,000
training images, 2,000 test images), the same optimizer (AdamW with a one-cycle schedule, C3.1–C3.2), 6 epochs and the
same peak learning rate:

```text
== a tiny ViT and a CNN of similar size ==
tiny ViT: 49 patch tokens + 1 class token, d = 64, 4 heads, 4 blocks; parameters 205,066 (patch embedding 1,088, position embeddings 3,200, blocks 199,936)
small CNN parameters 220,234
tiny ViT : test accuracy by epoch 0.4895 0.6920 0.7670 0.7970 0.8090 0.8305; final train loss 0.4213
small CNN: test accuracy by epoch 0.7395 0.8180 0.8195 0.8640 0.8780 0.8715; final train loss 0.2537
```

- **The CNN wins, and learns faster.** After one epoch it is at 74% while the ViT is at 49%; at the end, 87% against 83%.
  The ViT spends its early epochs discovering what the CNN's 3×3 kernels assume. Its final training loss is also higher
  (0.42 against 0.25), so it is not overfitting more: it is learning more slowly.
- **97.5% of the ViT's parameters are in the blocks.** The patch embedding is tiny (16 pixels × 64 + 64); all the capacity is
  in attention and the MLPs, the parts that have to learn the image structure.
- **Time.** The `~` timing lines show the ViT took about twice as long per epoch (42 s against 19 s for 6 epochs here) on this CPU, for a similar parameter
  count: every block mixes all 50 tokens, while the CNN's work shrinks as its feature maps are pooled.

**What the position embeddings learned.** Cosine similarity between the 49 patch position vectors, averaged by distance
on the 7×7 grid (distance here is the larger of the row gap and the column gap):

```text
== learned position embeddings ==
at initialization (random) : mean cosine similarity at grid distance 1, 2, 3: -0.005 -0.007 +0.005; same column (distance >= 2) -0.010, same row +0.025, neither +0.002
after training             : mean cosine similarity at grid distance 1, 2, 3: +0.214 +0.012 -0.047; same column (distance >= 2) +0.195, same row +0.069, neither -0.063
```

At initialization every number is about zero: random 64-dimensional vectors are nearly orthogonal. After training,
immediate neighbours have similarity +0.21 and patches two steps away almost none, and patches in the same column are
clearly similar (+0.20) even when far apart. The 2-D structure was learned, weakly, from 10,000 images.

**A pretrained ViT, checked against our code.** `google/vit-base-patch16-224` (ViT-B/16, pretrained on ImageNet-21k and
fine-tuned on ImageNet-1k, VERIFY (as of 2026-12) the checkpoint and its licence) loads through `transformers`. Its
`embeddings` module should compute exactly $\mathbf{Z}^{[0]}$, so the lab recomputes it with our `patchify`, the library's
convolution weights reshaped to $\mathbf{W}_E$, the class token and the position embeddings:

```text
== pretrained ViT: our patch embedding versus the library's ==
google/vit-base-patch16-224: parameters 85,798,656; patch size 16, d 768, 12 blocks, 12 heads; processor resizes to 224x224, mean [0.5, 0.5, 0.5], std [0.5, 0.5, 0.5]
source: torchvision.datasets.CIFAR10 -> data/cifar10
pixel_values (2, 3, 224, 224) -> our patchify @ W + b, class token, position embeddings (2, 197, 768) == vit.embeddings(pixel_values): OK
```

Note the preprocessing: this checkpoint expects pixels scaled to $[-1, 1]$ (mean 0.5, standard deviation 0.5 per channel),
not the ImageNet mean and standard deviation that torchvision's ResNets use. Always take the preprocessing from the
checkpoint's own processor; a mismatch costs accuracy without raising an error.

**Linear probe on CIFAR-10.** 500 training and 250 test images, upscaled from 32×32 to 224×224, through three frozen
feature extractors, each followed by the same standardized logistic regression:

```text
== linear probe on CIFAR-10: pretrained ViT versus ResNet-18 features ==
probe train 500 images (class counts [52, 44, 41, 51, 57, 48, 51, 54, 47, 55]), test 250
ViT-B/16 class token (768-d): probe train accuracy 1.0000, test accuracy 0.9840
ResNet-18 avg pool (512-d): probe train accuracy 1.0000, test accuracy 0.7880
raw pixels (3072-d), same probe: train accuracy 1.0000, test accuracy 0.2800
```

- **Pretrained features are the whole story.** The same logistic regression goes from 28% on raw pixels to 79% on
  ResNet-18 features (your D2.1 extractor) to 98% on ViT-B/16 features, with only 50 labelled images per class.
- **This is not "ViT beats CNN".** ViT-B/16 has 86M parameters and was pretrained on about 14M images; ResNet-18 has 11M
  and saw ImageNet-1k's 1.3M. The comparison mixes architecture, size and pretraining data. And ImageNet's classes
  overlap CIFAR-10's (cars, trucks, ships, dog breeds), which flatters both. A fair architecture comparison holds size
  and data fixed; this one only says which off-the-shelf extractor to reach for.
- **250 test images** give a standard error of about $\sqrt{0.98 \times 0.02 / 250} \approx 0.9$ points at 98% and about 2.6 points at
  79% (B4.2): the gap is real, the third digit is not.
- **Cost.** The `~` lines show about 160 ms per image for ViT-B/16 on this CPU against about 20 ms for ResNet-18: about
  17.5 billion multiply-adds per image against 1.8 billion. If you embed millions of images, that factor is your bill.

## In practice

- **When to use it:** use a pretrained ViT (or a ViT-based encoder such as CLIP's or DINOv2's, VERIFY (as of 2026-12) current
  options) whenever you have a pretrained checkpoint for your kind of images and a modest labelled set: linear probe
  first, then fine-tune if the probe is not enough. Train a ViT from scratch only with a lot of data or strong
  augmentation and patience. For small data, small models and edge devices, a CNN (or a hybrid) is still a strong and
  cheaper default.
- **Failure modes:**
  - *Wrong preprocessing.* Image size, interpolation and normalization must match the checkpoint. Symptom: probe or
    fine-tune accuracy several points below published numbers, with no error. Use the model's own processor.
  - *Changing the resolution without interpolating position embeddings.* A model pretrained at 224 has 197 position
    vectors; at 384 it needs 577. Libraries interpolate when asked (in `transformers`, `interpolate_pos_encoding=True`,
    VERIFY (as of 2026-12)); forgetting it raises a shape error or, worse, silently crops.
  - *Patch size too large for small details.* A 16-pixel patch of a 224-pixel image is 7% of the width; thin scratches or
    small text can vanish inside one patch's linear projection. Symptom: errors concentrated on small objects. Use a
    higher resolution or a smaller patch, and pay the quadratic attention cost.
  - *Training from scratch on small data.* Slow convergence and a gap to a CNN, as in the lab. Symptom: learning curves
    like the key plot's. Fix with pretraining, augmentation (D2.2), or a CNN.
  - *Patch order bugs* in hand-written patchify code (channels first versus last). Symptom: a pretrained model loaded into
    your code gives near-chance accuracy. Check against `F.unfold` or the library's embeddings, as the lab does.
- **Defaults that work:** patch 16 at 224 pixels for general images; AdamW with weight decay around 0.05, warmup and a
  cosine or one-cycle schedule; strong augmentation (RandAugment, Mixup or CutMix) if training from scratch; for a probe,
  standardized class-token (or mean-pooled) features and logistic regression with the regularization tuned by
  cross-validation (B3.2).

## Exercises

Save your work to `my-work/G/g2_1_vision_transformers.md` (or `.py`) and ask for a review.

1. **By hand:** (a) A ViT reads 32×32 RGB images with $d = 192$. For $P = 8$ and for $P = 4$, give $N$, the length of a patch
   vector, the number of patch-embedding parameters, the number of position-embedding parameters (class token
   included), and the number of attention-score entries per head per layer. (b) The single-channel 2×4 image
   $\begin{pmatrix}1 & 2 & 3 & 4\\ 5 & 6 & 7 & 8\end{pmatrix}$ is patchified with $P = 2$. Write the patch vectors, then the outputs of a
   `Conv2d(1, 1, kernel_size=2, stride=2)` with kernel $\begin{pmatrix}1 & 0\\ 0 & -1\end{pmatrix}$ and bias 0.5, and confirm they equal
   $\mathbf{W}_E^\top\mathbf{p}_i + b$ with the kernel flattened. (c) A ViT-B/16 pretrained at 224×224 is fine-tuned at 320×320. How
   many position vectors does it have, how many does it need, and what grid would you interpolate to?
2. **Code:** Starting from the lab, (a) train the tiny ViT and the small CNN on 2,000, 5,000 and 20,000 Fashion-MNIST
   images (same 6 epochs, same test set) and plot final test accuracy against training-set size for both. Does the gap
   shrink as data grows? (b) Retrain the tiny ViT on 10,000 images with the position embeddings removed (set to zero and
   frozen). How much accuracy is lost, and why is it less than you might expect for a model that "cannot tell where any
   patch is"?
3. **Think:** Your team has 3,000 labelled 512×512 photos of manufacturing defects in 6 classes, some defects only a few
   pixels wide. Options: train a ViT from scratch, fine-tune a pretrained ViT-B/16, linear-probe a pretrained ViT, or
   fine-tune a pretrained CNN. Which do you try first and in what order, how many tokens does a 512×512 image cost at
   $P = 16$ and what does that do to compute, and how do you make sure the small defects are not lost?

## Takeaways

1. A ViT cuts an image `(C, H, W)` into $N = (H/P)(W/P)$ patches, embeds each with one shared linear map (equal to a
   `Conv2d` with kernel and stride $P$), prepends a class token, adds learned position embeddings, and runs an unmasked
   transformer encoder.
2. Patchify is a pure rearrangement (`reshape`, `transpose`, `reshape`); check its feature order against `F.unfold` or the
   library before loading pretrained weights.
3. The token count sets the cost: attention grows as $(N + 1)^2$, and halving $P$ quadruples $N$. 224 pixels at $P = 16$ is
   196 patches.
4. A CNN builds in locality and weight sharing; a ViT must learn them. On small data the CNN wins (lab: 87% against 83%
   on 10,000 images); with large-scale pretraining the ViT wins, and its frozen features are excellent (lab: 98% probe
   accuracy on CIFAR-10 from 50 labels per class).
5. In practice you use ViTs pretrained: probe first, fine-tune second, with the checkpoint's own preprocessing and
   interpolated position embeddings when the resolution changes.

**What builds on this:** [G2.2](g2_2_clip.md) (CLIP's image encoder is a ViT); [G2.3](g2_3_vision_language_models.md)
(a ViT's patch tokens become an LLM's visual tokens); [G2.4](g2_4_latent_diffusion_guidance.md) (transformer denoisers
on latent patches); L2.2 (vision in system design).

**References:** A. Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
ICLR 2021, arXiv:2010.11929 (VERIFY link). H. Touvron et al., "Training data-efficient image transformers & distillation
through attention" (DeiT), ICML 2021, arXiv:2012.12877 (VERIFY link). Hugging Face `transformers` documentation for
`ViTModel` and `ViTImageProcessor` (VERIFY (as of 2026-12) the API).
