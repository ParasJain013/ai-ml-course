# Answer key: G2.1 Vision Transformers: images as patch tokens

Lesson: [`lessons/G/g2_1_vision_transformers.md`](../../../lessons/G/g2_1_vision_transformers.md)

## Exercise 1 (by hand)

**Solution.**

(a) $C = 3$, $H = W = 32$, $d = 192$.

| | $P = 8$ | $P = 4$ |
|---|---|---|
| $N = (32/P)^2$ | $4^2 = $ **16** | $8^2 = $ **64** |
| patch vector length $C P^2$ | $3 \cdot 64 = $ **192** | $3 \cdot 16 = $ **48** |
| patch-embedding parameters $C P^2 d + d$ | $192 \cdot 192 + 192 = $ **37,056** | $48 \cdot 192 + 192 = $ **9,408** |
| position-embedding parameters $(N + 1)d$ | $17 \cdot 192 = $ **3,264** | $65 \cdot 192 = $ **12,480** |
| attention entries per head per layer $(N + 1)^2$ | $17^2 = $ **289** | $65^2 = $ **4,225** |

Halving the patch size makes the patch embedding *smaller* (shorter patch vectors) but quadruples the tokens, and the
attention cost grows about 15× (289 → 4,225). Small patches are expensive in compute, not in parameters.

(b) With $P = 2$ the 2×4 image has $N = 1 \times 2 = 2$ patches, read row by row inside each patch:
$\mathbf{p}_1 = (1, 2, 5, 6)$, $\mathbf{p}_2 = (3, 4, 7, 8)$. The kernel flattened in (row, column) order is $\mathbf{w} = (1, 0, 0, -1)$, so
$z_1 = 1 - 6 + 0.5 = $ **−4.5** and $z_2 = 3 - 8 + 0.5 = $ **−4.5**. The convolution with stride 2 places the kernel on exactly the
same two windows and computes the same dot products plus the bias, so its two outputs are also −4.5 and −4.5.

(c) At 224 with $P = 16$: $14 \times 14 = 196$ patch positions plus the class token, **197** position vectors. At 320: $20 \times 20 =
400$ patches, **401** needed. Keep the class token's vector as it is, reshape the 196 patch vectors into their 14×14 grid
(each cell a 768-vector), resize that grid to **20×20** with 2-D (bicubic or bilinear) interpolation, and flatten back.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) $N$ and patch-vector length for both $P$ | 2 |
| (a) both parameter counts and attention entries for both $P$, with the class token included | 3 |
| (b) correct patch vectors in row-major order inside each patch | 2 |
| (b) both outputs, and the argument that the strided convolution computes the same dot products | 1 |
| (c) 197 and 401, class token kept, interpolation on the 2-D grid (not on the flat list of 196) | 2 |

**Likely mistakes:**

- Forgetting the class token in the position-embedding count or the attention size ($N^2$ instead of $(N + 1)^2$).
- Writing the patch column by column, (1, 5, 2, 6), instead of row by row. With this kernel the answer is the same by
  coincidence (the first and last entries do not move), so a correct number does not prove a correct order: test your
  ordering with a kernel such as (1, 2, 3, 4).
- Interpolating the 196 vectors as a 1-D sequence (stretching the list to 400): it destroys the 2-D neighbourhoods the
  model learned.

## Exercise 2 (code)

**Solution.** [`g2_1_vision_transformers_ex2.py`](g2_1_vision_transformers_ex2.py) reuses the lab's tiny ViT, CNN and
training recipe (AdamW, one-cycle to $2 \times 10^{-3}$, 6 epochs, seed 0) on nested subsets of Fashion-MNIST (the 2,000 images
are inside the 5,000, which are inside the 20,000) and the same 2,000 test images, then retrains the ViT on 10,000
images with the position embeddings frozen at zero. Real output (run 2026-12):

```text
== (a) test accuracy against training-set size ==
n =  2,000: tiny ViT 0.6470, small CNN 0.8065, gap +0.1595
n =  5,000: tiny ViT 0.7475, small CNN 0.8545, gap +0.1070
n = 20,000: tiny ViT 0.8630, small CNN 0.9075, gap +0.0445

== (b) no position embeddings, 10,000 images ==
position embeddings on : test accuracy 0.8350
position embeddings off: test accuracy 0.7945
~ elapsed: 578.5 s
```

**Reading it.**

- **(a) The gap shrinks as data grows:** the CNN's lead is 16 points at 2,000 images, 11 at 5,000 and 4.5 at 20,000. That is the inductive-bias story in numbers: the CNN's
  built-in locality and weight sharing are worth most when data is scarce; the ViT has to *learn* them from examples,
  and catches up as examples accumulate. The CNN still wins at 20,000, and nothing here shows the ViT overtaking; that
  needs far more data (pretraining on millions of images, as the lesson's pretrained probe shows).
- **(b) Removing position embeddings costs 4 points** (0.8350 to 0.7945), not a collapse. Without them, attention is
  permutation-equivariant and the class token pools a *bag* of patches. But each 4×4 patch's *content* still says a
  lot: a patch of sole, collar or strap is informative wherever it sits, and Fashion-MNIST images are centred, so
  some content (an all-black border patch, say) correlates with position. What is lost is layout ("the strap is above
  the sole"), which matters for the classes that differ mainly in shape (shirt, T-shirt, pullover, coat).
- **The 10,000-image run with position embeddings** scores 0.8350 here against 0.8305 in the lab: the subsets differ
  (nested subsets drawn for this exercise, not the lab's sample), so half a point is run-to-run noise. Treat any
  difference below about 1 point on 2,000 test images as noise.
- **Caveats:** one seed per point, 6 epochs (the ViT is further from convergence than the CNN at every size), three
  sizes. The *direction* of each finding is solid; the exact gaps are not.

Plot: `outputs/g2_1_ex2/accuracy_vs_data.png`.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| Same recipe, seed and test set for every run; nested training subsets (or a stated reason not to) | 2 |
| (a) both models at three sizes, plotted on a log x-axis, with the gap at each size | 3 |
| (a) correct reading: the gap shrinks with data, and the claim is limited to what three sizes and one seed show | 2 |
| (b) position embeddings removed properly (zero *and* frozen, or the parameter deleted), not just re-initialized | 2 |
| (b) explains why the loss is small: patch contents carry position cues, attention is permutation-equivariant, the class token sees a bag of patches | 2 |
| Code quality: shapes, no leakage of test data into normalization, runs end to end | 1 |

**Likely mistakes:**

- Re-drawing a fresh random subset for each size, so differences mix data size with which images were drawn.
- Training the larger subsets for the same number of *steps* instead of epochs (or the reverse) without saying so; both
  are defensible, but they answer different questions.
- Setting `self.pos` to zeros but leaving `requires_grad=True`, so the model simply learns them back.
- Concluding "the ViT overtakes the CNN at 20,000 images" from one seed when the gap is within a point.

## Exercise 3 (think)

**Strong answer:** "Start with what is cheapest and most likely to work, and measure each step on a fixed validation
split stratified by class (and by production line or date if the data has such groups, to avoid leakage, B1.4).
(1) A linear probe on a pretrained encoder's features (ViT-B/16 or a self-supervised one such as DINOv2, VERIFY current
options) gives a baseline in an hour. (2) Fine-tune a pretrained CNN and a pretrained ViT end to end with augmentation
that preserves the defect (flips and small crops, not heavy blur). (3) Training a ViT from scratch on 3,000 images is
the last resort: the lab and the ViT paper both show it trails a CNN at this scale. At 512×512 with $P = 16$ the image
is $32 \times 32 = 1{,}024$ tokens, so attention costs about $(1025/197)^2 \approx 27$ times the 224-pixel cost per layer; fine-tuning
is still feasible on one GPU with a small batch, mixed precision and position-embedding interpolation. For defects a
few pixels wide, a 16-pixel patch (3% of the width at 512) can average them away; I would check per-class recall on the
smallest defects, try a higher resolution or tiling the image into crops, and compare with a CNN, whose early layers
work at pixel resolution. I would also look at the errors (D2.5) and at Grad-CAM or attention maps to confirm the model
looks at the defect, not at the background or the camera."
**Weak answer:** "Use a ViT because transformers are the state of the art, and train it on the 3,000 images."
**Why the weak one fails:** ignores the data-scale argument, ignores pretraining, gives no token or compute estimate, no
evaluation plan, and no thought for small defects.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Order: probe → fine-tune pretrained (CNN and ViT) → from scratch last, with the data-scale reason | 3 |
| Token count 1,024 at 512/16 and the quadratic attention cost | 2 |
| A concrete plan for small defects (resolution, tiling, per-class recall on small defects) | 2 |
| Evaluation design: grouped or stratified split, error analysis | 1 |

## Scoring

Total 30 pts. Pass ≥ 70% (21). Topic ids to revisit for each lost criterion: patch counts and shapes → G2.1, D1.1;
transformer block and attention cost → F1.2, F1.1; transfer learning, probes and fine-tuning → D2.1; augmentation →
D2.2; splits and leakage → B1.4; error analysis → D2.5.
