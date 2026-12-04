# Answer key: D1.2 Pooling, receptive fields and a CNN in PyTorch

Lesson: [`lessons/D/d1_2_pooling_cnn_pytorch.md`](../../../lessons/D/d1_2_pooling_cnn_pytorch.md)

## Exercise 1 (by hand)

**Solution (a).** Shape: $\lfloor(5 - 3)/2\rfloor + 1 = 2$, so 2×2. The windows overlap (rows and columns 0–2 and 2–4 share row and column 2):

| Output | Window (rows, cols) | Values | Max, at |
|---|---|---|---|
| $(0,0)$ | 0–2, 0–2 | 1 5 2 / 4 2 6 / 0 3 1 | 6 at $(1, 2)$ |
| $(0,1)$ | 0–2, 2–4 | 2 0 3 / 6 1 0 / 1 7 2 | 7 at $(2, 3)$ |
| $(1,0)$ | 2–4, 0–2 | 0 3 1 / 2 1 0 / 5 0 2 | 5 at $(4, 0)$ |
| $(1,1)$ | 2–4, 2–4 | 1 7 2 / 0 4 1 / 2 1 3 | 7 at $(2, 3)$ |

$\mathbf{Y} = \begin{pmatrix}6 & 7\\ 5 & 7\end{pmatrix}$. With $\partial\mathcal{L}/\partial\mathbf{Y}$ = ones, each window sends 1 to its winner: $(1, 2)$ gets 1, $(4, 0)$ gets 1, and $(2, 3)$ gets **2**, because it wins two
windows (it lies in the overlap of windows $(0, 1)$ and $(1, 1)$ and is the largest value in both). Every other entry is 0. The 6 at $(1, 2)$
is also in window $(0, 1)$, but loses there to the 7.

```text
== check of exercise 1 ==
(a) Y (2, 2): [[6, 7], [5, 7]]
(a) dL/dX:
tensor([[0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 2, 0],
        [0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0]], dtype=torch.int32)
```

**(b)** With $r \leftarrow r + (k - 1)j$, then $j \leftarrow js$:

| Layer | conv3 | conv3 | pool2 | conv3 | conv3 | pool2 | conv3 | conv3 | conv3 | pool2 |
|---|---|---|---|---|---|---|---|---|---|---|
| $r$ | 3 | 5 | 6 | 10 | 14 | 16 | 24 | 32 | 40 | 44 |
| $j$ | 1 | 1 | 2 | 2 | 2 | 4 | 4 | 4 | 4 | 8 |

After the third pool the jump is 8, so each further 3×3 conv adds $2 \times 8 = 16$: $44 + 16n \ge 100$ needs $n \ge 3.5$, so **4 convs** ($r = 108$).

```text
(b) VGG-16 start, (r, j) per layer: [(3, 1), (5, 1), (6, 2), (10, 2), (14, 2), (16, 4), (24, 4), (32, 4), (40, 4), (44, 8)]
(b) extra 3x3 convs to reach r >= 100: 4 (r = 108)
```

**(c)** Flatten head: `(32, 32, 32)` [$32(3 \cdot 9 + 1) = 896$] → `(32, 16, 16)` → `(64, 16, 16)` [$64(32 \cdot 9 + 1) = 18{,}496$] → `(64, 8, 8)` → `(4096,)` → `(10,)` [$4096 \cdot 10 + 10 = 40{,}970$].
Total **60,362**. GAP head: the same up to `(64, 8, 8)`, then `(64, 1, 1)` → `(64,)` → `(10,)` [$650$]. Total **20,042**: two thirds of the flatten model's
parameters were in its head.

```text
(c) flatten head: [(32, 32, 32), (32, 16, 16), (64, 16, 16), (64, 8, 8), (4096,), (10,)], params 60,362
(c) gap     head: [(32, 32, 32), (32, 16, 16), (64, 16, 16), (64, 8, 8), (64, 1, 1), (64,), (10,)], params 20,042
```

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) Shape and the four values | 2 |
| (a) $\partial\mathcal{L}/\partial\mathbf{X}$ with the 2 at $(2, 3)$, and the overlapping-window explanation | 2 |
| (b) The table of $r$ and $j$ | 2 |
| (b) 4 extra convs, with the jump of 8 as the reason | 1 |
| (c) Both shape traces and parameter counts | 2 |
| (c) Notes where the parameters went (the flatten head) | 1 |

**Likely mistakes:**

- Treating 3×3 stride-2 pooling as non-overlapping and drawing four disjoint tiles (impossible on a 5×5 map).
- Giving $(2, 3)$ a gradient of 1: forgetting that the backward pass *adds* over windows.
- In (b), updating $j$ before $r$ (using the new jump for the current layer): the pool rows come out 2 too big and the error grows.
- Adding $k - 1 = 2$ per conv regardless of the jump, and concluding that 28 more convs are needed.
- In (c), $\lfloor 32/2\rfloor$ applied before the conv, or forgetting that `padding=1` keeps the size.

## Exercise 2 (code)

**Solution:** [`d1_2_pooling_cnn_pytorch_ex2.py`](d1_2_pooling_cnn_pytorch_ex2.py). (a) Iterate over `model.named_children()`, and for each
`nn.Conv2d`, `nn.MaxPool2d` or `nn.AvgPool2d` read `kernel_size` and `stride` (they are ints on pooling layers and tuples on `Conv2d`; normalize them),
then apply the recursion. Activations, `Flatten` and `Linear` do not change $r$ or $j$. The check rebuilds the convolutional part as
single-channel, all-ones convolutions and average pools, so nothing can cancel, and measures the non-zero region of the
input gradient of one central unit, as the lab did.

```text
== 2(a) receptive field read from a model ==
LeNet-style: [('0:Conv2d', 5, 1), ('2:MaxPool2d', 6, 2), ('3:Conv2d', 14, 2), ('5:MaxPool2d', 16, 4)]
  calculator 16, measured 16: OK
small CNN: [('0:Conv2d', 3, 1), ('2:MaxPool2d', 4, 2), ('3:Conv2d', 8, 2), ('5:MaxPool2d', 10, 4)]
  calculator 10, measured 10: OK
```

(b) Same data, seed, batches, optimizer and epochs as the lab; only the head changes.

```text
== 2(b) global-average-pooling head versus flatten head ==
flatten head: params 50,186  test acc 0.8760  shifted 1, 2, 3 px: 0.812 0.586 0.288
gap     head: params 19,466  test acc 0.7005  shifted 1, 2, 3 px: 0.673 0.573 0.510
```

(The flatten-head numbers differ from the lab's in the third decimal for the shifted sets: this script evaluates in one
batch, the lab in batches of 512, and float32 sums in a different order can flip a prediction that sits on a tie.)

**The explanation, which is the point of the exercise.** The GAP head is far more shift-tolerant (51% at 3 pixels against
29%: the accuracy *drops less*, 19 points against 59), and it has 61% fewer parameters. But its clean accuracy falls from 87.6% to 70.1%. The reason is the
receptive field from part (a): the small CNN's last units see only **10×10 pixels** of a 28×28 image. GAP averages 49 such
local readings into one vector of 64 numbers, so the head knows *which local textures* occur but not *where*. Telling a
shirt from a pullover or a coat needs the layout (collar here, sleeves there), which the flatten head keeps and GAP
throws away. GAP works in ResNets because their last units see the whole image (ResNet-18's theoretical receptive field
is larger than a 224×224 input, D1.3): each channel is then already a whole-object feature, and averaging loses little.
The fix here is not to abandon GAP but to deepen the network, or add downsampling, so that the last layer's receptive
field covers the object before pooling it away.

**Rubric (14 pts):**

| Criterion | Points |
|---|---|
| (a) Reads kernel and stride from the modules, handles int vs tuple, skips non-spatial layers | 3 |
| (a) Checked against a measured receptive field on both models | 2 |
| (b) GAP model correct (`AdaptiveAvgPool2d(1)`, `Flatten`, `Linear(64, 10)`), trained identically (same seed, batches, epochs) | 3 |
| (b) Reports parameters, clean accuracy and all three shifts for both heads | 2 |
| (b) Explains the clean-accuracy drop with the 10-pixel receptive field and the lost layout | 3 |
| Readable, typed, shapes stated | 1 |

**Likely mistakes:**

- Concluding "GAP is worse, don't use it" from one small model. The result depends on the receptive field; in a deep network
  GAP is the standard head.
- Comparing the two heads with different batch orders or seeds, then reading a 1-point difference as a finding.
- Counting `nn.ReLU` or `nn.Flatten` as layers in the recursion, or crashing on `kernel_size` being an int for pooling and a tuple
  for convolutions.
- Measuring the receptive field on the trained network with random inputs and max pooling, which gives a smaller, input-
  dependent region (the lab's 242 of 324 pixels), not the theoretical one.

## Exercise 3 (think)

**Strong answer:** Six blocks of conv3, conv3, pool2 on 256×256 end in a **4×4** map ($256/2^6$) with a theoretical receptive field of
**316 pixels** (jump 64), larger than the image, so the last layer can in principle see everything; the effective receptive field
is smaller and centre-weighted. Two separate losses:

- *The resize from 1024 to 256* divides every length by 4 before the network sees anything. A 5–10 pixel nodule becomes
  1.25–2.5 pixels, mixed with its neighbours by the resampling; for the faintest ones the information is simply gone,
  and no architecture can recover it. The enlarged heart (half the image, about 128 pixels after resizing) survives easily.
- *The pooling* then halves the resolution six times. That is what makes the large receptive field possible, and it is fine
  for global findings, but a tiny nodule's signal must survive five rounds of max pooling mixed with everything else in its
  64×64-pixel cell at the end, and GAP then averages it with 15 other cells. Small, local findings get diluted.

What to change: keep more resolution (512×512 or full resolution with crops/tiles, using mixed precision and gradient
checkpointing from C4.2 to pay for the memory), or a two-scale design: the downsampled image for global findings plus
high-resolution patches or a feature pyramid for small ones; replace GAP with attention or max pooling over positions for
findings that occupy a small area. What to measure: recall (sensitivity) **broken down by finding size** (B4.1 metrics per
group, B4.6), not only overall AUC, since overall numbers are dominated by the large, common findings; check with Grad-CAM
(D2.5) that small-nodule positives are detected *at the nodule*; and keep a test set with radiologist-marked nodule sizes.
Compare against the current model on the same split, with confidence intervals.

**Weak answer:** "The receptive field is 316, which covers the whole image, so the model can see everything and the design
is fine; downsampling just saves memory." It confuses being *able* to see the whole image with *resolving* small details,
ignores that the resize discards the nodule before the network starts, and proposes no measurement by finding size.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Correct receptive field (316) and final map (4×4), with the effective-receptive-field caveat | 2 |
| Separates the two losses: the resize destroys small detail; pooling/GAP dilutes local signals | 3 |
| A concrete change (higher resolution, tiles, two scales, pyramid, different pooling) | 1 |
| Measures recall by finding size (and checks localization), not only an overall metric | 2 |

## Scoring

Total 32 pts. Pass ≥ 70% (23 pts). Topic ids to revisit for each lost criterion: pooling forward and backward → this
lesson's math section and A4.3; the receptive-field recursion → this lesson; the output-shape formula and parameter
counts → D1.1; per-group metrics in exercise 3 → B4.1 and B4.6; Grad-CAM → D2.5.
