# D1.2 Pooling, receptive fields and a CNN in PyTorch

**Core** · Part D, week D1 (course week 17) · ~2.5 h · Lab:
[`labs/D/d1_2_pooling_cnn_pytorch.py`](../../labs/D/d1_2_pooling_cnn_pytorch.py)

## Why it matters

One convolution looks at a 3×3 patch. To recognise a shoe, a network needs units that see the whole shoe, so CNNs stack
convolutions and shrink the feature maps between them. Pooling is the cheapest way to shrink, and the **receptive
field** is how you check that the last layer can actually see the objects you care about. A detector whose deepest units
see 40 pixels will not recognise a 300-pixel object from its shape, however long you train it. This lesson puts the
pieces together into a complete CNN in PyTorch and compares it with your Part C MLP on Fashion-MNIST. The result is less
dramatic than the folklore, and the reasons are worth understanding: what a CNN buys you is fewer parameters and some
tolerance to small shifts, not magic.

## Prerequisite check

- Can you compute an output size with $\lfloor(n + 2p - k)/s\rfloor + 1$ and a convolution's parameter count? If not, revisit
  [D1.1](d1_1_convolution.md).
- Can you say why a pixel that sits in several windows receives the *sum* of their gradients? If not, revisit
  [D1.1](d1_1_convolution.md) and [A4.3](../A/a4_3_chain_rule_graphs.md).
- Can you write the C2.2 training and evaluation loops, with `model.train()`, `model.eval()` and `torch.no_grad()`? If not,
  revisit [C2.2](../C/c2_2_dataset_dataloader_training_loop.md).
- Can you say what Adam does differently from SGD, in one sentence? If not, revisit [C3.1](../C/c3_1_optimizers.md).

## Intuition

**Pooling summarises a neighbourhood.** Split a feature map into 2×2 tiles and keep one number per tile: the largest
(**max pooling**) or the mean (**average pooling**). The map's height and width halve, the number of channels stays the
same, and there is nothing to learn: pooling has no parameters. It works on each channel separately.

Why throw information away? Three reasons.

1. **Compute.** Halving height and width quarters the number of positions, so every later convolution is 4× cheaper.
2. **Tolerance to small shifts.** Max pooling answers "did the detector fire *somewhere* in this 2×2 tile?". If an edge
   moves by one pixel but stays in the same tile, the pooled output does not change (the lab shows this with a single
   bright pixel). This is partial, local *invariance*, on top of the convolution's equivariance (D1.1). It is not full
   shift invariance: a move into the next tile changes the output.
3. **Bigger receptive fields** for the next layer, which is the next idea.

**The receptive field of a unit is the patch of the input image that can affect it.** A unit of the first 3×3 conv sees
3×3 pixels. A unit of a second 3×3 conv sees 3×3 *units* of the first layer, each of which sees 3×3 pixels, overlapping:
together 5×5 pixels. A third: 7×7. Each stride-1 layer adds $k - 1$ pixels. After a stride-2 layer (a 2×2 pool, say),
neighbouring units are 2 input pixels apart, so the *next* 3×3 conv adds $2 \times 2 = 4$ pixels instead of 2. Strides make
receptive fields grow fast. That is why CNNs downsample: a network of only stride-1 3×3 convs would need 100 layers to see
a 200-pixel object.

Stacking small kernels beats one big kernel. Three 3×3 convs see 7×7, like one 7×7 conv, but use $27C^2$ weights instead of
$49C^2$ (for $C$ channels in and out) and put three ReLUs in between instead of one, so they can compute more complicated
functions. VGG (D1.3) is built on this observation.

**A CNN is a feature pyramid.** The standard pattern is `[conv → ReLU] × a few → pool`, repeated: height and width shrink,
channels grow (6 → 16, or 32 → 64), and each stage's units see a larger part of the image with more kinds of detectors.
At the end, a **head** turns the final feature maps into class scores, either by flattening them into one long vector
for a dense layer (LeNet, VGG) or by **global average pooling** (GAP: the mean of each channel over all positions)
followed by one dense layer (ResNet and most networks after it). GAP has no parameters, works for any input size, and
throws away *where* a feature fired, which makes the classifier more shift-tolerant.

> **Bridge:** a CNN resembles a log aggregation pipeline: per-line parsers (first convs) feed per-minute rollups
> (pooling), which feed per-hour dashboards (deeper layers) where each number summarises a large window of raw lines.
> **Where it breaks:** a rollup's windows are fixed and its summaries are designed by you; a CNN's windows overlap,
> its "summaries" are learned features, and a max pool's gradient flows back only to the one value that won.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{X}$ | input to a pooling layer | `(N, C, H, W)` |
| $\mathbf{Y}$ | pooled output | `(N, C, H_out, W_out)` |
| $k$, $s$ | pooling window size and stride | int |
| $\mathcal{W}_{ij}$ | the set of input positions in output $(i, j)$'s window | set of $k^2$ positions |
| $r_l$ | receptive field (side, in input pixels) of a unit after layer $l$; $r_0 = 1$ | int |
| $j_l$ | jump: input pixels between two neighbouring units after layer $l$; $j_0 = 1$ | int |
| $k_l$, $s_l$ | kernel size and stride of layer $l$ | int |

As in D1.1, indices start at 0 and pooling is applied to each image $n$ and channel $c$ separately (dropped from the
formulas below).

**Forward.** The output size follows D1.1's formula, usually with $p = 0$: $H_{\text{out}} = \lfloor(H - k)/s\rfloor + 1$. With $k = s = 2$ the windows tile the map and
$H_{\text{out}} = \lfloor H/2\rfloor$. Then

$$Y_{ij} = \max_{(a, b) \in \mathcal{W}_{ij}} X_{ab}\quad\text{(max)},\qquad Y_{ij} = \frac{1}{k^2}\sum_{(a, b) \in \mathcal{W}_{ij}} X_{ab}\quad\text{(average)},$$

where $\mathcal{W}_{ij}$ holds rows $is$ to $is + k - 1$ and columns $js$ to $js + k - 1$.

**Backward, average pooling.** $Y_{ij}$ is a sum with weight $1/k^2$ on each input in its window, so
$\partial Y_{ij}/\partial X_{ab} = 1/k^2$ for $(a, b) \in \mathcal{W}_{ij}$. By the chain rule, each input gets $1/k^2$ of the upstream gradient of every window it is in:

$$\frac{\partial\mathcal{L}}{\partial X_{ab}} = \sum_{(i, j):\,(a, b) \in \mathcal{W}_{ij}}\frac{1}{k^2}\,\frac{\partial\mathcal{L}}{\partial Y_{ij}}.$$

**Backward, max pooling.** Within one window, the max equals the winning input $X_{a^*b^*}$; nudging the winner nudges the output
by the same amount, and nudging a loser (by a small amount) changes nothing. So $\partial Y_{ij}/\partial X_{ab} = 1$ if $(a, b)$ is the winner
$(a^*, b^*)$ of window $(i, j)$, and 0 otherwise:

$$\frac{\partial\mathcal{L}}{\partial X_{ab}} = \sum_{(i, j):\,(a, b) = \text{winner of } \mathcal{W}_{ij}}\frac{\partial\mathcal{L}}{\partial Y_{ij}}.$$

The forward pass must remember *which* input won (the "argmax"), because the backward pass needs it. With non-overlapping
windows each input wins at most once; with overlapping windows ($k > s$) the same input can win several windows and adds
their gradients. Ties (two equal maxima) are a non-differentiable point; PyTorch sends the gradient to the first maximum
in reading order, and so does the lab.

**Receptive field.** Walk the layers from the input. Let $j_{l-1}$ be the jump before layer $l$: moving one unit along the
previous layer's map moves $j_{l-1}$ pixels in the input. Layer $l$'s window covers $k_l$ neighbouring units of the previous layer.
Their receptive fields are each $r_{l-1}$ wide and start $j_{l-1}$ pixels apart, so together they span

$$r_l = r_{l-1} + (k_l - 1)\,j_{l-1}.$$

Neighbouring units of layer $l$ are $s_l$ units of layer $l - 1$ apart, so

$$j_l = j_{l-1}\,s_l.$$

Start from $r_0 = 1$ (a pixel sees itself) and $j_0 = 1$. Padding does not change $r_l$ (it adds zeros around the image, not
information); it changes where the receptive field sits, which matters only at the border.

**Effective receptive field.** The formula gives the region that *can* affect a unit. How much each pixel affects it is
not uniform: central pixels lie on many more paths through the network than border pixels (D1.1's window-count grid,
compounded over layers), so the gradient map is peaked in the middle and fades towards the edge. The key plot's left
panel shows it. The effective region is smaller than the theoretical one (Luo et al., 2016, in the references).

**Parameters of stacked versus single kernels.** Three 3×3 convs with $C$ channels in and out: $3 \times 9C^2 = 27C^2$ weights. One 7×7: $49C^2$. Same
receptive field, 45% fewer weights, three non-linearities instead of one.

## Worked example by hand

**Pooling a 4×4 map** with 2×2 windows and stride 2:

$$\mathbf{X} = \begin{pmatrix}1 & 3 & 2 & 0\\ 4 & 2 & 1 & 5\\ 0 & 1 & 3 & 2\\ 2 & 6 & 1 & 1\end{pmatrix}.$$

The four windows are the top-left $\{1, 3, 4, 2\}$, top-right $\{2, 0, 1, 5\}$, bottom-left $\{0, 1, 2, 6\}$ and bottom-right $\{3, 2, 1, 1\}$.

- Max: $(4, 5; 6, 3)$. The winners are at $(1, 0)$, $(1, 3)$, $(3, 1)$ and $(2, 2)$.
- Average: top-left $10/4 = 2.5$, top-right $8/4 = 2$, bottom-left $9/4 = 2.25$, bottom-right $7/4 = 1.75$.

Backward with $\partial\mathcal{L}/\partial\mathbf{Y} = (1, 2; 3, 4)$: max pooling puts 1 at $(1, 0)$, 2 at $(1, 3)$, 3 at $(3, 1)$, 4 at $(2, 2)$ and 0 everywhere else. Average pooling
spreads each value over its window: $1/4 = 0.25$ for the top-left four, $0.5$ top-right, $0.75$ bottom-left, $1$ bottom-right.

```text
== worked example by hand ==
input:
[[1 3 2 0]
 [4 2 1 5]
 [0 1 3 2]
 [2 6 1 1]]
max pool 2x2, stride 2:
[[4 5]
 [6 3]]
avg pool 2x2, stride 2:
[[2.5  2.  ]
 [2.25 1.75]]
backward with dL/dY = [[1, 2], [3, 4]]
max pool dX (gradient goes to each window's winner only):
[[0 0 0 0]
 [1 0 0 2]
 [0 0 4 0]
 [0 3 0 0]]
avg pool dX (each window shares its gradient equally):
[[0.25 0.25 0.5  0.5 ]
 [0.25 0.25 0.5  0.5 ]
 [0.75 0.75 1.   1.  ]
 [0.75 0.75 1.   1.  ]]
```

**Receptive field of conv3 → pool2 → conv3 → pool2 → conv3**, one row per layer, using $r_l = r_{l-1} + (k_l - 1)j_{l-1}$ then $j_l = j_{l-1}s_l$:

| Layer | $k$, $s$ | $r$ | $j$ |
|---|---|---|---|
| input | | 1 | 1 |
| conv3 | 3, 1 | $1 + 2 \times 1 = 3$ | 1 |
| pool2 | 2, 2 | $3 + 1 \times 1 = 4$ | 2 |
| conv3 | 3, 1 | $4 + 2 \times 2 = 8$ | 2 |
| pool2 | 2, 2 | $8 + 1 \times 2 = 10$ | 4 |
| conv3 | 3, 1 | $10 + 2 \times 4 = 18$ | 4 |

The last conv adds 8 pixels where the first added 2: same kernel, four times the jump.

**Shapes and parameters of the LeNet-style CNN** on a 28×28 image:

| Layer | Output | Parameters |
|---|---|---|
| `Conv2d(1, 6, 5, padding=2)` | $\lfloor(28 + 4 - 5)/1\rfloor + 1 = 28$: `(6, 28, 28)` | $6(1 \cdot 25 + 1) = 156$ |
| `MaxPool2d(2)` | `(6, 14, 14)` | 0 |
| `Conv2d(6, 16, 5)` | $14 - 5 + 1 = 10$: `(16, 10, 10)` | $16(6 \cdot 25 + 1) = 2{,}416$ |
| `MaxPool2d(2)` | `(16, 5, 5)` | 0 |
| `Flatten` | $16 \times 5 \times 5 = 400$ | 0 |
| `Linear(400, 120)`, `Linear(120, 84)`, `Linear(84, 10)` | 120, 84, 10 | $48{,}120 + 10{,}164 + 850$ |

Total 61,706. Notice where the parameters are: 2,572 in the convolutions, 59,134 in the dense layers.

## Key plot

![Three panels. Left: the gradient of one unit with respect to the input pixels is non-zero exactly in an 18 by 18 square, brightest in the middle. Middle: validation accuracy over 8 epochs; the small CNN is highest at about 0.88, the MLP and the LeNet-style CNN end near 0.84 to 0.85. Right: test accuracy against a shift of 0 to 3 pixels; all three start between 0.83 and 0.88, the CNNs keep 0.78 to 0.81 at 1 pixel while the MLP drops to 0.68, and all fall to between 0.21 and 0.34 at 3 pixels](img/d1_2_receptive_field_cnn_vs_mlp.png)

Left: the calculator's 18×18 receptive field, measured by back-propagating from one unit, and brighter in the middle (the
effective receptive field). Middle: a small modern CNN beats the MLP with a quarter of its parameters; the 1998-sized
LeNet only ties it after 8 epochs. Right: none of the models is shift invariant, but the CNNs degrade more slowly.

## From scratch in NumPy

**Pooling forward** stores the argmax of every window; **backward** routes the gradient with it. For max pooling,
`np.divmod(arg, k)` turns the winner's flat index inside the $k \times k$ window into a row and column offset, and `np.add.at` adds the
upstream gradient there (`add.at`, not `+=` with fancy indexing, so that an input that wins several overlapping windows
gets all their gradients):

```python
win = X[:, :, i*stride : i*stride + k, j*stride : j*stride + k].reshape(N, C, k * k)
arg[:, :, i, j] = win.argmax(axis=-1)            # forward: remember the winner
Y[:, :, i, j] = win.max(axis=-1)
...
u, v = np.divmod(arg[:, :, i, j], k)               # backward: row, column of the winner
np.add.at(dX, (n_idx, c_idx, i*stride + u, j*stride + v), dY[:, :, i, j])
```

```text
== pooling from scratch, checked against PyTorch ==
max pool k=2 stride=2: Y (2, 3, 4, 4), forward and backward match PyTorch: OK
max pool k=3 stride=2: Y (2, 3, 4, 3), forward and backward match PyTorch: OK
max pool k=3 stride=1: Y (2, 3, 7, 6), forward and backward match PyTorch: OK
avg pool k=2 stride=2: Y (2, 3, 4, 4), forward and backward match PyTorch: OK
avg pool k=3 stride=2: Y (2, 3, 4, 3), forward and backward match PyTorch: OK
(k=3, stride 2 and stride 1 are overlapping windows: one input can win in several windows)

== pooling and small shifts ==
bright pixel at column 2: max-pooled row 1 = [0, 1, 0, 0]
bright pixel at column 3: max-pooled row 1 = [0, 1, 0, 0]
bright pixel at column 4: max-pooled row 1 = [0, 0, 1, 0]
```

Columns 2 and 3 are in the same 2×2 tile, so the pooled output does not move; column 4 is in the next tile, and it does.

**The receptive-field calculator** is the two-line recursion:

```python
def receptive_field(layers):           # layers: [(kernel, stride), ...]
    r, j, out = 1, 1, []
    for k, s in layers:
        r = r + (k - 1) * j
        j = j * s
        out.append((r, j))
    return out
```

To check it, the lab builds each stack with all weights equal to 1, no ReLUs and average pooling (so no path can cancel
another or be switched off), back-propagates a gradient of 1 from one output unit near the centre, and measures the
bounding box of the input pixels whose gradient is non-zero:

```text
== receptive field calculator ==
three 3x3 convs                          r after each layer [3, 5, 7], jumps [1, 1, 1]
one 7x7 conv                             r after each layer [7], jumps [1]
conv3, pool2, conv3, pool2, conv3        r after each layer [3, 4, 8, 10, 18], jumps [1, 2, 2, 4, 4]
LeNet-style: conv5, pool2, conv5, pool2  r after each layer [5, 6, 14, 16], jumps [1, 2, 2, 4]
weights with C channels in and out: three 3x3 convs 3 x 9 C^2 = 27 C^2; one 7x7 conv 49 C^2

== receptive field, measured by back-propagating one pixel ==
three 3x3 convs                          output (42, 42), non-zero input region 7x7, calculator 7: OK
one 7x7 conv                             output (42, 42), non-zero input region 7x7, calculator 7: OK
conv3, pool2, conv3, pool2, conv3        output (8, 8), non-zero input region 18x18, calculator 18: OK
LeNet-style: conv5, pool2, conv5, pool2  output (9, 9), non-zero input region 16x16, calculator 16: OK
same stack with max pooling and random weights: 242 input pixels get gradient (the receptive field has 324)
```

The last line is the real-network version: with max pooling only the winners pass gradient back, so for one particular
input only 242 of the 324 pixels in the receptive field affected the unit at all. The receptive field is an upper bound.

## With PyTorch

**The models.** The lab trains three models with identical data (10,000 training images, 2,000 validation, 2,000 test,
pixels in $[0, 1]$), optimizer (Adam, $\eta = 10^{-3}$), batches (64 images, in the same order for each model) and 8 epochs: the Part C MLP (C2.2, without dropout), the LeNet-style CNN from
the worked example, and a small modern CNN with 3×3 kernels:

```python
small_cnn = nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # (32, 14, 14)
    nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # (64, 7, 7)
    nn.Flatten(),                                                              # (3136,)
    nn.Linear(64 * 7 * 7, 10),
)
```

The lab prints every layer's output shape by passing a zero tensor through the layers one at a time. Do this for every
CNN you write; it takes a second and catches the `Linear` input-size bug before training:

```text
== a LeNet-style CNN: shapes and parameters ==
Conv2d     -> (6, 28, 28)  params    156
ReLU       -> (6, 28, 28)  params      0
MaxPool2d  -> (6, 14, 14)  params      0
Conv2d     -> (16, 10, 10)  params   2416
ReLU       -> (16, 10, 10)  params      0
MaxPool2d  -> (16, 5, 5)  params      0
Flatten    -> (400,)  params      0
Linear     -> (120,)  params  48120
ReLU       -> (120,)  params      0
Linear     -> (84,)  params  10164
ReLU       -> (84,)  params      0
Linear     -> (10,)  params    850
LeNet-style total params 61,706
small CNN Conv2d     -> (32, 28, 28)  params    320
small CNN MaxPool2d  -> (32, 14, 14)  params      0
small CNN Conv2d     -> (64, 14, 14)  params  18496
small CNN MaxPool2d  -> (64, 7, 7)  params      0
small CNN Flatten    -> (3136,)  params      0
small CNN Linear     -> (10,)  params  31370
small CNN total params 50,186; MLP 784-256-10 params 203,530
```

**Training and the test set.** The C2.2 loops, unchanged. Then the test set once, and the same test images shifted right
and down by 1, 2 and 3 pixels (the models never saw shifted images in training):

```text
== training the CNN and the MLP ==
MLP 784-256-10     params 203,530  train loss by epoch 0.806 0.534 0.474 0.438 0.417 0.389 0.370 0.353
                   val acc by epoch 0.779 0.834 0.824 0.825 0.843 0.849 0.837 0.842
LeNet-style CNN    params  61,706  train loss by epoch 1.132 0.675 0.601 0.560 0.516 0.482 0.453 0.430
                   val acc by epoch 0.730 0.743 0.774 0.793 0.817 0.821 0.830 0.847
small CNN 32-64    params  50,186  train loss by epoch 0.799 0.472 0.406 0.362 0.338 0.309 0.291 0.275
                   val acc by epoch 0.788 0.856 0.839 0.860 0.855 0.880 0.864 0.882

== test set, once, and shifted test images ==
MLP 784-256-10     test loss 0.4445  test accuracy 0.8345  shifted by 1, 2, 3 px: 0.684 0.383 0.207
LeNet-style CNN    test loss 0.4467  test accuracy 0.8370  shifted by 1, 2, 3 px: 0.779 0.616 0.343
small CNN 32-64    test loss 0.3539  test accuracy 0.8760  shifted by 1, 2, 3 px: 0.811 0.587 0.288
```

How to read this honestly:

- **The small CNN wins on the clean test set by about 4 points** (87.6% vs 83.5%) with a quarter of the parameters. On 2,000
  test images the standard error of one accuracy is about $\sqrt{0.85 \times 0.15/2000} \approx 0.8$ points (A6.2), so a 4-point gap is well outside
  the noise; a 1-point gap would not be. It also has the lowest training loss: here the CNN is not winning by
  overfitting less; it fits the data better per parameter.
- **The LeNet-style CNN only ties the MLP.** Its 6 and 16 channels were sized for 1998 hardware; with so few detectors it
  learns slowly (val accuracy 0.73 after epoch 1, against 0.79 for the small CNN). Width matters.
- **Fashion-MNIST is easy mode for an MLP.** Every item is centred, upright and the same size, so a pixel position means
  roughly the same thing in every image, and the MLP's position-specific weights are not a handicap. The bigger
  advantage of CNNs shows on photos where objects appear anywhere, at any size (CIFAR-10 in D1.3).
- **Shifts break the MLP fastest.** One pixel costs the MLP 15 points and the CNNs 6–7. But *no* model is shift invariant:
  at 3 pixels everything is between 21% and 34%. The convolutions are equivariant, but the `Flatten` + `Linear` head ties each
  feature to a position. A global-average-pooling head and shift augmentation (D2.2) are the fixes; exercise 2 tests the
  first one.

**Global average pooling** is one line, `nn.AdaptiveAvgPool2d(1)` then `nn.Flatten()`, and it makes the head independent of the
input size:

```text
== global average pooling ==
feature map (2, 16, 5, 5) -> GAP -> (2, 16); equals mean over H, W: True
feature map (2, 16, 7, 7) -> GAP -> (2, 16); equals mean over H, W: True
feature map (2, 16, 13, 9) -> GAP -> (2, 16); equals mean over H, W: True
```

## In practice

- **When to use it:** `MaxPool2d(2)` after a block of convolutions to halve the resolution is the classic choice and still
  fine for small models. Many modern networks downsample with stride-2 convolutions instead (learned downsampling), and
  almost all end with global average pooling before the classifier. Compute the receptive field of your last layer and
  compare it with the size of the objects in your images.
- **Failure modes:**
  - *Receptive field smaller than the objects:* the model classifies on texture, not shape, and fails on objects that
    share textures. Notice it by computing $r$ for the last layer; fix it with more stride or depth, or by downsampling the
    input.
  - *Downsampling too early or too much:* small objects disappear (a 6-pixel object after three 2× poolings is less than
    one unit). Notice it as poor recall on small objects (D2.3); fix it with fewer early strides or a feature pyramid.
  - *Hard-coded `Linear` input size:* changing the image size or a padding breaks `Flatten`'s output size. Print the shape
    trace, use `nn.LazyLinear`, or use GAP.
  - *Assuming invariance:* a model with a flatten head trained on centred images fails on shifted ones (the lab's right
    panel). Test on shifted or cropped images before trusting it.
  - *Ties in max pooling* after a ReLU (many exact zeros): the gradient goes to the first zero; harmless in practice, but
    it is why a finite-difference gradient check of max pooling must avoid ties.
- **Defaults that work:** 3×3 convs with `padding=1`, channels doubling each time the resolution halves (32 → 64 → 128),
  `MaxPool2d(2)` or a stride-2 conv to downsample, `AdaptiveAvgPool2d(1)` + one `Linear` as the head. Normalize inputs with the
  training set's mean and standard deviation (Fashion-MNIST works in $[0, 1]$ too). VERIFY (as of 2026-12): `nn.MaxPool2d`'s tie-breaking
  and `ceil_mode=False` default.

## Exercises

Save your work to `my-work/D/d1_2_pooling_cnn_pytorch.md` (or `.py`) and ask for a review.

1. **By hand:** (a) Apply 3×3 max pooling with stride 2 (no padding) to
   $\mathbf{X} = \begin{pmatrix}1 & 5 & 2 & 0 & 3\\ 4 & 2 & 6 & 1 & 0\\ 0 & 3 & 1 & 7 & 2\\ 2 & 1 & 0 & 4 & 1\\ 5 & 0 & 2 & 1 & 3\end{pmatrix}$:
   give the output shape, the values, and $\partial\mathcal{L}/\partial\mathbf{X}$ for $\partial\mathcal{L}/\partial\mathbf{Y}$ = all ones. Which input receives gradient from more than one window,
   and why? (b) Compute $r$ and $j$ after every layer of: conv3, conv3, pool2, conv3, conv3, pool2, conv3, conv3, conv3, pool2 (the
   start of VGG-16). How many more 3×3 stride-1 convs would be needed to reach a 100-pixel receptive field without any
   further pooling? (c) Give the shape trace and parameter count of `Conv2d(3, 32, 3, padding=1)` → `MaxPool2d(2)` → `Conv2d(32, 64, 3,
   padding=1)` → `MaxPool2d(2)` → `Flatten` → `Linear(?, 10)` on a 32×32×3 image, and again with `AdaptiveAvgPool2d(1)` before the `Flatten`.
2. **Code:** (a) Write `rf_from_model(model)` that reads `kernel_size` and `stride` from every `nn.Conv2d`, `nn.MaxPool2d` and `nn.AvgPool2d` in an
   `nn.Sequential` (ignoring other layers) and returns $(r, j)$ after each. Check it on the lab's LeNet-style and small CNNs against
   the measured (back-propagated) receptive field. (b) Give the small CNN a global-average-pooling head
   (`AdaptiveAvgPool2d(1)`, `Flatten`, `Linear(64, 10)`), train it exactly as the lab does, and compare it with the flatten-head small CNN on
   parameters, clean test accuracy and the 1-, 2- and 3-pixel shift tests. Explain the result.
3. **Think:** You are classifying 1024×1024 chest X-rays as normal or abnormal. A colleague proposes a CNN of six blocks,
   each `conv3 → conv3 → MaxPool2d(2)`, ending in global average pooling, on images downsampled to 256×256 "to save GPU memory".
   Compute the receptive field and the size of the final feature map, and say what is lost at each of the two
   downsampling decisions (the resize, and the pooling). Some abnormalities (a small nodule) are 5–10 pixels wide at full
   resolution; others (an enlarged heart) span half the image. What would you change, and what would you measure to
   check that the change helped?

## Takeaways

1. Pooling summarises each window per channel (max or mean), has no parameters, cuts later compute by 4× per 2× halving,
   and makes the output tolerant to shifts within a window.
2. Max pooling's backward pass sends each window's gradient to its winner only; average pooling shares it equally. The
   forward pass must store the winners.
3. Receptive field: $r_l = r_{l-1} + (k_l - 1)j_{l-1}$, $j_l = j_{l-1}s_l$. Strides make it grow fast; three 3×3 convs see 7×7 with fewer weights and more non-linearities than
   one 7×7. The effective receptive field is smaller and centre-weighted.
4. A CNN is conv-ReLU-pool stages that shrink space and grow channels, plus a head; print the shape trace, and prefer a
   global-average-pooling head.
5. On centred Fashion-MNIST a small CNN beats the MLP by about 4 points with 4× fewer parameters and degrades more slowly
   under shifts, but no flatten-head model is shift invariant.

**What builds on this:** [D1.3](d1_3_lenet_to_resnet.md) (LeNet, VGG and ResNet are this lesson's pattern at scale);
[D2.1](../D/d2_1_transfer_learning.md) (reusing a pretrained CNN's feature pyramid); [D2.3](../D/d2_3_object_detection.md)
(receptive fields and strides decide which objects a detector can see); [D2.4](../D/d2_4_segmentation.md) (a U-Net
undoes the pooling); [D2.5](../D/d2_5_vision_error_analysis.md) (Grad-CAM reads the last feature maps before global
pooling).

**References:** Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, "Gradient-Based Learning Applied to Document Recognition",
*Proceedings of the IEEE*, 1998 (LeNet-5). W. Luo, Y. Li, R. Urtasun, R. Zemel, "Understanding the Effective Receptive
Field in Deep Convolutional Neural Networks", NeurIPS 2016, arXiv:1701.04128 (VERIFY link). M. Lin, Q. Chen, S. Yan,
"Network In Network", 2013, arXiv:1312.4400 (global average pooling; VERIFY link). Stanford CS231n course notes,
"Convolutional Neural Networks" (VERIFY link: https://cs231n.github.io/convolutional-networks/).
