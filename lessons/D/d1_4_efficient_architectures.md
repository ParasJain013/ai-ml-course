# D1.4 Efficient architectures: depthwise separable convolutions (MobileNet, EfficientNet)

**Depth** · Part D, week D1 (course week 17) · ~1.5 h · Lab:
[`labs/D/d1_4_efficient_architectures.py`](../../labs/D/d1_4_efficient_architectures.py)

## Why it matters

A model is only useful if it runs where it is needed, within its latency and cost budget: on a phone, on a CPU-only
server, or for millions of images a day where every millisecond is money. A ResNet-50 needs about 4 billion
multiply–adds per 224×224 image; a MobileNetV3-Small needs 57 million, for about 8 points less ImageNet accuracy. The
building block behind that gap is the depthwise separable convolution. This lesson teaches how it works and how to
count its cost. It also teaches the trap that catches most people the first time: **fewer multiply–adds does not mean
proportionally faster**. You will measure it on this laptop. When you serve a model in J2.1, this is the trade-off you
will be deciding.

## Prerequisite check

- Can you write the parameter count $C_{\text{out}}(C_{\text{in}}k^2 + 1)$ and the multiply–add count of a convolution layer? If not, revisit [D1.1](d1_1_convolution.md).
- Can you explain a residual block and a 1×1 projection shortcut? If not, revisit [D1.3](d1_3_lenet_to_resnet.md).
- Can you say what arithmetic intensity is and why a memory-bound operation runs below the hardware's peak FLOP/s?
  If not, revisit [C4.1](../C/c4_1_gpu_training.md).
- Can you say what BatchNorm does at inference time? If not, revisit [C3.4](../C/c3_4_normalization.md).

## Intuition

**A standard convolution does two jobs at once.** Each output value looks at a $k \times k$ window (*spatial filtering*)
across all $C_{\text{in}}$ channels (*channel mixing*), with a separate $k \times k$ slice of weights for every pair of input and output channels.
That is $C_{\text{out}} \times C_{\text{in}} \times k^2$ weights, and each is used at every output position.

**Do the two jobs separately.** A **depthwise separable convolution** splits the layer in two:

1. **Depthwise** $k \times k$ convolution: one $k \times k$ filter *per input channel*, applied to that channel only. No mixing: channel 5 of
   the output depends only on channel 5 of the input. In PyTorch this is `nn.Conv2d(C, C, k, groups=C)`.
2. **Pointwise** 1×1 convolution: at each pixel, mix the $C_{\text{in}}$ channel values into $C_{\text{out}}$ new ones. No spatial extent at all.

The spatial work is now done once per channel instead of once per channel *pair*, and the channel mixing costs only
$C_{\text{in}} C_{\text{out}}$ per pixel instead of $C_{\text{in}} C_{\text{out}} k^2$. For 3×3 kernels and typical channel counts that is 8–9 times fewer multiply–adds.

**What you give up.** The separable layer is a *restricted* standard convolution. It can only represent kernels in which,
for each input channel, every output channel uses the same spatial pattern, scaled by its own number. The lab checks
this: the separable block equals a standard convolution with kernel $W_{o,c,u,v} = P_{o,c}D_{c,u,v}$, and that kernel has rank 1 in a sense made precise
below, while a random standard kernel has rank 9. In practice networks built from separable blocks are a little less
accurate per layer, and make it up with more layers and channels for the same cost.

**The family.**

- **MobileNet v1** (2017): a VGG-like stack where every 3×3 conv after the first is replaced by depthwise + pointwise, each
  followed by BatchNorm and ReLU.
- **MobileNet v2** (2018): the **inverted residual** block. A 1×1 conv *expands* a narrow input (say 24 channels) by a factor
  of about 6, a depthwise 3×3 filters the wide tensor, a 1×1 conv *projects* back to narrow, with no ReLU after it (a
  "linear bottleneck": ReLU on a narrow tensor destroys information). The residual connection joins the narrow ends. It
  is "inverted" because a ResNet bottleneck is wide–narrow–wide.
- **MobileNet v3** (2019): blocks found by automated architecture search, plus squeeze-and-excitation (a tiny gate that
  rescales each channel using its global average) and the hard-swish activation.
- **EfficientNet** (2019): inverted-residual blocks with squeeze-and-excitation, and **compound scaling**: to make a bigger
  model, grow depth, width and input resolution together by fixed ratios rather than only one of them.

> **Bridge:** a 1×1 convolution is a `Linear(C_in, C_out)` applied independently at every pixel, exactly like
> mapping a function over the rows of a table. **Where it breaks:** a pointwise conv never looks at neighbouring
> pixels; all spatial context in a separable block comes from the depthwise filter, which never looks at other channels.
> Neither half alone can detect "a red horizontal edge"; together they can.

> **Bridge:** multiply–add counts are like big-O: a good first estimate, not a latency measurement. An $O(n)$ scan with
> random memory access can lose to an $O(n \log n)$ algorithm that stays in cache. **Where it breaks:** for convolutions
> the "cache misses" are predictable: a depthwise convolution does very little arithmetic per byte it reads, so it is
> memory-bound (C4.1) and runs far below the hardware's peak. Measure on the target device.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $C_{\text{in}}$, $C_{\text{out}}$ | input and output channels | int |
| $k$ | kernel size | int |
| $H_{\text{out}}$, $W_{\text{out}}$ | output height and width; $M = H_{\text{out}}W_{\text{out}}$ positions | int |
| $\mathbf{D}$ | depthwise weights, one $k \times k$ filter per channel | `(C_in, k, k)` |
| $\mathbf{P}$ | pointwise weights (a 1×1 conv) | `(C_out, C_in)` |
| $\mathbf{W}$ | a standard conv's weights | `(C_out, C_in, k, k)` |
| $g$ | number of groups in a grouped convolution | int |
| $\phi$ | EfficientNet's compound-scaling exponent | scalar |

Biases are left out of the counts (with BatchNorm after each conv, there are none). One **multiply–add** (MAC) is one
multiplication and one addition; "FLOPs" in papers and in torchvision's model tables usually means multiply–adds, though
some authors count $2 \times$ MACs. Check which convention a number uses before comparing two of them.

**Costs.** From D1.1, a standard convolution has $C_{\text{out}}C_{\text{in}}k^2$ weights, each used once per output position:

$$\text{weights}_{\text{std}} = C_{\text{out}}C_{\text{in}}k^2,\qquad \text{MACs}_{\text{std}} = C_{\text{out}}C_{\text{in}}k^2 M.$$

Depthwise: $C_{\text{in}}$ filters of $k^2$ weights, so $C_{\text{in}}k^2$ weights and $C_{\text{in}}k^2 M$ MACs. Pointwise: $C_{\text{out}}C_{\text{in}}$ weights and $C_{\text{out}}C_{\text{in}} M$ MACs. The ratio of the separable to the
standard cost (the same for weights and MACs, since $M$ cancels):

$$\frac{C_{\text{in}}k^2 + C_{\text{in}}C_{\text{out}}}{C_{\text{in}}C_{\text{out}}k^2} = \frac{C_{\text{in}}k^2}{C_{\text{in}}C_{\text{out}}k^2} + \frac{C_{\text{in}}C_{\text{out}}}{C_{\text{in}}C_{\text{out}}k^2} = \frac{1}{C_{\text{out}}} + \frac{1}{k^2}.$$

With $k = 3$ and $C_{\text{out}}$ in the hundreds, the first term is tiny and the ratio approaches $1/9$: about 8–9× cheaper.

**Grouped convolution** is the general case: split the $C_{\text{in}}$ input channels into $g$ groups, and let each output channel see only
the $C_{\text{in}}/g$ channels of its group. Weights and MACs divide by $g$: $C_{\text{out}}(C_{\text{in}}/g)k^2$. $g = 1$ is a standard conv; $g = C_{\text{in}} = C_{\text{out}}$ is depthwise.
PyTorch's weight for `groups=g` has shape `(C_out, C_in / g, k, k)`; for depthwise it is `(C, 1, k, k)`.

**What the separable layer can represent.** Composing the two steps: output channel $o$ at a position is
$\sum_c P_{o,c}\,(D_c \star X_c)$, where $D_c \star X_c$ is channel $c$ filtered by $D_c$. Convolution is linear, so
$P_{o,c}(D_c \star X_c) = (P_{o,c}D_c) \star X_c$, and the block equals a standard convolution with kernel

$$W_{o,c,u,v} = P_{o,c}\,D_{c,u,v}.$$

Fix an input channel $c$ and stack the 64 output channels' flattened 3×3 slices into a `(C_out, 9)` matrix: every row is a multiple
of the same row $D_c$, so the matrix has rank 1. A standard convolution's slices are unconstrained (rank up to 9).

**Inverted residual cost** (MobileNetV2, expansion factor $t$, $C$ channels in and out, stride 1): expand $C \to tC$ ($tC^2$), depthwise
$k \times k$ on $tC$ channels ($tCk^2$), project $tC \to C$ ($tC^2$); total $tC(2C + k^2)$ weights.

**Compound scaling** (EfficientNet). Scale depth by $\alpha^\phi$, width (channels) by $\beta^\phi$ and input resolution by $\gamma^\phi$. A conv layer's MACs grow
linearly with depth, with the square of the width (both $C_{\text{in}}$ and $C_{\text{out}}$ grow) and with the square of the resolution (both $H$ and $W$
grow), so total MACs grow by $(\alpha\beta^2\gamma^2)^\phi$. The paper fixes $\alpha\beta^2\gamma^2 \approx 2$ so each step of $\phi$ roughly doubles the compute; its grid search found
$\alpha = 1.2$, $\beta = 1.1$, $\gamma = 1.15$ (VERIFY against Tan and Le, 2019, Section 3.3).

**Why fewer MACs is not proportionally faster.** Arithmetic intensity (C4.1) is MACs per byte moved. A standard 3×3 conv
reuses each input value $C_{\text{out}} \cdot 9$ times. A depthwise 3×3 conv reuses each input value only 9 times (one filter per channel),
so it does little arithmetic for every byte it reads: it is memory-bound. A pointwise conv is a plain matrix
multiplication and runs efficiently. The separable block's run time is often dominated by its *cheap* half.

## Worked example by hand

A layer with $C_{\text{in}} = 32$, $C_{\text{out}} = 64$, $k = 3$, output 16×16 ($M = 256$):

- **Standard:** weights $64 \times 32 \times 9 = 18{,}432$; MACs $18{,}432 \times 256 = 4{,}718{,}592$.
- **Depthwise:** weights $32 \times 9 = 288$; MACs $288 \times 256 = 73{,}728$.
- **Pointwise:** weights $64 \times 32 = 2{,}048$; MACs $2{,}048 \times 256 = 524{,}288$.
- **Separable total:** weights $288 + 2{,}048 = 2{,}336$; MACs $73{,}728 + 524{,}288 = 598{,}016$.
- **Ratio:** $598{,}016/4{,}718{,}592 = 0.1267$; formula $1/64 + 1/9 = 0.0156 + 0.1111 = 0.1267$. The separable layer is 7.9× cheaper, and 88% of its
  MACs are in the pointwise half.

```text
== worked example by hand ==
standard 3x3, 32 -> 64:  weights 64*32*9 = 18,432   multiply-adds x 16*16 = 4,718,592
depthwise 3x3, 32 groups: weights 32*1*9  = 288       multiply-adds = 73,728
pointwise 1x1, 32 -> 64:  weights 64*32   = 2,048     multiply-adds = 524,288
separable total:          weights 2,336    multiply-adds 598,016
ratio separable / standard = 0.1267; formula 1/C_out + 1/k^2 = 1/64 + 1/9 = 0.1267
```

## Key plot

![Left: published ImageNet top-1 accuracy against measured CPU latency for five torchvision models; mobilenet_v3_small is fastest at about 10 ms and 67.7%, efficientnet_b0 is most accurate at 77.7% and about as fast as resnet18, resnet50 is slowest. Right: for three block widths, the separable block's share of multiply-adds is 0.11 to 0.14 of the standard block's, but its share of time is 0.22 to 0.75](img/d1_4_accuracy_latency.png)

Left: on this laptop, EfficientNet-B0 is about as fast as ResNet-18 but 8 points more accurate; MobileNetV3-Small is 3×
faster than ResNet-18 for 2 points less. Right: the separable block always does about 1/8 of the arithmetic, but
its time saving is much smaller, especially for few channels at high resolution, where the depthwise half dominates.
(Your timings will differ; the pattern should not.)

## From scratch in NumPy

**Depthwise:** loop over the $k^2$ kernel offsets (as `im2col` did in D1.1) and multiply each shifted view of the input by that
offset's weight for every channel at once; broadcasting `D[None, :, u, v, None, None]` gives each channel its own weight:

```python
for u in range(k):
    for v in range(k):
        Y += Xp[:, :, u : u + h_out, v : v + w_out] * D[None, :, u, v, None, None]
```

**Pointwise:** a matrix multiplication over the channel axis at every pixel, `np.einsum("oc,nchw->nohw", P, X)`.

```text
== from scratch: depthwise and pointwise convolutions ==
X (2, 32, 16, 16) -> depthwise (2, 32, 16, 16) -> pointwise (2, 64, 16, 16)
depthwise matches F.conv2d(groups=32), pointwise matches a 1x1 F.conv2d: OK
equivalent standard kernel (64, 32, 3, 3): same output: OK
rank of the (64, 9) matrix of slices W[:, 0]: separable 1, random standard kernel 9
```

The last two lines are the "what you give up" argument made concrete: the separable block *is* a standard convolution,
with a rank-1 kernel for each input channel.

## With PyTorch

`nn.Conv2d(C, C, 3, padding=1, groups=C)` is the depthwise conv and `nn.Conv2d(C_in, C_out, 1)` the pointwise one. The lab counts weights
directly and multiply–adds with forward hooks (each `Conv2d` contributes `output elements × (C_in / groups) × k²`), and checks both
against the formulas:

```text
== with PyTorch: counting weights and multiply-adds ==
standard  block 32 -> 64 at 16x16: conv weights 18,432 (formula 18,432), multiply-adds 4,718,592 (formula 4,718,592)
separable block 32 -> 64 at 16x16: conv weights 2,336 (formula 2,336), multiply-adds 598,016 (formula 598,016)
```

**Timing the blocks.** Three widths, each at a resolution typical for that width in a real network, batch 8:

```text
== timing a standard and a separable block on this CPU ==
C =  32 at 64x64: separable/standard multiply-adds 0.142 (formula 0.142)
~   time standard    2.54 ms, separable    1.90 ms, separable/standard 0.75
C = 128 at 32x32: separable/standard multiply-adds 0.119 (formula 0.119)
~   time standard    7.67 ms, separable    4.14 ms, separable/standard 0.54
C = 512 at 8x8: separable/standard multiply-adds 0.113 (formula 0.113)
~   time standard    9.00 ms, separable    1.97 ms, separable/standard 0.22
```

The arithmetic ratio is about 0.12 at every width; the time ratio ranges from 0.22 to 0.75. With 32 channels at 64×64, the
depthwise conv reads a large activation tensor and does only 9 MACs per value; its time, plus BatchNorm and ReLU on two
tensors instead of one, eats most of the saving. With 512 channels at 8×8, the pointwise matmul dominates and the saving
is close to the theory. That is why early-layer efficiency matters as much as total MACs.

**The torchvision models.** Built with `weights=None` (same architecture, random weights, nothing downloaded); the
published ImageNet accuracy is read from each weights enum's metadata:

```text
== torchvision models: size, compute, latency and accuracy ==
mobilenet_v3_small  params  2.54 M  multiply-adds 0.057 G  published ImageNet top-1 67.7% (torchvision GFLOPs 0.057)
~ mobilenet_v3_small  CPU latency batch 1:   10.2 ms   batch 8:   25.3 ms (  3.2 ms/image)
mobilenet_v3_large  params  5.48 M  multiply-adds 0.217 G  published ImageNet top-1 74.0% (torchvision GFLOPs 0.217)
~ mobilenet_v3_large  CPU latency batch 1:   23.5 ms   batch 8:   92.5 ms ( 11.6 ms/image)
efficientnet_b0     params  5.29 M  multiply-adds 0.386 G  published ImageNet top-1 77.7% (torchvision GFLOPs 0.386)
~ efficientnet_b0     CPU latency batch 1:   27.4 ms   batch 8:  134.4 ms ( 16.8 ms/image)
resnet18            params 11.69 M  multiply-adds 1.814 G  published ImageNet top-1 69.8% (torchvision GFLOPs 1.814)
~ resnet18            CPU latency batch 1:   30.1 ms   batch 8:  219.1 ms ( 27.4 ms/image)
resnet50            params 25.56 M  multiply-adds 4.089 G  published ImageNet top-1 76.1% (torchvision GFLOPs 4.089)
~ resnet50            CPU latency batch 1:   91.4 ms   batch 8:  458.3 ms ( 57.3 ms/image)
mobilenet_v3_small vs resnet18: 4.6x fewer params, 32x fewer multiply-adds, 2.1 points lower top-1
~ and 2.9x faster at batch 1 on this CPU
```

What to take from it (the accuracies are torchvision's published numbers for its own training recipes, VERIFY (as of
2026-12) in the torchvision model docs; later recipes improved several of them, so compare models trained the same way):

- **Our hook count equals torchvision's "GFLOPs" column**: torchvision counts multiply–adds.
- **32× fewer multiply–adds bought 2.9× lower latency at batch 1.** EfficientNet-B0 does 4.7× less arithmetic than ResNet-18 and
  is barely faster on this CPU.
- **Batch size changes the picture.** Per image, MobileNetV3-Small goes from 10.2 ms (batch 1) to 3.2 ms (batch 8): at batch 1 the
  small model leaves the CPU's cores idle. Benchmark at the batch size you will serve.
- **Accuracy per MAC is where the efficient families win.** EfficientNet-B0 beats ResNet-50 (77.7% against 76.1%) with 11× fewer
  multiply–adds and 5× fewer parameters. If you pay per FLOP (energy on a phone battery) that is a large win; if you
  pay per millisecond on a given chip, measure it.

## In practice

- **When to use it:** when the deployment target has a latency, memory or energy budget: phones, embedded devices,
  CPU-only inference servers, high-volume batch jobs. Also as a transfer-learning backbone when the dataset is small
  (P5 may use `mobilenet_v3_large` or `efficientnet_b0` on a laptop). For training research models on GPUs, a ResNet is often
  simpler and trains faster per wall-clock second.
- **Failure modes:**
  - *Choosing by multiply–adds or parameters alone:* the model is "30× cheaper" and 2× faster. Notice it by measuring
    latency on the target hardware, at the serving batch size, with the serving runtime (ONNX Runtime, TFLite, Core ML:
    J2.1), after warm-up.
  - *Benchmarking at batch 64 for a service that sees batch 1* (or the reverse): the ranking of models can change.
  - *Depthwise layers on GPUs:* low arithmetic intensity leaves tensor cores idle; an EfficientNet can train slower per
    epoch than a ResNet with more FLOPs. Notice it as low GPU utilization (C4.1).
  - *Quantization surprises:* depthwise layers are known to lose more accuracy than standard convs under int8
    post-training quantization in some models. Re-evaluate accuracy after quantizing (VERIFY (as of 2026-12) for the
    runtime and model you use).
  - *Comparing published accuracies across different training recipes*: newer recipes (longer training, stronger
    augmentation) add several points to old architectures. Compare models trained the same way.
- **Defaults that work:** for a phone-class budget start from a pretrained `mobilenet_v3_large` or `efficientnet_b0`; lower the input
  resolution before shrinking the model if you need more speed (MACs fall with the square of the resolution); measure
  p50 and p95 latency on the target device; export with ONNX (J2.1). VERIFY (as of 2026-12): the torchvision model names and
  weight enums used here.

## Exercises

Save your work to `my-work/D/d1_4_efficient_architectures.md` (or `.py`) and ask for a review.

1. **By hand:** (a) A layer with $C_{\text{in}} = 128$, $C_{\text{out}} = 256$, $k = 5$ and a 28×28 output: weights and multiply–adds of a standard conv and of a depthwise
   separable one, and the ratio from the formula. (b) The same standard layer with `groups=4`: weights, multiply–adds and the shape
   of its weight tensor. (c) A MobileNetV2 inverted-residual block with $C = 32$, expansion $t = 6$, $k = 3$, stride 1, against a ResNet
   `BasicBlock` with 32 channels: weights of each (convs only), and the multiply–adds of each at 32×32. Which uses more memory for
   activations, and why?
2. **Code:** (a) Write `grouped_conv(X, W, groups)` in NumPy by splitting the channels into groups and running D1.1's `conv2d_im2col` on
   each, and check it against `F.conv2d(..., groups=g)` for $g \in \{1, 2, 4, C_{\text{in}}\}$. (b) Write `layer_costs(model, input_shape)` that returns, for every
   `Conv2d`, its multiply–adds, the bytes it moves in float32 (input activation + weights + output activation, each read or
   written once), and its arithmetic intensity (MACs per byte). Run it on the lab's standard and separable blocks at
   C = 32, 64×64 and C = 512, 8×8, and use the intensities to explain the lab's timing ratios.
3. **Think:** Your team runs an image classifier in an Android app. The current model is a ResNet-50 at 76% top-1 on your
   validation set, with 300 ms latency on a mid-range phone; the product requirement is under 50 ms. The product
   manager says: "MobileNetV3-Small has 70× fewer FLOPs, so it will take about 4 ms. Switch." Write the plan you would
   follow instead: what you would measure, on what, at what batch size; what accuracy you expect to lose and how you would
   check it on *your* data; and which other levers (input resolution, quantization, distillation, a different family)
   you would try, in what order, with the reason for each.

## Takeaways

1. A depthwise separable convolution splits spatial filtering (one $k \times k$ filter per channel) from channel mixing (a 1×1 conv);
   its cost relative to a standard conv is $1/C_{\text{out}} + 1/k^2$, about 1/8 for 3×3 kernels.
2. It is a standard convolution with a constrained, rank-1-per-input-channel kernel: cheaper and slightly less expressive,
   compensated with more layers and channels.
3. MobileNetV2's inverted residual (expand, depthwise, linear projection, residual between the narrow ends) and
   EfficientNet's compound scaling of depth, width and resolution build on it.
4. Multiply–adds are not latency. Depthwise convs are memory-bound, small models underuse hardware at batch 1, and the
   runtime matters: measure on the target device at the serving batch size.
5. The efficient families win on accuracy per multiply–add (EfficientNet-B0 beats ResNet-50 with 11× fewer), which matters most
   where energy or compute is billed, less where a fast chip sits idle.

**What builds on this:** [D2.1](d2_1_transfer_learning.md) (MobileNet and EfficientNet as pretrained backbones);
[J2.1](../J/j2_1_model_serving.md) (exporting to ONNX, quantization and latency measurement for serving);
[G2.1](../G/g2_1_vision_transformers.md) (accuracy against compute for transformer-based vision models).

**References:** A. G. Howard et al., "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision
Applications", 2017, arXiv:1704.04861 (VERIFY link). M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen,
"MobileNetV2: Inverted Residuals and Linear Bottlenecks", CVPR 2018, arXiv:1801.04381 (VERIFY link). A. Howard et al.,
"Searching for MobileNetV3", ICCV 2019, arXiv:1905.02244 (VERIFY link). M. Tan, Q. V. Le, "EfficientNet: Rethinking Model
Scaling for Convolutional Neural Networks", ICML 2019, arXiv:1905.11946 (VERIFY link). F. Chollet, "Xception: Deep Learning
with Depthwise Separable Convolutions", CVPR 2017, arXiv:1610.02357 (VERIFY link). torchvision model documentation (VERIFY
link: https://pytorch.org/vision/stable/models.html).
