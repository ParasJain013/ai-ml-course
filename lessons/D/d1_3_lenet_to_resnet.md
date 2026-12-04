# D1.3 Architectures from LeNet to ResNet: what each added, and why residual connections work

**Core** · Part D, week D1 (course week 17) · ~3.5 h (including the ResNet paper) · Lab:
[`labs/D/d1_3_lenet_to_resnet.py`](../../labs/D/d1_3_lenet_to_resnet.py)

## Why it matters

Almost every vision model you will use at work is a descendant of four designs: LeNet, AlexNet, VGG and ResNet. Each added
one idea that is still in use, and the last one, the **residual connection**, reaches far beyond vision: every transformer
block in every LLM (F1.2) wraps its attention and its MLP in exactly the $\mathbf{x} + F(\mathbf{x})$ shortcut you will build here. Interviewers ask
"why do residual connections work?" because the honest answer needs two separate ideas (an optimization argument and a
gradient argument) and a piece of evidence (the degradation problem) that most candidates misdescribe as overfitting or
vanishing gradients. This lesson builds the ResNet block from scratch, counts the parameters of the classic networks to
see where their size comes from, and trains a 20-layer network with and without shortcuts on CIFAR-10 so you can see the
difference in the *training* loss yourself. Read the ResNet paper alongside it, with the guide in
[`papers/2015_resnet.md`](../../papers/2015_resnet.md).

## Prerequisite check

- Can you write a CNN's shape trace and compute a receptive field with $r_l = r_{l-1} + (k_l - 1)j_{l-1}$? If not, revisit [D1.2](d1_2_pooling_cnn_pytorch.md).
- Can you count a convolution's parameters, $C_{\text{out}}(C_{\text{in}}k^2 + 1)$? If not, revisit [D1.1](d1_1_convolution.md).
- Can you say what He initialization keeps constant from layer to layer? If not, revisit [C3.3](../C/c3_3_initialization.md).
- Can you say what BatchNorm computes in training and in eval mode, and why a conv followed by BatchNorm needs no bias? If not,
  revisit [C3.4](../C/c3_4_normalization.md).
- Can you log per-layer gradient norms and read them? If not, revisit [C4.3](../C/c4_3_debugging_training.md).

## Intuition

**Four networks, four ideas.**

- **LeNet-5** (LeCun et al., 1998) set the pattern you built in D1.2: convolutions with shared weights, subsampling
  (pooling), then dense layers, all trained end to end with backpropagation. About 60,000 parameters, 32×32 grayscale digits.
- **AlexNet** (Krizhevsky, Sutskever and Hinton, 2012) took the same pattern to ImageNet (1.2 million photos, 1,000 classes):
  8 layers and about 60 million parameters, trained on two GPUs, with ReLU instead of tanh (much faster training),
  dropout in the dense layers, and data augmentation. It won the 2012 ImageNet competition by a wide margin and started
  the deep-learning era in vision. Nothing in it was new in isolation; scale, GPUs and those training tricks were.
- **VGG** (Simonyan and Zisserman, 2014) asked how far simple depth goes. Every convolution is 3×3 with padding 1; a block
  of 2–3 convs is followed by a 2×2 max pool; channels double after each pool (64, 128, 256, 512, 512). D1.2 showed why
  3×3 stacks work: three of them see 7×7 with fewer weights and more ReLUs. VGG-16 reached 16 weight layers, but its three
  dense layers make it huge: 138 million parameters, three quarters of them in the first dense layer.
- **ResNet** (He, Zhang, Ren and Sun, 2015) found that going deeper than VGG made networks *worse*, explained why, and fixed it
  with a shortcut around every pair of convolutions. It also dropped the dense layers for global average pooling and put
  BatchNorm after every conv. ResNets of 18 to 152 layers train reliably, and ResNet-50 is still a standard baseline.

**The degradation problem.** Take a 20-layer network that trains well, and make a 56-layer version of it. You might expect
the deeper one to fit the training set at least as well: it could, in principle, copy the 20 good layers and make the
other 36 compute the identity. In practice the 56-layer *plain* network ends with a **higher training error** than the
20-layer one. This is not overfitting: overfitting means *lower* training error and higher test error, and here the
training error itself is worse. It is not obviously vanishing gradients either: these networks use BatchNorm and good
initialization, and the paper checked that the gradients have healthy sizes. The optimizer simply fails to find a solution
as good as the one we know exists. He et al. call this **degradation**.

**The fix: make the identity the easy thing to learn.** A plain block has to learn the whole mapping $H(\mathbf{x})$ it should
compute. If the best thing a block can do is (close to) nothing, a stack of conv–BN–ReLU layers must learn to reproduce its
input exactly, which is surprisingly hard from a random start. A **residual block** instead computes

$$\mathbf{y} = \text{ReLU}\big(F(\mathbf{x}) + \mathbf{x}\big),$$

so the layers only learn the *change* $F(\mathbf{x}) = H(\mathbf{x}) - \mathbf{x}$. "Do nothing" is now $F = 0$, which the optimizer reaches by shrinking weights towards zero, the
thing weight decay already pushes it to do. Each block starts as a small edit of its input rather than a random
transformation of it.

**The gradient view.** Backpropagation through the block gives $\partial\mathbf{y}/\partial\mathbf{x} = \partial F/\partial\mathbf{x} + \mathbf{I}$ (before the ReLU). The identity term means that
the gradient reaching a block's output always has a direct route to its input, however small or badly scaled $\partial F/\partial\mathbf{x}$ is.
In a plain network the gradient at the first layer is a *product* of one Jacobian per layer, and a product of many
factors drifts towards 0 or infinity. In a residual network the output is a sum over many paths of different lengths,
including short ones, and the gradient is too. The worked example below makes this concrete with scalars.

> **Bridge:** a residual block is like shipping a config *diff* instead of the whole config: the default ("no change")
> is free and always correct, and each layer only states what it changes. **Where it breaks:** a diff of a config file is
> exact, but $F$ is learned and every block's change is applied on top of all the previous ones, so a residual network is
> still a deep composition; the shortcut makes it *easier to optimize*, not shallow.

**When the shape changes.** At the start of each stage the block halves the height and width (stride 2 in its first conv)
and doubles the channels, so $F(\mathbf{x})$ has a different shape from $\mathbf{x}$ and they cannot be added. The **projection shortcut** fixes this
with a 1×1 conv of the same stride (plus BatchNorm) on the shortcut path: $\mathbf{y} = \text{ReLU}(F(\mathbf{x}) + \mathbf{W}_s\mathbf{x})$. The paper also tried zero-padding the
extra channels (no parameters) and found the difference small; torchvision and this lab use projections, only where the
shape changes.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{x}$ | a block's input feature map | `(C_in, H, W)` (per example) |
| $F(\mathbf{x})$ | the residual branch: conv3–BN–ReLU–conv3–BN | `(C_out, H/s, W/s)` |
| $H(\mathbf{x})$ | the mapping the block should compute | same as $F(\mathbf{x})$ |
| $\mathbf{W}_s$ | the projection shortcut: 1×1 conv, stride $s$, + BN | weight `(C_out, C_in, 1, 1)` |
| $s$ | the block's stride (1, or 2 at the start of a stage) | int |
| $n$ | blocks per stage in the CIFAR ResNets; depth $6n + 2$ | int |
| $L$ | number of layers (or blocks) in a chain | int |
| $a$ | a scalar layer's weight in the worked example | scalar |

**The basic block** (ResNet-18 and -34, the CIFAR ResNets):

$$F(\mathbf{x}) = \text{BN}_2\big(\text{conv}_2(\text{ReLU}(\text{BN}_1(\text{conv}_1(\mathbf{x}))))\big),\qquad \mathbf{y} = \text{ReLU}\big(F(\mathbf{x}) + \text{shortcut}(\mathbf{x})\big),$$

where $\text{conv}_1$ is 3×3 with stride $s$ from $C_{\text{in}}$ to $C_{\text{out}}$ channels, $\text{conv}_2$ is 3×3, stride 1, $C_{\text{out}}$ to $C_{\text{out}}$, and the shortcut is the identity if $s = 1$ and $C_{\text{in}} = C_{\text{out}}$,
otherwise $\mathbf{W}_s$. The addition comes *before* the final ReLU: if the ReLU were applied to $F(\mathbf{x})$ first, the branch could only add
non-negative values and could never decrease a feature.

**Parameters of a basic block** (no conv biases, since BatchNorm follows each conv; each BatchNorm has a scale $\gamma$ and shift $\beta$ per
channel):

$$\underbrace{9C_{\text{in}}C_{\text{out}}}_{\text{conv}_1} + \underbrace{2C_{\text{out}}}_{\text{BN}_1} + \underbrace{9C_{\text{out}}^2}_{\text{conv}_2} + \underbrace{2C_{\text{out}}}_{\text{BN}_2}\ \big[+\ \underbrace{C_{\text{in}}C_{\text{out}} + 2C_{\text{out}}}_{\text{projection}}\big].$$

**The bottleneck block** (ResNet-50 and deeper) replaces the two 3×3 convs with 1×1 (reduce channels by 4), 3×3 at the reduced
width, 1×1 (restore). For 256 channels: $256 \cdot 64 + 9 \cdot 64^2 + 64 \cdot 256 = 69{,}632$ conv weights, against $2 \times 9 \times 256^2 = 1{,}179{,}648$ for two 3×3 convs at full width.

**Gradients through a chain.** Take $L$ scalar layers, $h_l = a\,h_{l-1}$ (plain) or $h_l = h_{l-1} + a\,h_{l-1}$ (residual). Each plain layer multiplies by $a$, so its derivative is $\partial h_l/\partial h_{l-1} = a$; each residual layer is
$h_l = (1 + a)h_{l-1}$, so its derivative is $1 + a$. The chain rule (A4.3) multiplies the $L$ per-layer derivatives:

$$\text{plain: } \frac{\partial h_L}{\partial h_0} = a^L,\qquad \text{residual: } \frac{\partial h_L}{\partial h_0} = (1 + a)^L.$$

For a small $a$ (a layer that has not learned much yet) $a^L$ vanishes and $(1 + a)^L$ stays near 1. Real layers are matrices and
BatchNorm rescales activations, so a well-initialized plain network's gradients do not simply vanish (the lab shows them
*largest* near the input), but the structure is the same: a product of $L$ factors versus a product of $L$ factors that are each "identity plus something".
Expanding $(1 + a)^L$ gives a sum of $2^L$ terms, one per path that uses or skips each layer: the residual network behaves like
a collection of paths of many lengths.

**The CIFAR ResNets** (paper Section 4.2): a 3×3 conv with 16 channels; three stages of $n$ basic blocks with 16, 32 and 64
channels on 32×32, 16×16 and 8×8 maps (the first block of stages 2 and 3 has stride 2); global average pooling; one
linear layer. Weight layers: $1 + 3 \cdot 2n + 1 = 6n + 2$ (20 for $n = 3$, 56 for $n = 9$; projection shortcuts are not counted). The **plain** twin is
the same network with the shortcuts removed.

## Worked example by hand

**Scalar chains**, $L = 10$:

- $a = 0.5$: plain $0.5^{10} = 1/1024 \approx 0.000977$; residual $1.5^{10} \approx 57.7$.
- $a = 0.05$: plain $0.05^{10} \approx 9.8 \times 10^{-14}$; residual $1.05^{10} \approx 1.63$.

The plain chain's gradient is 13 orders of magnitude smaller for small weights; the residual one barely moves from 1.
(With $a = 0.5$ the residual gradient grows instead; in real networks BatchNorm keeps the branches' scale in check, and
a further trick, initializing each block's last BN scale $\gamma$ to 0, makes every block start as exactly the identity.)

**A basic block's parameters**, 64 → 128 channels, stride 2: $\text{conv}_1$ $9 \times 64 \times 128 = 73{,}728$; $\text{conv}_2$ $9 \times 128^2 = 147{,}456$; two BNs $2 \times 2 \times 128 = 512$;
projection $64 \times 128 = 8{,}192$ plus its BN 256. Total 230,144.

**The CIFAR ResNet-20's extra parameters** over its plain twin are only the two projections: $16 \cdot 32 + 2 \cdot 32 = 576$ and
$32 \cdot 64 + 2 \cdot 64 = 2{,}176$, total 2,752. The comparison is fair: same layers, same width, almost the same size.

```text
== worked example: gradients through plain and residual chains ==
a = 0.5: plain chain gradient a^10 = 0.000977; residual chain (1 + a)^10 = 57.6650
a = 0.05: plain chain gradient a^10 = 9.77e-14; residual chain (1 + a)^10 = 1.6289
autograd, residual chain with a = 0.05: dh_10/dh_0 = 1.6289
block with f(x) = 0 (all residual weights zero): output = ReLU(x + 0) = x for x >= 0, the identity
```

## Key plot

![Left: training loss per step for plain-20 and ResNet-20 on 5,000 CIFAR-10 images over 3 epochs; the ResNet's loss falls faster from the first steps and ends near 1.47 against the plain network's 1.79. Right: mean gradient norm of each of the 19 main-path conv layers, log scale; the plain network's gradients are largest near the input and fall by a factor of about 3 towards the output, while the ResNet's stay within a narrower band in the later layers](img/d1_3_plain_vs_resnet.png)

Left: the two networks have the same 19 conv layers, the same data, batches, optimizer and schedule; the only difference is
the shortcuts (2,752 extra parameters, all in the two projections). The ResNet's training loss falls faster from the
start, and after 117 steps it is about 0.3 nats lower. This is the *training* loss: the plain network is not overfitting,
it is fitting worse. Right: neither network's gradients vanish. The plain network's gradient norms are, if anything,
largest near the input; the difference is that they are not well balanced across depth, and the loss still falls
slowly. That is the paper's point: degradation is an optimization problem, not (only) vanishing gradients.

## From scratch in NumPy

This lesson's "from scratch" is architectural: count every parameter of the classic networks from their definitions, and
build the residual block out of the `Conv2d`, `BatchNorm2d` and ReLU you wrote yourself in D1.1, C3.4 and C1.1 (the lab uses
PyTorch's versions so it can train in minutes).

**Counting parameters.** The lab's `conv_params`, `bn_params` and `linear_params` are the formulas above; walking VGG-16's
configuration (`[64, 64, "M", 128, …]`) and ResNet-18's four stages of two blocks gives exactly torchvision's counts:

```text
== parameter counts: LeNet-5, VGG-16, ResNet-18 ==
LeNet-style (full C3 connections, as in D1.2): 61,706
VGG-16: conv layers 14,714,688 + fully connected 123,642,856 = 138,357,544 (torchvision 138,357,544)
  share of VGG-16's parameters in the first fully connected layer: 74.3%
ResNet-18: 11,689,512 (torchvision 11,689,512)
formulas match torchvision: OK
ResNet-18: torchvision ImageNet top-1 69.8%, 1.81 GFLOPs per image (VERIFY)
VGG-16: torchvision ImageNet top-1 71.6%, 15.47 GFLOPs per image (VERIFY)
ResNet-18 receptive field (main path): 435 pixels, jump 32; a 224x224 input ends as a 7x7 map
```

What the numbers say:

- **VGG-16's size is its head.** The first dense layer maps the flattened $512 \times 7 \times 7 = 25{,}088$ values to 4,096: $25{,}088 \times 4{,}096 + 4{,}096 \approx 102.8$ million
  parameters, 74% of the network. Its 13 conv layers hold only 14.7 million.
- **ResNet-18 is 12× smaller than VGG-16 and needs 8.5× fewer multiply–adds** (1.81 against 15.47 GFLOPs, torchvision's
  numbers, which count multiply–adds as D1.4 shows), for about 2 points less top-1 accuracy at 18 layers; ResNet-50 and
  deeper overtake VGG. Global average pooling replaced 124 million dense parameters with one $512 \times 1{,}000$ layer.
- **ResNet-18's receptive field is 435 pixels,** larger than the 224-pixel input: every unit of the final 7×7 map can
  see the whole image (the effective receptive field, D1.2, is smaller).

**The basic block.** The lab's `BasicBlock(c_in, c_out, stride, residual)` follows the math above; `residual=False` removes the
shortcut and gives the plain block:

```python
def forward(self, x):
    out = F.relu(self.bn1(self.conv1(x)))
    out = self.bn2(self.conv2(out))       # F(x)
    if self.residual:
        out = out + self.shortcut(x)      # x + F(x); shortcut = Identity or 1x1 conv + BN
    return F.relu(out)
```

`cifar_resnet(n, residual)` stacks a stem, three stages of $n$ blocks, global average pooling and a linear layer, and uses He
initialization (C3.3) for every conv:

```text
== from scratch: BasicBlock, ResNet-20 and plain-20 ==
BasicBlock(16, 16): params 4,672 = 2 x 16*16*9 + 2 x 2*16
BasicBlock(16, 32, stride 2): params 14,528 (projection shortcut 576)
  shapes: x (2, 16, 32, 32) -> F(x) and shortcut(x) both (2, 32, 16, 16) -> output (2, 32, 16, 16)
  with the last BN's gamma = 0, BasicBlock(x) == x for x >= 0: True
ResNet-20: 272,474 params; plain-20: 269,722 params
  layer  3 BasicBlock        -> (16, 32, 32)
  layer  4 BasicBlock        -> (16, 32, 32)
  layer  6 BasicBlock        -> (32, 16, 16)
  layer  9 BasicBlock        -> (64, 8, 8)
  layer 12 AdaptiveAvgPool2d -> (64, 1, 1)
  layer 14 Linear            -> (10,)
```

The fourth line is the "identity is easy" argument in code: with $\text{BN}_2$'s $\gamma = 0$ the branch outputs exactly 0, and the block passes
its (non-negative, post-ReLU) input through unchanged. Layer indices 0–2 are the stem (conv, BN, ReLU); the shape trace
shows the two stride-2 blocks halving the map while doubling the channels.

## With PyTorch

**Training plain-20 and ResNet-20** on 5,000 CIFAR-10 training images (normalized with the subset's channel means and
standard deviations), validated on 1,000 others, for 3 epochs: SGD with momentum 0.9, weight decay $5 \times 10^{-4}$, learning rate
0.05 with cosine decay (C3.2), batch 128. Both networks start from the same seed and see the same batches. Every 10 steps the
lab records the gradient norm of every main-path conv layer, the C4.3 tooling. The "train loss" below is measured in
eval mode over the whole training subset at the end of each epoch.

```text
== data: CIFAR-10 subset ==
source: torchvision.datasets.CIFAR10 -> data/cifar10
train (5000, 3, 32, 32), val (1000, 3, 32, 32); channel means [0.491, 0.483, 0.448]
classes ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
train class counts [511, 510, 506, 509, 502, 472, 500, 470, 500, 520]

== training plain-20 and ResNet-20 ==
plain-20   train loss (eval mode) by epoch 2.071 1.883 1.774  train acc 0.191 0.263 0.308
           val loss by epoch 2.051 1.905 1.811  val acc 0.192 0.262 0.295
~ plain-20: 51.6 s
ResNet-20  train loss (eval mode) by epoch 2.282 1.598 1.464  train acc 0.230 0.382 0.450
           val loss by epoch 2.212 1.635 1.534  val acc 0.236 0.375 0.424
~ ResNet-20: 60.7 s

== gradient norms per conv layer ==
plain-20   step 0: first conv 1.1043, middle 0.2286, last 0.1669; ratio first/last 6.62
           mean over training: first 0.3978, middle 0.3173, last 0.1303; ratio first/last 3.05
ResNet-20  step 0: first conv 0.3866, middle 0.1916, last 0.1976; ratio first/last 1.96
           mean over training: first 0.5376, middle 0.3010, last 0.2106; ratio first/last 2.55
```

How to read it:

- **On the training set, eval mode, after 3 epochs:** ResNet-20 loss 1.464 and accuracy 45.0%; plain-20 loss 1.774 and accuracy 30.8%. Same
  layers, same budget: the shortcuts buy 14 points of *training* accuracy. Validation follows (42.4% against 29.5%), so the gap is
  about fitting, not generalization. (These are low accuracies because 3 epochs on 5,000 images is a tiny budget;
  the paper's full training, with augmentation and about 160 epochs, reaches about 91% test accuracy.)
- **Epoch 1 looks reversed** (ResNet 2.282, plain 2.071) although the ResNet's per-step training loss was already lower (key
  plot). After only 39 steps BatchNorm's running averages (momentum 0.1, C3.4) still lag behind the network's real
  statistics, and eval mode uses them; the gap closes from epoch 2. Compare networks on per-step training loss early in
  training, or after the running statistics have settled.
- **The gradient norms are the evidence against "vanishing gradients".** At step 0 the plain network's first conv has a
  gradient 6.6× larger than its last, not smaller; averaged over training, every layer of both networks has a gradient
  norm between about 0.13 and 0.54. BatchNorm and He initialization keep the signal alive in both. The plain network
  simply makes slower progress with gradients of a healthy size, which is what He et al. observed too.
- **The cost is nearly the same:** the shortcut adds one addition per block and two small 1×1 convs. The timing lines
  (marked `~`) vary by tens of percent from run to run on a laptop, so do not read the difference between them.

**What the paper's full-size experiment adds.** The CPU default is a small version of the paper's Figure 6: 5,000 images
instead of 45,000, 3 epochs instead of about 160, 20 layers instead of 56. The degradation gap grows with depth (plain-20 is
the *least* affected plain network in the paper), so the lab shows that the residual network optimizes faster within
a fixed budget; it does not show the degradation problem itself, which is a *deeper* plain network ending with a higher
training error than a *shallower* one. To see that, run `GPU_SCALE = True` (56 layers, 45,000 images, 30 epochs; VERIFY the
time, roughly 40 minutes on a free T4) and once more with `BLOCKS_PER_STAGE = 3`, and compare plain-56's final training loss
with plain-20's. The paper's Figure 6 is what you should expect; this lesson's numbers come only from the CPU run above,
so the GPU result is yours to check. The paper reports CIFAR-10 test errors of 8.75% for ResNet-20 and 6.97% for ResNet-56 with augmentation and full training
(VERIFY against Table 6).

**torchvision's versions.** `torchvision.models.resnet18(weights=None)` builds the ImageNet ResNet-18 (a 7×7 stride-2 stem and a
max pool, so it expects images of about 224×224, not 32×32), and `zero_init_residual=True` applies the zero-$\gamma$ trick. With
`weights=ResNet18_Weights.IMAGENET1K_V1` you get the pretrained network that D2.1 fine-tunes (VERIFY (as of 2026-12) the
weight enum names in the torchvision docs).

## In practice

- **When to use it:** any CNN deeper than about 10–15 layers should have residual connections; a pretrained ResNet-18
  or ResNet-50 is the default first backbone for a new vision problem (D2.1, P5). Use the ImageNet stem for images of
  about 224×224 and the CIFAR-style 3×3 stem without max pooling for small images (32–64 pixels), or the early downsampling
  will throw away most of the image.
- **Failure modes:**
  - *Calling degradation "overfitting":* a deeper plain network with a *higher training loss* needs better optimization
    (shortcuts, normalization, initialization, learning-rate warm-up), not dropout. Notice it by plotting the training
    loss, evaluated in eval mode, next to the validation loss.
  - *Shape mismatch on the shortcut:* `out + x` fails when the stride or channels change; add a projection (or zero-padding)
    exactly where they do.
  - *ReLU before the addition:* the block then can only increase features. It trains, but worse; it is a classic bug in
    hand-written blocks (quiz question 13).
  - *A plain or under-normalized deep network* that trains in fp32 on a small learning rate but diverges at the rate a
    ResNet tolerates: read the per-layer gradient norms (C4.3) before blaming the data.
  - *Very deep is not automatically better:* the paper's 1,202-layer CIFAR ResNet trained fine but tested worse than the
    110-layer one, which the authors attribute to overfitting on 50,000 images. Depth beyond what the data supports is a
    generalization problem, which regularization and more data address.
- **Defaults that work:** He (Kaiming) initialization with `mode="fan_out"`; conv–BN–ReLU with `bias=False` on convs; projection
  shortcuts only where the shape changes; `zero_init_residual=True` for training from scratch with large batches; SGD with
  momentum 0.9 and weight decay $5 \times 10^{-4}$ (CIFAR) or $10^{-4}$ (ImageNet), or AdamW, with a warm-up and cosine schedule (C3.2).

## Exercises

Save your work to `my-work/D/d1_3_lenet_to_resnet.md` (or `.py`) and ask for a review.

1. **By hand:** (a) Count the parameters of a bottleneck block with 256 channels in and out and a 64-channel bottleneck
   (stride 1, identity shortcut, every conv without bias and followed by BatchNorm), and compare with a basic block of two
   3×3 convs at 256 channels. (b) Compute the receptive field of the CIFAR ResNet-20's last conv layer along the main path
   (stem 3×3; then 18 convs of 3×3, the 7th and 13th of them with stride 2). Is it larger than the 32×32 image? (c) A chain of
   $L = 20$ scalar layers has $a = -0.5$ in every layer. Compute $\partial h_L/\partial h_0$ for the plain chain and for the residual chain, and say what
   happens to the plain chain's gradient sign as $L$ changes.
2. **Code:** (a) Add a `zero_init_residual` option to `cifar_resnet` that sets every block's $\text{BN}_2$ $\gamma$ to 0. Check that, at
   initialization, every block with an identity shortcut outputs exactly its input, then train ResNet-20 for one epoch
   on the lab's 5,000 images with and without it (same seed, same batches, constant learning rate) and compare the
   training loss. (b) For plain-20, ResNet-20, plain-56 and ResNet-56 at initialization, back-propagate one batch of 128 and
   report the gradient norm of the first and last main-path conv layers and their ratio. What changes between 20 and 56
   layers, for each family?
3. **Think:** A colleague trains a 56-layer plain CNN on 45,000 CIFAR-10 images and gets 88% validation accuracy, while
   their 20-layer version gets 91%. They propose three explanations: "it is overfitting", "the gradients vanish", "the
   learning rate is too high for the deep one". For each, say what evidence would confirm or rule it out, which plots or
   logged numbers you would ask for, and what fix each explanation implies. Then say what you expect to see, based on the
   paper and your lab, and what you would change first.

## Takeaways

1. LeNet set the conv–pool–dense pattern; AlexNet scaled it with GPUs, ReLU, dropout and augmentation; VGG showed that
   uniform 3×3 stacks go deep (but put 74% of its 138 million parameters in one dense layer); ResNet made 50–150 layers
   trainable.
2. The degradation problem is deeper plain networks reaching *higher training error*: an optimization failure, not
   overfitting, and not (only) vanishing gradients.
3. A residual block outputs $\text{ReLU}(F(\mathbf{x}) + \mathbf{x})$: the identity is the easy default ($F = 0$), and the Jacobian $\mathbf{I} + \partial F/\partial\mathbf{x}$ gives the gradient a direct path.
4. Where the stride or channels change, a 1×1 projection shortcut matches the shapes; add before the final ReLU.
5. ResNets replace the dense head with global average pooling and put BatchNorm after every conv: ResNet-18 has 12× fewer
   parameters than VGG-16 and 8.5× fewer multiply–adds.

**What builds on this:** [D1.4](d1_4_efficient_architectures.md) (inverted residuals: the same shortcut with cheaper
convolutions); [D2.1](d2_1_transfer_learning.md) (fine-tuning a pretrained ResNet); [F1.2](../F/f1_2_transformer_block.md)
(every transformer block is two residual blocks around attention and an MLP); [G1.4](../G/g1_4_diffusion_ddpm.md)
(diffusion models' U-Nets are built from residual blocks).

**References:** Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, "Gradient-Based Learning Applied to Document Recognition",
*Proceedings of the IEEE*, 1998. A. Krizhevsky, I. Sutskever, G. E. Hinton, "ImageNet Classification with Deep
Convolutional Neural Networks", NeurIPS 2012. K. Simonyan, A. Zisserman, "Very Deep Convolutional Networks for
Large-Scale Image Recognition", ICLR 2015, arXiv:1409.1556 (VERIFY link). K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual
Learning for Image Recognition", CVPR 2016, arXiv:1512.03385 (VERIFY link). K. He, X. Zhang, S. Ren, J. Sun, "Identity
Mappings in Deep Residual Networks", ECCV 2016, arXiv:1603.05027 (VERIFY link). A. Veit, M. Wilber, S. Belongie, "Residual
Networks Behave Like Ensembles of Relatively Shallow Networks", NeurIPS 2016, arXiv:1605.06431 (VERIFY link). H. Li, Z. Xu,
G. Taylor, C. Studer, T. Goldstein, "Visualizing the Loss Landscape of Neural Nets", NeurIPS 2018, arXiv:1712.09913 (VERIFY
link).
