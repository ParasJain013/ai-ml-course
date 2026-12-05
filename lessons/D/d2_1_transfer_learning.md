# D2.1 Transfer learning: feature extraction versus fine-tuning with pretrained weights

**Core** · Part D, week D2 (course week 18) · ~2 h · Lab:
[`labs/D/d2_1_transfer_learning.py`](../../labs/D/d2_1_transfer_learning.py)

## Why it matters

At work you rarely have a million labelled images. You have 600 photos of five kinds of thing and a deadline. Training a
CNN from random weights on 600 images gives you a model that has barely learned what an edge is; starting from a network
pretrained on ImageNet gives you one that already knows edges, textures, fur and eyes, and only has to learn which
combination means "beagle". That is **transfer learning**, and it is the default way vision (and, in J1.3, language)
models are built. Done wrong, it fails quietly: forget the input normalization the weights were trained with, or leave a
"frozen" backbone in training mode, and you lose 5–10 points of accuracy with no error message. This lesson shows the
four options side by side, with their real cost on a laptop CPU, and the two silent bugs.

## Prerequisite check

- Can you write softmax regression's loss and its gradient $(\mathbf{P} - \mathbf{Y})/n$? If not, revisit [B2.1](../B/b2_1_logistic_regression.md) and
  [C1.4](../C/c1_4_stable_softmax_cross_entropy.md).
- Can you say what BatchNorm does differently in `train()` and `eval()` mode, and what its running statistics are? If not,
  revisit [C3.4](../C/c3_4_normalization.md).
- Can you describe ResNet-18's stages (`conv1`, `layer1`–`layer4`, global average pooling, `fc`)? If not, revisit [D1.3](d1_3_lenet_to_resnet.md).
- Can you give two optimizer parameter groups different learning rates, and add a cosine schedule? If not, revisit
  [C3.1](../C/c3_1_optimizers.md) and [C3.2](../C/c3_2_lr_schedules.md).
- Can you explain why you standardize features with the *training* set's mean and standard deviation only? If not,
  revisit [B1.4](../B/b1_4_data_leakage.md).

## Intuition

**A pretrained CNN is a feature pipeline you did not have to build.** D1.2 showed that a CNN is a pyramid: early layers
respond to edges and colours, middle layers to textures and parts, late layers to whole-object patterns. ImageNet (1.28
million photos, 1,000 classes) forced those layers to become general: an edge detector is useful for every class. Only
the last layer, `fc`, is specific to ImageNet's 1,000 labels. So you cut it off and keep everything else.

What is left maps an image to a vector: in ResNet-18, global average pooling outputs 512 numbers per image, the
**embedding**. Images of similar things get nearby embeddings, even for classes ImageNet never had. The question is how
much of the network you let change on your data. Four options, from cheapest to most expensive:

| Strategy | What trains | Cost |
|---|---|---|
| **(a) Feature extraction** | Nothing in the network. Compute every image's embedding once, then fit a small classifier (logistic regression) on the vectors. | One forward pass per image, total. |
| **(b) Head only** | A new `Linear(512, K)` inside PyTorch; the backbone is frozen. | A forward pass per image per epoch (or (a)'s cost if you cache the embeddings). |
| **(c) Fine-tuning** | The new head and some or all of the backbone, starting from the pretrained weights, with a smaller learning rate for the backbone. | Forward and backward per image per epoch: about 3× a forward. |
| **(d) From scratch** | Everything, from random weights. | As (c), for many more epochs. |

**How to choose.** Two questions: how much labelled data do you have, and how similar is it to ImageNet?

- **Little data, similar domain** (pets, products, everyday objects): (a) or (b). The features already separate your
  classes; fine-tuning 11 million weights on 600 images mostly adds variance.
- **Little data, different domain** (X-rays, satellite images, microscope slides): (b) first, then fine-tune only the
  top stage (`layer4`), where the features are most ImageNet-specific. Early layers (edges) transfer to almost anything.
- **Lots of data, similar domain:** fine-tune everything; it will beat (a) by a few points.
- **Lots of data, different domain:** fine-tune everything; pretrained weights still converge faster than random ones,
  even when the final accuracy ends up similar.
- **From scratch** only with a very large dataset or inputs that are not photos at all (spectrograms are a grey area:
  ImageNet starts still often help).

The Oxford-IIIT Pet breeds in the lab are close to ImageNet, which has over 100 dog breeds among its classes and several
cat types. With 599 training images, the theory predicts that (a) does about as well as (c), and the lab confirms it.

> **Bridge:** feature extraction is calling a well-tested library through its public API; fine-tuning is forking the
> library and patching it. Forking lets you fix what the API cannot express, but now you own the maintenance, and a
> careless patch (a learning rate that is too high) breaks behaviour that used to work. **Where it breaks:** a library
> has a documented contract; a pretrained network's "contract" is unwritten: the exact input preprocessing it was
> trained with. Violate it (skip the normalization) and nothing raises an error; accuracy just drops.

**The contract: preprocessing.** The pretrained weights expect inputs prepared exactly as in their training:
RGB channel order, pixel values scaled to $[0, 1]$, then per-channel standardization with ImageNet's mean
$(0.485, 0.456, 0.406)$ and standard deviation $(0.229, 0.224, 0.225)$. torchvision bundles this with the weights as
`weights.transforms()` (resize to 256, centre-crop 224, normalize; VERIFY (as of 2026-12)). The first convolution's
weights were learned for inputs centred near 0 with spread near 1; feed it values in $[0, 1]$ and every activation
downstream is shifted.

**The second trap: BatchNorm in a frozen backbone.** Setting `requires_grad=False` stops the *optimizer* from changing the
weights. It does not stop BatchNorm from updating its running mean and variance in `train()` mode (C3.4): those are
buffers, not parameters, updated during the forward pass. A "frozen" backbone in `train()` mode drifts away from the
statistics the head was trained against. Frozen means `requires_grad=False` *and* `eval()` mode for the backbone.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{x}$ | one image, RGB, values in $[0, 1]$ | `(3, H, W)` |
| $\mu_c$, $s_c$ | ImageNet mean and standard deviation of channel $c$ | scalars, $c = 1, 2, 3$ |
| $f_{\boldsymbol{\phi}}$ | the backbone (everything up to global average pooling) with parameters $\boldsymbol{\phi}$ | `(3, H, W)` → `(512,)` |
| $\boldsymbol{\phi}_0$ | the pretrained (ImageNet) values of $\boldsymbol{\phi}$ | 11,176,512 numbers in ResNet-18 |
| $\mathbf{h}_i$ | the embedding of image $i$, $f_{\boldsymbol{\phi}}(\tilde{\mathbf{x}}_i)$ | `(512,)` |
| $\mathbf{H}$ | all embeddings, one row per image | `(n, 512)` |
| $\mathbf{W}$, $\mathbf{b}$ | the new head's weights and bias | `(512, K)`, `(K,)` |
| $K$ | number of classes (5 in the lab) | int |
| $\eta_{\text{head}}$, $\eta_{\text{body}}$ | learning rates of the head and the backbone | scalars |

**Preprocessing.** For each channel $c$ and pixel:

$$\tilde{x}_c = \frac{x_c - \mu_c}{s_c}.$$

**The model is the same in every strategy:** logits $\mathbf{z} = \mathbf{W}^\top f_{\boldsymbol{\phi}}(\tilde{\mathbf{x}}) + \mathbf{b}$, shape `(K,)`, and the loss is the mean
cross-entropy over the $n$ training images (C1.4). What changes is which parameters move.

**(a) and (b): $\boldsymbol{\phi} = \boldsymbol{\phi}_0$ is fixed.** Then each $\mathbf{h}_i$ is a constant: compute $\mathbf{H}$ once, and the problem is softmax regression on
`(n, 512)` features:

$$\min_{\mathbf{W}, \mathbf{b}}\ \mathcal{L}(\mathbf{W}, \mathbf{b}) = -\frac{1}{n}\sum_{i=1}^{n}\log p_{i, y_i} + \frac{\lambda}{2}\lVert\mathbf{W}\rVert^2, \qquad \mathbf{P} = \operatorname{softmax}(\mathbf{H}\mathbf{W} + \mathbf{b}).$$

This is **convex** (B2.1): one global minimum, no sensitivity to initialization. Its gradient is
$\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{H}^\top(\mathbf{P} - \mathbf{Y})/n + \lambda\mathbf{W}$, shape `(512, K)`, with $\mathbf{Y}$ the one-hot labels `(n, K)`. Strategies (a) and (b) optimize the same objective; (a)
uses an exact solver on cached embeddings, (b) uses mini-batch Adam and recomputes the embeddings every epoch.

**(c) fine-tuning: $\boldsymbol{\phi}$ also moves, starting at $\boldsymbol{\phi}_0$.** Now the loss is the full non-convex network loss, and where you
start matters. Gradient descent with learning rate $\eta$ moves each parameter by $\eta$ times its gradient per step. Two
choices keep $\boldsymbol{\phi}$ near $\boldsymbol{\phi}_0$, where the good features are:

1. **A smaller learning rate for the backbone than for the head**, typically $\eta_{\text{body}} = \eta_{\text{head}}/10$ (the lab uses $10^{-4}$ and $10^{-3}$). The head starts from
   random numbers and has to move far; the backbone only needs nudging.
2. **Freeze first, unfreeze later.** In the first epoch the new head's random weights send large, meaningless gradients
   back into the backbone. Training only the head (and here also the top stage) first, then everything, avoids wrecking
   the early layers with that noise.

A small learning rate and few steps act as a regularizer: the solution stays close to $\boldsymbol{\phi}_0$, which is like adding a
penalty $\lVert\boldsymbol{\phi} - \boldsymbol{\phi}_0\rVert^2$ (an L2 penalty towards the pretrained weights rather than towards 0, C3.5).

**Step size for the from-scratch solver (A4.4).** Gradient descent on (a)'s loss is stable when $\eta < 2/L$, where $L$ bounds
the curvature. The cross-entropy's curvature in the logits is at most $1/2$: its second derivative with respect to the logits is the
softmax Jacobian $\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ (C1.4); for two classes its largest eigenvalue is $2p(1 - p)$, which peaks at $1/2$ when
$p = 0.5$, and the same bound holds for any number of classes. So
$L \le \tfrac{1}{2}\lambda_{\max}(\mathbf{H}^\top\mathbf{H}/n) + \lambda$, with $\lambda_{\max}$ the largest eigenvalue (A3.1). 512 correlated embedding features make
$\lambda_{\max}$ large (about 99 after standardization), so the safe step is small ($1/L \approx 0.02$), and the lab adds momentum (C3.1) to reach the
minimum in 3,000 steps.

## Worked example by hand

**1. Normalizing one pixel.** An orange-ish pixel $(R, G, B) = (0.60, 0.40, 0.20)$:

$$\tilde{x}_R = \frac{0.60 - 0.485}{0.229} = \frac{0.115}{0.229} = 0.5022,\quad \tilde{x}_G = \frac{0.40 - 0.456}{0.224} = \frac{-0.056}{0.224} = -0.25,\quad \tilde{x}_B = \frac{0.20 - 0.406}{0.225} = -0.9156.$$

Without normalization the network would see $(0.60, 0.40, 0.20)$: all positive, mean around 0.45 instead of around 0. On 200 of the lab's
training images, the per-channel means are about $0.51, 0.47, 0.42$ before and $0.11, 0.05, 0.04$ after; the standard deviations about $0.26$
before and $1.1$–$1.2$ after. Not exactly 0 and 1 (these pets are not ImageNet's average photo), but on the scale the first
convolution was trained for.

**2. What each strategy trains.** ResNet-18 has 11,689,512 parameters, 513,000 of them in the 1,000-class `fc`
($512 \times 1000 + 1000$). Replace `fc` with a 5-class head: $512 \times 5 + 5 = 2{,}565$ parameters. The new network has
$11{,}689{,}512 - 513{,}000 + 2{,}565 = 11{,}179{,}077$ parameters.

- (a), (b): 2,565 trainable, $2565/11{,}179{,}077 = 0.023\%$.
- (c) first epoch, `layer4` + head: $8{,}393{,}728 + 2{,}565 = 8{,}396{,}293$. `layer4` holds 75% of all the weights (its convolutions have 512 channels in and out).
- (c) later epochs, (d): all 11,179,077.

**3. What each strategy costs**, counting one forward pass of one image as 1 unit and a backward pass as about 2 (it does
roughly twice the work, C1.2). With 999 images (599 train, 200 val, 200 test) and 3 epochs:

- (a): embed every image once: 999 units, then a logistic regression on a `(599, 512)` matrix (seconds).
- (c), (d): $3 \times 599 \times 3 = 5{,}391$ units for training, plus forwards for the validation set every epoch.

So (a) is about 5× cheaper here, and the gap grows with every epoch and every hyperparameter you try: (a)'s embeddings are
computed once and reused for every classifier you fit.

**4. BatchNorm drift.** With PyTorch's BatchNorm update weight $m = 0.1$, a running mean that starts at 0 and sees
batches whose mean is 0.5 becomes $0.1 \times 0.5 = 0.05$ after one batch and $0.5(1 - 0.9^{10}) = 0.5 \times 0.651 = 0.326$ after ten. Ten batches in
`train()` mode are enough to move most of the way to the new data's statistics.

```text
== worked example by hand ==
pixel (R, G, B) = (0.60, 0.40, 0.20) -> normalized [0.5022, -0.25, -0.9156]
200 training images, per-channel mean: [0, 1] input [0.511, 0.466, 0.415], normalized [0.113, 0.046, 0.039]
                     per-channel std:  [0, 1] input [0.258, 0.258, 0.27], normalized [1.126, 1.151, 1.201]
resnet18 parameters: 11,689,512; by stage: conv1 9,408, bn1 128, layer1 147,968, layer2 525,568, layer3 2,099,712, layer4 8,393,728, fc 513,000
new head Linear(512, 5): 512 x 5 + 5 = 2,565 parameters
trainable: (a)/(b) head only 2,565 = 0.023% of the network; (c) stage 1 layer4 + head 8,396,293; (c) stage 2 / (d) all 11,179,077
cost in forward-pass units (backward ~ 2 forwards): (a) embed every image once = 999; (c)/(d) 3 epochs x 599 images x 3 = 5,391 plus evaluation
```

## Key plot

![Validation accuracy against training time on the laptop CPU. Embeddings plus logistic regression reach 0.825 in about 10 seconds; the head-only model reaches 0.79 in about 25 seconds; fine-tuning reaches 0.795 after about 70 seconds; training from scratch reaches only 0.475 after about 70 to 100 seconds; the majority class is 0.2](img/d2_1_strategies_acc_vs_time.png)

The three pretrained starts land within 3.5 points of each other, which is less than two standard errors on 200
validation images. Training from scratch for the same 3 epochs gets 47.5%, 30+ points behind. The cheapest strategy is
also the best one here, because this data is small and close to ImageNet. (The time axis varies from machine to machine
and from run to run; the accuracies do not.)

## From scratch in NumPy

**The data.** 999 images of five breeds, two of them (Birman and Ragdoll) long-haired cats with dark points that even owners
confuse. The official lists are pooled and re-split 60/20/20, stratified by breed, so each class has about 120 training
images. Every image is stored once at 144×144 and centre-cropped to 128×128 (ImageNet weights work at 224; 128 keeps the CPU
budget, at some cost in accuracy).

```text
== data: Oxford-IIIT Pet subset ==
source: torchvision.datasets.OxfordIIITPet -> data/oxford_pets/oxford-iiit-pet
999 images, 5 classes: ['Birman', 'Ragdoll', 'Siamese', 'basset_hound', 'beagle']
split: train 599, val 200, test 200; train per class [120, 120, 119, 120, 120]
images (999, 3, 144, 144) uint8, cached at data/oxford_pets/d2_1_5cls_144.pt
```

**Feature extraction.** Replace `fc` with `nn.Identity()` so the network returns the 512-d GAP output, put it in `eval()` mode, and
run every image through it once under `torch.no_grad()` (no graph, no gradients: about a third of training's memory and time):

```python
backbone = torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
backbone.fc = nn.Identity()            # (N, 512) out instead of (N, 1000)
backbone.eval()
with torch.no_grad():
    E_tr = backbone(normalize(X_tr))   # (599, 512), once
```

```text
== feature extraction: embeddings computed once ==
embeddings: train (599, 512), val (200, 512), test (200, 512)
embedding values are >= 0 (GAP after ReLU): min 0.0000, mean 1.5603, max 20.4022
```

**Softmax regression from scratch** on the standardized embeddings (training mean and standard deviation only), with the
gradient from the math section and momentum:

```python
P = softmax(X @ W + b)                       # (n, K)
G = (P - Y) / n                              # dL/dZ, (n, K)
vW = beta * vW + X.T @ G + lam * W           # (d, K)
W -= lr * vW                                 # and the same for b, without the penalty
```

scikit-learn's `LogisticRegression` minimizes $C\sum_i \ell_i + \tfrac12\lVert\mathbf{W}\rVert^2$. Divide by $Cn$ and it becomes $\frac{1}{n}\sum_i\ell_i + \frac{1}{2Cn}\lVert\mathbf{W}\rVert^2$, the same objective as ours
when $\lambda = 1/(Cn)$, that is $C = 1/(\lambda n)$. With $\lambda = 0.1$ and $n = 599$, $C = 0.0167$:

```text
== softmax regression from scratch on the embeddings ==
curvature bound L = 49.83, step size 1/L = 0.0201, momentum 0.95, 3000 steps
loss at steps 1, 10, 100, 3000: 1.6094 0.3630 0.2389 0.2324
from-scratch softmax regression: train acc 0.9883, val acc 0.8250
scikit-learn LogisticRegression(C = 1/(lam n) = 0.0167): val acc 0.8250
max |p_numpy - p_sklearn| on val = 0.00148; predictions agree on 100%
matches scikit-learn: OK
forgot the mean/std normalization: val acc 0.7950 (with it: 0.8250)
```

The first loss is $\log 5 = 1.6094$: with $\mathbf{W} = \mathbf{0}$ every class gets probability $1/5$. The last line is the preprocessing contract:
the same network and classifier, fed $[0, 1]$ pixels, lose 3 points (6 validation images). The damage is small here because
the classifier is retrained on the shifted embeddings and partly adapts. With a network fine-tuned on normalized inputs
and *served* with unnormalized ones (a train/serve mismatch), nothing adapts, and the loss is usually much larger.

## With PyTorch

**Strategies (b), (c) and (d)** share one training function, the same data, the same batches in the same order and 3 epochs,
so only the strategy differs. The pieces that matter:

```python
model = torchvision.models.resnet18(weights=WEIGHTS)       # None for (d)
model.fc = nn.Linear(512, K)                               # new head, random init
# (b): only the head trains, and the backbone stays in eval mode
for name, p in model.named_parameters():
    p.requires_grad_(name.startswith("fc."))
model.eval()                                               # BatchNorm keeps ImageNet statistics
# (c): two parameter groups, the backbone 10x slower; cosine decay over all steps
opt = torch.optim.AdamW([{"params": body, "lr": 1e-4}, {"params": head, "lr": 1e-3}], weight_decay=1e-4)
# (c) epoch 1: requires_grad only for layer4 and fc; epochs 2-3: everything
```

```text
== training: head only, fine-tuning, from scratch ==
(b) head only, frozen backbone   train loss by epoch 1.101 0.518 0.442
                                 val acc by epoch    0.750 0.790 0.790
(c) fine-tune, layer4 then all   train loss by epoch 0.913 0.266 0.103
                                 val acc by epoch    0.750 0.780 0.795
(d) from scratch, random init    train loss by epoch 1.577 1.165 0.857
                                 val acc by epoch    0.225 0.380 0.475
(a) embeddings + logistic regr.  val acc 0.8250 (one pass over the data, no epochs)
```

How to read this:

- **(a) and (b) solve the same problem**, so they should agree. (b) is 3.5 points lower because 3 epochs of Adam on mini-batches
  have not reached the minimum that (a)'s solver finds. More epochs of (b) would close the gap, at more cost.
- **(c) fits the training set far better** (loss 0.103 against 0.442) without a better validation score: the extra 11 million
  free parameters bought memorization, not generalization, on 599 images. On a larger or less ImageNet-like dataset, (c)
  usually wins; P5 is where you check that on your own data.
- **(d) is learning** (the loss falls every epoch, validation rises from 22.5% to 47.5%) but it starts from edges it has to invent.
  It would need tens of epochs and still trail the pretrained starts on 599 images.
- **The differences between (a), (b) and (c) are within the noise.** On 200 validation images one image is 0.5 points and the
  standard error of an accuracy near 0.8 is $\sqrt{0.8 \times 0.2/200} = 2.8$ points (A6.2). "(a) beat (c) by 3 points" is not a finding; "(d) is 30 points
  behind" is.

**The BatchNorm trap,** demonstrated: take (b)'s trained head, put the frozen backbone in `train()` mode, and run 10 batches of
forward passes, without any optimizer step:

```text
== the BatchNorm trap with a frozen backbone ==
head-only model, val acc with ImageNet BatchNorm statistics: 0.7900
after 10 batches of forward passes in train(): bn1.running_mean moved by 0.0626 (max abs), no parameter changed
same head, val acc now: 0.7050  (the head was trained on features from the old statistics)
```

8.5 points lost, and every parameter has `requires_grad=False`. The same thing happens if you call `model.train()` at the top of
each epoch, as the C2.2 loop does, and forget to put the frozen part back into `eval()`.

**The test set, once,** for the strategy chosen on validation. With ties broken towards the cheaper strategy, the choice is (a):

```text
== test set, once ==
validation  (a) embeddings + logistic regr.  0.8250
validation  (b) head only, frozen backbone   0.7900
validation  (c) fine-tune, layer4 then all   0.7950
validation  (d) from scratch, random init    0.4750
chosen on validation: (a) embeddings + logistic regr.; test acc 0.8900 (95% bootstrap CI 0.845-0.930, n = 200)
one validation image = 0.5 points; standard error of a val accuracy near 0.8: 2.8 points
for reference, majority class on test: 0.2000
```

The test accuracy (89%) is higher than the validation accuracy (82.5%). That is not a bug: with 200 images each, a 6.5-point gap
is about two standard errors of their difference, which chance in which images landed where can produce. Report the test
number with its interval, not the validation number, and do not go back and re-choose.

## In practice

- **When to use it:** almost always, for images. Start with (a): it takes minutes, gives you a strong baseline, and
  tells you whether the pretrained features already separate your classes. Fine-tune when (a) plateaus and you have
  enough data (rule of thumb: hundreds of images per class or more) or your domain is far from ImageNet. Train from
  scratch only with a very large dataset.
- **Failure modes:**
  - *Wrong preprocessing* (no normalization, BGR from OpenCV instead of RGB, a different resize): a few points lost
    silently. Notice it by comparing your input tensor's per-channel mean and std with what the weights expect; fix it by
    using `weights.transforms()` or its numbers.
  - *Frozen backbone in train mode:* BatchNorm statistics drift and accuracy drops (8.5 points above). Notice it by checking
    that `bn.running_mean` is unchanged after an epoch; fix it with `backbone.eval()` after every `model.train()`.
  - *One large learning rate for everything:* the first steps, driven by the random head, damage the pretrained features;
    validation accuracy dips after epoch 1 and recovers slowly, if at all. Fix: 10× lower rate for the backbone, head-only
    warm-up.
  - *Comparing strategies on one run of 200 images:* differences of 2–4 points are noise. Use more validation data,
    cross-validation for (a), or several seeds (P5 asks for 3).
  - *Leakage through the pretrained data:* if your test images (or near-copies) were in the pretraining set, the score is
    optimistic. Rarely checkable for ImageNet; keep it in mind for public benchmarks.
- **Defaults that work:** `resnet18` or `efficientnet_b0` with ImageNet weights; inputs via `weights.transforms()`; AdamW, head
  $10^{-3}$, backbone $10^{-4}$, weight decay $10^{-4}$, cosine schedule; one head-only epoch, then unfreeze; batch size 32. VERIFY (as of 2026-12): the
  weight enums (`ResNet18_Weights.IMAGENET1K_V1`, `.DEFAULT`) and their bundled transforms in the torchvision docs.

## Exercises

Save your work to `my-work/D/d2_1_transfer_learning.md` (or `.py`) and ask for a review.

1. **By hand:** (a) Normalize the pixel $(R, G, B) = (0.20, 0.50, 0.80)$ with the ImageNet mean and standard deviation. (b) You
   replace ResNet-18's `fc` by a 37-class head (all Oxford-IIIT Pet breeds). How many parameters does the head have, and what
   fraction of the new network is it? How many parameters train in (c)'s first epoch (`layer4` + head)? (c) A BatchNorm
   running mean starts at 0.2; the batches you feed it in `train()` mode all have mean $-0.3$. What is the running mean after 1, 5
   and 20 batches ($m = 0.1$)? After how many batches is it within 0.05 of $-0.3$? (d) With 2,000 training images, 10 epochs of fine-tuning
   and 20 hyperparameter settings tried, compare the cost in forward-pass units of grid-searching the logistic regression's
   $C$ on cached embeddings with grid-searching the fine-tuning learning rate.
2. **Code:** Extend the lab with (e): fine-tune with a **single** learning rate of $10^{-3}$ for every parameter, all layers unfrozen
   from the first step, same epochs, batches and schedule. Print train loss and validation accuracy per epoch next to (c),
   and the relative change $\lVert\boldsymbol{\phi} - \boldsymbol{\phi}_0\rVert / \lVert\boldsymbol{\phi}_0\rVert$ of `conv1`'s weights and of `layer4`'s weights for both. Then repeat (a) on embeddings from the 128×128
   crop and from the full 144×144 stored image. What do the numbers say about where fine-tuning changes the network,
   and about input size?
3. **Think:** A hospital asks you to classify skin-lesion photos into 4 classes. It has 1,200 labelled images from one
   clinic's dermatoscope, and will deploy to three other clinics with different devices. Which strategy do you start
   with and why, which do you try next, and what do you freeze? Name two checks you would run before trusting a
   validation score here (think about the split and about the devices), and one reason ImageNet features might
   transfer *worse* than they did for pets.

## Takeaways

1. A pretrained CNN minus its last layer is a feature extractor: 512 numbers per image (ResNet-18) that already separate
   most everyday visual classes.
2. Feature extraction (embed once, fit logistic regression) is cheap, convex and a strong baseline; on small data close
   to ImageNet it matches fine-tuning (82.5% vs 79.5% on validation here, within the noise).
3. Fine-tuning moves the backbone too: start from the pretrained weights, give the backbone a 10× smaller learning rate,
   train the new head first. Training from scratch on 600 images is 30+ points behind after the same epochs.
4. The weights come with a contract: the same resize, RGB order and ImageNet mean/std. Breaking it costs accuracy without
   any error.
5. Frozen means `requires_grad=False` and `eval()` mode: BatchNorm's running statistics change in `train()` mode even without an
   optimizer step (79% → 70.5% here).

**What builds on this:** [D2.2](d2_2_data_augmentation.md) (augmenting the fine-tuning data); [D2.3](d2_3_object_detection.md) and
[D2.4](d2_4_segmentation.md) (detection and segmentation models are pretrained backbones with new heads);
[D2.5](d2_5_vision_error_analysis.md) (Grad-CAM on a fine-tuned model); P5 (all of it, on your own dataset); G2.1 (CLIP
embeddings as features); [J1.3](../J/j1_3_lora_qlora.md) (fine-tuning language models, where the same freeze-or-train
decision becomes LoRA).

**References:** J. Yosinski, J. Clune, Y. Bengio, H. Lipson, "How transferable are features in deep neural networks?",
NeurIPS 2014, arXiv:1411.1792 (VERIFY link). S. Kornblith, J. Shlens, Q. V. Le, "Do Better ImageNet Models Transfer
Better?", CVPR 2019, arXiv:1805.08974 (VERIFY link). O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, "Cats and
Dogs", CVPR 2012 (the Oxford-IIIT Pet dataset). PyTorch tutorial, "Transfer Learning for Computer Vision" (VERIFY link:
https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).
