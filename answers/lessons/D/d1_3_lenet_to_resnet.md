# Answer key: D1.3 Architectures from LeNet to ResNet: what each added, and why residual connections work

Lesson: [`lessons/D/d1_3_lenet_to_resnet.md`](../../../lessons/D/d1_3_lenet_to_resnet.md)

## Exercise 1 (by hand)

**Solution (a).** Bottleneck, 256 → 64 → 64 → 256, stride 1, identity shortcut:

- 1×1 reduce: $256 \times 64 = 16{,}384$; BN 128.
- 3×3: $9 \times 64 \times 64 = 36{,}864$; BN 128.
- 1×1 restore: $64 \times 256 = 16{,}384$; BN 512.
- Total: $69{,}632$ conv weights $+ 768$ BN $= \mathbf{70{,}400}$ (torchvision's `Bottleneck(256, 64)` has exactly this many).

Basic block at 256 channels: $2 \times 9 \times 256^2 = 1{,}179{,}648$ conv weights $+ 2 \times 2 \times 256 = 1{,}024$ BN $= 1{,}180{,}672$. The bottleneck is **16.8× smaller** (and needs 16.9× fewer
multiply–adds at the same resolution), which is why ResNet-50 and deeper use it: three layers for the price of a fraction
of two.

**(b)** $r_0 = 1$, $j = 1$. Stem 3×3: $r = 3$. Stage 1, six 3×3 convs at stride 1: $r = 3 + 6 \times 2 = 15$. Stage 2: the first conv has stride 2, $r = 15 + 2 \times 1 = 17$, then
$j = 2$; five more convs: $r = 17 + 5 \times 2 \times 2 = 37$. Stage 3: first conv $r = 37 + 2 \times 2 = 41$, then $j = 4$; five more: $r = 41 + 5 \times 2 \times 4 = 81$. **Receptive field 81 pixels, jump 4**:
larger than the 32×32 image (with padding), so every unit of the final 8×8 map can be influenced by every pixel; global
average pooling then loses nothing it needs (the effective receptive field is smaller, D1.2).

**(c)** Plain: $\partial h_L/\partial h_0 = a^L = (-0.5)^{20} = 0.5^{20} \approx 9.5 \times 10^{-7}$; its sign alternates with $L$ (negative for odd $L$: $(-0.5)^{21} \approx -4.8 \times 10^{-7}$). Residual:
$(1 + a)^L = 0.5^{20} \approx 9.5 \times 10^{-7}$, always positive. **The residual chain vanishes just as fast here.** The shortcut keeps the gradient near 1
only when each branch's derivative is small *compared with 1* ($|a| \ll 1$); a branch that cancels half of its input at every
layer shrinks the signal like a plain layer. In real networks this is why initialization (small or zero residual
branches) and BatchNorm still matter in ResNets.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) Bottleneck count, with the BN parameters | 2 |
| (a) Basic-block count and the ratio, with the reason deep ResNets use bottlenecks | 1 |
| (b) Receptive field 81, with the jump changing at the two stride-2 convs | 3 |
| (b) Compared with the image size, with a sentence on what it means | 1 |
| (c) Both gradients and the sign behaviour | 2 |
| (c) Notices the residual chain also vanishes for $a = -0.5$ and says why | 1 |

**Likely mistakes:**

- Counting the bottleneck's 3×3 at full width ($9 \times 256 \times 64$), or forgetting that the restore conv goes back to 256.
- Leaving out the BN parameters, or counting BN's running mean and variance (buffers, not parameters).
- In (b), updating the jump *before* using it for the stride-2 layer (the layer's own stride affects the *next* layer's
  growth): that gives 87 instead of 81.
- In (c), assuming "residual means the gradient never vanishes" and computing $(1 + |a|)^L$.

## Exercise 2 (code)

**Solution:** [`d1_3_lenet_to_resnet_ex2.py`](d1_3_lenet_to_resnet_ex2.py). (a) `zero_init_residual` calls `nn.init.zeros_(block.bn2.weight)` for every
`BasicBlock` after He initialization. The identity check passes the input through each block and compares; the inputs to every
block after the stem are post-ReLU and so non-negative, which makes $\text{ReLU}(\mathbf{x} + 0) = \mathbf{x}$ exact. Training uses one epoch, constant learning rate
0.05, same seed and batches for both. (b) One batch of 128 in train mode, backward, gradient norm of every main-path conv.

Real output (`uv run python answers/lessons/D/d1_3_lenet_to_resnet_ex2.py`, CPU, PyTorch 2.14.1):

```text
== (a) zero_init_residual: identity blocks at initialization ==
identity-shortcut blocks whose output equals their input at initialization: 7 of 7
(the 2 projection blocks output ReLU(BN(W_s x)) instead: they still change the shape)
zero_init_residual=False: first-step loss 2.459, mean loss steps 1-10 2.320, last 10 1.852; after 1 epoch train loss 2.135, val acc 0.267
zero_init_residual=True : first-step loss 2.343, mean loss steps 1-10 2.296, last 10 2.027; after 1 epoch train loss 2.011, val acc 0.236

== (b) gradient norm per conv layer at initialization, one batch ==
plain-20   first conv 1.0479  last conv 0.1578  first/last   6.64  smallest/largest layer 1.14e-01
ResNet-20  first conv 0.6969  last conv 0.1517  first/last   4.59  smallest/largest layer 1.86e-01
plain-56   first conv 654.6581  last conv 0.2917  first/last 2244.65  smallest/largest layer 1.89e-04
ResNet-56  first conv 5.1843  last conv 0.2412  first/last  21.49  smallest/largest layer 3.74e-02
```

**What a strong answer concludes.**

- **(a) Zero-init gives exact identity blocks** (7 of 7 identity-shortcut blocks; the 2 projection blocks cannot be the identity
  because they change the shape). **At this scale it does not clearly help:** the first-step loss is lower (2.343 against 2.459,
  since the network starts as a shallower one), but the last-10-step training loss is higher (2.027 against 1.852) and the
  eval-mode numbers disagree with each other (lower train loss, lower validation accuracy). One epoch and one seed cannot
  separate these; a strong answer says so and does not declare a winner. The trick was reported to help mainly in large-batch
  ImageNet training (Goyal et al., 2017, "Accurate, Large Minibatch SGD"; VERIFY), which is where torchvision suggests it.
- **(b) At 20 layers both families have healthy gradients** (first/last 6.6 for plain, 4.6 for ResNet; every layer within a
  factor of 9 of the largest). **At 56 layers the plain network's gradients explode towards the input**: the first conv's
  gradient is 2,245 times the last conv's, and the smallest layer gradient is $1.9 \times 10^{-4}$ of the largest. They do not vanish: with
  BatchNorm in train mode, the backward pass through many conv–BN–ReLU layers amplifies. ResNet-56 has the same layers, but
  its first/last ratio is 21 and its spread 100× narrower, because each block's gradient is the upstream one plus a
  correction rather than a product. An SGD step at a learning rate that suits the last layers is then far too large for
  the first ones in the plain network, which is one concrete way "harder to optimize" shows up.
- Linking (b) to the lesson: the lab's plain-20 also had its *largest* gradients near the input. "Vanishing gradients" is the
  wrong diagnosis for BN networks; badly *balanced* gradients across depth is closer.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) `zero_init_residual` applied after initialization, to `bn2` of every block | 2 |
| (a) Identity checked numerically, with the projection blocks correctly excluded and explained | 2 |
| (a) Controlled comparison (same seed, batches, schedule) and an honest conclusion about noise | 2 |
| (b) Correct main-path conv list (projections excluded), one batch in train mode, four networks | 2 |
| (b) Reports that plain-56 explodes towards the input (not vanishes) and ResNet-56 stays balanced, with the numbers | 3 |
| Readable, typed, seeds fixed | 1 |

**Likely mistakes:**

- Zeroing `bn2.weight` *before* the He-initialization loop (it is not overwritten, since that loop only touches convs, but a
  generic `reset_parameters()` call afterwards would undo it), or zeroing `bn1` (that kills the branch's ReLU input instead of
  its output and leaves the BN shift).
- Checking the identity on a random input with negative values: $\text{ReLU}(\mathbf{x}) \ne \mathbf{x}$, so the check "fails" for the wrong reason.
- Computing (b) in eval mode: BatchNorm then uses its initial running statistics (mean 0, variance 1), which is a different
  network from the one being trained.
- Declaring zero-init "better" or "worse" from one run's last-10-step loss.

## Exercise 3 (think)

**Strong answer:** First, all three explanations predict different things about the *training* curve, so ask for the
training loss of both networks (evaluated in eval mode on the training set, or at least the per-step loss) next to the
validation loss, over the whole run.

- **Overfitting** predicts the 56-layer network has *lower* training loss and higher validation loss than the 20-layer
  one. Ruled out if the 56-layer training loss is *higher*; then dropout or more weight decay would make it worse. Fix if
  confirmed: regularization, augmentation, more data, early stopping.
- **Vanishing gradients** predicts tiny gradient norms in the early layers and early layers whose weights barely change. Ask
  for per-layer gradient norms and update-to-weight ratios (C4.3). With BatchNorm and He initialization, expect them *not* to
  vanish (the lab's plain networks had their largest gradients near the input, and a 56-layer plain network at
  initialization had a first-layer gradient about 2,000× its last). Fix if confirmed: normalization, initialization,
  shortcuts.
- **Learning rate too high for the deep network** predicts loss spikes, divergence or a noisy plateau early, and update
  ratios far above about $10^{-3}$ in some layers. Ask for the loss in the first few hundred steps and a short learning-rate sweep
  on the 56-layer network. Fix if confirmed: a lower rate or a warm-up.

What I expect, from the paper and the lab: the 56-layer plain network's training loss is higher than the 20-layer's
throughout training (degradation), its gradients are not small but badly balanced across depth, and a learning-rate
sweep improves it a little without closing the gap. The first change is architectural: add residual connections with
projection shortcuts at the two stage boundaries and compare at equal depth, same schedule and seed; ResNet-56 should
train to a lower training loss than ResNet-20 and beat it on validation. I would also report a few seeds before reading a
3-point gap, since it is small enough to depend on the run.

**Weak answer:** "56 layers on 45,000 images is too much capacity, so it overfits; add dropout and data augmentation."

**Why the weak one fails:** it never looks at the training loss, which decides the question; if degradation is the cause,
dropout raises the training loss further.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Asks for the training loss of both networks and states what each explanation predicts about it | 3 |
| Names the evidence for vanishing gradients (per-layer norms, update ratios) and for the learning rate (early loss, sweep) | 2 |
| Expects degradation, with reasons from the paper or the lab, and says gradients need not vanish | 2 |
| Proposes the controlled fix (shortcuts, same depth and schedule) and a fair comparison (seeds) | 1 |

## Scoring

Total 30 pts. Pass ≥ 70% (21 pts). Topic ids to revisit for each lost criterion: parameter counts and receptive fields →
D1.1 and D1.2; residual blocks, degradation and the shortcut → this lesson and the ResNet paper guide; initialization and
BatchNorm → C3.3 and C3.4; per-layer gradient diagnostics → C4.3.
