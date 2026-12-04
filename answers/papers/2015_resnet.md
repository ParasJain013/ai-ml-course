# Answer notes: Deep Residual Learning for Image Recognition (He, Zhang, Ren, Sun, 2015)

Guide: [`papers/2015_resnet.md`](../../papers/2015_resnet.md). The answers follow the paper's section, table and figure
numbers in arXiv 1512.03385 (v1); notation as in D1.3. Numbers quoted from the paper's tables should be checked against
the PDF (VERIFY): they are given here to orient a review, not to be memorized. When reviewing a learner's answers, check
the reasoning, not the wording.

## 1. The degradation problem (Section 1, Figure 1)

Figure 1 plots training error (left) and test error (right) against iterations for a 20-layer and a 56-layer *plain*
network (no shortcuts) on CIFAR-10. The 56-layer network is worse on **both**. Overfitting means low training error and
high test error: a model that fits the training set *better* but generalizes worse. Here the deeper model fits the training
set *worse*, so it is not overfitting; the optimizer is failing to find a solution as good as the shallower network's.

The constructed-solution argument (also Section 1): take the trained shallower network, add layers that compute the
identity. This deeper network has exactly the shallower one's training error, so a solution at least that good exists
for the deeper architecture. If training does not find it, the optimizer (SGD on this parameterization) is the
problem. The paper calls this "degradation".

**What a strong answer adds:** the argument needs the extra layers to be *able* to compute the identity; with ReLU and BN
they can only approximate it, and learning that approximation from random initialization is exactly what turns out to
be hard.

## 2. The residual-learning hypothesis (Section 3.1)

Let $H(\mathbf{x})$ be the mapping a few stacked layers should compute. Instead of fitting $H$ directly, fit $F(\mathbf{x}) = H(\mathbf{x}) - \mathbf{x}$ and output $F(\mathbf{x}) + \mathbf{x}$. As
functions these are equivalent (any $H$ can be written this way), but they are not equally easy to *reach* by gradient
descent from a random start. The hypothesis is that the residual form is easier to optimize. In the extreme case where the
identity is optimal, the solver only needs to push $F$'s weights towards zero, whereas a plain stack has to learn the
identity through several non-linear layers. More generally, if the optimal mapping is *close* to the identity, learning a
small perturbation of it is easier than learning it from scratch.

Evidence later in the paper: Figure 4 and Figure 6 (residual networks reach lower *training* error than plain networks
of the same depth, and keep improving with depth), and Figure 7 (the learned residual functions have small responses,
that is, they are close to zero, as the hypothesis predicts).

## 3. Shortcuts that cost nothing; options A, B, C (Sections 3.2 and 4.1, Table 3)

Identity shortcuts add no parameters and only an elementwise addition, so a plain network and its residual twin have the
same number of parameters, depth, width and FLOPs. That makes the comparison controlled: any difference in training is
caused by the shortcuts, not by extra capacity or compute. (Highway networks, the closest predecessor in Section 2, used
*gated* shortcuts with their own parameters.)

When the shape changes (stride 2 and twice the channels):

- **A:** identity shortcut with zero-padding for the extra channels (and stride-2 subsampling): still parameter-free.
- **B:** projection shortcuts ($\mathbf{W}_s\mathbf{x}$, 1×1 convolutions) only where dimensions increase; identity elsewhere.
- **C:** projections on every shortcut.

Table 3 shows all three are much better than the plain network, B slightly better than A, and C marginally better than
B (top-1 errors about 25.0, 24.5 and 24.2 for ResNet-34; VERIFY). The authors conclude projections are not essential to
solving degradation, and use B (or A on CIFAR-10) to avoid the cost of C, which matters for bottleneck blocks (question 6).
The D1.3 lab uses option B.

## 4. The plain baseline's design rules and its cost (Section 3.3, Figure 3)

The plain networks follow VGG's philosophy with two rules: (i) layers with the same output feature-map size have the same
number of filters; (ii) when the feature-map size is halved, the number of filters is doubled, so the compute per layer
stays roughly constant. Downsampling is done by stride-2 convolutions, and the network ends with global average pooling
and one 1,000-way fully connected layer.

The 34-layer network needs 3.6 billion FLOPs (multiply–adds), about 18% of VGG-19's 19.6 billion. VGG spends most of its
*parameters* in its three fully connected layers (the first alone, $25{,}088 \times 4{,}096$, holds about 103 million of VGG-16's 138 million, as
the D1.3 lab computes); ResNet replaces them with global average pooling, and spends its compute on convolutions at
lower width early on.

## 5. Plain versus residual on ImageNet (Section 4.1, Figure 4, Table 2)

Plain: the 34-layer network has *higher* validation error than the 18-layer one (Table 2, about 28.5% against 27.9% top-1; VERIFY),
and Figure 4 (left) shows its training error is higher throughout training: degradation. Residual: the situation reverses.
ResNet-34 is about 2.8 points better than ResNet-18 (about 25.0% against 27.9%) and has lower training error. ResNet-18 and
plain-18 reach similar accuracy, but the ResNet converges faster early in training: at moderate depth the shortcuts mostly speed up
optimization.

Why not vanishing gradients: every conv is followed by BN, which keeps forward activations at non-zero variance, and
the authors verified that the backward gradients have healthy norms. Neither signal vanishes. They also note the plain-34
still reaches competitive accuracy, so the solver is working somewhat. Their conjecture is that deep plain nets may have
exponentially low convergence rates, which slows the reduction of training error, and they leave the cause open. (Your
D1.3 lab's per-layer gradient norms are the same check at small scale.)

## 6. Bottleneck blocks (Section 4.1, Figure 5)

A bottleneck block is 1×1 conv reducing the channels (for example 256 → 64), 3×3 conv at the reduced width (64 → 64), 1×1 conv
restoring them (64 → 256), each with BN (and ReLU except after the last, before the addition), plus the shortcut. The 1×1
convolutions make the expensive 3×3 conv run on 4× fewer channels: weights $256 \cdot 64 + 9 \cdot 64^2 + 64 \cdot 256 = 69{,}632$ against $2 \times 9 \times 256^2 = 1{,}179{,}648$ for two 3×3
convs at 256 channels, so deeper networks (50, 101, 152 layers) stay affordable.

Identity shortcuts matter more here because the shortcut connects the two *wide* ends (256 channels at the block's
input and output). A projection shortcut would be a 256 × 256 (or wider) 1×1 conv on every block, doubling the block's cost
and size. With identity shortcuts the bottleneck design is efficient; that is why option C is avoided.

## 7. The CIFAR-10 networks (Section 4.2)

Input 32×32 with per-pixel mean subtracted; a 3×3 conv with 16 filters; then three stages of $2n$ 3×3 conv layers on 32×32,
16×16 and 8×8 maps with 16, 32 and 64 filters (each stage is $n$ basic blocks of two layers); downsampling by stride-2 convs; global average
pooling; a 10-way fully connected layer: $6n + 2$ weighted layers (20, 32, 44, 56, 110 for $n = 3, 5, 7, 9, 18$). Option A (zero-padding)
shortcuts everywhere. Training: SGD with batch 128, weight decay 0.0001, momentum 0.9, learning rate 0.1 divided by 10 at
32k and 48k iterations, stopped at 64k iterations (about 164 epochs); 45k/5k train/validation split; augmentation by 4-pixel
padding, random 32×32 crops and horizontal flips. ResNet-110 uses a warm-up at 0.01 for the first few hundred iterations.

The D1.3 lab's CPU defaults differ in ways that shrink the gap: 5,000 images instead of 45,000, 3 epochs instead of about
160, no augmentation, a cosine schedule, option-B projections, and only 20 layers (the paper's degradation grows with depth:
plain-20 is the *least* affected plain network in Figure 6). With so few steps both networks are far from converged, so
the lab shows mostly that the residual network optimizes faster, not the final gap. The `GPU_SCALE` settings (56 layers,
45,000 images, 30 epochs) move it much closer to Figure 6.

## 8. Layer responses and the 1,202-layer network (Section 4.2, Figure 7)

Figure 7 plots the standard deviation of each 3×3 layer's output (after BN, before the non-linearity and the addition)
across the network. The ResNets' responses are generally smaller than the plain networks', and the deeper the ResNet, the
smaller its responses. Small responses mean the residual functions $F$ are close to zero: each block makes a small
modification to its input, as the hypothesis in Section 3.1 predicted if the identity is a good starting point.

The 1,202-layer network ($n = 200$, about 19.4 million parameters; VERIFY) trains without optimization difficulty (training error
comparable to the 110-layer network) but its test error is worse (about 7.9% against 6.4%; VERIFY). The authors attribute this to
overfitting: the model is very large for a 50,000-image dataset, and they used no stronger regularization such as
dropout or maxout. That is a generalization problem, not degradation.

## Reviewer's checklist

- Does the learner distinguish degradation (training error) from overfitting (test error) in answers 1, 5 and 8?
- Does answer 2 say that the two parameterizations represent the same functions but differ in how easy they are to optimize?
- Does answer 3 explain *why* zero-cost shortcuts make the comparison fair?
- Does answer 7 connect the paper's set-up to the lab's actual settings, rather than claiming the lab reproduces Figure 6 exactly?
