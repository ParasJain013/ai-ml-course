# Deep Residual Learning for Image Recognition (Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun, 2015)

Read in week 17 with D1.3. Link: arXiv 1512.03385, https://arxiv.org/abs/1512.03385 (VERIFY link); published at CVPR 2016.
Time: ~1.5 h.

## Why read it

This is one of the most cited papers in machine learning, and the idea in it is now inside almost every deep network
you will use: the residual connection, $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$. Every transformer block (F1.2) has two of them. The paper is also a
model of how to argue from an experiment. It starts from a surprising observation (a deeper plain network has *higher
training* error than a shallower one, so the problem is optimization, not overfitting), proposes the simplest fix that
could explain it, and tests that fix with controlled comparisons: same depth, same parameter count, same compute,
shortcut or no shortcut. Your D1.3 lab runs a small version of its central comparison (plain-20 against ResNet-20 on CPU; 56 layers with `GPU_SCALE`). Interviewers ask "why do residual
connections work?" often; this paper is the source of the first, and still standard, answer.

## Before you start

- [D1.1](../lessons/D/d1_1_convolution.md) and [D1.2](../lessons/D/d1_2_pooling_cnn_pytorch.md): convolutions, strides,
  pooling, parameter counts, global average pooling.
- [D1.3](../lessons/D/d1_3_lenet_to_resnet.md): VGG, the degradation problem, the basic block and the projection shortcut;
  do the lesson and run the lab first.
- [C3.3](../lessons/C/c3_3_initialization.md): He initialization (the same first author, published the same year) and
  vanishing gradients.
- [C3.4](../lessons/C/c3_4_normalization.md): BatchNorm, which every ResNet layer uses and which the paper leans on to rule
  out vanishing gradients.
- [B4.5](../lessons/B/b4_5_bias_variance.md): training error versus test error, to see why "higher training error" rules
  out overfitting.

## How to read it

1. **Read closely, Section 1 and Figure 1.** The degradation problem in one figure: 20 and 56 layers, training and test
   error on CIFAR-10. Before reading further, write down what you would have expected and why the figure is surprising.
2. **Read closely, Sections 3.1–3.2.** The residual-learning argument and Equations 1 and 2. This is the whole idea; it
   takes two pages. Compare Equation 2 with your D1.3 `BasicBlock` and its projection shortcut.
3. **Read for the design, Section 3.3 and Figure 3.** The two design rules of the plain baseline, the three shortcut
   options (A, B, C) and the FLOP comparison with VGG. Skim the architecture table (Table 1) to see how ResNet-18/34/50 differ.
4. **Read closely, Section 4.1 up to "Deeper Bottleneck Architectures"**, with Figure 4 and Table 2: plain-18/34 against
   ResNet-18/34 on ImageNet, and the paragraph arguing that vanishing gradients are *not* the cause.
5. **Read for the idea, the bottleneck paragraph and Figure 5.** Why ResNet-50 and deeper use 1×1 → 3×3 → 1×1 blocks.
6. **Read Section 4.2 (CIFAR-10) and Figure 6**, then Figure 7 (layer responses). This is the experiment your lab
   reproduces; note the architecture ($6n + 2$ layers) and the training schedule.
7. **Skim**, Section 2 (related work: highway networks are the closest predecessor), Section 3.4 (implementation details:
   useful as a recipe), Table 3 and the remaining ImageNet tables, and Section 4.3 (detection on PASCAL and COCO, which
   shows the features transfer).

## Key ideas

- **The degradation problem.** Adding layers to a plain network beyond some depth makes *training* error higher. A deeper
  network can represent everything a shallower one can (copy the shallow one, make the extra layers the identity), so
  this is a failure of optimization, not of capacity, and not overfitting.
- **Residual learning.** Instead of asking a stack of layers to learn the desired mapping $H(\mathbf{x})$ directly, let it learn the
  residual $F(\mathbf{x}) = H(\mathbf{x}) - \mathbf{x}$ and output $F(\mathbf{x}) + \mathbf{x}$. If the identity is close to optimal, driving $F$ towards zero is easier than fitting an
  identity with a stack of non-linear layers.
- **Identity shortcuts are free.** $\mathbf{y} = F(\mathbf{x}, \{\mathbf{W}_i\}) + \mathbf{x}$ adds no parameters and negligible compute, which makes the plain/residual comparison
  fair: same depth, width, parameters and FLOPs. When shapes change, a 1×1 projection $\mathbf{W}_s\mathbf{x}$ (or zero-padding) matches them.
- **BatchNorm rules out the easy explanation.** With BN, the plain networks' forward signals and backward gradients have
  healthy magnitudes, so the authors argue the degradation is not vanishing gradients but harder optimization (they
  conjecture very slow convergence).
- **Depth becomes a usable knob.** With shortcuts, deeper is better up to 152 layers on ImageNet and 110 on CIFAR-10; at
  1,202 layers on CIFAR-10 training still works but test error rises, which the authors attribute to overfitting a small dataset.
- **Bottleneck blocks** (1×1 reduce, 3×3, 1×1 expand) keep very deep networks affordable: ResNet-152 has fewer FLOPs than VGG-16.

## The one equation or figure to understand

Equation 1 of Section 3.2, in this course's notation, for a block whose input $\mathbf{x}$ and output have the same shape `(B, C, H, W)`:

$$\mathbf{y} = F(\mathbf{x}, \{\mathbf{W}_i\}) + \mathbf{x},\qquad F(\mathbf{x}) = \mathbf{W}_2\,\sigma(\mathbf{W}_1\mathbf{x})\ \text{(two layers; BN omitted)},$$

where $\sigma$ is ReLU here (not the sigmoid) and $\mathbf{W}_1$, $\mathbf{W}_2$ are 3×3 convolutions. (The paper applies a second ReLU after the addition.)
Make sure you can (1) show that the gradient of the loss with respect to $\mathbf{x}$ is $\frac{\partial\mathcal{L}}{\partial\mathbf{y}}\big(\mathbf{I} + \frac{\partial F}{\partial\mathbf{x}}\big)$, so the identity term always passes the upstream
gradient through unchanged, whatever $F$'s Jacobian is; (2) say what the block computes when $\mathbf{W}_2 = \mathbf{0}$; and (3) write Equation 2's version for
a stage boundary, where $\mathbf{x}$ has $C$ channels at $H \times W$ and $\mathbf{y}$ has $2C$ at $\frac{H}{2} \times \frac{W}{2}$, and say what $\mathbf{W}_s$ is in PyTorch.

Then compare Figure 1 (plain-20 against plain-56) with Figure 6 (plain against ResNet at four depths) and with your own
D1.3 key plot.

## Questions while reading

Answer these in `my-work/papers/2015_resnet.md`; the reference answers are in `answers/papers/2015_resnet.md`.

1. (Section 1, Figure 1) What exactly does Figure 1 show, and why does the *training* error curve rule out overfitting as
   the explanation? What is the "constructed solution" argument for why a deeper model should be no worse?
2. (Section 3.1) State the residual-learning hypothesis in your own words. Why should learning $F(\mathbf{x}) = H(\mathbf{x}) - \mathbf{x}$ be easier than learning $H(\mathbf{x})$,
   if the two are mathematically equivalent? What evidence later in the paper supports it?
3. (Section 3.2) Why do the authors insist that the identity shortcut adds no parameters and no computation? What are
   options A, B and C for shortcuts when dimensions change, and what does Table 3 conclude about them?
4. (Section 3.3) What two design rules define the plain baseline? How many FLOPs does the 34-layer network need compared
   with VGG-19, and where does VGG spend most of its parameters?
5. (Section 4.1, Figure 4, Table 2) Compare plain-18 and plain-34 with ResNet-18 and ResNet-34 on ImageNet, for training
   error and validation error. Why do the authors believe the plain-34's problem is *not* vanishing gradients? What do they
   conjecture instead?
6. (Section 4.1, bottleneck paragraph) Draw the bottleneck block. Why does it use 1×1 convolutions, and why do identity
   shortcuts matter more for bottleneck blocks than for basic blocks?
7. (Section 4.2) Describe the CIFAR-10 architecture ($6n + 2$ layers) and training schedule. How does it differ from the D1.3
   lab's CPU defaults, and which differences could change the size of the plain-versus-residual gap?
8. (Section 4.2, Figure 7, and the 1,202-layer result) What do the layer-response standard deviations show, and how do they
   support the residual hypothesis? What happens at 1,202 layers, and what explanation do the authors give?

## What changed since

VERIFY (as of 2026-12): architecture fashions and benchmark numbers move fast.

- **Kept everywhere:** the residual connection. Every transformer block (Vaswani et al., 2017) wraps attention and its MLP
  in residual connections, as do U-Nets in diffusion models (G1.4) and most modern CNNs.
- **Refined:** He et al., "Identity Mappings in Deep Residual Networks" (ECCV 2016) moved BN and ReLU *before* each conv
  ("pre-activation") so the shortcut path is a pure identity from input to output, which trains 1,000-layer networks
  better. Pre-norm transformers (LayerNorm before attention, F1.2) are the same idea. Initializing each block's last
  BN scale to zero, so every block starts as the identity, became a standard trick (Goyal et al., "Accurate, Large
  Minibatch SGD", 2017).
- **Extended:** wider residual networks (Wide ResNets, Zagoruyko and Komodakis, BMVC 2016), grouped convolutions in each
  block (ResNeXt, Xie et al., CVPR 2017), dense connections (DenseNet, Huang et al., CVPR 2017), and the efficient
  inverted residuals of D1.4.
- **Re-explained:** later work offered other views of *why* residual networks train well: they behave somewhat like
  ensembles of many shallower paths (Veit, Wilber and Belongie, NeurIPS 2016), and skip connections make the loss surface
  much smoother (Li et al., "Visualizing the Loss Landscape of Neural Nets", NeurIPS 2018). The paper's own "easier to
  learn the identity" story remains the standard short answer.
- **Retrained:** the original ResNet-50 reaches about 76% ImageNet top-1; modern training recipes (longer schedules,
  stronger augmentation, label smoothing) take the *same* architecture to about 80% (Wightman, Touvron and Jégou, "ResNet
  strikes back", 2021). When comparing architectures, compare training recipes too.
- **Challenged as the default backbone:** Vision Transformers (G2.1) and modernized CNNs such as ConvNeXt (Liu et al., CVPR
  2022) now lead the large-scale benchmarks; ResNets remain the standard baseline and are still widely deployed.

## Connection to the course

- [D1.3](../lessons/D/d1_3_lenet_to_resnet.md): the lesson's degradation argument and the lab's plain-20 versus ResNet-20
  experiment are Section 4.2 at small scale.
- [D2.1](../lessons/D/d2_1_transfer_learning.md) and P5: a pretrained ResNet-18 is the default backbone you fine-tune.
- [D2.5](../lessons/D/d2_5_vision_error_analysis.md): Grad-CAM reads the last residual stage, before global average pooling.
- [F1.2](../lessons/F/f1_2_transformer_block.md): residual connections and pre-norm in the transformer block.
- [G1.4](../lessons/G/g1_4_diffusion_ddpm.md): the residual blocks inside the DDPM U-Net.
