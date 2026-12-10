# G1.3 GANs: the generator/discriminator game, mode collapse, DCGAN

**Depth** · Part G, week G1 (course week 30) · ~2 h · Lab: [`labs/G/g1_3_gans.py`](../../labs/G/g1_3_gans.py)

## Why it matters

From 2014 to about 2021, generative adversarial networks made the sharpest generated images, and the ideas they
introduced are still in use: an adversarial loss trains the decoder of the autoencoder inside latent diffusion (G2.4)
and other image decoders, because a learned critic penalizes blur in a way that pixel losses cannot. GANs are also
where you meet, in its clearest form, a problem that haunts every generative model: **mode collapse**, a model that
produces convincing samples of only a few kinds of thing. And GAN training is the textbook case of a training run that
is unstable by design, which makes it a good place to practise the debugging habits of C4.3. This topic is Depth: for
new image-generation work, diffusion (G1.4) is usually the first choice, but interviewers still ask for the GAN
objective, why the generator's loss is changed in practice, and what mode collapse is.

## Prerequisite check

- Can you write binary cross-entropy for a classifier that outputs a probability, and its gradient with respect to the
  logit? If not, revisit [C1.4](../C/c1_4_stable_softmax_cross_entropy.md).
- Can you define the KL divergence and say what $D_{\mathrm{KL}}(p \,\|\, q) = 0$ means? If not, revisit
  [A6.4](../A/a6_4_entropy_cross_entropy_kl.md).
- Can you explain what BatchNorm does at training and at evaluation time? If not, revisit
  [C3.4](../C/c3_4_normalization.md).
- Can you compute the output size of a transposed convolution? If not, revisit [D2.4](../D/d2_4_segmentation.md).
- Do you know what to look at when a loss curve oscillates or a run diverges? If not, revisit
  [C4.3](../C/c4_3_debugging_training.md).

## Intuition

**Two networks, one game.** The **generator** $G$ turns random noise $\mathbf{z}$ into a sample (a 2-D point, an image).
The **discriminator** $D$ looks at a sample and outputs the probability that it is real. They train in turns:

1. *Discriminator step:* show $D$ a batch of real samples (label 1) and a batch of $G$'s fakes (label 0); update $D$ to
   classify them better. This is ordinary logistic-regression-style training.
2. *Generator step:* make a fresh batch of fakes, ask $D$ what it thinks, and update $G$ so that $D$ is more likely to
   call them real. The gradient flows *through* $D$ into $G$; $D$'s weights are not changed in this step.

The usual picture is a counterfeiter and a detective. Each improves by exploiting the other's weaknesses, and if both
keep improving, the counterfeits become indistinguishable from real money. At that point the best the detective can do
is guess: $D(\mathbf{x}) = 0.5$ everywhere.

**What a GAN does not have.** No encoder, no reconstruction, and no likelihood. A VAE (G1.2) tells you how probable an
image is (a bound, at least); a GAN cannot. It only learns to make samples that one particular critic cannot tell apart
from data. That is why GAN samples are sharp (blur is easy for the critic to spot) and why measuring a GAN is hard.

**Mode collapse.** The generator is rewarded per sample: is *this* fake convincing? Nothing rewards it for producing
*different* fakes. If it finds a few outputs the discriminator currently accepts, it can send most of its noise there.
The discriminator then learns to reject those, and the generator moves to others: the two chase each other around, and
at any moment the generator may cover only a few of the real data's **modes** (its separate clusters: the 10 digits, or
the 8 blobs in the lab). The fixes give the discriminator a way to see variety (show it statistics of the whole batch),
or keep the game balanced so the generator is not chased from mode to mode.

> **Bridge:** a GAN is like a fraud model and a fraudster adapting to each other: each release of the detector shifts
> what gets through, and the fraudster shifts to match. **Where it breaks:** in production you want the detector to
> win; in a GAN the detector is scaffolding, thrown away after training, and the goal is a stalemate. And a real
> fraudster pays for being caught; the generator loses nothing by producing the same fake a thousand times, which is
> exactly why it collapses onto a few modes.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{x}$ | a real sample, $\mathbf{x} \sim p_{\text{data}}$ | `(2,)` on the ring, `(1, 28, 28)` for MNIST |
| $\mathbf{z}$ | noise, $\mathbf{z} \sim p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$ | `(8,)` on the ring, `(64,)` for MNIST |
| $G_{\boldsymbol\theta}(\mathbf{z})$ | the generator: noise to sample | same shape as $\mathbf{x}$ |
| $p_g$ | the distribution of $G(\mathbf{z})$ when $\mathbf{z} \sim p(\mathbf{z})$ | — |
| $D_{\boldsymbol\phi}(\mathbf{x}) = \sigma(a)$ | the discriminator's probability that $\mathbf{x}$ is real, from its logit $a$ | scalar in $(0, 1)$ |
| $V(D, G)$ | the value of the game | scalar |
| $D^*$ | the best discriminator for a fixed $G$ | function |
| $\mathrm{JSD}(p \,\|\, q)$ | Jensen–Shannon divergence | scalar, $0 \le \mathrm{JSD} \le \log 2$ |

**The minimax game** (Goodfellow et al., 2014):

$$\min_G \max_D\ V(D, G) = \mathbb{E}_{\mathbf{x} \sim p_{\text{data}}}\big[\log D(\mathbf{x})\big] + \mathbb{E}_{\mathbf{z} \sim p(\mathbf{z})}\big[\log\big(1 - D(G(\mathbf{z}))\big)\big].$$

For $D$, maximizing $V$ is minimizing binary cross-entropy with label 1 on real samples and 0 on fakes:
$\mathcal{L}_D = -\log D(\mathbf{x}) - \log(1 - D(G(\mathbf{z})))$, averaged over a batch of each. For $G$, only the second
term depends on $\boldsymbol\theta$, so $G$ minimizes $\mathbb{E}_{\mathbf{z}}[\log(1 - D(G(\mathbf{z})))]$.

**The best discriminator.** Fix $G$. Averaging over noise $\mathbf{z}$ and then passing it through $G$ is the same as
averaging over the fakes it produces, so $\mathbb{E}_{\mathbf{z}}[\log(1 - D(G(\mathbf{z})))] = \mathbb{E}_{\mathbf{x} \sim p_g}[\log(1 -
D(\mathbf{x}))]$. Now both expectations are over $\mathbf{x}$ and can be written as one integral:

$$V = \int \Big[p_{\text{data}}(\mathbf{x})\log D(\mathbf{x}) + p_g(\mathbf{x})\log\big(1 - D(\mathbf{x})\big)\Big]\,d\mathbf{x}.$$

$D$ can choose its output at each $\mathbf{x}$ separately, so maximize the bracket pointwise. With $a = p_{\text{data}}(\mathbf{x})$,
$b = p_g(\mathbf{x})$ and $y = D(\mathbf{x})$, maximize $a\log y + b\log(1 - y)$: set the derivative $a/y - b/(1 - y)$ to zero,
which gives $a(1 - y) = by$, so

$$D^*(\mathbf{x}) = \frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}.$$

Where only real data lives, $D^* = 1$; where only fakes live, 0; where the two densities are equal, 0.5.

**What the generator is then minimizing.** Put $D^*$ back into $V$, and write $m = \frac12(p_{\text{data}} + p_g)$ for the
average of the two densities, so $p_{\text{data}} + p_g = 2m$:

$$V(D^*, G) = \mathbb{E}_{p_{\text{data}}}\!\left[\log\frac{p_{\text{data}}}{2m}\right] + \mathbb{E}_{p_g}\!\left[\log\frac{p_g}{2m}\right] = D_{\mathrm{KL}}(p_{\text{data}} \,\|\, m) + D_{\mathrm{KL}}(p_g \,\|\, m) - 2\log 2 = -\log 4 + 2\,\mathrm{JSD}(p_{\text{data}} \,\|\, p_g).$$

(Each $\log\frac{p}{2m} = \log\frac{p}{m} - \log 2$; the expectation of $\log\frac pm$ under $p$ is a KL; and
$\mathrm{JSD}(p \,\|\, q)$ is defined as $\frac12 D_{\mathrm{KL}}(p \,\|\, m) + \frac12 D_{\mathrm{KL}}(q \,\|\, m)$.) The JSD is 0 exactly when
$p_g = p_{\text{data}}$, so *if* the discriminator were always optimal, the generator would be minimizing a true
divergence and its best move would be to match the data. In practice $D$ is never optimal, the two are trained by
alternating small steps, and the game need not converge at all.

**The non-saturating generator loss.** Look at the generator's gradient through the discriminator's logit $a$
($D = \sigma(a)$, and $\sigma'(a) = \sigma(a)(1 - \sigma(a))$):

$$\frac{\partial}{\partial a}\log\big(1 - \sigma(a)\big) = -\frac{\sigma(a)(1 - \sigma(a))}{1 - \sigma(a)} = -\sigma(a) = -D, \qquad \frac{\partial}{\partial a}\big(-\log\sigma(a)\big) = -\frac{\sigma(a)(1 - \sigma(a))}{\sigma(a)} = -(1 - D).$$

Early in training the fakes are bad and $D(G(\mathbf{z})) \approx 0$. The minimax loss's gradient is then $-D \approx 0$: the
generator gets almost no signal exactly when it needs one most (the loss **saturates**). The **non-saturating** loss,
$\mathcal{L}_G = -\log D(G(\mathbf{z}))$, has the same goal (make $D(G(\mathbf{z}))$ large) and a gradient of size $1 - D
\approx 1$ there. In code it is BCE with label 1 on the fakes. Every practical GAN uses it or a variant.

**Minibatch standard deviation** (from the progressive-GAN paper, Karras et al., 2018) is one cheap fix for mode
collapse. Inside $D$, compute the standard deviation of each feature over the batch, average it to one number, and
append it as an extra feature to every example. A batch of near-identical fakes now has a visibly small value, so $D$
can reject "too little variety" even when each fake looks fine on its own.

**DCGAN** (Radford, Metz, Chintala, 2016) turned GANs into something that trains reliably on images, with a set of
rules the lab follows: a generator made of transposed convolutions (D2.4) from a small spatial map up to the image, a
discriminator made of strided convolutions (no pooling), BatchNorm in both (but not on the discriminator's input or the
generator's output), ReLU in the generator with a tanh output (images scaled to $[-1, 1]$), LeakyReLU (slope 0.2) in
the discriminator, weights initialized from $\mathcal{N}(0, 0.02^2)$, and Adam with learning rate $2 \times 10^{-4}$ and
$\beta_1 = 0.5$ (a shorter momentum memory than the default 0.9, because the target keeps moving).

## Worked example by hand

**One discriminator loss.** $D$ says 0.8 for a real point and 0.3 for a fake: $\mathcal{L}_D = -[\log 0.8 + \log(1 - 0.3)]
= 0.2231 + 0.3567 = 0.5798$.

**The optimal discriminator in a 3-point world.** Real data sits on points 1 and 2 with probability $\frac12$ each:
$p_{\text{data}} = (0.5, 0.5, 0)$. The generator puts its mass on points 1 and 3: $p_g = (0.5, 0, 0.5)$. Then
$D^* = p_{\text{data}}/(p_{\text{data}} + p_g) = (0.5/1,\ 0.5/0.5,\ 0/0.5) = (0.5, 1, 0)$: undecided where both put mass, certain
elsewhere.

The value: $V = 0.5\log 0.5 + 0.5\log 1$ (real data) $+\ 0.5\log(1 - 0.5) + 0.5\log(1 - 0)$ (fakes) $= \log 0.5 = -0.6931$.
Check with the JSD: $m = (0.5, 0.25, 0.25)$; $D_{\mathrm{KL}}(p_{\text{data}} \,\|\, m) = 0.5\log\frac{0.5}{0.5} + 0.5\log\frac{0.5}{0.25} =
0.5\log 2 = 0.3466$, and by symmetry the same for $p_g$, so $\mathrm{JSD} = 0.3466$, and $-\log 4 + 2(0.3466) = -1.3863 +
0.6931 = -0.6931$. It matches.

**The two generator gradients**, as a function of how much the discriminator believes a fake:

| $D(G(\mathbf{z}))$ | minimax, $-D$ | non-saturating, $-(1 - D)$ |
|---|---|---|
| 0.01 | −0.01 | −0.99 |
| 0.10 | −0.10 | −0.90 |
| 0.50 | −0.50 | −0.50 |
| 0.90 | −0.90 | −0.10 |

They agree at 0.5 and are mirror images: the minimax loss pushes hardest on fakes that already fool $D$, the
non-saturating one on fakes that do not.

```text
== worked example by hand ==
D(x) = 0.8 on a real point, D(G(z)) = 0.3 on a fake: discriminator loss -[log 0.8 + log(1 - 0.3)] = 0.5798
p_data = [0.5, 0.5, 0.0], p_g = [0.5, 0.0, 0.5] -> D* = p_data / (p_data + p_g) = [0.5, 1.0, 0.0]
V(D*, G) = E_data[log D*] + E_g[log(1 - D*)] = -0.6931; -log 4 + 2 JSD = -0.6931 (JSD = 0.3466 = ln(2)/2 = 0.3466)
generator gradients with respect to the discriminator's logit a, where D = sigmoid(a):
  D(G(z)) = 0.01: minimax  d/da log(1 - D) = -D = -0.01   non-saturating  d/da -log D = -(1 - D) = -0.99
  D(G(z)) = 0.10: minimax  d/da log(1 - D) = -D = -0.10   non-saturating  d/da -log D = -(1 - D) = -0.90
  D(G(z)) = 0.50: minimax  d/da log(1 - D) = -D = -0.50   non-saturating  d/da -log D = -(1 - D) = -0.50
  D(G(z)) = 0.90: minimax  d/da log(1 - D) = -D = -0.90   non-saturating  d/da -log D = -(1 - D) = -0.10
```

## Key plot

![A 3 by 4 grid of scatter plots of 2-D points at training steps 250, 1000, 2000 and 3000, with 8 grey real clusters on a circle of radius 2 in each panel. Top row, equal learning rates: the generated green points start as a wide cloud and by step 1000 form a ring through all 8 clusters, tightening onto them by step 3000. Middle row, a discriminator learning 5 times faster: the blue points form an arc, then a ring, then shrink to a partial arc that touches only 2 clusters at step 3000, leaving the bottom-left clusters empty. Bottom row, the fast discriminator with a minibatch standard-deviation feature: the orange points form a ring through all 8 clusters by step 1000 and keep most of them](img/g1_3_mode_collapse_ring.png)

The middle row is mode collapse as it happens: the generator's points cover 6 clusters at step 1000 and only 2 by step
3000, while the bottom-left blobs are abandoned. Two details are worth seeing. Even the good runs leave a thin trail
of points *between* clusters: the generator is a continuous function of a connected noise space, so it cannot jump
from one cluster to the next without passing points in between. And collapse is not monotone; it comes and goes,
which is why one snapshot can mislead.

## From scratch in NumPy

GAN training needs automatic differentiation through two networks, so the NumPy part is the losses. Both generator
losses and their gradients with respect to the logit, from the formulas above, checked against PyTorch's autograd:

```python
g_minimax = -sigmoid(logits)          # d/da of log(1 - sigmoid(a))
g_nonsat  = -(1 - sigmoid(logits))    # d/da of -log(sigmoid(a))
```

```text
== generator losses from scratch, checked against autograd ==
gradient of both losses with respect to the logit matches autograd: OK
  logit -6 (D = 0.0025): |minimax grad| 0.0025   |non-saturating grad| 0.9975
  logit -3 (D = 0.0474): |minimax grad| 0.0474   |non-saturating grad| 0.9526
  logit +0 (D = 0.5000): |minimax grad| 0.5000   |non-saturating grad| 0.5000
  logit +3 (D = 0.9526): |minimax grad| 0.9526   |non-saturating grad| 0.0474
  logit +6 (D = 0.9975): |minimax grad| 0.9975   |non-saturating grad| 0.0025
```

A confident discriminator (logit −6 on a fake) gives the minimax generator a gradient of 0.0025, 400 times smaller than
the non-saturating one. The lab also saves both curves to `outputs/g1_3/generator_loss_gradients.png`.

## With PyTorch

**The toy data and the coverage measure.** 8 Gaussian blobs (standard deviation 0.05) on a circle of radius 2. A mode
counts as *covered* if at least 2% of 2,000 generated points lie within 4 standard deviations (0.2) of its centre; the
"share near a mode" is the fraction of generated points that are that close to *any* centre (a precision-like number:
how many samples look real).

```text
== data: a ring of 8 Gaussians ==
8 modes on a circle of radius 2.0, std 0.05; 2,000 real points cover 8 modes, 100.0% within 4 std of a mode
```

**The toy GAN:** a generator MLP ($8 \to 128 \to 128 \to 2$, ReLU) and a discriminator MLP ($2 \to 128 \to 128 \to 1$,
LeakyReLU), Adam with $\beta_1 = 0.5$, batch 512, 3,000 alternating steps, the non-saturating loss. The training step:

```python
x_real, x_fake = real_batch(batch, gen), G(torch.randn(batch, 8))
loss_d = bce_logits(D(x_real), ones) + bce_logits(D(x_fake.detach()), zeros)   # detach: D step only
opt_d.zero_grad(); loss_d.backward(); opt_d.step()
loss_g = bce_logits(D(G(torch.randn(batch, 8))), ones)                         # -log D(G(z))
opt_g.zero_grad(); loss_g.backward(); opt_g.step()
```

The `.detach()` in the discriminator step is essential: without it, `loss_d.backward()` also computes gradients for
the generator's weights (wasted work, and if the optimizers are mixed up, a generator trained to help the
discriminator). Three configurations, each with three seeds:

```text
== a GAN on the ring: mode collapse and a fix ==
equal rates (G 1e-3, D 1e-3)   modes covered (seeds (0, 1, 2)): 7 8 8   share near a mode: 0.92 0.86 0.93
fast D (G 1e-3, D 5e-3)        modes covered (seeds (0, 1, 2)): 2 4 7   share near a mode: 0.82 0.85 0.90
fast D + minibatch std         modes covered (seeds (0, 1, 2)): 6 8 8   share near a mode: 0.86 0.90 0.89
seed 0, equal rates (G 1e-3, D 1e-3): step 250: 0 modes, step 1000: 8 modes, step 2000: 7 modes, step 3000: 7 modes
seed 0, fast D (G 1e-3, D 5e-3): step 250: 4 modes, step 1000: 6 modes, step 2000: 3 modes, step 3000: 2 modes
seed 0, fast D + minibatch std: step 250: 4 modes, step 1000: 8 modes, step 2000: 6 modes, step 3000: 6 modes
```

How to read this honestly:

- **Collapse came from an unbalanced game.** With the discriminator learning 5 times faster than the generator, two of
  three seeds ended on 2 and 4 of the 8 modes. The samples it *does* make are good (82–90% near a mode): collapse is
  a variety failure, not a quality failure, which is exactly why it is easy to miss if you only look at a few samples
  or only measure realism.
- **Two fixes worked here:** balancing the learning rates (7, 8, 8 modes) and giving the fast discriminator a
  minibatch-std feature (6, 8, 8). Both give the generator a reason to spread out: in the first, the discriminator does
  not overreact to every cluster the generator visits; in the second, it can see that a batch lacks variety.
- **Not every advice-list fix helped in this setting.** While building this lab, other common suggestions were tried
  (a lower generator learning rate on its own, a larger batch on its own) and did not reliably prevent collapse across
  seeds; those runs are not part of the lab. GAN behaviour depends on the whole configuration; treat any fix as a
  hypothesis to test on your problem, over several seeds.
- **One seed is not a result.** Seed 2 of the fast-discriminator run covered 7 modes; seed 0 covered 2. With GANs,
  report several seeds, and look at the samples over time, not one snapshot.

**The DCGAN on MNIST.** 10,000 training images scaled to $[-1, 1]$; the generator maps 64 noise numbers through a
linear layer to a `(128, 7, 7)` map, then two transposed convolutions (4×4, stride 2, padding 1: $7 \to 14 \to 28$) to
one channel with tanh. The discriminator mirrors it with strided convolutions. Five epochs (390 steps), and a judge (a
logistic-regression classifier trained on real digits) that reports how confident it is and which digit it thinks each
of 2,000 samples is:

```text
== data: MNIST for the DCGAN ==
source: torchvision.datasets.MNIST -> data/mnist; images (10000, 1, 28, 28), range [-1, 1], class counts [995, 1107, 946, 1012, 966, 936, 988, 1030, 994, 1026]
judge: logistic regression on pixels, test accuracy 0.8785
real test digits: confidence mean 0.905; predicted classes [182, 239, 206, 206, 212, 190, 181, 198, 181, 205] (largest share 11.9%)

== a DCGAN on MNIST ==
parameters: generator 546,177, discriminator 138,689
epoch 1: loss D 0.247, loss G 3.064, mean D(x) 0.933, mean D(G(z)) 0.134 | samples: confidence mean 0.728; predicted classes [0, 0, 226, 1546, 0, 94, 0, 14, 120, 0] (largest share 77.3%)
epoch 2: loss D 0.367, loss G 3.432, mean D(x) 0.900, mean D(G(z)) 0.101 | samples: confidence mean 0.795; predicted classes [48, 2, 536, 429, 9, 374, 93, 227, 192, 90] (largest share 26.8%)
epoch 3: loss D 0.415, loss G 2.616, mean D(x) 0.851, mean D(G(z)) 0.144 | samples: confidence mean 0.768; predicted classes [171, 48, 292, 389, 91, 283, 186, 198, 247, 95] (largest share 19.4%)
epoch 4: loss D 0.486, loss G 2.272, mean D(x) 0.818, mean D(G(z)) 0.179 | samples: confidence mean 0.779; predicted classes [144, 57, 222, 413, 105, 267, 189, 185, 293, 125] (largest share 20.6%)
epoch 5: loss D 0.557, loss G 2.012, mean D(x) 0.783, mean D(G(z)) 0.206 | samples: confidence mean 0.781; predicted classes [123, 62, 294, 388, 94, 273, 214, 180, 206, 166] (largest share 19.4%)
```

- **The losses do not measure quality.** The discriminator's loss *rises* every epoch (0.25 → 0.56) and the generator's
  falls: that means the generator is catching up ($D(x)$ falls from 0.93, $D(G(z))$ rises to 0.21), not that anything is
  getting worse. A GAN at equilibrium would sit at $D = 0.5$ for both. You cannot early-stop a GAN on its loss.
- **Epoch 1 is a trap for the judge, not mode collapse.** The judge calls 77% of the epoch-1 samples a "3", but those
  samples are grey noise (see `outputs/g1_3/dcgan_epochs.png`): a classifier must name *some* class, and on noise this
  one prefers 3. Check what a metric does on garbage before reading it as a finding.
- **By epoch 5 the class mix is broad but uneven**: every digit appears, 3s are over-represented (19%, against 10% in
  the data) and 1s under-represented (3%). Partial mode imbalance, not collapse, and the samples are rough strokes at
  this budget; the `GPU_SCALE` run (60,000 images, 25 epochs) gives clean digits.

## In practice

- **When to use it:** when you need sharp samples from one fast forward pass (real-time image-to-image translation,
  super-resolution, some audio vocoders), or as an extra adversarial loss on top of a reconstruction loss to remove blur
  from a decoder (the VAE inside latent diffusion is trained this way, G2.4). For new general-purpose image
  generation, start from diffusion (G1.4); GANs are harder to train and to evaluate. VERIFY (as of 2026-12) which
  fast few-step image generators currently use adversarial training; this changes quickly.
- **Failure modes:**
  - *Mode collapse.* Samples look good but lack variety. Notice it with a class histogram of samples (a trustworthy
    classifier), per-mode coverage, or a Fréchet distance (P10), and always over several seeds and checkpoints.
  - *Discriminator wins outright.* $D(x) \to 1$, $D(G(z)) \to 0$, generator gradients vanish (worse with the minimax
    loss). Use the non-saturating loss, slow the discriminator or regularize it.
  - *Oscillation and divergence.* Losses swing, samples change wildly between checkpoints. Lower both learning rates,
    use $\beta_1 = 0.5$, keep checkpoints and pick by sample quality, not loss.
  - *BatchNorm leaking between real and fake batches.* Normalizing a mixed or separate batch changes what $D$ sees;
    keep real and fake batches separate through $D$ (as the lab does) and be consistent.
  - *Trusting the loss curve.* GAN losses are not a quality measure; use samples and a validated metric.
- **Defaults that work:** non-saturating loss; DCGAN architecture rules; Adam $2 \times 10^{-4}$, $\beta_1 = 0.5$; equal
  learning rates to start; minibatch-std in the discriminator; several seeds; sample grids from a fixed noise batch
  every epoch. For more stability, the literature's standard additions are spectral normalization in the
  discriminator, a Wasserstein loss with gradient penalty (WGAN-GP), and an exponential moving average of the
  generator's weights.

## Exercises

Save your work to `my-work/G/g1_3_gans.md` (or `.py`) and ask for a review.

1. **By hand:** (a) $D$ outputs 0.9 on a real image and 0.6 on a fake. Compute $\mathcal{L}_D$, the minimax generator loss
   $\log(1 - D(G(\mathbf{z})))$, the non-saturating loss $-\log D(G(\mathbf{z}))$, and the gradient of each generator loss
   with respect to the discriminator's logit. (b) On 4 points, $p_{\text{data}} = (0.25, 0.25, 0.25, 0.25)$ and $p_g = (0.5,
   0.5, 0, 0)$ (a generator covering half the modes). Compute $D^*$ at each point, $V(D^*, G)$, and the JSD. (c) What
   are $D^*$ and $V(D^*, G)$ when $p_g = p_{\text{data}}$? (d) The DCGAN generator in the lab maps $\mathbf{z}$ `(B, 64)`
   to `(B, 6272)` with a linear layer without bias. How many parameters is that, and what share of the generator's
   546,177 parameters?
2. **Code:** Starting from the lab's toy GAN with **equal learning rates**, train it with the **minimax** generator loss
   (minimize $\log(1 - D(G(\mathbf{z})))$) instead of the non-saturating one, for 3 seeds. Record the mode coverage and
   the mean $D(G(\mathbf{z}))$ every 250 steps, and plot both against steps for both losses. Does the minimax generator get
   stuck? Use your measured $D(G(\mathbf{z}))$ and the gradient formula to explain why or why not. Then make the
   discriminator stronger (hidden width 512) and repeat. Finally, without running it, predict what would happen to
   each loss if the discriminator were trained alone for 500 steps before the generator starts, and why.
3. **Think:** A team trains a GAN to generate synthetic images of rare manufacturing defects to augment a classifier's
   training set. Their dashboard shows the discriminator and generator losses settling and "FID improving". How could
   mode collapse still hurt the downstream classifier, how would you detect it, and how would you decide whether the
   synthetic images help at all? Name the experiment and the metric you would trust.

## Takeaways

1. A GAN trains a generator and a discriminator against each other; the discriminator is a binary classifier (BCE), and
   with an optimal discriminator the generator would minimize $2\,\mathrm{JSD}(p_{\text{data}} \,\|\, p_g) - \log 4$, so
   matching the data is its best move.
2. The optimal discriminator is $D^* = p_{\text{data}}/(p_{\text{data}} + p_g)$; at equilibrium $D = 0.5$ everywhere.
3. The minimax generator loss saturates when fakes are easy to spot (gradient $-D \approx 0$); the non-saturating loss
   $-\log D(G(\mathbf{z}))$ has gradient $-(1 - D)$ there and is what everyone uses.
4. Mode collapse is a variety failure with good-looking samples; in the lab a 5×-faster discriminator collapsed the
   generator to 2 and 4 of 8 modes in two of three seeds, and balanced rates or a minibatch-std feature fixed it. Always
   check several seeds and checkpoints.
5. GAN losses do not measure quality, and a classifier judge can label noise confidently; DCGAN's architecture rules
   (strided and transposed convolutions, BatchNorm, LeakyReLU, Adam with $\beta_1 = 0.5$) make image GANs trainable, but
   diffusion has replaced them as the default image generator, while the adversarial loss survives inside other models.

**What builds on this:** [G1.4](g1_4_diffusion_ddpm.md) (diffusion: stable training, slower sampling);
[G2.4](g2_4_latent_diffusion_guidance.md) (an adversarial loss trains latent diffusion's autoencoder); P10 (measuring
sample quality and variety with a Fréchet distance).

**References:** I. Goodfellow et al., "Generative Adversarial Nets", NeurIPS 2014, arXiv:1406.2661 (VERIFY link).
A. Radford, L. Metz, S. Chintala, "Unsupervised Representation Learning with Deep Convolutional Generative Adversarial
Networks", ICLR 2016, arXiv:1511.06434 (VERIFY link). T. Salimans et al., "Improved Techniques for Training GANs",
NeurIPS 2016 (minibatch discrimination), arXiv:1606.03498 (VERIFY link). T. Karras, T. Aila, S. Laine, J. Lehtinen,
"Progressive Growing of GANs for Improved Quality, Stability, and Variation", ICLR 2018 (minibatch standard deviation),
arXiv:1710.10196 (VERIFY link). L. Metz, B. Poole, D. Pfau, J. Sohl-Dickstein, "Unrolled Generative Adversarial
Networks", ICLR 2017 (the ring-of-Gaussians experiment), arXiv:1611.02163 (VERIFY link). I. Gulrajani et al.,
"Improved Training of Wasserstein GANs", NeurIPS 2017, arXiv:1704.00028 (VERIFY link). T. Miyato et al., "Spectral
Normalization for Generative Adversarial Networks", ICLR 2018, arXiv:1802.05957 (VERIFY link).
