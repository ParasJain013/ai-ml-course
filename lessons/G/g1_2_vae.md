# G1.2 Variational autoencoders: the ELBO and the reparameterization trick

**Core** · Part G, week G1 (course week 30) · ~3 h · Lab: [`labs/G/g1_2_vae.py`](../../labs/G/g1_2_vae.py)

## Why it matters

G1.1 ended with a problem: an autoencoder's code space has holes, so decoding a random code gives a blob. The
**variational autoencoder** (VAE) fixes that by making the code a probability distribution and pulling all those
distributions towards one simple shape, $\mathcal{N}(\mathbf{0}, \mathbf{I})$, that you can sample from. It is the first
model in the course that generates new images, and its ideas travel far: the **ELBO** it maximizes also trains diffusion
models (G1.4); its encoder is the image compressor inside latent diffusion (G2.4); and the **reparameterization trick**,
the way it backpropagates through random sampling, is the low-variance alternative to the score-function gradient you
will meet as REINFORCE in H2.1. Interviewers ask for the ELBO, its two terms and the trick, often on a whiteboard.

## Prerequisite check

- Can you write the KL divergence $D_{\mathrm{KL}}(q \,\|\, p)$ and say why it is never negative? If not, revisit
  [A6.4](../A/a6_4_entropy_cross_entropy_kl.md).
- Can you estimate an expectation by averaging samples, and say how its error shrinks with the number of samples? If
  not, revisit [A5.4](../A/a5_4_lln_clt_monte_carlo.md).
- Can you explain why binary cross-entropy is the negative log-likelihood of a Bernoulli model? If not, revisit
  [A5.5](../A/a5_5_mle_map.md).
- Can you write the density of $\mathcal{N}(\mu, \sigma^2)$ and its log? If not, revisit
  [A5.2](../A/a5_2_common_distributions.md).
- Can you say why a plain autoencoder cannot generate? If not, revisit [G1.1](g1_1_autoencoders.md).
  (Helpful, not required: the lower bound in EM, [B5.3](../B/b5_3_gmm_em.md).)

## Intuition

**Encode to a cloud, not a point.** A plain autoencoder maps an image to one point in code space. A VAE's encoder maps
it to a small Gaussian cloud: a centre $\boldsymbol\mu$ and a spread $\boldsymbol\sigma$ per code dimension. During
training, the decoder gets a *random point from the cloud*, not the centre. So it has to produce a sensible image for
every point near $\boldsymbol\mu$, not just for $\boldsymbol\mu$ itself.

**Pull every cloud towards the same place.** A second term in the loss, a KL divergence, penalizes each cloud for being
different from the standard Gaussian $\mathcal{N}(\mathbf{0}, \mathbf{I})$: centres far from the origin cost, and so do
spreads much smaller than 1. Left alone, the encoder would shrink every cloud to a point and spread the points out
(that is a plain autoencoder again). The KL term stops both. The clouds of all training images end up overlapping and
together covering the region around the origin, so there are no gaps.

**Then sampling works.** To make a new image, draw $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ and decode it. That
point is inside the region the training clouds covered, so the decoder knows what to do with it. The key plot shows a
2-D version: every point on a grid decodes to something digit-like.

**The trade-off.** The two terms pull in opposite directions. Reconstruction wants clouds small and far apart (so codes
are precise); the KL wants them wide and centred (so the space is filled). The balance gives a VAE its character:
smooth, sampleable, and blurrier than a plain autoencoder. A weight $\beta$ on the KL term moves the balance.

**Why it needs a trick.** "Feed the decoder a random point from the cloud" is a sampling step in the middle of the
network, and backpropagation cannot differentiate through "draw a random number". The fix is to draw the randomness
*outside* the network: draw $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, then compute $\mathbf{z} =
\boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\epsilon$. Now $\mathbf{z}$ is an ordinary differentiable function of
$\boldsymbol\mu$ and $\boldsymbol\sigma$, with $\boldsymbol\epsilon$ as an input that needs no gradient.

> **Bridge:** the reparameterization trick is dependency injection for randomness. Instead of the function calling
> `Math.random()` inside (untestable, and here un-differentiable), the random value is injected as an argument, and the
> function becomes deterministic given its inputs. **Where it breaks:** injection works for any dependency in code; the
> trick only works for distributions you can write as "a fixed noise source pushed through a differentiable function"
> (Gaussians, and many continuous ones). For discrete choices (pick a token, pick an action) there is no such function,
> and you are back to the high-variance score-function estimator, which is exactly the situation of REINFORCE (H2.1).

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{x}$ | one image, pixels in $[0, 1]$ | `(d,)`, $d = 784$ |
| $\mathbf{z}$ | latent code | `(k,)` |
| $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I}_k)$ | the **prior**: how codes are drawn when generating | density over `(k,)` |
| $p_{\boldsymbol\theta}(\mathbf{x} \mid \mathbf{z})$ | the decoder, a distribution over images given a code | density over `(d,)` |
| $q_{\boldsymbol\phi}(\mathbf{z} \mid \mathbf{x})$ | the encoder, an approximate posterior: which codes could have made $\mathbf{x}$ | density over `(k,)` |
| $\boldsymbol\mu$, $\log\boldsymbol\sigma^2$ | the encoder's outputs for one image | `(k,)` each |
| $\boldsymbol\epsilon$ | standard Gaussian noise | `(k,)` |
| $p_{\boldsymbol\theta}(\mathbf{x})$ | the **evidence**: probability the model assigns to an image | scalar |
| $\boldsymbol\theta$, $\boldsymbol\phi$ | decoder and encoder weights | — |
| $\beta$ | weight on the KL term ($\beta = 1$ is the true ELBO) | scalar |
| $f$ | any function whose expected value we differentiate | scalar-valued |

**The generative story.** A VAE says each image was made in two steps: draw a code $\mathbf{z} \sim p(\mathbf{z})$, then
draw the image from the decoder's distribution $p_{\boldsymbol\theta}(\mathbf{x} \mid \mathbf{z})$. For MNIST the decoder
outputs 784 logits, and each pixel is a Bernoulli variable with probability $\hat{x}_j = \sigma(\text{logit}_j)$:

$$\log p_{\boldsymbol\theta}(\mathbf{x} \mid \mathbf{z}) = \sum_{j=1}^{d}\big[x_j\log\hat{x}_j + (1 - x_j)\log(1 - \hat{x}_j)\big] = -\text{BCE}(\hat{\mathbf{x}}, \mathbf{x}),$$

binary cross-entropy summed over pixels (A5.5). Training should make real images probable, i.e. maximize
$\log p_{\boldsymbol\theta}(\mathbf{x})$, the log of

$$p_{\boldsymbol\theta}(\mathbf{x}) = \int p_{\boldsymbol\theta}(\mathbf{x} \mid \mathbf{z})\,p(\mathbf{z})\,d\mathbf{z}.$$

That integral runs over every possible code, and for a neural decoder it has no formula. Sampling $\mathbf{z}$ from the
prior to estimate it is hopeless too: almost every random code explains a given image terribly, so the average is
dominated by rare lucky draws.

**The ELBO.** Bring in the encoder $q_{\boldsymbol\phi}(\mathbf{z} \mid \mathbf{x})$, which proposes codes that are likely
to explain this particular $\mathbf{x}$. Multiply and divide by it inside the integral (nothing changes), and read the
integral as an expectation over $q$:

$$\log p_{\boldsymbol\theta}(\mathbf{x}) = \log \int q_{\boldsymbol\phi}(\mathbf{z} \mid \mathbf{x})\,\frac{p_{\boldsymbol\theta}(\mathbf{x} \mid \mathbf{z})\,p(\mathbf{z})}{q_{\boldsymbol\phi}(\mathbf{z} \mid \mathbf{x})}\,d\mathbf{z} = \log \mathbb{E}_{q}\!\left[\frac{p_{\boldsymbol\theta}(\mathbf{x} \mid \mathbf{z})\,p(\mathbf{z})}{q_{\boldsymbol\phi}(\mathbf{z} \mid \mathbf{x})}\right].$$

**Jensen's inequality** says the log of an average is at least the average of the log (log is concave: a chord lies
below the curve; B5.3 used the same step). So

$$\log p_{\boldsymbol\theta}(\mathbf{x}) \ \ge\ \mathbb{E}_q\!\left[\log p_{\boldsymbol\theta}(\mathbf{x} \mid \mathbf{z}) + \log p(\mathbf{z}) - \log q_{\boldsymbol\phi}(\mathbf{z} \mid \mathbf{x})\right] = \underbrace{\mathbb{E}_q\big[\log p_{\boldsymbol\theta}(\mathbf{x} \mid \mathbf{z})\big]}_{\text{reconstruction}} \;-\; \underbrace{D_{\mathrm{KL}}\big(q_{\boldsymbol\phi}(\mathbf{z} \mid \mathbf{x}) \,\|\, p(\mathbf{z})\big)}_{\text{regularizer}}.$$

The middle step split the log of a product into a sum; the last two terms together are $-\mathbb{E}_q[\log q - \log p]$,
which is the definition of minus a KL divergence (A6.4). The right-hand side is the **evidence lower bound**, the ELBO.
The VAE maximizes it over $\boldsymbol\theta$ and $\boldsymbol\phi$ together; in code, it minimizes $-\text{ELBO}$:

- **Reconstruction term**, $\mathbb{E}_q[\log p_{\boldsymbol\theta}(\mathbf{x} \mid \mathbf{z})]$: sample codes from the
  encoder's cloud; the decoder should make the image probable from each of them. With one sample per image this is minus
  the summed BCE.
- **KL term**: keep each image's cloud close to the prior. It is what fills the holes.

**How loose is the bound?** The gap has an exact form. Start from the KL between the encoder and the *true* posterior
$p_{\boldsymbol\theta}(\mathbf{z} \mid \mathbf{x})$, and use Bayes' rule $p_{\boldsymbol\theta}(\mathbf{z} \mid \mathbf{x}) =
p_{\boldsymbol\theta}(\mathbf{x} \mid \mathbf{z})p(\mathbf{z})/p_{\boldsymbol\theta}(\mathbf{x})$:

$$D_{\mathrm{KL}}\big(q \,\|\, p_{\boldsymbol\theta}(\mathbf{z} \mid \mathbf{x})\big) = \mathbb{E}_q\big[\log q - \log p_{\boldsymbol\theta}(\mathbf{x} \mid \mathbf{z}) - \log p(\mathbf{z}) + \log p_{\boldsymbol\theta}(\mathbf{x})\big] = -\text{ELBO} + \log p_{\boldsymbol\theta}(\mathbf{x}),$$

because $\log p_{\boldsymbol\theta}(\mathbf{x})$ does not depend on $\mathbf{z}$ and comes out of the expectation. Rearranged:
$\log p_{\boldsymbol\theta}(\mathbf{x}) = \text{ELBO} + D_{\mathrm{KL}}(q \,\|\, p_{\boldsymbol\theta}(\mathbf{z} \mid \mathbf{x}))$.
The gap is how wrong the encoder is about which codes made $\mathbf{x}$. In EM (B5.3) the E-step computes the true
posterior exactly, so the gap is zero after every E-step. A VAE cannot (the posterior of a neural decoder has no
formula), so it trains one network $q_{\boldsymbol\phi}$ that guesses the posterior for any image in one forward pass
(**amortized inference**) and accepts a gap that never quite closes.

**The KL in closed form.** The encoder outputs a diagonal Gaussian, $q = \mathcal{N}(\boldsymbol\mu,
\operatorname{diag}(\boldsymbol\sigma^2))$, and the prior is $\mathcal{N}(\mathbf{0}, \mathbf{I})$. Both factor over
dimensions, so the log-ratio is a sum over dimensions and so is the KL. For one dimension:

$$\log q(z) = -\tfrac12\log(2\pi\sigma^2) - \frac{(z - \mu)^2}{2\sigma^2}, \qquad \log p(z) = -\tfrac12\log(2\pi) - \frac{z^2}{2}.$$

Subtract (the $\log 2\pi$ cancels) and take the expectation over $z \sim q$, using $\mathbb{E}[(z - \mu)^2] = \sigma^2$
and $\mathbb{E}[z^2] = \mu^2 + \sigma^2$:

$$D_{\mathrm{KL}} = -\tfrac12\log\sigma^2 - \frac{\sigma^2}{2\sigma^2} + \frac{\mu^2 + \sigma^2}{2} = \tfrac12\big(\mu^2 + \sigma^2 - \log\sigma^2 - 1\big), \qquad D_{\mathrm{KL}}^{\text{total}} = \tfrac12\sum_{j=1}^{k}\big(\mu_j^2 + \sigma_j^2 - \log\sigma_j^2 - 1\big).$$

It is 0 only at $\mu = 0$, $\sigma = 1$. $\mu^2$ charges for being off-centre; $\sigma^2 - \log\sigma^2 - 1$ charges for any
spread other than 1, and goes to infinity as $\sigma \to 0$, which is what forbids collapsing a cloud to a point. The
encoder outputs $\log\sigma^2$ rather than $\sigma$, so any real number is valid and $\sigma = \exp(\frac12\log\sigma^2)$
is always positive.

**The reparameterization trick.** We need the gradient of an expectation whose distribution depends on the parameters,
$\nabla_\mu \mathbb{E}_{z \sim \mathcal{N}(\mu, \sigma^2)}[f(z)]$. Writing $z = \mu + \sigma\epsilon$ with $\epsilon \sim
\mathcal{N}(0, 1)$ makes the distribution of $\epsilon$ fixed, so the gradient moves inside:

$$\nabla_\mu\,\mathbb{E}_{\epsilon}\big[f(\mu + \sigma\epsilon)\big] = \mathbb{E}_{\epsilon}\big[f'(\mu + \sigma\epsilon)\cdot 1\big] \approx \frac1S\sum_{s=1}^{S} f'(\mu + \sigma\epsilon_s).$$

This is the **pathwise** (reparameterization) estimator: it uses the slope of $f$. The alternative, which works even
when $f$ has no slope (discrete $z$, a reward from the outside world), is the **score-function estimator**. Write the
expectation as an integral, differentiate the density instead, and use $\nabla q = q\,\nabla\log q$:

$$\nabla_\mu\int f(z)\,q(z)\,dz = \int f(z)\,q(z)\,\nabla_\mu\log q(z)\,dz = \mathbb{E}_q\!\left[f(z)\,\frac{z - \mu}{\sigma^2}\right].$$

Both are unbiased (right on average). They differ in variance. For $f(z) = z^2$ with $\mu = \sigma = 1$ (true gradient
$2\mu = 2$), the pathwise term $2z$ has variance $4\sigma^2 = 4$. The score-function term is $z^2(z - 1)$; writing $z = 1 +
\epsilon$, its square is $(1 + \epsilon)^4\epsilon^2 = \epsilon^2 + 4\epsilon^3 + 6\epsilon^4 + 4\epsilon^5 + \epsilon^6$, whose
expectation is $1 + 0 + 6 \cdot 3 + 0 + 15 = 34$ (odd powers average 0; $\mathbb{E}[\epsilon^4] = 3$, $\mathbb{E}[\epsilon^6] =
15$), so its variance is $34 - 2^2 = 30$, 7.5 times more. The score-function estimator only knows *whether* a sample was
good, not *which way* to move; the pathwise one reads the direction off $f'$.

**The loss in code**, per image, with one sample of $\boldsymbol\epsilon$, and the β-weighted version:

$$\mathcal{L}_\beta(\mathbf{x}) = \underbrace{\text{BCE}\big(\text{dec}(\boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\epsilon),\ \mathbf{x}\big)}_{\approx\,-\mathbb{E}_q[\log p(\mathbf{x} \mid \mathbf{z})]} \;+\; \beta\cdot\tfrac12\sum_j\big(\mu_j^2 + \sigma_j^2 - \log\sigma_j^2 - 1\big),$$

averaged over a batch. With $\beta = 1$ it is $-\text{ELBO}$, measured in nats per image. $\beta > 1$ (a **β-VAE**) pushes
codes harder towards the prior: smoother, more independent code dimensions, blurrier images. $\beta < 1$ does the
opposite and slides back towards a plain autoencoder.

**Posterior collapse.** If the decoder can model $\mathbf{x}$ well *without* looking at $\mathbf{z}$, the cheapest
solution is $q_{\boldsymbol\phi}(\mathbf{z} \mid \mathbf{x}) = p(\mathbf{z})$ for every image: the KL term becomes exactly 0
and the code carries no information. Powerful decoders (autoregressive ones that see the previous pixels or tokens) do
this, and so does any decoder given a shortcut to the input. A useful diagnostic is the number of **active units**: code
dimension $j$ is active if its mean $\mu_j$ varies across images, $\operatorname{Var}_{\mathbf{x}}[\mu_j(\mathbf{x})] > 0.01$
(a dimension that ignores the input is pinned at 0).

## Worked example by hand

**The KL for one image**, $k = 2$: the encoder outputs $\boldsymbol\mu = (0.5, -1)$ and $\boldsymbol\sigma = (1, 0.5)$, so
$\log\boldsymbol\sigma^2 = (\log 1, \log 0.25) = (0, -1.3863)$.

- Dimension 1: $\frac12(0.25 + 1 - 0 - 1) = 0.125$. Only the off-centre mean costs.
- Dimension 2: $\frac12(1 + 0.25 + 1.3863 - 1) = \frac12(1.6363) = 0.8181$. The off-centre mean costs $\frac12 \cdot 1$, and
  the too-narrow spread costs $\frac12(0.25 + 1.3863 - 1) = 0.3181$.
- Total: $0.9431$ nats.

**One reparameterized sample:** with $\boldsymbol\epsilon = (0.2, -1)$, $\mathbf{z} = \boldsymbol\mu + \boldsymbol\sigma \odot
\boldsymbol\epsilon = (0.5 + 0.2,\ -1 - 0.5) = (0.7, -1.5)$.

**A one-sample ELBO** for a 3-pixel image $\mathbf{x} = (1, 0, 1)$, if the decoder turns this $\mathbf{z}$ into pixel
probabilities $\hat{\mathbf{x}} = (0.9, 0.2, 0.6)$: $\log p(\mathbf{x} \mid \mathbf{z}) = \log 0.9 + \log(1 - 0.2) + \log 0.6 =
-0.1054 - 0.2231 - 0.5108 = -0.8393$. ELBO $= -0.8393 - 0.9431 = -1.7825$ nats (from the unrounded terms). The loss
the optimizer sees is $1.7825$.

```text
== worked example by hand ==
mu = [0.5, -1.0], sigma = [1.0, 0.5], log sigma^2 = [0.0, -1.3863]
KL per dimension = [0.125, 0.8181], total 0.9431
reparameterized sample: eps = [0.2, -1.0] -> z = mu + sigma * eps = [0.7, -1.5]
3-pixel Bernoulli decoder: x = [1.0, 0.0, 1.0], p = [0.9, 0.2, 0.6]: log p(x | z) = -0.8393
one-sample ELBO = log p(x | z) - KL = -0.8393 - 0.9431 = -1.7825 nats
```

## Key plot

![Left: a scatter of 2,000 MNIST test images' latent means from a VAE with a 2-dimensional code, coloured and marked by digit, with digit labels at each class's median; the classes sit side by side in a region around the origin, with 1s in a band at the bottom, 0 at the top centre, 7, 9 and 4 to the upper right. Right: a 15 by 15 grid of images decoded from evenly spaced latent points between the 5% and 95% Gaussian quantiles; every cell is a digit-like image, morphing smoothly from 1s at the bottom through 3s and 8s to 0s, 9s and 7s at the top](img/g1_2_latent_space_grid.png)

Left: where the encoder puts the test digits. Right: what the decoder makes of *every* point on a grid over the same
region, including points no training image was mapped to. Each grid cell is a digit-like image and neighbours change
gradually: the holes of G1.1 are gone, which is what makes sampling possible.

## From scratch in NumPy

**The closed-form KL against Monte Carlo** (A5.4): average $\log q(\mathbf{z}) - \log p(\mathbf{z})$ over 100,000 samples
from $q$ and compare with the formula. Then check the formula against `torch.distributions`.

```python
def kl_diag_gaussian(mu, log_var):
    return 0.5 * np.sum(mu**2 + np.exp(log_var) - log_var - 1.0, axis=-1)
z_mc = mu + sd * rng.normal(size=(N_MC, 3))      # samples from q
terms = log_q(z_mc) - log_p(z_mc)                 # (N_MC,): one-sample KL estimates
```

```text
== closed-form KL versus Monte Carlo ==
q = N(mu = [1.0, -0.5, 0.0], sigma = [0.5, 2.0, 1.0]) vs p = N(0, I)
closed form 1.7500; Monte Carlo with 100,000 samples 1.7431 +- 0.0152 (95%)
one-sample estimates are noisy: std of a single log q - log p term 2.4513, and 12.7% of them are negative although KL >= 0
torch.distributions.kl_divergence 1.7500: matches the closed form: OK
```

The Monte Carlo estimate's interval contains 1.75. The second line matters for training: a single-sample estimate of
the KL is very noisy and is often negative. That is why VAEs use the closed form for the KL and keep sampling only for
the reconstruction term, where there is no closed form.

**The gradient-variance experiment.** Estimate $\frac{d}{d\mu}\mathbb{E}[z^2]$ at $\mu = \sigma = 1$ (true value 2) with
both estimators, 1,000 times each, with 1, 10 and 100 samples per estimate:

```python
grad_reparam = np.mean(2 * (MU + SIGMA * eps))                       # f'(z) = 2z
grad_score   = np.mean(z**2 * (z - MU) / SIGMA**2)                   # f(z) * d log q / d mu
```

```text
== reparameterization versus score-function gradients ==
true gradient d/dmu E[z^2] = 2 mu = 2.0; each estimate repeated 1000 times
samples per estimate   1: reparameterization mean 1.972 var   4.322 | score function mean 2.149 var  33.448 | ratio 7.7x
samples per estimate  10: reparameterization mean 2.020 var   0.394 | score function mean 2.114 var   3.041 | ratio 7.7x
samples per estimate 100: reparameterization mean 1.999 var   0.039 | score function mean 2.032 var   0.327 | ratio 8.4x
per-sample variance in theory: reparameterization 4 sigma^2 = 4; score function E[z^4 (z - mu)^2] - 4 = 34 - 4 = 30 (for mu = sigma = 1)
autograd through z = mu + sigma * eps: 1.7579 = mean of 2 z by hand: OK
Normal.has_rsample = True: rsample() keeps the graph, sample() does not (sample().requires_grad = False)
```

Both means are near 2 (both unbiased); the variances match the theory (4 and 30 per sample, divided by the number of
samples) up to sampling noise, a ratio near 7.5. To get the same precision, the score-function estimator needs about 8
times as many samples here, and in a VAE with thousands of parameters and a decoder as $f$, the gap is far larger. The
last two lines are the PyTorch view: autograd through $\mu + \sigma\epsilon$ is exactly the pathwise estimator, and
`Normal.rsample()` ("reparameterized sample") does it for you, while `.sample()` cuts the graph.

## With PyTorch

**The data.** 20,000 MNIST training images and 2,000 test images. Pixels are greyscale in $[0, 1]$, and the Bernoulli
loss treats each as the probability of "ink". Most pixels are exactly 0, few are exactly 1:

```text
== data: MNIST ==
source: torchvision.datasets.MNIST -> data/mnist
train (20000, 784), test (2000, 784); share of pixels exactly 0: 0.809, exactly 1: 0.007
```

Binary cross-entropy with non-binary targets is standard practice but not a true log-likelihood of greyscale pixels,
so read the "nats" below as a training objective for comparing models on the same data, not as an exact probability.

**The model:** an MLP encoder $784 \to 400 \to (\boldsymbol\mu, \log\boldsymbol\sigma^2)$, the reparameterized sample, and an
MLP decoder $k \to 400 \to 784$ logits. The whole training step:

```python
mu, log_var = model.encode(xb)                                   # (B, k) each
z = mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)         # the reparameterization trick
logits = model.dec(z)                                            # (B, 784)
rec = F.binary_cross_entropy_with_logits(logits, xb, reduction="none").sum(dim=1)   # (B,): -log p(x|z)
kl = 0.5 * (mu**2 + log_var.exp() - log_var - 1).sum(dim=1)      # (B,)
loss = (rec + beta * kl).mean()
```

`reduction="none"` then `.sum(dim=1)` matters: the default `"mean"` averages over the 784 pixels, which silently divides
the reconstruction term by 784 and makes the KL term 784 times more important (a hidden $\beta = 784$).

```text
== a VAE on MNIST ==
k = 2:  epoch 1: rec 208.7 KL 6.6; epoch 2: rec 176.8 KL 5.5; epoch 12: rec 156.1 KL 5.3
        test: rec 156.98 + KL 5.24 = -ELBO 162.22 nats per image
k = 16: epoch 1: rec 199.8 KL 10.6; epoch 2: rec 132.5 KL 16.0; epoch 12: rec 88.8 KL 22.8
        test: rec 87.58 + KL 23.22 = -ELBO 110.80 nats per image, active units 16 of 16
parameters (k = 16): 648,016
```

With 2 code dimensions the decoder has to describe a digit with 2 numbers: reconstruction is poor (157 nats) and the
KL is small (5.2). With 16 dimensions the reconstruction term falls to 88 and the model chooses to *spend* more KL
(23 nats): extra information in the code is worth its cost. The total, $-$ELBO, is the fair comparison: 110.8 against
162.2 nats per image, so the 16-dimensional model gives the test digits a far higher probability bound.

**The library checks.** The KL in the loss equals `torch.distributions.kl_divergence` on a batch of real encoder outputs,
and `mu + sigma * randn` equals `Normal(mu, sigma).rsample()` with the same seed:

```text
== checked against torch.distributions ==
KL term = kl_divergence(Normal(mu, sigma), Normal(0, 1)).sum(-1): OK
mu + sigma * randn = Normal(mu, sigma).rsample() with the same seed: OK
```

**Sampling, interpolation and β.** Samples come from decoding $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$. To judge
them without looking, the lab uses the same yardstick as G1.1: a pixel classifier trained on real digits, and how
confident it is about each image. (A judge, not a quality metric you should trust alone: P10 builds a better one.)

```text
== samples, interpolation and beta ==
64 samples from N(0, I) decoded; mean pixel 0.1109 (real test images 0.1321)
interpolated digit 2 -> digit 7 in 9 steps; test-set code means: per-dimension mean of |mu| 0.056, mean variance 1.096 (the prior asks for 0 and about 1)
judge: a pixel classifier (logistic regression), test accuracy 0.9125
real test images:          confidence mean 0.919, above 0.9 77.0%
reconstructions (k = 16):  confidence mean 0.921, above 0.9 77.1%  <- decoded test-image codes
beta = 0.1: test rec  78.18  KL  51.22  -ELBO (beta = 1) 129.40  active units 16 of 16 | samples from N(0, I): confidence mean 0.725, above 0.9 28.6%
beta = 1.0: test rec  87.58  KL  23.22  -ELBO (beta = 1) 110.80  active units 16 of 16 | samples from N(0, I): confidence mean 0.748, above 0.9 33.4%
beta = 4.0: test rec 120.14  KL   8.57  -ELBO (beta = 1) 128.71  active units 16 of 16 | samples from N(0, I): confidence mean 0.775, above 0.9 38.1%
saved outputs/g1_2/samples_interp_beta.png
```

- **The codes look like the prior**, as the KL term asked: across the test set each code dimension's mean is near 0
  (0.056 on average) and its spread near 1 (variance 1.10). That is what lets $\mathcal{N}(\mathbf{0}, \mathbf{I})$ stand in
  for "a code of a real image".
- **β moves along a trade-off curve.** β = 0.1 reconstructs best (78 nats) but spends 51 nats of KL; β = 4 squeezes the
  KL to 8.6 and pays 120 nats of reconstruction. β = 1 has the best total (110.8), as it must: it is the only one
  that optimizes the ELBO itself.
- **Samples get *more* recognizable as β grows** (judge confidence 0.725 → 0.748 → 0.775, one seed each, 2,000
  samples), even though reconstructions get worse. That is the hole-filling at work: with a strong pull towards the prior, a random $\mathbf{z}$ is more likely
  to land where the decoder was trained. With β = 0.1 the clouds are small and spread out, and the model behaves
  more like G1.1's autoencoder.
- **The gap that remains.** Reconstructions of real test images are judged exactly as confidently as the originals
  (0.921 against 0.919), so blur alone does not fool this judge. Prior samples score 0.748: many of them land where
  the decoder is unsure. The prior is not a perfect match for where the encoder actually puts real images (the **prior hole**
  problem), and VAE samples are blurry because the decoder averages over the cloud. Both are why G1.4's diffusion
  models produce sharper images. The `outputs/g1_2/samples_interp_beta.png` figure shows the samples, a smooth
  interpolation from a 2 to a 7, and the β curve.

**Posterior collapse.** Give the decoder a shortcut, a 14×14 average-pooled copy of the input image, concatenated to
$\mathbf{z}$. The decoder can now draw most of the digit without the code:

```text
== posterior collapse with a decoder shortcut ==
decoder also sees a 14x14 average-pooled copy of x: epoch 1: rec 184.9 KL 3.5; epoch 2: rec 107.1 KL 1.8; epoch 12: rec 60.1 KL 0.9
test: rec 59.40  KL 0.80  active units 1 of 16 (without the shortcut: rec 87.58, KL 23.22, 16 active)
KL per latent dimension (nats), sorted: 0.79 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
```

The KL falls from 23 to 0.8 nats and 15 of 16 code dimensions switch off completely: for them $q(\mathbf{z} \mid \mathbf{x})$
equals the prior for every image. The reconstruction got *better* (59 against 88), so the loss looks great while the
latent space has become useless for generation: you cannot sample a digit from 1 active number plus a copy of a digit
you do not have. Watch the KL and the active units, not just the total loss. The usual fixes are KL annealing (start
with β near 0 and ramp it to 1), "free bits" (do not penalize the first few nats of KL per dimension), or a weaker
decoder.

## In practice

- **When to use it:** when you need a smooth, low-dimensional latent space you can sample from, interpolate in, or use
  as a compressor: the autoencoder inside latent diffusion (G2.4), anomaly detection with a likelihood-style score,
  representation learning on tabular or scientific data, and conditional generation where speed matters (one decoder
  pass per sample). For the best-looking images, diffusion (G1.4) has replaced the plain VAE.
- **Failure modes:**
  - *Blurry samples.* The Gaussian cloud plus a per-pixel likelihood averages over plausible images. Expected; it is
    why practical image VAEs add perceptual or adversarial losses (G1.3) to the decoder.
  - *Posterior collapse.* KL near 0, few active units, good reconstructions. Check the per-dimension KL; fix with KL
    annealing, free bits or a weaker decoder.
  - *Wrong reduction.* Averaging the reconstruction over pixels instead of summing (`reduction="mean"`) silently sets
    β to $d$; samples become blurry blobs. Check that the two terms are of the size you expect (here about 88 and 23).
  - *Variance explosion.* Predicting $\sigma$ directly (negative values, `log(0)`). Predict $\log\sigma^2$; clamp it to a
    sane range if training is unstable.
  - *Comparing "nats" across setups.* BCE on greyscale pixels, different preprocessing, or different $\beta$ make
    ELBO numbers incomparable. Compare $-$ELBO at $\beta = 1$ on the same data only.
- **Defaults that work:** encoder outputs $\boldsymbol\mu$ and $\log\boldsymbol\sigma^2$; closed-form KL; one sample of
  $\boldsymbol\epsilon$ per image per step; reconstruction loss summed over pixels; Adam $10^{-3}$; $k$ from 2 (to plot) to
  16–64; β = 1 unless you want disentanglement (β > 1) or sharper reconstructions (β < 1); KL annealing over the first
  few thousand steps when the decoder is strong.

## Exercises

Save your work to `my-work/G/g1_2_vae.md` (or `.py`) and ask for a review.

1. **By hand:** (a) An encoder outputs $\boldsymbol\mu = (0, 2, -0.5)$ and $\log\boldsymbol\sigma^2 = (0, \log 4, \log 0.25)$.
   Compute the KL to $\mathcal{N}(\mathbf{0}, \mathbf{I})$ per dimension and in total. Which dimension is closest to
   "switched off", and why? (b) With $\boldsymbol\epsilon = (1, -0.5, 2)$, compute the reparameterized $\mathbf{z}$. (c) A
   2-pixel image $\mathbf{x} = (0, 1)$ is decoded to probabilities $(0.3, 0.8)$. Compute the one-sample ELBO and the
   loss. (d) For $f(z) = z$ and $z \sim \mathcal{N}(\mu, \sigma^2)$, write both gradient estimators of
   $\frac{d}{d\mu}\mathbb{E}[f(z)]$ and their per-sample variances. Which is exact even with one sample?
2. **Code:** Starting from the lab, implement **KL annealing**: multiply the KL term by $\beta_t = \min(1, t / T_{\text{warm}})$
   where $t$ counts optimizer steps. Train the collapse model (decoder with the 14×14 shortcut) with $T_{\text{warm}} \in
   \{0, 1000\}$ (the lab trains for about 1,900 steps) and with **free bits** (replace each dimension's KL by $\max(\text{KL}_j, \lambda)$ with $\lambda = 0.5$
   nats, averaged over the batch before the max). For each, report test reconstruction, KL, $-$ELBO at β = 1, and the
   number of active units. Which method keeps the latent space in use, and what does it cost in $-$ELBO?
3. **Think:** A team wants to generate synthetic patient records (age, lab values, diagnoses) with a VAE so that
   analysts can work without access to real records. Discuss: what "good" means here and how you would measure it
   (fidelity, usefulness for the analysts' questions, privacy); whether a VAE can leak real records and how you would
   test for it (think of nearest-neighbour distances and membership inference); why blurriness, mode coverage and the
   prior hole matter for tabular data; and what you would tell a manager who asks "is synthetic data anonymous?"
   (J2.5).

## Takeaways

1. A VAE encodes each image to a Gaussian cloud $q(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(\boldsymbol\mu,
   \operatorname{diag}\boldsymbol\sigma^2)$ and trains on the ELBO, $\mathbb{E}_q[\log p(\mathbf{x} \mid \mathbf{z})] -
   D_{\mathrm{KL}}(q \,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I}))$, a lower bound on $\log p(\mathbf{x})$ whose gap is the KL to the
   true posterior.
2. The KL term, $\frac12\sum(\mu^2 + \sigma^2 - \log\sigma^2 - 1)$ in closed form, pulls every cloud towards the prior, which
   fills the holes of a plain autoencoder so that $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ decodes to plausible images.
3. The reparameterization $\mathbf{z} = \boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\epsilon$ makes sampling
   differentiable; its gradient had about 7.5× less variance than the score-function (REINFORCE) estimator on the
   lab's toy problem, because it uses $f'$ instead of only $f$.
4. β trades reconstruction against KL (78/51 nats at β = 0.1, 120/8.6 at β = 4); β = 1 gives the best ELBO, larger β
   gives smoother, more sampleable, blurrier models.
5. Posterior collapse (KL → 0.8 nats, 1 of 16 units active) happens when the decoder can do without $\mathbf{z}$; watch
   per-dimension KL and active units, and use KL annealing or free bits.

**What builds on this:** [G1.4](g1_4_diffusion_ddpm.md) (a diffusion model is trained on an ELBO too);
[G2.4](g2_4_latent_diffusion_guidance.md) (a VAE compresses images for latent diffusion);
[H2.1](../H/h2_1_policy_gradients.md) (the score-function estimator as REINFORCE); P10 (M1 trains this VAE).

**References:** D. P. Kingma, M. Welling, "Auto-Encoding Variational Bayes", ICLR 2014, arXiv:1312.6114 (VERIFY
link). D. J. Rezende, S. Mohamed, D. Wierstra, "Stochastic Backpropagation and Approximate Inference in Deep Generative
Models", ICML 2014, arXiv:1401.4082 (VERIFY link). I. Higgins et al., "β-VAE: Learning Basic Visual Concepts with a
Constrained Variational Framework", ICLR 2017. S. R. Bowman et al., "Generating Sentences from a Continuous Space",
CoNLL 2016 (posterior collapse and KL annealing), arXiv:1511.06349 (VERIFY link). Y. Burda, R. Grosse,
R. Salakhutdinov, "Importance Weighted Autoencoders", ICLR 2016 (active units), arXiv:1509.00519 (VERIFY link).
G. Loaiza-Ganem, J. P. Cunningham, "The continuous Bernoulli: fixing a pervasive error in variational autoencoders",
NeurIPS 2019 (BCE on greyscale pixels). D. P. Kingma, M. Welling, "An Introduction to Variational Autoencoders",
Foundations and Trends in Machine Learning, 2019, arXiv:1906.02691 (VERIFY link).
