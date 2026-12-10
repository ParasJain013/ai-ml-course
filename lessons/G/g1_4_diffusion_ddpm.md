# G1.4 Diffusion models: forward noising, the denoising objective, a tiny DDPM sampler

**Core** · Part G, week G1 (course week 30) · ~3.5 h (including the paper) · Lab:
[`labs/G/g1_4_diffusion_ddpm.py`](../../labs/G/g1_4_diffusion_ddpm.py) · Paper guide:
[`papers/2020_ddpm.md`](../../papers/2020_ddpm.md)

## Why it matters

Diffusion models are behind most of today's image, video and audio generators. The idea is almost embarrassingly
simple: destroy data by adding a little Gaussian noise many times, until nothing is left but noise, and train a network
to undo *one* small step of that destruction. To generate, start from pure noise and apply the network again and again.
Training is a plain regression (predict the noise that was added, with a mean-squared error): no adversary to balance
(G1.3), no posterior to collapse (G1.2). The price is paid at sampling time: hundreds of network calls per sample
instead of one. This lesson builds the whole method, the DDPM of Ho, Jain and Abbeel (2020), from scratch, first on 2-D
points and then on 28×28 digits, and checks every formula against the `diffusers` library. G2.4 puts the same sampler
inside latent diffusion with text conditioning; interviewers expect you to write the forward process, the loss and one
sampler step from memory.

## Prerequisite check

- Do you know that a sum of independent Gaussians is Gaussian with the variances added, and how to sample from
  $\mathcal{N}(\boldsymbol\mu, \sigma^2\mathbf{I})$ as $\boldsymbol\mu + \sigma\boldsymbol\epsilon$? If not, revisit
  [A5.2](../A/a5_2_common_distributions.md) and the reparameterization trick in [G1.2](g1_2_vae.md).
- Can you say what a denoising autoencoder is trained to do? If not, revisit [G1.1](g1_1_autoencoders.md).
- Can you write the ELBO and say why each of its KL terms between Gaussians has a closed form? If not, revisit
  [G1.2](g1_2_vae.md).
- Can you sketch a U-Net (encoder, decoder, skip connections) and compute its feature-map sizes? If not, revisit
  [D2.4](../D/d2_4_segmentation.md).
- Do you remember the sinusoidal position encoding of the transformer? If not, revisit
  [F1.2](../F/f1_2_transformer_block.md).

## Intuition

**Forward: destroy slowly.** Take an image $\mathbf{x}_0$. At step 1, shrink it a tiny bit and add a tiny bit of
Gaussian noise; at step 2, do it again; and so on for $T = 1000$ steps. Each step is so small that the image at step
$t - 1$ and step $t$ look almost identical, but after 1,000 of them the image is gone: what is left is indistinguishable
from a sample of $\mathcal{N}(\mathbf{0}, \mathbf{I})$. Nothing is learned in this direction; it is a fixed recipe. The
key plot's top row shows it on 2-D points: two moons blur into a round Gaussian cloud.

**Reverse: repair slowly.** If you could undo one small step (given a slightly noisy image, produce the slightly less
noisy one), you could start from pure noise and undo all 1,000 steps, ending at a brand-new image. Undoing a *small*
step of Gaussian noise is a learnable job: the less-noisy image is, to a good approximation, a Gaussian centred near the
current one, so the network only has to predict where that centre is. It is the denoising autoencoder of G1.1, trained
at every noise level at once and told which noise level it is looking at.

**Predict the noise, not the image.** The network is shown a noisy image $\mathbf{x}_t$ and the step number $t$, and asked
to guess the noise $\boldsymbol\epsilon$ that was mixed in. Knowing the noise is the same as knowing the clean image (one is
the other rearranged), but noise is a target with the same scale at every $t$, which makes it an easy regression
problem. Training never runs the chain: because Gaussians compose, you can jump from $\mathbf{x}_0$ to any $\mathbf{x}_t$
in one line.

**Why sampling is slow.** Training costs one network call per example, at a random $t$. Sampling has to walk all the
steps in order, one network call each: 1,000 calls for one sample, where a VAE decoder or a GAN generator needs one.
Skipping steps (striding) trades quality for speed; the samplers that do this well (DDIM and successors) are why
modern diffusion models generate in 20–50 steps.

> **Bridge:** sampling is an iterative refinement loop, like a reconciliation job that runs many passes over a dataset,
> each fixing a little of what is still wrong, guided by one function that estimates the remaining error. **Where it
> breaks:** a reconciliation job runs until nothing changes; the sampler runs a fixed number of steps on a fixed
> schedule, and it *adds fresh randomness* at every step on purpose, because it is drawing a sample from a
> distribution, not converging to one right answer. Start it twice from the same noise with different step noise and
> you get two different images.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{x}_0$ | a data point (2-D point or image scaled to $[-1, 1]$) | `(2,)` or `(1, 28, 28)` |
| $t$ | the step, $1, \dots, T$; here $T$ is the number of diffusion steps (1,000), not a sequence length | integer |
| $\mathbf{x}_t$ | the data after $t$ noising steps | same as $\mathbf{x}_0$ |
| $\beta_t$ | the noise variance added at step $t$ (the **noise schedule**), $\beta_1 = 10^{-4}$ to $\beta_T = 0.02$, linear | scalar |
| $\alpha_t = 1 - \beta_t$ | the share of variance kept at step $t$ | scalar |
| $\bar\alpha_t = \prod_{s=1}^{t}\alpha_s$ | the share of the *original* signal's variance left after $t$ steps | scalar |
| $\boldsymbol\epsilon$ | standard Gaussian noise, $\mathcal{N}(\mathbf{0}, \mathbf{I})$ | same as $\mathbf{x}_0$ |
| $\boldsymbol\epsilon_\theta(\mathbf{x}_t, t)$ | the network: its guess of the noise in $\mathbf{x}_t$ | same as $\mathbf{x}_0$ |
| $q$, $p_\theta$ | the fixed forward process and the learned reverse process | distributions |
| $\sigma_t^2$ | the variance of the noise added in each reverse step | scalar |

**One forward step.** $q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}(\sqrt{\alpha_t}\,\mathbf{x}_{t-1}, \beta_t\mathbf{I})$, that is,
$\mathbf{x}_t = \sqrt{\alpha_t}\,\mathbf{x}_{t-1} + \sqrt{\beta_t}\,\boldsymbol\epsilon_t$ with fresh noise $\boldsymbol\epsilon_t$ each step. The
signal is shrunk by $\sqrt{\alpha_t}$ so that, if $\mathbf{x}_{t-1}$ has variance 1, so does $\mathbf{x}_t$: $\alpha_t \cdot 1 + \beta_t = 1$.
That is why the data is standardized (moons) or scaled to $[-1, 1]$ (images) first: the process is built for unit scale.

**Jumping to any step.** Two steps: $\mathbf{x}_2 = \sqrt{\alpha_2}(\sqrt{\alpha_1}\,\mathbf{x}_0 + \sqrt{\beta_1}\,\boldsymbol\epsilon_1) +
\sqrt{\beta_2}\,\boldsymbol\epsilon_2 = \sqrt{\alpha_1\alpha_2}\,\mathbf{x}_0 + \big(\sqrt{\alpha_2\beta_1}\,\boldsymbol\epsilon_1 + \sqrt{\beta_2}\,\boldsymbol\epsilon_2\big)$.
The bracket is a sum of two independent Gaussians, so it is one Gaussian with variance $\alpha_2\beta_1 + \beta_2 = \alpha_2(1 -
\alpha_1) + 1 - \alpha_2 = 1 - \alpha_1\alpha_2$. Repeating the argument for every $t$:

$$q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}\big(\sqrt{\bar\alpha_t}\,\mathbf{x}_0,\ (1 - \bar\alpha_t)\mathbf{I}\big), \qquad \text{so} \qquad \mathbf{x}_t = \sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\,\boldsymbol\epsilon.$$

$\sqrt{\bar\alpha_t}$ is the **signal weight** and $\sqrt{1 - \bar\alpha_t}$ the **noise weight**; their squares add to 1. With the
linear schedule, $\bar\alpha_{1000} \approx 4 \times 10^{-5}$: the signal weight is 0.006, so $\mathbf{x}_T$ is pure noise to any
practical precision.

**The training objective.** Pick a data point, a uniform random $t$ and fresh noise $\boldsymbol\epsilon$; build
$\mathbf{x}_t$ with the formula above; ask the network for the noise:

$$\mathcal{L}_{\text{simple}}(\theta) = \mathbb{E}_{\mathbf{x}_0,\, t,\, \boldsymbol\epsilon}\Big[\big\|\boldsymbol\epsilon - \boldsymbol\epsilon_\theta\big(\sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\,\boldsymbol\epsilon,\ t\big)\big\|^2\Big].$$

That is **Algorithm 1** of the paper, and `train_denoiser` in the lab: a loop with no loop over $t$ inside it.

**Why predicting the noise is enough.** Rearranging the jump formula, a noise guess gives a clean-image guess:
$\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sqrt{1 - \bar\alpha_t}\,\hat{\boldsymbol\epsilon})/\sqrt{\bar\alpha_t}$. And the distribution of one step
back, *if you knew* $\mathbf{x}_0$, is a Gaussian with a closed form (the paper's Eqs. 6–7, derived with Bayes' rule from
the Gaussians above). Writing its mean in terms of the noise gives (the paper-notes answer key does the algebra):

$$\tilde{\boldsymbol\mu}_t = \frac{1}{\sqrt{\alpha_t}}\Big(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\,\boldsymbol\epsilon\Big), \qquad \tilde\beta_t = \frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\,\beta_t.$$

Replace the true $\boldsymbol\epsilon$ by the network's guess and you have one reverse step.

**One reverse step (Algorithm 2).** Starting from $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, for $t = T, \dots, 1$:

$$\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}}\Big(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\,\boldsymbol\epsilon_\theta(\mathbf{x}_t, t)\Big) + \sigma_t\mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),$$

with $\sigma_t^2 = \tilde\beta_t$ (the lab's choice; $\sigma_t^2 = \beta_t$ works about as well) and no noise at the last step.
Read it as: remove a small, scaled share of the predicted noise, undo the shrinking, then add back a little fresh noise.
This is called **ancestral sampling**: each $\mathbf{x}_{t-1}$ is drawn from a distribution that depends on its "parent"
$\mathbf{x}_t$.

**The link to the ELBO.** A DDPM is a VAE with $T$ latent variables $\mathbf{x}_1, \dots, \mathbf{x}_T$, all the size of the
data, whose encoder $q$ is fixed. Its ELBO splits into one KL term per step between two Gaussians, $q(\mathbf{x}_{t-1} \mid
\mathbf{x}_t, \mathbf{x}_0)$ and $p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$. When two Gaussians share the same fixed variance $\sigma^2\mathbf{I}$, the
KL between them is just a scaled squared distance between their means, $D_{\mathrm{KL}} = \|\boldsymbol\mu_1 - \boldsymbol\mu_2\|^2/(2\sigma^2)$
(the general Gaussian KL behind G1.2's formula has variance-ratio and log-variance terms; with equal variances they
cancel, and only the means term is left). Both means here have the form
$\frac{1}{\sqrt{\alpha_t}}(\mathbf{x}_t - c_t\,\cdot)$ with the true noise in one and the predicted noise in the other, so their
difference is $\frac{c_t}{\sqrt{\alpha_t}}(\boldsymbol\epsilon - \boldsymbol\epsilon_\theta)$ and each KL term is a weighted
$\|\boldsymbol\epsilon - \boldsymbol\epsilon_\theta\|^2$, with $c_t = \beta_t/\sqrt{1 - \bar\alpha_t}$. $\mathcal{L}_{\text{simple}}$ is that bound with the weights set to 1. The paper
found the unweighted version gives better samples (and a slightly worse likelihood), because the exact weights put
most of the effort on the tiny-noise steps that matter least to the eye.

**Strided sampling.** To sample with fewer network calls, visit only every $k$-th step: $t = 1000, 990, \dots, 10$ for
100 calls. The jump formula holds between any two steps, so a step from $t$ to an earlier $s$ uses the same reverse
formula with the *effective* $\alpha = \bar\alpha_t/\bar\alpha_s$ and $\beta = 1 - \bar\alpha_t/\bar\alpha_s$ (that is what
`diffusers`' `DDPMScheduler` does after `set_timesteps(100)`, and the lab checks it matches). The network was trained at
every $t$, so it can be queried at any subset. With big jumps, though, "one step back is nearly Gaussian" stops being
true, so quality falls; DDIM (G2.4's samplers) is a better way to take big steps with the same trained network.

**The network.** Any network with input $(\mathbf{x}_t, t)$ and output the shape of $\mathbf{x}_t$ works. For points, an MLP on
$\mathbf{x}_t$ concatenated with a **timestep embedding** (the sinusoidal encoding of F1.2, with $t$ as the position). For
images, a U-Net (D2.4): input and output are both images, and the skip connections carry fine detail. The timestep
embedding goes through a small MLP and is added, as a per-channel shift, inside every residual block, so every layer
knows how noisy its input is.

## Worked example by hand

**The first three steps of the schedule.** $\beta_t$ rises linearly from $10^{-4}$ to 0.02 over 1,000 steps, by
$(0.02 - 0.0001)/999 = 1.992 \times 10^{-5}$ per step. So $\beta_1 = 0.0001$, $\beta_2 = 0.00011992$, $\beta_3 = 0.00013984$, and

- $\bar\alpha_1 = 1 - 0.0001 = 0.9999$
- $\bar\alpha_2 = 0.9999 \times 0.99988008 = 0.99978009$
- $\bar\alpha_3 = 0.99978009 \times 0.99986016 = 0.99964028$

After three steps 99.96% of the signal's variance is left: the early steps barely touch the data. By $t = 500$,
$\bar\alpha = 0.0786$ (signal weight 0.28); by $t = 1000$, $4 \times 10^{-5}$.

**One forward jump.** $\mathbf{x}_0 = (1.0, -0.5)$, $\boldsymbol\epsilon = (0.3, -1.2)$, at a step where $\bar\alpha_t = 0.64$: the weights are
$\sqrt{0.64} = 0.8$ and $\sqrt{0.36} = 0.6$, so $\mathbf{x}_t = 0.8(1.0, -0.5) + 0.6(0.3, -1.2) = (0.8 + 0.18,\ -0.4 - 0.72) = (0.98, -1.12)$.

**Recovering the clean point.** If the network predicts the noise exactly, $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - 0.6\,\hat{\boldsymbol\epsilon})/0.8 =
((0.98 - 0.18)/0.8,\ (-1.12 + 0.72)/0.8) = (1.0, -0.5)$.

**One reverse step's mean,** with $\beta_t = 0.02$ ($\alpha_t = 0.98$) at that step: the noise coefficient is $\beta_t/\sqrt{1 -
\bar\alpha_t} = 0.02/0.6 = 0.0333$, so the mean is $(\mathbf{x}_t - 0.0333\,\hat{\boldsymbol\epsilon})/\sqrt{0.98} = ((0.98 - 0.01)/0.98995,\
(-1.12 + 0.04)/0.98995) = (0.9798, -1.0910)$. One step removes only 3.3% of the predicted noise: the trip from noise to
data is a thousand small moves, not one big one.

```text
== worked example by hand ==
t = 1: beta = 0.00010000, alpha = 0.99990000, alpha_bar = 0.99990000
t = 2: beta = 0.00011992, alpha = 0.99988008, alpha_bar = 0.99978009
t = 3: beta = 0.00013984, alpha = 0.99986016, alpha_bar = 0.99964028
t =  100: alpha_bar = 0.897018, signal weight sqrt(alpha_bar) = 0.9471, noise weight sqrt(1 - alpha_bar) = 0.3209
t =  500: alpha_bar = 0.078587, signal weight sqrt(alpha_bar) = 0.2803, noise weight sqrt(1 - alpha_bar) = 0.9599
t = 1000: alpha_bar = 0.000040, signal weight sqrt(alpha_bar) = 0.0064, noise weight sqrt(1 - alpha_bar) = 1.0000
forward: x0 = [1.0, -0.5], eps = [0.3, -1.2], alpha_bar = 0.64: x_t = 0.8 x0 + 0.6 eps = [0.98, -1.12]
if the network predicts eps exactly: x0_hat = (x_t - 0.6 eps_hat) / 0.8 = [1.0, -0.5]
reverse step mean with beta_t = 0.02: (x_t - (0.02 / 0.6) eps_hat) / sqrt(0.98) = [0.9798, -1.091]
```

## Key plot

![Three rows. Top row, blue scatter plots: the two-moons data, then the same points noised in closed form at t = 100 (two blurred blobs), t = 250, 500 and 1000 (a round Gaussian cloud). Middle row, orange scatter plots of the reverse process from 2,000 noise points: a round cloud at t = 999, 500 and 250, a rough two-blob shape at t = 100, and two clean interlocking moons at the end. Bottom rows: four 28 by 28 image trajectories from t = 999 to t = 0 in 11 columns; the first six columns are pure static, strokes appear around t = 299 to 199, and the last column shows four rough, digit-like strokes](img/g1_4_forward_reverse_trajectory.png)

Read the middle row against the top row: the reverse process is not the forward process played backwards point by
point (every reverse point is new), but its *distribution* at each $t$ matches the forward one, which is exactly what
training asks for. On images, almost nothing visible happens for the first half of the chain: the large-$t$ steps
decide the rough layout, and recognizable strokes appear only in the last 300 steps. The low-noise steps carry the detail, which
is one reason schedules and samplers that spend fewer steps at high noise lose little.

## From scratch in NumPy

The schedule and one reverse step, the two pieces of the sampler, written from the formulas and checked against
`diffusers`' `DDPMScheduler` with the same settings (`variance_type="fixed_small"` is $\sigma_t^2 = \tilde\beta_t$):

```python
betas = np.linspace(1e-4, 0.02, 1000); alphas = 1 - betas; alpha_bars = np.cumprod(alphas)

def ddpm_step(x_t, eps_hat, t_idx, prev_idx, ab, z):
    ab_prev = ab[prev_idx] if prev_idx >= 0 else 1.0
    alpha_t = ab[t_idx] / ab_prev            # effective alpha, also for a strided step
    mean = (x_t - (1 - alpha_t) / np.sqrt(1 - ab[t_idx]) * eps_hat) / np.sqrt(alpha_t)
    sigma = np.sqrt((1 - ab_prev) / (1 - ab[t_idx]) * (1 - alpha_t)) if prev_idx >= 0 else 0.0
    return mean + sigma * z
```

(Code indexes steps from 0, so math step $t$ is array index $t - 1$, and "index $-1$" means $\mathbf{x}_0$.) The check runs
one full-chain step and two strided steps with the same noise $\mathbf{z}$ that `diffusers` drew:

```text
== schedule and sampler step, checked against diffusers ==
betas and alpha_bars match DDPMScheduler (float32): OK; alpha_bar_T = 4.04e-05
step t index 500 -> 499 (1000 sampling steps): my step matches DDPMScheduler.step: OK
step t index 990 -> 980 (100 sampling steps): my step matches DDPMScheduler.step: OK
step t index 10 -> 0 (100 sampling steps): my step matches DDPMScheduler.step: OK
```

And the closed-form jump really is the same as running the one-step process $t$ times, checked on 20,000 chains that
all start at $\mathbf{x}_0 = (1.5, -0.5)$:

```text
== forward process: closed form versus t single steps ==
t =   10: iterated mean [1.499, -0.5] vs sqrt(alpha_bar) x0 [1.499, -0.5]; variance [0.002, 0.002] vs 1 - alpha_bar 0.002
t =  100: iterated mean [1.421, -0.476] vs sqrt(alpha_bar) x0 [1.421, -0.474]; variance [0.103, 0.102] vs 1 - alpha_bar 0.103
t =  500: iterated mean [0.422, -0.133] vs sqrt(alpha_bar) x0 [0.421, -0.14]; variance [0.94, 0.914] vs 1 - alpha_bar 0.921
t = 1000: iterated mean [-0.009, 0.008] vs sqrt(alpha_bar) x0 [0.01, -0.003]; variance [1.004, 0.991] vs 1 - alpha_bar 1.000
```

The means agree to Monte Carlo error (about $\sqrt{0.92/20{,}000} \approx 0.007$ at $t = 500$; A5.4), and by $t = 1000$ the
starting point is forgotten: mean 0, variance 1, whatever $\mathbf{x}_0$ was.

## With PyTorch

**Stage 1: two moons.** 20,000 points, standardized to mean 0 and standard deviation 1. The denoiser is an MLP (3 hidden
layers of 128, SiLU) on $\mathbf{x}_t$ concatenated with a 32-dimensional sinusoidal embedding of $t$. Algorithm 1 in
PyTorch:

```python
x0  = data[torch.randint(0, len(data), (batch,))]
t   = torch.randint(0, T, (batch,))                  # array index, math t = index + 1
eps = torch.randn_like(x0)
ab_t = alpha_bars[t].view(-1, 1)                     # broadcast over the coordinates
loss = F.mse_loss(model(ab_t.sqrt() * x0 + (1 - ab_t).sqrt() * eps, t), eps)
```

To score samples without a classifier, the lab measures two nearest-neighbour distances against a fresh set of real
points: *sample → real* (how far each sample is from the nearest real point: are the samples on the moons?) and *real →
sample* (how far each real point is from the nearest sample: are all parts of the moons covered?). Lower is better for
both; real-versus-real and Gaussian noise give the floor and a bad reference.

Two models, trained for 6,000 steps of batch 512 each: one with $T = 1000$, one with $T = 100$ (the same $\beta$
range squeezed into 100 steps). Then sampling, with the full chain and with strided chains:

```text
== stage 1: a DDPM on two moons ==
baselines (2,000 points): real vs real sample->real 0.0148, real->sample 0.0205; Gaussian noise sample->real 0.2493, real->sample 0.0453
T = 1000: trained 6000 steps, loss every 1,000 steps 0.271 0.244 0.237 0.234 0.231 0.230
T =  100: trained 6000 steps, loss every 1,000 steps 0.667 0.609 0.596 0.595 0.591 0.593
parameters: 37,762
T = 1000: alpha_bar_T = 4.04e-05, signal weight at the last step 0.006
T =  100: alpha_bar_T = 3.64e-01, signal weight at the last step 0.603
trained with T = 1000, sampled with 1000 network calls: sample->real 0.0231, real->sample 0.0231
trained with T = 1000, sampled with  100 network calls: sample->real 0.0238, real->sample 0.0226
trained with T = 1000, sampled with   10 network calls: sample->real 0.0667, real->sample 0.0437
trained with T =  100, sampled with  100 network calls: sample->real 0.0202, real->sample 0.0221
```

- **It works.** With the full 1,000-step chain, samples sit 0.023 from the nearest real point, against 0.015 for real
  data and 0.25 for Gaussian noise: close to the data, with both moons covered (real → sample 0.023 against 0.021 for
  real data). The key plot's middle row is this run.
- **The loss is not comparable across $T$, and it does not reach zero.** The noise in a nearly clean point is a small
  part of $\mathbf{x}_t$ and hard to guess exactly; with $T = 100$ more of the training steps fall at low noise levels (see
  the next point), so its loss is higher even though its samples are as good. A diffusion loss is only useful to
  compare runs with the same schedule.
- **Striding by 10 costs almost nothing; by 100 it costs a lot.** 100 network calls instead of 1,000 gave the same
  distances (0.0238 against 0.0231), 10× faster. With 10 calls, samples drift off the moons (0.067): each jump is too big
  for one Gaussian step to describe.
- **A trap in the $T = 100$ comparison.** Squeezing the same $\beta$ range into 100 steps leaves $\bar\alpha_T = 0.36$, a signal
  weight of 0.60 at the last step: the forward process never reaches pure noise, yet sampling starts from
  $\mathcal{N}(\mathbf{0}, \mathbf{I})$. On standardized moons it happens to work (0.0202, the best of the four, because each of
  its 100 timesteps got 10× more training). It is still a train-versus-sample mismatch, and on images a signal left at
  the last training step is known to restrict samples' overall brightness (Lin et al., "Common Diffusion Noise
  Schedules and Sample Steps Are Flawed", arXiv:2305.08891, VERIFY). Fewer steps need a schedule rescaled so that $\bar\alpha_T$
  is still near zero (larger $\beta$s, or the cosine schedule of Exercise 2).

**Stage 2: MNIST digits.** 20,000 training images scaled to $[-1, 1]$. The U-Net has two downsampling levels
($28 \to 14 \to 7$, strided convolutions), a middle block, and two upsampling levels with transposed convolutions and skip
connections (D2.4). Each block is a residual block of two 3×3 convolutions with GroupNorm (BatchNorm's batch statistics
would mix noise levels, since every image in a batch has its own $t$) and SiLU; the timestep embedding is projected to
the block's channel count and added after the first convolution:

```python
h = F.silu(self.norm1(self.conv1(x)))
h = h + self.t_proj(temb)[:, :, None, None]   # (B, c_out, 1, 1): the same shift at every pixel
h = F.silu(self.norm2(self.conv2(h)))
return h + self.skip(x)
```

The CPU default is narrow (16 channels at the top level, 161,409 parameters) and trained for only 1,500 steps of batch
64 with a one-cycle learning-rate schedule (C3.2), because that is what fits the time budget. Then 64 samples with the
full chain and with two strided chains, judged by a logistic-regression classifier trained on real digits:

```text
== stage 2: a small U-Net denoiser ==
U-Net parameters: 161,409; output shape (2, 1, 28, 28)
training loss (mean of each 200 steps): 0.2971 0.0589 0.0434 0.0370 0.0340 0.0313 0.0304

== stage 2: sampling, full and strided ==
judge (logistic regression) test accuracy 0.8865; real test digits: confidence mean 0.910, predicted classes [180, 245, 210, 212, 212, 168, 183, 202, 183, 205]
1000 network calls: confidence mean 0.783, predicted classes [10, 4, 13, 6, 6, 5, 8, 2, 7, 3]; pixels outside [-1, 1] before clipping 32.8%
 100 network calls: confidence mean 0.780, predicted classes [4, 6, 10, 9, 10, 3, 6, 5, 8, 3]; pixels outside [-1, 1] before clipping 19.7%
  20 network calls: confidence mean 0.745, predicted classes [6, 5, 9, 8, 9, 5, 6, 2, 10, 4]; pixels outside [-1, 1] before clipping 27.7%
```

- **The samples are digit-shaped strokes, rough as expected at this budget** (see `outputs/g1_4/samples_by_steps.png`
  and the key plot's bottom rows). Some are clear 7s, 9s and 3s; many are plausible strokes that are no digit; the
  occasional sample is a failed grey blob. The judge is less confident on them (0.78) than on real digits (0.91), and
  every class appears in each set of 64, so there is no sign of collapse, though 64 samples is too few to measure
  variety properly (P10 uses 2,000).
- **The cost is in the sampler.** On this laptop the timing lines show roughly 1 second per image for 1,000 calls and a
  tenth of that for 100. The VAE of G1.2 decodes a sample in well under a millisecond. Fewer calls barely changed the
  judge's confidence at 100 steps and lowered it at 20 (0.745).
- **Clip the output.** Most MNIST pixels are background at exactly −1, so a sampler that lands near that edge overshoots
  it often: 20–33% of pixels end outside $[-1, 1]$. Always clip before display or scoring (`diffusers` can also clip the
  predicted $\hat{\mathbf{x}}_0$ at every step, `clip_sample=True`).
- **Where the quality goes.** The `GPU_SCALE` block widens the U-Net to 64 channels, trains for 30,000 steps of batch
  128 with fp16 autocast (C4.2), and samples from an exponential moving average of the weights: 40 times as many training
  images, through a network about 16 times as costly per image (4× the channels, so about 16× the convolution work).
  That compute is what turns strokes into clean digits; nothing in the algorithm changes.

## In practice

- **When to use it:** diffusion (in pixel space for small images, in a VAE's latent space for large ones, G2.4) is the
  default for high-quality image, audio and video generation, and for conditional generation (text-to-image,
  inpainting, super-resolution). Choose it when sample quality and variety matter more than sampling speed, and when
  you want training that behaves like ordinary supervised learning. For one-pass speed, distilled few-step diffusion
  models or GANs; for a compact latent code, a VAE. VERIFY (as of 2026-12) which architectures (U-Net, diffusion
  transformers) and training objectives (noise prediction, $\mathbf{v}$-prediction, flow matching) current open models use.
- **Failure modes:**
  - *Data not at unit scale.* The schedule assumes data of variance about 1; images in $[0, 255]$ or $[0, 1]$ make
    $\mathbf{x}_T$ not pure noise, and samples come out washed out or saturated. Scale to $[-1, 1]$ or standardize.
  - *Off-by-one in $t$.* Training on index $t$ and sampling with $t + 1$ (or using $\bar\alpha_{t}$ where
    $\bar\alpha_{t-1}$ is needed) gives samples that are slightly noisy or blurry, with no error raised. Check one step
    against a reference implementation, as the lab does with `diffusers`.
  - *Too few training steps.* The loss falls fast and then crawls; samples keep improving long after the curve looks
    flat. The loss is averaged over all $t$ and is dominated by the large-noise steps, so it is a poor stopping signal;
    judge by samples and a metric (P10).
  - *Too few sampling steps with the DDPM sampler.* Quality degrades; use a sampler designed for few steps (DDIM,
    G2.4) instead of striding the ancestral one hard.
  - *Sampling with the raw training weights.* Use an exponential moving average of the weights (the `GPU_SCALE` block);
    it makes a visible difference on images.
- **Defaults that work:** $T = 1000$, a linear schedule $10^{-4}$ to 0.02 (or the cosine schedule of Nichol and
  Dhariwal, 2021, better for small images), $\boldsymbol\epsilon$-prediction with the simple MSE, a U-Net with GroupNorm and a
  timestep embedding in every block, Adam around $2 \times 10^{-4}$, EMA 0.999–0.9999, data in $[-1, 1]$, and
  `diffusers`' schedulers instead of hand-written ones in production.

## Exercises

Save your work to `my-work/G/g1_4_diffusion_ddpm.md` (or `.py`) and ask for a review.

1. **By hand:** (a) A toy schedule has $T = 3$ and $\beta = (0.1, 0.2, 0.3)$. Compute $\alpha_t$ and $\bar\alpha_t$ for
   $t = 1, 2, 3$, and the signal and noise weights at $t = 3$. (b) With $\mathbf{x}_0 = (2, 0)$ and $\boldsymbol\epsilon = (-1, 1)$,
   compute $\mathbf{x}_2$ in one jump. (c) Given that $\mathbf{x}_2$ and a perfect noise prediction, compute
   $\hat{\mathbf{x}}_0$, the reverse-step mean to $\mathbf{x}_1$, and $\tilde\beta_2$. (d) A strided sampler jumps from $t = 3$ straight
   to $t = 1$. What effective $\alpha$ and $\beta$ does it use?
2. **Code:** Implement the cosine schedule, $\bar\alpha_t = f(t)/f(0)$ with $f(t) = \cos^2\big(\frac{t/T + s}{1 + s}\cdot\frac{\pi}{2}\big)$,
   $s = 0.008$, and $\beta_t = 1 - \bar\alpha_t/\bar\alpha_{t-1}$ clipped to at most 0.999. Plot $\bar\alpha_t$ for the linear and
   cosine schedules on one figure. Then train the lab's toy denoiser on the moons with each schedule ($T = 1000$, the
   same training budget and seed) and compare sample quality with the lab's two distances at 1,000, 100 and 20 strided
   steps. Which schedule degrades less when you stride, and why, in terms of how fast $\bar\alpha_t$ falls?
3. **Think:** A product team wants to add a "generate a product photo" feature with a p95 latency of 2 seconds. Your
   prototype is a pixel-space DDPM that needs 1,000 network calls and takes 40 seconds per image on the target GPU.
   List the options that could get you under the budget, what each one costs in quality, engineering effort or money,
   and how you would measure whether quality stayed acceptable before shipping.

## Takeaways

1. The forward process adds a little Gaussian noise $T$ times with a fixed schedule; in closed form,
   $\mathbf{x}_t = \sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\,\boldsymbol\epsilon$, so training can jump to any step.
2. A DDPM is trained by plain regression: predict the added noise, $\|\boldsymbol\epsilon - \boldsymbol\epsilon_\theta(\mathbf{x}_t, t)\|^2$, at a
   random $t$; this is a reweighted ELBO of a VAE with $T$ latents and a fixed encoder.
3. Sampling starts from $\mathcal{N}(\mathbf{0}, \mathbf{I})$ and applies
   $\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}}\big(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\boldsymbol\epsilon_\theta\big) + \sigma_t\mathbf{z}$ for every
   step: one network call per step, which is why diffusion samples slowly where a VAE or GAN needs one call.
4. Striding uses the same formula with effective $\alpha = \bar\alpha_t/\bar\alpha_s$; it trades quality for speed, and
   few-step samplers (DDIM and later) do that trade much better.
5. The denoiser is a U-Net (for images) with a timestep embedding added in every block; at CPU scale its samples are
   rough strokes, and compute (steps, width, EMA) is what makes them clean.

**What builds on this:** [G2.4](g2_4_latent_diffusion_guidance.md) (latent diffusion, text conditioning and
classifier-free guidance on this sampler); P10 (DDPM versus VAE with a validated metric);
[the DDPM paper guide](../../papers/2020_ddpm.md).

**References:** J. Ho, A. Jain, P. Abbeel, "Denoising Diffusion Probabilistic Models", NeurIPS 2020, arXiv:2006.11239
(VERIFY link). J. Sohl-Dickstein, E. Weiss, N. Maheswaranathan, S. Ganguli, "Deep Unsupervised Learning using
Nonequilibrium Thermodynamics", ICML 2015, arXiv:1503.03585 (VERIFY link). A. Nichol, P. Dhariwal, "Improved Denoising
Diffusion Probabilistic Models", ICML 2021, arXiv:2102.09672 (VERIFY link). J. Song, C. Meng, S. Ermon, "Denoising
Diffusion Implicit Models", ICLR 2021, arXiv:2010.02502 (VERIFY link). Hugging Face `diffusers` documentation for
`DDPMScheduler` (VERIFY (as of 2026-12) the API). L. Weng, "What are Diffusion Models?", 2021,
https://lilianweng.github.io/posts/2021-07-11-diffusion-models/ (VERIFY link).
