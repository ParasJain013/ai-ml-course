# G2.4 Latent diffusion, text conditioning and classifier-free guidance; `[RAI]` deepfakes and watermarking

**Depth** · `[RAI]` · Part G, week G2 (course week 31) · ~2 h · Lab:
[`labs/G/g2_4_latent_diffusion_guidance.py`](../../labs/G/g2_4_latent_diffusion_guidance.py)

## Why it matters

Text-to-image systems (Stable Diffusion, and the image features of the large hosted assistants) are last week's DDPM
with three additions: the denoiser works on a *compressed* image made by a VAE, it reads the prompt through
*cross-attention*, and at sampling time a dial called the **guidance weight** trades variety for "does what the prompt
says". Each of these is a few lines of code on top of what you built in G1.2 and G1.4, and each shows up in practice:
the VAE is why generation is affordable, the text encoder is why prompts are interpreted the way CLIP interprets them,
and the guidance weight (the `guidance_scale` argument) is the first knob anyone turns. The same tools make convincing
fake images of real people cheap. An engineer who ships a generator, or a product that accepts uploaded images, has to
know what watermarks and provenance metadata can and cannot prove, and that is the `[RAI]` part of this lesson.

## Prerequisite check

- Can you write the DDPM training loss and run the ancestral sampler? If not, revisit
  [G1.4](g1_4_diffusion_ddpm.md).
- Do you know what a VAE's encoder and decoder output, and what the latent `z` is? If not, revisit [G1.2](g1_2_vae.md).
- Do you know what CLIP's text encoder produces? If not, revisit [G2.2](g2_2_clip.md).
- Can you write attention with queries from one sequence and keys and values from another (cross-attention)? If not,
  revisit [E2.4](../E/e2_4_bahdanau_attention.md) and [F2.1](../F/f2_1_bert_gpt_t5.md).
- Can you read a softmax classifier's predicted probabilities and compute their entropy? If not, revisit
  [C1.4](../C/c1_4_stable_softmax_cross_entropy.md).

## Intuition

**Three trained parts.** A latent-diffusion model such as Stable Diffusion (Rombach et al., 2022) is:

1. A **VAE** (G1.2) trained once to compress an image into a small grid of numbers, the **latent**, and to decode it
   back. Stable Diffusion's VAE turns a 512×512×3 image into a 64×64×4 latent: 48 times fewer numbers.
2. A **denoiser** (a U-Net, G1.4, or in newer models a transformer) trained with last week's noise-prediction loss, but
   on latents instead of pixels. Everything you learned about DDPM carries over unchanged; only the "image" is smaller.
3. A **text encoder**, typically CLIP's (G2.2), frozen. It turns the prompt into one vector per token, and the denoiser
   reads them through **cross-attention**: its spatial positions are the queries, the prompt tokens are the keys and
   values. Every location in the latent asks "which words are about me?", the mechanism you met in E2.4 and in T5's
   decoder (F2.1).

To generate: start from pure noise *in latent space*, run the sampler for 20–50 steps with the prompt attached, and
decode the final latent once with the VAE decoder. The expensive loop runs on 16,384 numbers instead of 786,432.

**Why compress first.** Most of an image's pixels encode detail the eye barely notices (exact texture, high-frequency
noise). A DDPM on pixels spends most of its capacity and compute on that. The VAE's job is to throw it away
(approximately) so the denoiser models what matters: layout, shapes, objects. The VAE is trained first, once, and then
frozen; the price is that the final image can be no better than the VAE's reconstructions (small text and faces are
where SD-style VAEs show it).

**Classifier-free guidance (CFG).** A conditional model $\boldsymbol\epsilon_\theta(\mathbf{x}_t, t, c)$ trained on (image, label) pairs learns $p(\mathbf{x} \mid c)$, and
its samples are varied and often only loosely on-topic. Ho and Salimans (2022) found a cheap way to make them more
on-topic: train *one* network to do both conditional and unconditional denoising, by replacing the condition with a
special **null** condition $\varnothing$ (an empty prompt, or an extra "no class" label) on a random 10–20% of training
examples. At sampling time, run it twice per step, once with the prompt and once with $\varnothing$, and move *further*
in the direction the prompt pushes:

$$\hat{\boldsymbol\epsilon} = \boldsymbol\epsilon_\theta(\mathbf{x}_t, t, \varnothing) + w\,\big(\boldsymbol\epsilon_\theta(\mathbf{x}_t, t, c) - \boldsymbol\epsilon_\theta(\mathbf{x}_t, t, \varnothing)\big).$$

$w = 0$ is the unconditional model, $w = 1$ the plain conditional model, and $w > 1$ exaggerates whatever makes the
conditional prediction different. Larger $w$: images that match the prompt more obviously, look cleaner and more
saturated, and vary less; too large and they become over-sharpened caricatures. Stable Diffusion's default is about 7.5.

> **Bridge:** CFG is like computing a diff between two outputs of the same service, one called with the feature flag
> on and one with it off, and then applying that diff three or seven times instead of once: whatever the flag changes
> gets amplified. **Where it breaks:** applying a code diff twice is meaningless, and amplifying a diff in a network's
> output is only sensible because the outputs are vectors that the sampler integrates over many small steps. Even so,
> too large a $w$ pushes the sample off the data the model was trained on, which is why very high guidance gives
> saturated, unnatural images rather than "more correct" ones.

**Deepfakes and watermarking (`[RAI]`).** The same pipeline, given a few photos of a real person (by fine-tuning, or by
editing a real photo through the noising-and-denoising loop), produces convincing images of them doing things they
never did. Two families of countermeasure exist. **Provenance metadata** (C2PA "content credentials") attaches a signed
record of how an image was made; it proves origin when present, but is stripped by a screenshot or most re-uploads, and
its absence proves nothing. **Invisible watermarks** hide a signal in the pixels themselves; they survive some edits and
not others, and the lab measures which.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $\mathbf{x}_0$ | an image (pixels scaled to $[-1, 1]$) | `(1, 28, 28)` here; `(3, 512, 512)` in SD |
| $\mathcal{E}, \mathcal{D}$ | the VAE's encoder (its mean $\boldsymbol\mu$) and decoder | functions |
| $\mathbf{z}_0 = \mathcal{E}(\mathbf{x}_0) / s$ | the scaled latent the denoiser is trained on | `(16,)` here; `(4, 64, 64)` in SD |
| $s$ | the **latent scaling factor**: one global number that gives the latents standard deviation about 1 | scalar |
| $t$, $T$, $\bar\alpha_t$ | the diffusion step, the number of steps (1,000), the signal share (G1.4) | integer, scalar |
| $c$ | the condition: a class id here, a prompt in SD | id, or text |
| $\varnothing$ | the null condition (class id 10 here; the empty prompt in SD) | id |
| $p_{\text{uncond}}$ | the share of training examples whose condition is replaced by $\varnothing$ (0.1) | scalar |
| $\boldsymbol\epsilon_\theta(\mathbf{x}_t, t, c)$ | the network's noise prediction given the condition | same as $\mathbf{x}_t$ |
| $w$ | the guidance weight (`guidance_scale` in `diffusers`) | scalar $\ge 0$ |
| $\hat{\boldsymbol\epsilon}$ | the guided noise estimate used by the sampler | same as $\mathbf{x}_t$ |
| $\mathbf{H}$ | the denoiser's feature map at one resolution, flattened: one row per spatial position | `(N, d)` |
| $\mathbf{C}$ | the text encoder's output: one row per prompt token (77 for CLIP) | `(L, d_text)` |

**Conditional training with label dropout.** The DDPM loss of G1.4 with the condition added, and the condition
replaced by $\varnothing$ with probability $p_{\text{uncond}}$:

$$\mathcal{L}(\theta) = \mathbb{E}_{\mathbf{x}_0,\, c,\, t,\, \boldsymbol\epsilon}\Big[\big\|\boldsymbol\epsilon - \boldsymbol\epsilon_\theta\big(\sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\,\boldsymbol\epsilon,\ t,\ \tilde c\big)\big\|^2\Big], \qquad \tilde c = \begin{cases}\varnothing & \text{with probability } p_{\text{uncond}}\\ c & \text{otherwise.}\end{cases}$$

One network, one loss; it learns $p(\mathbf{x} \mid c)$ from 90% of the examples and $p(\mathbf{x})$ from the other 10%. In the lab
the condition enters as a learned **class embedding** (an `nn.Embedding(11, 128)`: ten digits plus the null class)
added to the timestep embedding, so every residual block knows both "how noisy" and "which digit".

**Why guidance sharpens: the implicit classifier.** This needs one fact that G1.4 did not use. Write
$\nabla \log p(\mathbf{x}_t)$ for the gradient of the log-density of noisy images with respect to the image: a vector the same
shape as the image, pointing in the direction where noisy images become more likely. It is called the **score**. A
standard result (stated here without proof) is that the best possible noise prediction is a scaled score:

$$\boldsymbol\epsilon_\theta(\mathbf{x}_t, t) \approx -\sqrt{1 - \bar\alpha_t}\;\nabla \log p(\mathbf{x}_t).$$

Check it in the simplest case: one-number "images" and a dataset that is the single point $x_0 = 0$. Then
$x_t = \sigma\epsilon$ with $\sigma = \sqrt{1 - \bar\alpha_t}$, so $x_t \sim \mathcal{N}(0, \sigma^2)$, $\log p(x_t) = -x_t^2 / (2\sigma^2) + \text{const}$, and the score is
$-x_t / \sigma^2$. The formula gives $-\sigma \cdot (-x_t / \sigma^2) = x_t / \sigma = \epsilon$: exactly the noise that was added. The noise points
*away* from the data, and the sampler subtracts it, which moves uphill in density. The same holds for conditional
predictions, with $p(\mathbf{x}_t \mid c)$ in place of $p(\mathbf{x}_t)$.

Now Bayes' rule, $p(\mathbf{x} \mid c) = p(c \mid \mathbf{x})\,p(\mathbf{x}) / p(c)$. Take logs (products become sums) and then gradients with
respect to $\mathbf{x}$ (the $\log p(c)$ term has no $\mathbf{x}$ in it, so its gradient is 0):

$$\nabla \log p(\mathbf{x} \mid c) = \nabla \log p(\mathbf{x}) + \nabla \log p(c \mid \mathbf{x}).$$

Subtract the two noise predictions and use the scaled-score fact on each:

$$\boldsymbol\epsilon_\theta(\mathbf{x}_t, t, c) - \boldsymbol\epsilon_\theta(\mathbf{x}_t, t, \varnothing) \approx -\sqrt{1 - \bar\alpha_t}\,\big[\nabla \log p(\mathbf{x}_t \mid c) - \nabla \log p(\mathbf{x}_t)\big] = -\sqrt{1 - \bar\alpha_t}\;\nabla \log p(c \mid \mathbf{x}_t).$$

The difference is, up to the same scale factor, the gradient of $\log p(c \mid \mathbf{x})$: the direction a *classifier* would push
the image to make it look more like class $c$. No classifier was trained; it is implicit in the two predictions, hence
"classifier-free". Substituting into the CFG formula (and dropping the common factor $-\sqrt{1 - \bar\alpha_t}$):

$$\hat{\boldsymbol\epsilon} \;\leftrightarrow\; \nabla \log p(\mathbf{x}) + w\,\nabla \log p(c \mid \mathbf{x}) = \nabla \log \big[p(\mathbf{x})\,p(c \mid \mathbf{x})^{w}\big].$$

Guided sampling aims at the distribution $p(\mathbf{x})\,p(c \mid \mathbf{x})^w$. At $w = 1$ that is $p(\mathbf{x} \mid c)$ (times a constant). At $w > 1$
the factor $p(c \mid \mathbf{x})^w$ boosts images the implicit classifier is *very* sure about and suppresses borderline ones:
cleaner, more typical, less varied. That is the trade-off the lab measures. (This is the intuition; with noisy $\mathbf{x}_t$ and
an imperfect network the sampler does not exactly sample this distribution.)

**Cost.** Each sampling step needs both predictions, so guided sampling costs 2 network calls per step. Implementations
batch them: stack $[\mathbf{x}_t, \mathbf{x}_t]$ with $[c, \varnothing]$ and split the output in two, which is what `sample_cfg` in the lab does.

**Latent diffusion.** Train the VAE first. Encode every training image once, $\mathbf{z}_0 = \mathcal{E}(\mathbf{x}_0) / s$, where $s$ is chosen
so the latents have standard deviation about 1, the scale the noise schedule was designed for (G1.4: "the process is
built for unit scale"). Stable Diffusion v1 uses $s = 1/0.18215$, that is, it multiplies by 0.18215 (VERIFY (as of 2026-12) for
other versions). Then train the conditional denoiser on $\mathbf{z}_0$ exactly as above. To sample: run the guided sampler in
latent space to get $\hat{\mathbf{z}}_0$, then decode once: $\hat{\mathbf{x}}_0 = \mathcal{D}(s\,\hat{\mathbf{z}}_0)$.

**Text conditioning through cross-attention.** Inside the denoiser, at a resolution with $N$ spatial positions, the
feature map $\mathbf{H}$ (shape `(N, d)`) attends to the prompt's token vectors $\mathbf{C}$ (shape `(L, d_text)`):

$$\mathbf{Q} = \mathbf{H}\mathbf{W}_Q \;\; (N, d_k), \qquad \mathbf{K} = \mathbf{C}\mathbf{W}_K \;\; (L, d_k), \qquad \mathbf{V} = \mathbf{C}\mathbf{W}_V \;\; (L, d), \qquad \mathbf{H} \leftarrow \mathbf{H} + \operatorname{softmax}\!\Big(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\Big)\mathbf{V}.$$

The score matrix is $(N, L)$: one row per image position, a softmax over the prompt tokens. It is F1.1's attention with
the queries and the keys coming from different sequences, exactly as in a T5 decoder. The null condition for text is
the embedding of the empty prompt `""`, still 77 vectors long.

## Worked example by hand

**One guided step.** Take a 2-number "image" and the two predictions $\boldsymbol\epsilon_\theta(\cdot, \varnothing) = (0.2, -0.1)$ and $\boldsymbol\epsilon_\theta(\cdot, c) = (0.5, 0.3)$. The
condition direction is $(0.5 - 0.2,\ 0.3 - (-0.1)) = (0.3, 0.4)$, length $\sqrt{0.09 + 0.16} = 0.5$.

- $w = 0$: $\hat{\boldsymbol\epsilon} = (0.2, -0.1)$, length $\sqrt{0.04 + 0.01} = 0.224$: the unconditional prediction.
- $w = 1$: $(0.2 + 0.3,\ -0.1 + 0.4) = (0.5, 0.3)$, length 0.583: the conditional prediction.
- $w = 3$: $(0.2 + 0.9,\ -0.1 + 1.2) = (1.1, 1.1)$, length $\sqrt{2.42} = 1.556$.
- $w = 7$: $(0.2 + 2.1,\ -0.1 + 2.8) = (2.3, 2.7)$, length $\sqrt{5.29 + 7.29} = 3.547$.

The guided prediction grows with $w$. A noise prediction much larger than unit size pushes the sample hard, which is why
high guidance produces pixel values outside the valid range that must be clipped (the lab counts them).

**The implicit classifier, in numbers.** Two candidate images are equally likely under $p(\mathbf{x})$; the implicit classifier
gives the first $p(c \mid \mathbf{x}) = 0.8$ and the second 0.4. Guided sampling weights them by $p(c \mid \mathbf{x})^w$: at $w = 0$ the ratio is
$1 : 1$ (the condition is ignored); at $w = 1$, $0.8 : 0.4 = 2 : 1$; at $w = 3$, $0.512 : 0.064 = 8 : 1$; at $w = 7$, $2^7 = 128 : 1$. The
borderline image all but disappears. That is "less varied" written as arithmetic.

**What the VAE saves.** Stable Diffusion: $512 \times 512 \times 3 = 786{,}432$ values per image against a $64 \times 64 \times 4 =
16{,}384$-value latent, $786{,}432 / 16{,}384 = 48$ times fewer. The lab's VAE: $28 \times 28 = 784$ pixels to 16 latent values,
49 times fewer. (The two ratios are close by coincidence; SD keeps a spatial grid, the lab's MLP VAE does not.)

**Cross-attention's size.** At the 64×64 latent resolution, $N = 4{,}096$ positions attend to $L = 77$ prompt tokens: a
score matrix of $4{,}096 \times 77 = 315{,}392$ entries per head. Self-attention at the same resolution would be $4{,}096^2 =
16{,}777{,}216$, 53 times more; attending to a short prompt is cheap.

**The cost of guidance.** 50 sampling steps with CFG: $50 \times 2 = 100$ denoiser calls per image (in 50 batched calls of
twice the batch size). Without guidance, 50.

The lab prints the same numbers:

```text
== worked example by hand ==
eps_uncond = [0.2, -0.1], eps_cond = [0.5, 0.3], difference (the 'condition direction') = [0.3, 0.4]
w =   0: eps_hat = [0.2, -0.1]  (length 0.224)
w =   1: eps_hat = [0.5, 0.3]  (length 0.583)
w =   3: eps_hat = [1.1, 1.1]  (length 1.556)
w =   7: eps_hat = [2.3, 2.7]  (length 3.547)
Stable-Diffusion-style VAE: 512x512x3 = 786,432 values -> latent 64x64x4 = 16,384: 48x fewer
this lab's VAE: 28x28x1 = 784 values -> 16 latent values: 49x fewer
cross-attention at a 64x64 latent: queries (4096, d) from the image, keys/values (77, d) from the text -> score matrix (4096, 77) = 315,392 entries per head
guided sampling with 50 steps: 50 x 2 = 100 network calls (conditional + unconditional each step)
```

## Key plot

![Five panels. Four grids of generated MNIST digits from the same starting noise, rows 0 to 9, at guidance weights 0, 1, 3 and 7. At w = 0 the rows are mostly not the requested digit; at w = 1 most are, with blurry or odd ones; at w = 3 nearly all are clean, thick, on-class digits; at w = 7 all are on-class, very thick and bold and similar to each other. The fifth panel plots, against w, the judge's on-class accuracy rising from about 0.09 to 1.0, prediction entropy falling from about 0.66 to 0.04 nats, and diversity relative to real data falling from above 1 to under 0.8](img/g2_4_guidance_sweep.png)

Read it row by row: the starting noise is the same in every panel, so the differences are the guidance weight alone.
At $w = 0$ the model ignores the label (the rows are random digits); at $w = 1$ it mostly obeys, with some unclear
shapes; by $w = 7$ every row is the right digit, drawn thick and bold and much the same each time. The right panel puts
numbers on it: accuracy and confidence up, variety down.

## From scratch in PyTorch: guidance on your own model

The lab makes G1.4's MNIST U-Net class-conditional (one `nn.Embedding(11, 128)` added to the timestep embedding,
nothing else changed) and trains it for 2,000 steps with the label dropped 10% of the time. To judge the samples it
trains a small CNN classifier on real digits, the role your P10 classifier plays, and reports three numbers on 10
samples per digit: **on-class accuracy** (the judge agrees with the requested digit), **prediction entropy** (how unsure
the judge is, in nats: 0 is certain, $\log 10 = 2.30$ is uniform) and **within-class diversity** (the mean pixel distance
between samples of the same digit; real digits give the reference).

```text
== the judge: a CNN classifier on real digits ==
judge accuracy on 2,000 test digits 0.9630
real test digits, 10 per class: on-class accuracy 0.990, entropy 0.107 nats, within-class diversity 8.73

== a class-conditional pixel DDPM with label dropout ==
conditional U-Net parameters 162,817 (class embedding 1,408)
~ trained 2000 steps of batch 64 in 204 s
training loss (mean of each fifth of training): 0.2110 0.0416 0.0334 0.0295 0.0279
```

The guided sampler is G1.4's strided ancestral sampler (50 of the 1,000 steps) with one change: the noise estimate is
$\hat{\boldsymbol\epsilon}$, computed from one batched call.

```python
e_c, e_u = model(torch.cat([x, x]), tt, torch.cat([labels, null])).chunk(2)
eps_hat = e_u + w * (e_c - e_u)
```

The sweep uses the *same* starting noise for every $w$:

```text
== guidance weight sweep ==
checks: w = 1 gives the conditional prediction, w = 0 the unconditional one: OK
w =   0: on-class accuracy 0.090, entropy 0.661 nats, within-class diversity 9.18; pixels outside [-1, 1] before clipping 33.2%
~ 100 samples, 50 steps x 2 network calls, in 5.2 s
w =   1: on-class accuracy 0.680, entropy 0.432 nats, within-class diversity 8.56; pixels outside [-1, 1] before clipping 26.7%
~ 100 samples, 50 steps x 2 network calls, in 5.7 s
w =   3: on-class accuracy 0.980, entropy 0.072 nats, within-class diversity 7.56; pixels outside [-1, 1] before clipping 49.4%
~ 100 samples, 50 steps x 2 network calls, in 4.9 s
w =   7: on-class accuracy 1.000, entropy 0.039 nats, within-class diversity 6.74; pixels outside [-1, 1] before clipping 61.8%
~ 100 samples, 50 steps x 2 network calls, in 5.0 s
```

- **$w = 0$ is the unconditional model.** On-class accuracy is about chance (0.1): the label is ignored. The samples are
  mostly digit-like, but which digit each one becomes is decided by the starting noise, not by the request.
- **$w = 1$ (plain conditional) obeys only partly.** A 2,000-step model on the CPU has learned the condition weakly;
  many samples are blurred between two digits, and the judge's entropy stays high.
- **$w = 3$ and $w = 7$ fix that and cost variety.** Accuracy reaches 0.98 and 1.00, entropy falls by a factor of ten,
  and within-class diversity drops below that of real digits: the model draws a "typical" thick 4 every time. From $w = 1$
  upward, the share of pixels pushed outside $[-1, 1]$ before clipping climbs (27% to 62%), the overshoot the hand
  example predicted. ($w = 0$ is higher than $w = 1$: the unconditional model is itself unsure and overshoots too.)
- **The headline is the trade-off, not a best $w$.** Which $w$ is right depends on whether you want obedience or
  variety; with text prompts, people pick 5–9 by eye for most uses (VERIFY (as of 2026-12) current model defaults).

**A tiny latent diffusion.** G1.2's VAE ($k = 16$) is trained on the same digits for 8 epochs; each image's posterior mean
is its latent, divided by one global scale so the latents have standard deviation 1. A 4-layer MLP (not a U-Net: a
16-number latent has no spatial layout left) learns to denoise those latents with the same conditional loss, and samples
are decoded with the VAE decoder:

```text
== a tiny latent diffusion ==
~ VAE trained 8 epochs in 10 s
latents (20000, 16), global std 1.072 -> scaled to std 1.000; per-dimension mean |mu| 0.064
VAE reconstructions of real test digits (the ceiling for latent samples): on-class accuracy 0.940, entropy 0.208, diversity 6.74
latent denoiser parameters 157,136
~ trained 4000 steps of batch 512 in 24 s
training loss (mean of each fifth of training): 0.3891 0.2358 0.2232 0.2168 0.2129
latent model, w = 0: on-class accuracy 0.090, entropy 0.720 nats, within-class diversity 7.64
~ 100 samples in 0.06 s, including the VAE decoder
latent model, w = 3: on-class accuracy 1.000, entropy 0.008 nats, within-class diversity 6.07
~ 100 samples in 0.06 s, including the VAE decoder
~ training time: pixel U-Net 204 s; latent route VAE 10 s + denoiser 24 s; last pixel sampling run 5.0 s
values the denoiser works on per image: pixel space 784, latent space 16 (49x fewer)
```

- **It works, and it is cheap per step:** each denoiser call sees 16 numbers instead of 784, and sampling 100 images
  takes a fraction of a second. The VAE has to be trained first, and that time counts.
- **The VAE sets the ceiling.** Its reconstructions of real test digits score 0.94 on-class: no latent sample can be
  sharper than what the decoder can draw. Guided latent samples at $w = 3$ score 1.00 on-class with entropy near 0, but
  the diversity number is low and the digits are the VAE's blurred, average-looking strokes (compare the two grids in
  `outputs/g2_4/pixel_vs_latent.png`).
- **The point of the scale factor:** without dividing by the global standard deviation, the noise schedule would be
  mismatched to the data (G1.4), and the forward process would destroy the signal too early or too late.

### `[RAI]` Deepfakes, watermarks and provenance

**The harm.** Image generators and editors make realistic images of real people cheap: fabricated evidence, political
disinformation, fraud with a fake ID or a fake "photo of the damage", and above all non-consensual intimate imagery,
most of which targets women and which is illegal in a growing number of jurisdictions (VERIFY (as of 2026-12) the law
where you work). A product that generates or edits images needs policies before launch: refuse edits of identifiable
real people without their consent, block sexual content involving real people and anything involving minors, filter
prompts *and* outputs, rate-limit, keep abuse-reporting and takedown paths, and keep records you can audit (I4.1).

**Watermarks, measured.** The lab marks one generated image (an 8×8 grid of its $w = 3$ digits, rendered on a grey
background so the mark is not clipped away at black and white) in two ways, then applies everyday edits:

- **LSB:** write a 64-bit payload into every pixel's least significant bit; read it back by majority vote. Invisible,
  trivial to detect *if nothing touches the file*.
- **Spread spectrum:** add $\pm 2$ (following a secret random $\pm 1$ pattern) to about 20,000 mid-frequency DCT
  coefficients. Detection is **blind** (it does not need the original image): subtract a 3×3 median-filtered copy to
  remove most of the image content, correlate what is left with the secret pattern, and divide by what that correlation
  would be for an unmarked image. The result is a **z-score**: about $\mathcal{N}(0, 1)$ for unmarked images, large for marked
  ones. Each coefficient carries a tiny signal buried in the image, but summing over $N$ coefficients grows the signal
  like $N$ and the noise like $\sqrt N$, so $z \approx \alpha \sqrt{N} / \sigma$, with $\alpha$ the mark's strength and $\sigma$ the noise left in the
  residual.

```text
== [RAI] watermarking a generated image ==
PSNR of the marked images against the original: LSB 51.0 dB, spread spectrum 45.9 dB (above ~40 dB is invisible to the eye)
unmarked image: LSB bits recovered 0.469, spread-spectrum z -2.48; 20 other unmarked images: z from -2.78 to +2.05
detection rule: LSB bits >= 0.9 (chance is 0.5); spread-spectrum z >= 4
no edit                 : LSB bits 1.000 (detected) | spread spectrum z +11.11 (detected)
JPEG quality 90         : LSB bits 0.594 (lost) | spread spectrum z  +9.16 (detected)
JPEG quality 50         : LSB bits 0.469 (lost) | spread spectrum z  +4.72 (detected)
resize to half and back : LSB bits 0.625 (lost) | spread spectrum z  +2.91 (lost)
crop 8 px and pad       : LSB bits 0.500 (lost) | spread spectrum z  +0.84 (lost)
noise std 2             : LSB bits 0.469 (lost) | spread spectrum z +11.10 (detected)
```

- **Both are invisible** (PSNR above 40 dB) and both are detected on the untouched file. On unmarked images the
  spread-spectrum z stays between about −2.8 and +2.1, the range of chance, so the threshold of 4 gives no false alarm
  on these 21. (With $N \approx 20{,}000$ marked coefficients, $\sqrt N \approx 141$, so $z = 11.1$ means the residual's noise is about
  $2 \times 141 / 11.1 \approx 25$ in DCT units: 12 times the mark's strength per coefficient, and still detected.)
- **LSB dies on everything except an untouched file.** JPEG, resizing, noise and the crop all leave about half of the
  bits right, a coin flip. It is useful only as a fragile seal ("this exact file has not been changed").
- **Spread spectrum survives JPEG and mild noise**, because the mark lives in mid frequencies that those edits mostly
  keep, and the detector sums over thousands of them. Each edit lowers z: 11.1 untouched, 9.2 at JPEG quality 90, 4.7 at
  quality 50, just above the threshold. A stronger compression would push it under.
- **Spread spectrum dies on resizing (z 2.9) and on an 8-pixel crop (z 0.8).** Halving the size discards the upper
  half of the frequency band where much of the mark sits. Shifting the image misaligns it with the secret pattern, and a random
  $\pm 1$ pattern is uncorrelated with a shifted copy of itself. Robust schemes search over shifts and scales, embed
  synchronization patterns, or learn the embedding with a network trained against edits; all of them still fail
  against an attacker who knows the scheme, or who regenerates the image (passes it through a diffusion model's
  noising and denoising, which "launders" fine pixel detail).

**Provenance metadata and model-level watermarks.** **C2PA content credentials** are a signed manifest attached to the
file (who or what made it, with which tool, and what edits followed). When present and valid, they are strong evidence
of where an image came from; but they live in metadata, which screenshots, many social platforms and simple re-saving
strip, and they say nothing about images that never had them. **Model-level watermarks** such as Google DeepMind's
SynthID embed the mark during generation and are designed to survive common edits better than the schemes above; they
can only be checked by the provider's detector, cover only that provider's models, and published research shows
learned watermarks can be removed or forged with enough effort (VERIFY (as of 2026-12) current coverage, detector
availability and robustness claims). The honest summary: watermarks and credentials can help *show* that an image came
from a cooperating generator; neither can prove that an unmarked image is real, and open-source models can be run
without any mark at all. Detection is evidence, not proof, and a "no watermark found" result must never be reported as
"authentic". Policies on consent and use matter more than any detector.

## With `diffusers`: a real pipeline's parts

Hugging Face `diffusers` (VERIFY (as of 2026-12) the API) packages each part as a class. The lab builds tiny random
versions of the three that matter, from small configs and with no download, to read their shapes:

```python
vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(32, 32, 64, 64), ...)
unet = UNet2DConditionModel(in_channels=4, out_channels=4, cross_attention_dim=64,
                            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), ...)
scheduler = DDIMScheduler(num_train_timesteps=1000, beta_schedule="scaled_linear", ...)
latent = vae.encode(image).latent_dist.sample()
eps = unet(latent, t, encoder_hidden_states=text_states).sample
```

```text
== a latent-diffusion pipeline's components, in diffusers ==
VAE (AutoencoderKL): image (1, 3, 256, 256) -> latent (1, 4, 32, 32) (8x smaller per side) -> decoded (1, 3, 256, 256)
denoiser (UNet2DConditionModel): latent (1, 4, 32, 32) + timestep + text states (1, 77, 64) -> predicted noise (1, 4, 32, 32)
cross-attention layers (attn2) in this small U-Net: 4; scheduler: DDIM, 50 of 1000 steps, first timesteps [980, 960, 940]
```

| Part of the pipeline | `diffusers` / `transformers` class | Where you built it |
|---|---|---|
| Image ↔ latent compressor | `AutoencoderKL` (a convolutional VAE, trained with an extra adversarial loss, G1.3) | G1.2 (VAE), D1.1 (convolutions) |
| Denoiser | `UNet2DConditionModel` (or a transformer in newer models) | G1.4 (U-Net with timestep embedding), D2.4 (U-Net) |
| Text conditioning | `attn2` cross-attention layers inside the U-Net blocks | E2.4, F2.1 (cross-attention) |
| Text encoder | `CLIPTextModel` (frozen) | G2.2 |
| Sampler | `DDPMScheduler`, `DDIMScheduler`, and others | G1.4 (ancestral sampler, striding) |
| Guidance | `guidance_scale` argument of the pipeline | this lesson |

**DDIM** (Song et al., 2021) is a sampler for the *same* trained model that takes deterministic steps along a path
through fewer timesteps (here every 20th: 980, 960, 940, ...), so 20–50 steps give images close to what 1,000 ancestral
steps would. Schedulers are interchangeable because they all only need the noise prediction; that is why swapping
`pipe.scheduler` is a one-line change.

**On a GPU (optional `GPU_SCALE`).** Stable Diffusion is impractical on this laptop's CPU (minutes per image). On a free
Colab or Kaggle T4, in fp16 (C4.2), it takes a few seconds per image. A sketch, not run when this course was generated:

```python
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained("<a Stable Diffusion checkpoint>", torch_dtype=torch.float16).to("cuda")
g = torch.Generator("cuda").manual_seed(0)
for w in (1.0, 3.0, 7.5, 15.0):
    pipe("a watercolour painting of a lighthouse at dusk", guidance_scale=w, num_inference_steps=30,
         generator=g.manual_seed(0)).images[0].save(f"lighthouse_w{w}.png")
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)  # swap the sampler, same weights
```

Pick the checkpoint yourself and read its licence first: VERIFY (as of 2026-12) which Stable Diffusion checkpoints are
available, their licences and use restrictions, and the current pipeline API. Expect the same pattern as on MNIST: at
1 the image loosely follows the prompt, around 7.5 it follows it well, at 15 colours saturate and details turn harsh;
fewer steps with DPM-Solver or DDIM look close to many steps with the default scheduler.

## In practice

- **When to use it:** latent diffusion for any text-to-image or image-editing feature (inpainting, image-to-image,
  style); start from a hosted API or a pretrained open checkpoint (a few to a few hundred dollars of GPU time to
  fine-tune with LoRA, J1.3), never from scratch, which costs from hundreds of thousands of dollars up (VERIFY (as of
  2026-12)). CFG is on by default in every text-to-image pipeline; tune `guidance_scale` with the step count.
- **Failure modes:**
  - *Guidance too high:* oversaturated colours, harsh contrast, repeated "typical" compositions, pixel values clipped.
    Lower $w$ (and some pipelines offer guidance rescaling for exactly this).
  - *Guidance too low:* the prompt is half-ignored. Raise $w$, or improve the prompt.
  - *No null-condition training:* CFG needs $\boldsymbol\epsilon_\theta(\cdot, \varnothing)$; a model trained with $p_{\text{uncond}} = 0$ has an untrained null
    embedding, and guidance amplifies garbage. Train with 10–20% label dropout.
  - *Wrong latent scale:* forgetting the scaling factor (or applying it twice) gives washed-out or noisy decodes.
  - *VAE limits:* small text, hands and faces in small regions come out mangled however good the denoiser is.
  - *CLIP-style prompt reading:* counts, negation ("no people") and spatial relations are often ignored (G2.2);
    negative prompts (the unconditional branch replaced by an "avoid this" prompt) are the usual workaround.
  - *Treating watermark detection as proof* (either way). Report it as one signal among several.
- **Defaults that work:** $p_{\text{uncond}} = 0.1$; guidance around 7.5 for SD-style text-to-image, 1–3 for class
  conditioning; 20–50 steps with a DDIM or DPM-Solver scheduler; fp16 on GPU; fix the seed when comparing settings;
  attach C2PA credentials and an invisible watermark to everything you generate, and write the misuse section of the
  model card (J2.5) before launch.

## Exercises

Save your work to `my-work/G/g2_4_latent_diffusion_guidance.md` (or `.py`) and ask for a review.

1. **By hand:** (a) With $\boldsymbol\epsilon_\theta(\cdot, \varnothing) = (0.1, 0.4, -0.2)$ and $\boldsymbol\epsilon_\theta(\cdot, c) = (0.3, 0.1, -0.2)$, compute $\hat{\boldsymbol\epsilon}$ and its length for $w = 0, 1, 4$.
   Why does the third component never change? (b) Three candidate images are equally likely under $p(\mathbf{x})$, with
   implicit-classifier probabilities $p(c \mid \mathbf{x}) = 0.9, 0.6, 0.3$. What share of the guided probability does each get
   at $w = 0$, $w = 1$ and $w = 3$? (c) A Stable-Diffusion-style model generates 768×768 RGB images with an 8× VAE and 4
   latent channels. What is the latent's shape, and how many times fewer values does the denoiser handle? At the
   largest latent resolution, how many entries does one head's cross-attention score matrix have for a 77-token prompt?
   How many denoiser evaluations does one image take with 30 steps and CFG? (d) A spread-spectrum watermark gives
   $z = 12$. Using $z \approx \alpha \sqrt N / \sigma$, what $z$ do you expect if you halve the strength $\alpha$ to make the mark less
   visible? If someone crops the image to a quarter of its area (and the detector is told where the crop came from)?
   What does that say about watermarking small images or small regions?
2. **Code:** Using the lab's latent diffusion (VAE plus MLP denoiser), (a) sweep $w \in \{0, 1, 2, 3, 5, 8\}$ and plot on-class
   accuracy, entropy and diversity against $w$; (b) retrain the denoiser with $p_{\text{uncond}} \in \{0, 0.1, 0.5\}$ and sample at
   $w = 0$ and $w = 3$. What does the $p_{\text{uncond}} = 0$ model produce, and why? What does $p_{\text{uncond}} = 0.5$ cost the
   conditional model?
3. **Think:** Your photo-editing app wants to add "change the background / change the outfit" using a latent-diffusion
   inpainting model. List the misuse cases you expect, and design the safeguards: what you refuse and how you detect it
   (prompts, input images, outputs), consent for photos of real people, what you attach to every output (credentials,
   watermark) and what you tell users it does and does not prove, how a person reports abuse and what happens next,
   and what you write in the model card (J2.5).

## Takeaways

1. Latent diffusion is three trained parts: a VAE that compresses images (48 times fewer values in SD), a denoiser
   trained with the DDPM loss on the latents, and a frozen text encoder read through cross-attention.
2. Classifier-free guidance trains one network with the condition dropped 10% of the time, then samples with
   $\hat{\boldsymbol\epsilon} = \boldsymbol\epsilon_\theta(\mathbf{x}_t, t, \varnothing) + w(\boldsymbol\epsilon_\theta(\mathbf{x}_t, t, c) - \boldsymbol\epsilon_\theta(\mathbf{x}_t, t, \varnothing))$, at twice the cost per step.
3. The difference of the two predictions is an implicit classifier's gradient, so guidance samples roughly from
   $p(\mathbf{x})\,p(c \mid \mathbf{x})^w$: higher $w$ is more on-class and confident, less varied, and eventually oversaturated.
4. Schedulers (DDPM, DDIM, DPM-Solver) are interchangeable samplers for the same trained model; 20–50 steps suffice.
5. Invisible watermarks survive some edits and not others (LSB dies on any re-encoding; a spread-spectrum mark survives
   JPEG and noise and dies on resizing and a small crop); provenance metadata is stripped by a screenshot. Neither proves an
   unmarked image is real; consent and use policies come first.

**What builds on this:** P10 (generated images and their misuse section in the model card); L1.1 (multimodal
capstone options); L2.2 (text-to-image and content-moderation system-design cases); the misuse sections of every
generative model card (J2.5).

**References:** R. Rombach, A. Blattmann, D. Lorenz, P. Esser, B. Ommer, "High-Resolution Image Synthesis with Latent
Diffusion Models", CVPR 2022, arXiv:2112.10752 (VERIFY link). J. Ho, T. Salimans, "Classifier-Free Diffusion Guidance",
NeurIPS 2021 Workshop on Deep Generative Models, arXiv:2207.12598 (VERIFY link). J. Song, C. Meng, S. Ermon, "Denoising
Diffusion Implicit Models", ICLR 2021, arXiv:2010.02502 (VERIFY link). I. J. Cox, J. Kilian, F. T. Leighton, T. Shamoon,
"Secure Spread Spectrum Watermarking for Multimedia", IEEE Transactions on Image Processing, 1997 (VERIFY). The C2PA
specification at c2pa.org (VERIFY (as of 2026-12) the current version). Hugging Face `diffusers` documentation (VERIFY (as
of 2026-12) the API).
