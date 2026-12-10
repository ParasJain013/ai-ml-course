# Answer key: G2.4 Latent diffusion, text conditioning and classifier-free guidance; `[RAI]` deepfakes and watermarking

Lesson: [`lessons/G/g2_4_latent_diffusion_guidance.md`](../../../lessons/G/g2_4_latent_diffusion_guidance.md)

## Exercise 1 (by hand)

**Solution.**

(a) Condition direction $\boldsymbol\epsilon_\theta(\cdot, c) - \boldsymbol\epsilon_\theta(\cdot, \varnothing) = (0.3 - 0.1,\ 0.1 - 0.4,\ -0.2 - (-0.2)) = (0.2, -0.3, 0)$.

- $w = 0$: $(0.1, 0.4, -0.2)$, length $\sqrt{0.01 + 0.16 + 0.04} = \sqrt{0.21} = $ **0.458**.
- $w = 1$: $(0.3, 0.1, -0.2)$, length $\sqrt{0.09 + 0.01 + 0.04} = \sqrt{0.14} = $ **0.374**.
- $w = 4$: $(0.1 + 0.8,\ 0.4 - 1.2,\ -0.2) = (0.9, -0.8, -0.2)$, length $\sqrt{0.81 + 0.64 + 0.04} = \sqrt{1.49} = $ **1.221**.

The third component is the same in both predictions, so the difference is 0 there and no $w$ changes it: guidance only
amplifies what the condition changes. (Note that the length went *down* from $w = 0$ to $w = 1$: lengths need not grow
monotonically at small $w$, only once the $w$ term dominates.)

(b) Guided weights are proportional to $p(c \mid \mathbf{x})^w$ (the $p(\mathbf{x})$ factors are equal), then normalized:

| $w$ | raw weights | shares |
|---|---|---|
| 0 | $1, 1, 1$ | **0.333, 0.333, 0.333** |
| 1 | $0.9, 0.6, 0.3$ (sum 1.8) | **0.500, 0.333, 0.167** |
| 3 | $0.729, 0.216, 0.027$ (sum 0.972) | **0.750, 0.222, 0.028** |

At $w = 3$ the least classifiable image has almost vanished, and the most classifiable has three quarters of the mass.

(c) $768 / 8 = 96$, so the latent is **$4 \times 96 \times 96$ = 36,864 values** against $768 \cdot 768 \cdot 3 = 1{,}769{,}472$ pixels: **48 times
fewer** (the same ratio as at 512, because both sides scale with the image area: $3 \cdot 8^2 / 4 = 48$). Cross-attention at
the largest latent resolution: $N = 96^2 = 9{,}216$ positions times 77 tokens $= $ **709,632** scores per head. Denoiser
evaluations: $30 \times 2 = $ **60** (usually 30 batched calls on twice the batch), plus one VAE decode.

(d) $z$ is proportional to $\alpha$, so halving $\alpha$ gives **$z \approx 6$**. A quarter of the area has a quarter of the
coefficients, $\sqrt{N/4} = \sqrt N / 2$, so also **$z \approx 6$** (if the noise level per coefficient is unchanged). Both are still above a
threshold of 4, but with little margin; one more edit (JPEG on the crop) would lose it. Small images and small regions
carry fewer coefficients and so weaker evidence: a watermark on a 64×64 face crop is much easier to lose than on the
full image, and you cannot fix that by making the mark stronger without making it visible.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) three correct vectors and lengths | 2 |
| (a) explains the unchanged component (zero difference) | 1 |
| (b) weights as $p^w$, normalized, for all three $w$ | 2 |
| (c) latent shape, 48×, 709,632, 60 evaluations | 3 |
| (d) both halvings via $\alpha$ and $\sqrt N$, and the conclusion about small images | 2 |

**Likely mistakes:**

- Using $\boldsymbol\epsilon_\theta(\cdot, c)$ as the base: $\boldsymbol\epsilon_c + w(\boldsymbol\epsilon_c - \boldsymbol\epsilon_u)$ is guidance with weight $w + 1$.
- In (b), multiplying by $w$ instead of raising to the power $w$, or forgetting to normalize.
- In (c), dividing the side by 8 and forgetting the channel change from 3 to 4 (answering 64), or counting $96 \times 96$ as
  the number of values.
- In (d), assuming the crop quarters $z$ (it is $\sqrt N$, so a quarter of the coefficients halves it).

## Exercise 2 (code)

**Solution.** [`g2_4_latent_diffusion_guidance_ex2.py`](g2_4_latent_diffusion_guidance_ex2.py) rebuilds the lab's latent
route exactly (same data, judge, VAE, scale and denoiser recipe, same seeds), trains three denoisers with
$p_{\text{uncond}} \in \{0, 0.1, 0.5\}$, sweeps $w$ for the 0.1 model, samples all three at $w \in \{0, 1, 3\}$, and checks how far the
null-class embedding moved during training. The $p_{\text{uncond}} = 0.1$ rows at $w = 0$ and $w = 3$ reproduce the lab's latent
lines, which confirms the rebuild. Real output (run 2026-12):

```text
~ p_uncond 0.0: trained in 25 s
~ p_uncond 0.1: trained in 24 s
~ p_uncond 0.5: trained in 22 s
== (a) guidance sweep, p_uncond = 0.1 ==
w =   0: on-class accuracy 0.090, entropy 0.720 nats, diversity / real 0.87
w =   1: on-class accuracy 0.950, entropy 0.229 nats, diversity / real 0.75
w =   2: on-class accuracy 1.000, entropy 0.023 nats, diversity / real 0.71
w =   3: on-class accuracy 1.000, entropy 0.008 nats, diversity / real 0.69
w =   5: on-class accuracy 1.000, entropy 0.011 nats, diversity / real 0.70
w =   8: on-class accuracy 1.000, entropy 0.023 nats, diversity / real 0.72
== (b) label-dropout rate ==
p_uncond 0.0, w = 0: on-class accuracy 0.110, entropy 0.780, diversity / real 0.49
p_uncond 0.0, w = 1: on-class accuracy 0.950, entropy 0.224, diversity / real 0.75
p_uncond 0.0, w = 3: on-class accuracy 0.920, entropy 0.117, diversity / real 0.71
p_uncond 0.1, w = 0: on-class accuracy 0.090, entropy 0.720, diversity / real 0.87
p_uncond 0.1, w = 1: on-class accuracy 0.950, entropy 0.229, diversity / real 0.75
p_uncond 0.1, w = 3: on-class accuracy 1.000, entropy 0.008, diversity / real 0.69
p_uncond 0.5, w = 0: on-class accuracy 0.070, entropy 0.569, diversity / real 0.91
p_uncond 0.5, w = 1: on-class accuracy 0.920, entropy 0.259, diversity / real 0.75
p_uncond 0.5, w = 3: on-class accuracy 1.000, entropy 0.012, diversity / real 0.69
p_uncond 0.0: the null-class embedding moved 0.000 from its random initial value in training
p_uncond 0.1: the null-class embedding moved 0.918 from its random initial value in training
p_uncond 0.5: the null-class embedding moved 0.908 from its random initial value in training
saved outputs/g2_4_ex2/latent_sweep.png
~ elapsed 90.3 s
```

**Reading it.**

- **The rebuild matches the lab:** $p_{\text{uncond}} = 0.1$ at $w = 0$ gives 0.090 and entropy 0.720, at $w = 3$ 1.000 and
  0.008, as in the lab (diversity 7.64 and 6.07 divided by the real 8.73 is 0.87 and 0.69).
- **(a) The latent model saturates early.** Accuracy jumps from 0.09 at $w = 0$ to 0.95 at $w = 1$ and 1.00 from $w = 2$ on;
  entropy bottoms out near $w = 3$ (0.008) and creeps back up at 5 and 8; diversity falls from 0.87 of real to about 0.70
  and then stays flat. So past $w \approx 2$ more guidance buys nothing here and the samples only get more extreme. The
  latent model obeys the label much better at $w = 1$ than the lab's pixel model (0.95 against 0.68): its denoising
  task on 16 numbers is easier to learn in 4,000 steps. Its diversity is lower at every $w$, the VAE's ceiling again.
- **(b) $p_{\text{uncond}} = 0$: the null embedding never moved (0.000).** No training example ever used class 10, so its
  embedding row never got a gradient and is still its random initial value. The "unconditional" prediction is the
  network's response to a random vector it has never seen. At $w = 0$ the samples collapse (diversity 0.49 of real,
  the lowest in the table); at $w = 3$ guidance amplifies the difference from that meaningless baseline and accuracy
  *drops* below plain conditional sampling (0.92 against 0.95 at $w = 1$), while with $p_{\text{uncond}} = 0.1$ it rises to 1.00.
  Without label dropout, CFG has nothing sensible to extrapolate from.
- **$p_{\text{uncond}} = 0.5$ costs a little conditional quality:** at $w = 1$, 0.92 against 0.95, because half of the
  examples no longer teach the conditional model. Guidance hides it ($w = 3$: 1.000). The null embedding moved about as
  far as at 0.1 (0.908 and 0.918). On 100 samples a difference of 0.03 is three images, so treat the 0.92/0.95
  difference as suggestive, not shown; the $p_{\text{uncond}} = 0$ failure at $w = 0$ and $w = 3$ is the robust finding.
- **What the numbers cannot show:** a CNN judge's confidence is not image quality. Look at the grids before concluding
  that $w = 8$ is as good as $w = 2$.

Plot: `outputs/g2_4_ex2/latent_sweep.png`.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| Same starting noise (seed) for every $w$ and every model, so differences come from $w$ and $p_{\text{uncond}}$ only | 2 |
| (a) all six $w$ with accuracy, entropy and diversity; plotted | 2 |
| (a) reads the trade-off and where it saturates | 2 |
| (b) three models trained with only $p_{\text{uncond}}$ changed | 2 |
| (b) explains $p_{\text{uncond}} = 0$: the null embedding never receives a gradient, so the "unconditional" prediction is the network's response to a random vector, and guidance amplifies the difference from it | 2 |
| (b) explains what a large $p_{\text{uncond}}$ costs (fewer conditional examples) and what it does at $w = 1$ | 2 |

**Likely mistakes:**

- Resampling fresh noise for each $w$, so sample-to-sample noise is mistaken for an effect of $w$.
- Concluding "$p_{\text{uncond}} = 0$ works" from on-class accuracy alone: look at the samples and at $w = 0$, which is
  supposed to be unconditional.
- Reading 0.01 differences in accuracy on 100 samples as real: one sample is 0.01.

## Exercise 3 (think)

**Strong answer:** "Misuse I expect: non-consensual sexual imagery ('remove the clothes'), harassment edits of a real
person (putting someone in a compromising or false scene), fake evidence (damage photos for insurance, fake receipts or
IDs), political disinformation, and edits of minors. Safeguards in layers. *Inputs:* detect faces; for images with
identifiable people, allow background changes but block clothing and body edits by default, and block all edits on
images classified as containing minors; check uploads against hash lists of known abuse material where the law and our
provider allow. *Prompts:* a classifier for sexual, violent and impersonation intent, with refusals logged. *Outputs:*
a nudity and violence classifier on every result before it is shown, because prompts can be innocuous and outputs not.
*Consent:* edits of people are allowed on the user's own photos; for photos of others we show a consent attestation and
make the terms clear, knowing an attestation is weak, which is why the clothing and body restrictions do not depend
on it. *Marking:* attach C2PA content credentials saying the image was edited with generative AI, and an invisible
watermark; in the product and help pages say plainly that the credentials can be stripped and the watermark can be
removed, so their absence proves nothing, and that we will never tell anyone an image is 'authentic'. *Reporting:* an
in-app and a public form to report an image (including by people who are not users), a takedown target time,
escalation for sexual imagery and minors to a trained team and to the authorities where the law requires, account
suspension for repeat abuse, and retention of the logs needed to investigate, with a limit. *Model card (J2.5):*
intended uses, the misuse cases above, the filters and their measured false-negative and false-positive rates from
red-teaming, what the watermark survives (with our own test table: JPEG, resize, crop, screenshot), known gaps, and the
contact for reports. Before launch, red-team with people who know the abuse patterns, and re-run after every model
update."
**Weak answer:** "Add a content filter for nudity and a watermark so fake images can be detected. Users must accept
terms saying they won't misuse it."
**Why the weak one fails:** one filter at one point, a watermark presented as a detection guarantee, consent reduced to
terms of service, and no reporting path, minors policy, measurement of the filters or model-card content.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Concrete misuse cases (NCII, harassment, fake evidence, disinformation, minors) | 2 |
| Layered safeguards: inputs, prompts and outputs, with measured error rates | 2 |
| Consent handling that does not rely only on an attestation | 1 |
| Credentials and watermark, with an honest statement of their limits to users | 2 |
| Reporting and takedown path, escalation, account action, log retention | 2 |
| Model-card content (J2.5) and red-teaming before launch | 1 |

## Scoring

Total 32 pts. Pass ≥ 70% (23). Topic ids to revisit for each lost criterion: CFG, latent diffusion, cross-attention
shapes and watermarks → G2.4; the DDPM loss and sampler → G1.4; the VAE → G1.2; cross-attention → E2.4, F2.1; guardrails
→ I4.1; model cards → J2.5.
