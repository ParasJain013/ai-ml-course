# Answer key: G1.4 Diffusion models: forward noising, the denoising objective, a tiny DDPM sampler

Lesson: [`lessons/G/g1_4_diffusion_ddpm.md`](../../../lessons/G/g1_4_diffusion_ddpm.md)

## Exercise 1 (by hand)

**Solution.**

(a) $\alpha = (0.9, 0.8, 0.7)$; $\bar\alpha_1 = $ **0.9**, $\bar\alpha_2 = 0.9 \times 0.8 = $ **0.72**, $\bar\alpha_3 = 0.72 \times 0.7 = $ **0.504**. At
$t = 3$: signal weight $\sqrt{0.504} = $ **0.7099**, noise weight $\sqrt{0.496} = $ **0.7043**. (Three big steps destroy about
half the signal variance; the lab's schedule takes 258 steps to get there.)

(b) $\mathbf{x}_2 = \sqrt{0.72}\,(2, 0) + \sqrt{0.28}\,(-1, 1) = 0.8485\,(2, 0) + 0.5292\,(-1, 1) = $ **(1.1679, 0.5292)**.

(c) $\hat{\mathbf{x}}_0 = (\mathbf{x}_2 - 0.5292\,\boldsymbol\epsilon)/0.8485 = ((1.1679 + 0.5292)/0.8485,\ (0.5292 - 0.5292)/0.8485) = $ **(2, 0)**.
Reverse-step mean: the noise coefficient is $\beta_2/\sqrt{1 - \bar\alpha_2} = 0.2/0.5292 = 0.3780$, so the mean is
$(\mathbf{x}_2 - 0.3780\,\boldsymbol\epsilon)/\sqrt{0.8} = ((1.1679 + 0.3780)/0.8944,\ (0.5292 - 0.3780)/0.8944) = $ **(1.7283, 0.1690)**.
Check with the posterior-mean form, $\frac{\sqrt{\bar\alpha_1}\beta_2}{1 - \bar\alpha_2}\mathbf{x}_0 + \frac{\sqrt{\alpha_2}(1 - \bar\alpha_1)}{1 - \bar\alpha_2}\mathbf{x}_2
= 0.6776\,(2, 0) + 0.3194\,(1.1679, 0.5292) = (1.7283, 0.1690)$. ✓ $\tilde\beta_2 = \frac{1 - 0.9}{1 - 0.72} \times 0.2 = $ **0.0714**, smaller
than $\beta_2 = 0.2$: knowing (a good guess of) $\mathbf{x}_0$ narrows the step back.

(d) $\alpha = \bar\alpha_3/\bar\alpha_1 = 0.504/0.9 = $ **0.56** (which is $\alpha_2\alpha_3 = 0.8 \times 0.7$), so $\beta = $ **0.44**: one jump that
stands for the two steps it skips.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| (a) $\alpha_t$, $\bar\alpha_t$ and both weights | 3 |
| (b) $\mathbf{x}_2$ in one jump with $\bar\alpha_2$ (not $\alpha_2$) | 2 |
| (c) $\hat{\mathbf{x}}_0$, the reverse mean with $\alpha_2$ and $\bar\alpha_2$ in the right places, $\tilde\beta_2$ | 5 |
| (d) effective $\alpha$ and $\beta$ as a ratio of $\bar\alpha$s | 2 |

**Likely mistakes:**

- Using $\sqrt{\alpha_t}$ instead of $\sqrt{\bar\alpha_t}$ in the jump (that is the one-step formula).
- In the reverse mean, dividing by $\sqrt{\bar\alpha_2}$ instead of $\sqrt{\alpha_2}$, or using $\beta_2/(1 - \bar\alpha_2)$ without the square
  root. Both make the step far too large.
- (d): averaging the two $\beta$s or adding them (0.5) instead of multiplying the $\alpha$s.

## Exercise 2 (code)

**Solution.** [`g1_4_diffusion_ddpm_ex2.py`](g1_4_diffusion_ddpm_ex2.py) implements the cosine schedule, plots
$\bar\alpha_t$ for both schedules (`outputs/g1_4_ex2/alpha_bar_linear_vs_cosine.png`), and trains the lab's toy denoiser on
the moons with each, with the lab's budget (6,000 steps of batch 512, learning rate $2 \times 10^{-3}$, seed 0). Real
output (run 2026-12):

```text
linear alpha_bar  t=1: 0.9999, t=100: 0.8970, t=250: 0.5241, t=500: 0.0786, t=750: 0.0034, t=900: 0.0003, t=1000: 0.0000
cosine alpha_bar  t=1: 1.0000, t=100: 0.9721, t=250: 0.8470, t=500: 0.4938, t=750: 0.1443, t=900: 0.0241, t=1000: 0.0000
linear schedule, 1000 sampling steps: sample->real 0.0231, real->sample 0.0231
linear schedule,  100 sampling steps: sample->real 0.0238, real->sample 0.0226
linear schedule,   20 sampling steps: sample->real 0.0371, real->sample 0.0301
cosine schedule, 1000 sampling steps: sample->real 0.0196, real->sample 0.0214
cosine schedule,  100 sampling steps: sample->real 0.0200, real->sample 0.0224
cosine schedule,   20 sampling steps: sample->real 0.0204, real->sample 0.0253
```

The linear rows at 1,000 and 100 steps reproduce the lab exactly (same model, seed and sampler), which checks the
script. Real-versus-real is 0.0148 / 0.0205 for reference.

**Reading it.** The linear schedule destroys the signal early: $\bar\alpha$ is already 0.08 at $t = 500$ and 0.003 at
$t = 750$, so the last few hundred steps all look like pure noise and the network learns little from them, while the
low-noise end changes fast. The cosine schedule falls slowly at both ends and roughly linearly in the middle ($\bar\alpha$
0.49 at $t = 500$), so the noise levels are spread more evenly over the steps. Two consequences in the numbers:

- At full length the cosine model is slightly better (0.0196 against 0.0231 sample → real), with the same training
  budget: fewer of its training steps are wasted on indistinguishable high-noise levels.
- **Striding hurts the cosine schedule much less.** At 20 steps the linear model drifts off the moons (0.0371) while
  the cosine one barely changes (0.0204). Each 50-step jump of the linear schedule near the data end changes
  $\bar\alpha$ by a large factor, so one Gaussian step describes it badly; the cosine schedule's jumps are more even.
  This is one seed on a toy: a strong answer says the direction is clear (the 20-step gap is large) and the 1,000-step
  difference is small enough to need more seeds.

Plot: `outputs/g1_4_ex2/alpha_bar_linear_vs_cosine.png`, the linear curve dropping to near 0 by $t \approx 600$, the
cosine curve an S-shape reaching 0 only at $t = 1000$.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| Cosine schedule correct ($f(0)$ normalization, $\beta$ clipped at 0.999, $\bar\alpha$ rebuilt from the clipped $\beta$s) | 3 |
| The $\bar\alpha_t$ plot for both schedules | 2 |
| Same model, budget and seed for both; sampled at 1,000, 100 and 20 strided steps; the lab's two distances | 3 |
| Explains the result through how fast $\bar\alpha_t$ falls, using the measured numbers, without overclaiming | 4 |

**Likely mistakes:**

- Forgetting to divide by $f(0)$, so $\bar\alpha_0 \ne 1$ and the first step already removes signal.
- Not clipping $\beta$ near $t = T$, where $1 - \bar\alpha_t/\bar\alpha_{t-1}$ approaches 1 and the last steps blow up.
- Comparing schedules with different seeds or training steps, or on one sampling-step count only.
- Declaring a winner from one seed and differences in the third decimal; the honest conclusion may be "no clear
  difference on this toy".

## Exercise 3 (think)

**Solution.** 40 s for 1,000 calls is 40 ms per call; the budget is 2 s at p95, so about 50 calls at today's speed,
fewer once queueing and the decoder are counted. Options:

1. **A few-step sampler on the same model** (DDIM, DPM-Solver-style ODE solvers): 20–50 calls, a day or two of work,
   usually a small quality loss. First thing to try; it may meet the budget alone.
2. **Latent diffusion**: run the denoiser in a VAE's latent space (8× smaller per side for typical image VAEs): far
   cheaper per call, but it means retraining or adopting a pretrained latent model (weeks of work or a licence
   question), plus a decoder pass.
3. **Engineering on the same model**: fp16/bf16, compiled or fused kernels, a faster GPU, batching concurrent
   requests. Cheap to try; 1.5–3× typical (VERIFY on your hardware); batching helps throughput more than one user's
   latency.
4. **Distillation** to a few-step or one-step student (progressive, consistency or adversarial distillation): the
   largest speedup, but a research-grade training project, with a risk of less variety and artifacts.
5. **A smaller network** (fewer channels, pruning): linear speedup, visible quality loss.
6. **Product changes**: stream a low-step preview and refine, generate asynchronously and notify, cache popular
   requests. Changes the requirement rather than the model.

*Measuring quality before shipping:* fix a set of a few hundred representative prompts (or conditions) and seeds;
generate with the 1,000-step baseline and each candidate; compute a validated metric (a Fréchet distance in a suitable
feature space, with the same sample size) and a prompt-adherence score; run a blind side-by-side human preference test
against the baseline with a pre-registered threshold (for example, the candidate is not preferred less than 45% of the
time, with a confidence interval); check failure categories by hand (artifacts, text, hands); and measure p50/p95
latency and cost per image under realistic concurrency on the target hardware. Ship behind a canary (J2.4).

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Computes the call budget (about 50 calls at 40 ms) | 1 |
| At least four distinct options with a realistic cost for each (quality, effort, money) | 4 |
| A quality-measurement plan: fixed prompts and seeds, a validated metric, a blind human comparison with a threshold | 2 |
| Latency measured at p95 under load on the target hardware, and a staged rollout | 1 |

**Likely mistakes:**

- "Just stride the sampler to 50 steps": the ancestral DDPM sampler degrades much more under striding than DDIM-style
  samplers on the same model (the lab's 10-step result).
- Quoting average latency when the requirement is p95.
- Judging quality by looking at a handful of images.

## Scoring

Total 32 pts. Pass ≥ 70% (23 pts). Topic ids to revisit for each lost criterion: Exercise 1 →
[G1.4](../../../lessons/G/g1_4_diffusion_ddpm.md), [A5.2](../../../lessons/A/a5_2_common_distributions.md). Exercise 2 →
[G1.4](../../../lessons/G/g1_4_diffusion_ddpm.md). Exercise 3 → [J2.4](../../../lessons/J/j2_4_deployment.md),
[I4.3](../../../lessons/I/i4_3_cost_latency.md).
