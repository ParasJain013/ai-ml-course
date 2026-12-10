# P10 reference notes and rubric

Brief: [`projects/P10/BRIEF.md`](../../../projects/P10/BRIEF.md). These notes are for the reviewer. The learner chooses
the dataset, model sizes and compute, so there is no single right number; the review checks that the metric was
validated before use, that the comparison is fair, and that the conclusion follows from the evidence.
[`reference_p10.py`](reference_p10.py) is a real CPU run of the whole project at small scale on Fashion-MNIST (harness,
validation, VAE with a β ablation, DDPM with a step ablation); use its numbers for plausibility, not equality.

## What a strong submission looks like

- **The split is fixed and the test split is never trained on.** A seed, written class counts, and the test split
  used only as the "real" side of every Fréchet distance and for the classifier's accuracy. Generators trained on the
  training split only.
- **A judge classifier with a stated accuracy** (a two-convolution CNN reaches 0.85 in 3 epochs on 20,000 Fashion-MNIST images, higher with
  longer training) and a fixed penultimate layer (64–256 features).
- **A Fréchet distance written from the formula**, with `scipy.linalg.sqrtm`, the imaginary part dropped and said so,
  covariances with `rowvar=False`, and **the same number of generated images for every row** (at least 2,000). Strong
  submissions show they know the estimate is biased by sample size (for example, real-vs-real at 500 and at 2,000
  images).
- **A validation table run before any generator is scored**, with real-vs-real near zero, blur getting worse with
  strength, and noise far worse, plus a sentence on whether the ordering is what a person would expect. Strong
  submissions add a "one class only" row: real images of a single class score badly even though every image is
  perfect, which is the metric detecting missing variety.
- **Entropy *and* a class histogram** for every model: low entropy only says images look like *some* class.
- **Both models trained on the same data, sampled fairly**: fixed seeds, the same sample count, samples from the VAE's
  *prior* (not reconstructions of test images, which would flatter it), the DDPM sampler settings stated.
- **A comparison table with timing**: parameters, training time and hardware, sampling time per image measured on the
  same machine.
- **An ablation with a trade-off sentence**: DDPM sampling steps (quality against time) or VAE β (sharpness and
  variety against reconstruction).
- **A conclusion tied to the objectives**: the VAE's per-pixel likelihood and KL make it blurry but fast and stable;
  the DDPM's many denoising steps give sharper samples at a much higher sampling cost; any metric caveat backed by a
  sample grid.
- **"This is not FID"**, in those words or close.
- **A model card with a real misuse section**: what generated images of this kind could and could not be misused for
  (a garment or digit generator is low-risk; the same methods at scale enable deepfakes and non-consensual imagery),
  what provenance and watermarking can and cannot prove (G2.4), and the dataset licence.

## Reference approach and expected numbers

Run 2026-12 on the authoring laptop (CPU, on battery, so timings are about 2× slower than on mains power). Fashion-MNIST,
20,000 training images, the judge trained for 3 epochs, every row scored on 2,000 images against a 5,000-image
reference half of the test split.

Judge CNN test accuracy **0.8512** (3 epochs on 20,000 images; longer training on all 60,000 images should give more).

| Images scored (2,000 each) | Fréchet | Mean entropy (nats) | Largest class share |
|---|---|---|---|
| Real, the other test half | 0.91 | 0.368 | 14.3% |
| Real, training images | 0.80 | 0.369 | 12.4% |
| Real, Gaussian blur σ = 1 | 174.87 | 0.775 | 20.7% |
| Real, Gaussian blur σ = 2 | 387.58 | 1.276 | 24.9% |
| Uniform noise | 547.29 | 0.819 | 93.2% |
| Gaussian noise | 492.91 | 0.860 | 97.0% |
| Real, one class only (trousers) | 784.74 | 0.154 | 91.6% |
| VAE ($k = 16$, β = 0.5), prior samples | 176.41 | 1.138 | 24.5% |
| VAE (β = 1) | 169.81 | 1.089 | 23.3% |
| VAE (β = 4) | 191.73 | 1.072 | 18.3% |
| DDPM (161,409 params, 1,500 steps of batch 64), 100 sampling steps | 79.26 | 0.920 | 18.6% |
| DDPM, 20 sampling steps | 119.38 | 1.022 | 20.9% |

Timing on that laptop (battery): VAE (648,016 parameters) trained in 16–24 s per β and samples in about 0.002 ms per
image; the DDPM trained in 215 s and samples in 65 ms per image at 100 steps and 13 ms at 20 steps, roughly 30,000 times
slower than the VAE at 100 steps. `scipy.linalg.sqrtm` warned once that a product of covariances was singular; the
real part was used, and the real-versus-real rows near 1 show it did no harm here. A submission should mention such a
warning, not hide it.

What the reference run shows, and what a good report says about it:

- The metric passes validation: real-versus-real (0.8–0.9) is about 200 times smaller than the mildest blur, blur
  gets worse with strength, and noise is far off. Note that noise scores *better* than the one-class row (785) and
  only slightly worse than σ = 2 blur: this Fréchet score punishes missing variety heavily, which is what lets it catch
  mode collapse. Note also that noise gets a *lower* entropy than strong blur and a 93–97% single-class share: the
  judge calls noise confidently one class. Entropy alone would not have flagged it.
- The DDPM beats the VAE clearly on the Fréchet score (79 against 170 at its best β) with a quarter of the
  parameters, and its samples are sharper; the VAE's prior samples score about like σ = 1 blur, which matches how they
  look. The VAE wins on sampling cost by four orders of magnitude and trains faster.
- Ablations: 20 DDPM steps lose a lot (119 against 79) for a 5× speedup. β = 1 was best for the VAE; β = 4 lowers the
  largest-class share (more even classes) but scores worse overall, the usual sharpness-for-regularity trade.

What to expect from the learner's own runs:

- **Validation:** real-versus-real a small fraction of every corruption; blur and noise far above it; the one-class row
  well above real-versus-real. If real-versus-real is not clearly the smallest, the harness is wrong (features from
  the wrong layer, images in a different range from the classifier's training, or a covariance of the wrong
  orientation).
- **VAE versus DDPM:** the reference DDPM won clearly, but an undertrained or buggy DDPM can lose to the VAE; what matters is that the
  learner reports what they measured and explains it. The DDPM is always orders of magnitude slower to sample.
  With `GPU_SCALE` settings the DDPM should win clearly on the Fréchet score.

## Rubric

| Criterion | Weight | Full marks | Partial | Zero |
|---|---|---|---|---|
| Fixed split; judge classifier | 10 | Seeded split with class counts; test split never trained on; CNN accuracy reported; penultimate layer named | Split fixed but generators or classifier touched the test split for tuning | No fixed split, or generators trained on test images |
| Fréchet distance and entropy | 15 | Formula implemented correctly (sqrtm, real part, `rowvar=False`), same sample count everywhere, entropy and class histogram | Correct formula but varying sample counts, or entropy without the histogram | Wrong formula, or library FID called and presented as their own metric |
| Metric validated before use | 20 | Real-vs-real, two blur strengths and noise, run before scoring models; ordering checked and discussed; sample-size effect noted | Validation run but incomplete (one blur level) or after the models were scored | No validation |
| Models trained and sampled fairly | 15 | Same split; VAE samples from the prior; DDPM sampler stated; fixed seeds; same sample count | One unfairness (reconstructions instead of prior samples, different sample counts) | Models not comparable |
| Comparison table, timing and ablation | 15 | Fréchet, entropy, largest class share, parameters, training time and hardware, sampling time per image; one ablation with a trade-off sentence | Table missing timing or the ablation | No comparison table |
| Honest conclusion with a metric caveat | 15 | Says which model wins on which measure and why, in terms of the objectives; one metric caveat backed by a grid; "not FID" | Correct ranking but no mechanism, or a caveat without evidence | Claims not supported by the numbers |
| Reproducibility and model card | 10 | `evaluate.py` reproduces every number; no data or weights committed; model card with a concrete misuse section and the licence | Model card thin or misuse section generic | Missing |

Pass ≥ 70%.

## Common mistakes and how to spot them in a review

- **Scoring the VAE on reconstructions.** Reconstructions of test images look much better than prior samples and score
  close to real data. Look for `vae(x)` instead of `vae.dec(torch.randn(...))` in the sampling code.
- **Different sample sizes per row.** A Fréchet distance on 500 samples is larger than on 2,000 from the same model;
  comparing them ranks sample sizes, not models. Check that `N_GEN` is one constant.
- **Images in the wrong range for the judge.** The DDPM works in $[-1, 1]$; the classifier was trained on $[0, 1]$. A
  missing `(x + 1) / 2` makes every DDPM number terrible. Check the conversion and that samples are clipped.
- **Features from the logits instead of the penultimate layer.** Ten logits carry much less information than 128
  features and make every distance small. Check which layer `features()` returns.
- **Complex numbers from `sqrtm`.** Taking `abs()` or the norm of a complex result instead of the real part, or not
  noticing a large imaginary part (a sign of near-singular covariances from too few samples).
- **Reading entropy as quality.** A model that draws one perfect class has low entropy and terrible variety. The
  class histogram and the one-class validation row catch it.
- **Timing on different hardware** or including the first, warm-up call. Time several batches after one warm-up.
- **Calling it FID.**

## Production questions to ask in the review

- Your metric uses a classifier trained on this dataset. What would you use for a domain with no labels, and how would
  you validate it?
- A product manager wants one number on a dashboard for "image quality". What do you give them, and what do you warn
  them about?
- The DDPM takes this long per image on this hardware. What would you change to serve 10 images per second, and what
  would it cost in quality?
- Someone asks to train the same model on photos of people scraped from the web. What questions do you ask before
  starting (consent, licence, misuse), and what would your model card have to say?
- How would you detect that a generator is memorizing training images, and why does it matter?
