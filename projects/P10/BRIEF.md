# P10 Generative model: VAE versus DDPM with a validated quality metric

Part G · starts week 30 · due course week 31 · GPU: helpful (the DDPM's `GPU_SCALE` run; the CPU default works) ·
~4.5 h of project time

## The goal

Train two generative models on the same small image dataset, a VAE (G1.2) and a DDPM (G1.4), and answer one question
with evidence: *which model is better, on which measure, and why?* Before comparing anything you build and validate an
evaluation harness: a small CNN classifier trained on the real data, a Fréchet distance between Gaussians fitted to its
penultimate-layer features of real and generated images, and the classifier's prediction entropy on generated samples.
You prove the metric works (real versus real scores near zero; noise and blur score clearly worse, in a sensible order)
before you let it rank your models. You report quality, variety, model size, training time and sampling time per image,
one ablation, and a model card with a misuse section.

## Why it matters for the job

Generative models are judged by numbers that are easy to compute and easy to fool. An interviewer learns more from how
you *measure* a generator than from how pretty your samples are: did you check what the metric does on garbage, did
you compare like with like, did you notice when a model makes good samples of only some classes? This project shows
you can build an evaluation before trusting it (the same habit as the golden sets of I2.4 and the frozen eval sets of
P9), reason about the speed-quality trade-off between a one-pass and an iterative sampler, and write honestly about what
a generated-image system could be misused for.

## Data

- **Fashion-MNIST** (Xiao, Rasul, Vollgraf, 2017; MIT licence, VERIFY), the default. 60,000 training and 10,000 test
  grayscale 28×28 images of 10 clothing classes. Download with `torchvision.datasets.FashionMNIST(root="data/fashion_mnist",
  download=True)`, as in G1.1.
- **MNIST** (LeCun, Cortes, Burges; VERIFY licence), if you want to reuse the G1.4 lab as it is. Fashion-MNIST is
  harder and gives more room to see differences; choose it unless your CPU budget is tight.
- **CIFAR-10** (Krizhevsky, 2009; VERIFY licence), 32×32 colour, only if you will do the `GPU_SCALE` runs on Colab or
  Kaggle. Expect the CPU defaults to give unrecognizable CIFAR samples.

Fix the split at M1 and never change it: the training split trains the classifier and both generators; the **test
split is held out for the metric's reference statistics** (the "real" side of every Fréchet distance) and for the
classifier's accuracy. Data goes in `data/`; never commit data, checkpoints or weights.

## Milestones

| Milestone | Week | Deliverable | Hours |
|---|---|---|---|
| M1 Evaluation harness and VAE | 30 | `my-work/P10/harness.py`: the classifier, its test accuracy, `frechet_distance()` and `prediction_entropy()`; a validation table (real-vs-real, blur, noise) run and saved; `vae.py` trained on the split, with a sample grid and its scores | 1.5 |
| M2 DDPM, comparison and model card | 31 (due) | `ddpm.py` trained on the same split; `REPORT.md` with the comparison table, sample grids, the ablation and the conclusion; `MODEL_CARD.md` | 3 |

Commit after each milestone.

## Requirements

1. **One fixed split.** Training and test images chosen once at M1, with a seed; the class counts of each written in
   `REPORT.md`. Generators never see the test split.
2. **A judge classifier.** A small CNN (your D1.2 code) trained on the training split, with its test accuracy reported.
   Its penultimate layer (the features before the final linear layer) has a fixed width, for example 64 or 128.
3. **A Fréchet distance you wrote yourself.** Fit a Gaussian (mean $\boldsymbol\mu$, covariance $\boldsymbol\Sigma$) to the
   features of each image set and compute $d^2 = \|\boldsymbol\mu_r - \boldsymbol\mu_g\|^2 + \operatorname{Tr}\big(\boldsymbol\Sigma_r +
   \boldsymbol\Sigma_g - 2(\boldsymbol\Sigma_r\boldsymbol\Sigma_g)^{1/2}\big)$ with `scipy.linalg.sqrtm` (drop the tiny imaginary part
   it may return, and say so). Always use the **same number of generated images** (at least 2,000; more if you can
   afford it) for every number you compare, because the estimate depends on the sample size.
4. **Prediction entropy**, and a class histogram. For each generated image, the entropy of the classifier's predicted
   distribution (low means the classifier is confident the image is some class); report the mean. Also report the
   histogram of predicted classes: entropy says whether images look like *some* class, the histogram says whether all
   classes appear (mode collapse shows up there).
5. **Validate the metric before using it.** On the test split, report the Fréchet distance and mean entropy for: two
   disjoint real halves (real versus real), real versus blurred real (a Gaussian blur, at least two strengths), and
   real versus Gaussian noise images. The validation passes if real-versus-real is far smaller than every corruption
   and stronger blur scores worse than weaker blur. If it does not pass, fix the harness before going on, and say what
   you fixed.
6. **The VAE** (M1): your G1.2 VAE retrained on this dataset, latent size and β stated, samples drawn from the prior
   $\mathcal{N}(\mathbf{0}, \mathbf{I})$. Report its Fréchet distance, mean entropy and class histogram on the same number of
   samples as everything else.
7. **The DDPM** (M2): your G1.4 DDPM (U-Net with a timestep embedding, $\boldsymbol\epsilon$-prediction, ancestral sampler)
   trained on the same split, CPU default or `GPU_SCALE`, with the settings stated.
8. **The comparison table:** for each model, Fréchet distance, mean entropy, largest class share, number of parameters,
   training time and hardware, and sampling time per image (measured, same hardware). Sample grids of 64 images from
   each, generated from fixed seeds.
9. **One ablation:** the number of DDPM sampling steps (for example 1,000, 100 and 20 by striding) *or* β for the VAE
   (for example 0.5, 1, 4), with the metric for each setting and a sentence on the trade-off.
10. **The conclusion:** which model is better on which measure and *why*, in terms of what each model optimizes (G1.2,
    G1.4). Include at least one way your metric could be misleading here, with evidence (for example a sample grid that
    the metric ranks differently from your eye).
11. **Not FID.** Say explicitly that this score is not FID: published FID uses Inception-v3 features and large sample
    sets, so your numbers are only comparable with each other.
12. **Model card** (`[RAI]`, STYLE_GUIDE 6.10, adapted for a generator): intended use, out-of-scope uses, data and
    licence, metrics, known limitations, and a **misuse section**: what generated images of this kind could be misused
    for, and what does and does not change at the scale of real image generators (deepfakes, consent, provenance and
    watermarking, which G2.4 covers).

## Deliverables

In `my-work/P10/`:

- `harness.py` (data split, classifier training, `frechet_distance`, `prediction_entropy`, the validation table)
- `vae.py`, `ddpm.py` (training and sampling; checkpoints saved under `data/p10/`, not committed)
- `evaluate.py` (loads the saved samples or checkpoints and reproduces every number in the report)
- `REPORT.md` with the split, the validation table, the comparison table, sample grids (`vae_samples.png`,
  `ddpm_samples.png`), the ablation and the conclusion
- `MODEL_CARD.md`
- No data, checkpoints or weights in git.

## How it is graded

The rubric and scoring guide are in `answers/projects/P10/REFERENCE.md`. Criteria and weights:

| Criterion | Weight |
|---|---|
| Fixed split; judge classifier trained and reported | 10 |
| Fréchet distance and entropy implemented correctly | 15 |
| Metric validated (real-vs-real, blur, noise) before use | 20 |
| VAE and DDPM trained correctly and sampled fairly (same sample count, fixed seeds) | 15 |
| Comparison table, timing and the ablation | 15 |
| Honest conclusion tied to what each model optimizes, with a metric caveat backed by evidence | 15 |
| Reproducibility and model card with a misuse section | 10 |

Pass ≥ 70%.

## Stretch goals

- **CLIP zero-shot** (bonus, after G2.2): classify the dataset's test split zero-shot with a pretrained CLIP using at
  least two prompt templates ("a photo of a {class}", "a black and white photo of a {class}"), and compare with your
  judge classifier's accuracy.
- Add a precision-and-recall pair for generators: for each generated image, is its nearest real feature vector close
  (precision); for each real image, is its nearest generated one close (recall). Compare with the single Fréchet number.
- Run the DDPM with `GPU_SCALE` settings and an exponential moving average of the weights, and report how much the
  metric moves.
- Make the DDPM class-conditional (the first half of G2.4) and report the per-class metric.

## Topics used

G1.1, G1.2, G1.4, D1.2, D2.4, F1.2, A5.2, A6.4, B4.6, C4.1, C4.2, I2.4
