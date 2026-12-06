# Training Compute-Optimal Large Language Models (Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, et al., 2022)

Read in week 22 with F2.3. Link: arXiv 2203.15556, https://arxiv.org/abs/2203.15556 (VERIFY link); published at
NeurIPS 2022. Time: ~1.5 h. Known as the "Chinchilla paper", after the model it trained.

## Why read it

Before this paper, the field followed Kaplan et al. (2020): when compute grows, spend most of it on a bigger model and
train every model on about 300 billion tokens. Hoffmann et al. re-ran the scaling study more carefully, with over 400
models, and reached a different answer: model size and training tokens should grow in *equal* proportion. They tested
the claim by training Chinchilla, 70B parameters on 1.4T tokens. It used the same compute as their own 280B Gopher and
beat it on almost every benchmark. The paper changed how models are sized and why data became the bottleneck. It is
also a model of how to run a careful empirical study: three independent methods, a test at full scale, and stated
limitations. Interviewers expect you to know the 20-tokens-per-parameter rule, where it comes from, and why
production models now train well past it.

## Before you start

- [F2.3](../lessons/F/f2_3_scaling_laws.md): power laws, the Kaplan and Chinchilla forms, isoFLOP curves and the
  compute-optimal derivation. Do the lesson and its lab first: the lab is a toy version of Approaches 1–3.
- [F2.2](../lessons/F/f2_2_pretraining.md): $C \approx 6ND$, perplexity and bits per byte.
- [C3.2](../lessons/C/c3_2_lr_schedules.md): cosine learning-rate schedules, needed for the paper's main argument
  against Kaplan.
- [A6.2](../lessons/A/a6_2_confidence_intervals_bootstrap.md): the bootstrap, for the intervals in Table 2.

## How to read it

1. **Read closely, Section 1 and Figure 1, with Table 1.** The claim, the three approaches in one picture, and the
   models (GPT-3, Gopher, MT-NLG, …) all trained on about 300B tokens.
2. **Read closely, Section 2's paragraph on Kaplan et al.** The two reasons the results differ. This is the
   paragraph interviewers ask about.
3. **Read closely, Sections 3.1–3.3 with Figures 2–4.** The three approaches. For each, write down what was trained,
   what was measured and what was fitted. Read footnotes 4–7, which carry the schedule argument.
4. **Read, Section 3.4 with Tables 2 and 3.** The exponents and their bootstrap intervals, and the tokens needed for
   each model size.
5. **Skim, Section 4.1 and Table 4.** What changed between Gopher and Chinchilla besides size: AdamW, the tokenizer,
   the precision of the optimizer state.
6. **Read Section 4.2.1–4.2.2, skim the rest of 4.2.** Language modelling, with the authors' own caution about
   leakage, and MMLU (Table 6).
7. **Read closely, Section 5.** The limitations.
8. **Appendix, as needed:** B (cosine cycle length, Figure A1), D.2 (equation 10 with the fitted constants), D.4 (the
   head-to-head against Kaplan's recommendation at $10^{21}$ FLOPs).

## Key ideas

- **The question:** for a fixed compute budget $C \approx 6ND$, which $N$ (parameters) and $D$ (training tokens)
  minimize the final pretraining loss?
- **Three approaches, one answer:**
  - (1) Train a set of model sizes for several token counts and take the lowest loss at each $C$.
  - (2) IsoFLOP profiles: for 9 fixed budgets, vary $N$ and find each valley.
  - (3) Fit $\hat L(N, D) = E + A/N^\alpha + B/D^\beta$ to all runs.

  They give $N_{\text{opt}} \propto C^{a}$ with $a = 0.50$, $0.49$ and $0.46$, against Kaplan's 0.73. Parameters and
  tokens should grow about equally.
- **The schedule matters:** a cosine schedule that is longer than the run overstates the loss at intermediate points.
  Kaplan's fixed-schedule setup therefore understated the value of more data and favoured big models. Each run's
  cosine cycle should match its token count.
- **The consequence:** existing large models were over-sized for their budget. Gopher's budget ($5.76\times10^{23}$
  FLOPs) should have gone to a ~67B model on ~1.5T tokens. Approach 1 puts the optimum near 20 tokens per parameter
  at these scales.
- **The test:** Chinchilla (70B, 1.4T tokens) against Gopher (280B, 300B tokens) at the same compute. Chinchilla wins
  on nearly every task, for example MMLU 67.6% against 60.0% (5-shot), and it is 4× cheaper to serve.
- **Data becomes the bottleneck:** a compute-optimal 1T-parameter model would need over 20T tokens, so dataset size,
  quality and decontamination matter as much as model engineering.

## The one equation or figure to understand

Equation 2 (Section 3.3) with the fitted constants of equation 10 (Appendix D.2), and its minimizer, equation 4:

$$\hat L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta},\quad E = 1.69,\ A = 406.4,\ B = 410.7,\ \alpha = 0.34,\ \beta = 0.28;
\qquad N_{\text{opt}}(C) = G\left(\frac{C}{6}\right)^{\frac{\beta}{\alpha+\beta}},\ G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha+\beta}}.$$

Make sure you can:

1. Say what each term means: the irreducible entropy of text, the shortfall of a finite model, and the shortfall of
   finite training.
2. Derive equation 4 by substituting $D = C/(6N)$ and setting the derivative in $N$ to zero (the F2.3 lesson does it
   step by step).
3. Compute the predicted losses of Gopher (1.993) and Chinchilla (1.937) and the fit's own optimum for that budget.
4. Explain why the fit (Approach 3) gives a smaller $N_{\text{opt}}$ than Approaches 1 and 2.

Then look at Figure 3 (left). Each curve is one budget. Its valley is the compute-optimal size, and the valleys
moving right as the budget grows is the whole result.

## Questions while reading

Answer these in `my-work/papers/2022_chinchilla.md`; the reference answers are in `answers/papers/2022_chinchilla.md`.

1. (Section 1, Table 1) What trend in large-model training do the authors criticize? List the models of Table 1 with
   their sizes and token counts, and compute Gopher's tokens per parameter.
2. (Section 2, the paragraph on Kaplan et al.) Give the two reasons the authors' conclusions differ from Kaplan's.
   Explain the first in your own words: why does reading a long cosine run at an intermediate token count
   overestimate the loss, and which direction does that push the conclusion?
3. (Section 3.1, Figure 2, footnote 4) Describe Approach 1: what was trained, how the lowest-loss envelope was built,
   and what was fitted. What do the authors note about where the selected points lie within each run, and what does
   that suggest about choosing a training length?
4. (Section 3.2, Figure 3) Describe Approach 2. How do they find the minimum of each isoFLOP curve, how many budgets
   do they use, and what size and token count does it give for Gopher's budget?
5. (Section 3.3 and Appendix D.2) Explain the three terms of equation 2. Why do they fit $\log \hat L$ to $\log L$
   with a Huber loss rather than a squared error? Why does Approach 3 predict smaller models at large budgets than
   the other two (Section 3.4)?
6. (Section 3.4, Tables 2 and 3) Give the three approaches' exponents with their bootstrap intervals, and compare them
   with Kaplan's. Using Table 3, how many tokens would a compute-optimal 175B or 280B model need, and how does that
   compare with what those models were trained on?
7. (Sections 4.1–4.2) Besides size and tokens, what else changed between Gopher and Chinchilla? Why do the authors
   say the language-modelling comparison needs caution, and which results do they put more weight on? Give the MMLU
   numbers.
8. (Section 5) What limitations do the authors state? For each, say whether later practice has made it matter more
   or less.

## What changed since

VERIFY (as of 2026-12): token counts and model sizes of recent models are reported in their technical reports and
change quickly; check them before quoting.

- **Kept:** the idea of compute-optimal sizing, isoFLOP analysis as the standard method, $C \approx 6ND$, matching the
  schedule to the run, and the conclusion that earlier models were under-trained. "About 20 tokens per parameter"
  became the common shorthand.
- **Inference changed the objective.** Compute-optimal minimizes *training* compute. Models that serve many requests
  are deliberately trained far past it, on hundreds or thousands of tokens per parameter (the LLaMA papers argued
  this explicitly, VERIFY), because a smaller model is cheaper for every token served (F2.3, exercise 3).
- **The fit was re-examined.** Besiroglu et al. (2024), "Chinchilla Scaling: A replication attempt" (arXiv 2404.10102,
  VERIFY), reconstructed the data from the paper's figures and reported that the Approach 3 fit was inconsistent with
  Approaches 1 and 2, and had implausibly narrow intervals. Their refit agreed better with the other approaches. Treat
  equation 10's constants as approximate.
- **Data limits:** with high-quality text running short, Muennighoff et al. (2023) studied repeating data and found a
  few epochs nearly as good as fresh tokens. That is the multi-epoch regime the paper left for future work.
- **Beyond dense transformers:** mixture-of-experts models, distillation from larger models and synthetic data change
  what "parameters" and "tokens" cost, so the simple $N$–$D$ trade-off is one input among several.

## Connection to the course

- [F2.3](../lessons/F/f2_3_scaling_laws.md): the lesson is built on this paper. Your lab reproduces Approaches 1 and 2
  on toy models and shows why $E$ is hard to fit.
- [F2.2](../lessons/F/f2_2_pretraining.md): $6ND$, bits per byte (the paper reports The Pile in bits per byte), and
  decontamination (the authors' own caution about leakage).
- [F2.5](../lessons/F/f2_5_efficient_attention.md) and [F2.4](../lessons/F/f2_4_decoding.md): serving cost per token, which is
  why production models leave the compute-optimal point.
- [I4.3](../lessons/I/i4_3_cost_latency.md): the cost argument from the user's side.
- P6: sizing your GPT's training run before you start.
