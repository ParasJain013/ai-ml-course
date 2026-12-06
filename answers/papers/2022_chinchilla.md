# Answer notes: Training Compute-Optimal Large Language Models (Hoffmann et al., 2022)

Guide: [`papers/2022_chinchilla.md`](../../papers/2022_chinchilla.md). The answers follow the section, equation,
table and figure numbers of arXiv 2203.15556v1. Notation as in F2.3: $N$ parameters, $D$ training tokens,
$C \approx 6ND$ FLOPs. Numbers quoted from the paper should be checked against the PDF (VERIFY): they orient a review,
they are not to be memorized. When reviewing a learner's answers, check the reasoning, not the wording.

## 1. The trend they criticize (Section 1, Table 1)

Following Kaplan et al. (2020) and GPT-3's setup, recent large models were made bigger while the training data stayed
at about 300 billion tokens: compute went mostly into parameters. Table 1:

| Model | Parameters | Tokens |
|---|---|---|
| LaMDA | 137B | 168B |
| GPT-3 | 175B | 300B |
| Jurassic | 178B | 300B |
| Gopher | 280B | 300B |
| MT-NLG 530B | 530B | 270B |
| Chinchilla | 70B | 1.4T |

Gopher: $300/280 = $ **1.07 tokens per parameter**. Chinchilla: 20.

**What a strong answer adds:** the paper's claim is not "smaller is better" but "these models are too big *for
their compute budget*". With the same compute, a smaller model trained on more tokens reaches a lower loss.

## 2. Why the results differ from Kaplan's (Section 2)

1. **Fixed training length and schedule.** Kaplan et al. used the same number of tokens and the same learning-rate
   schedule for all models, and read losses at intermediate points of those runs. A cosine schedule set for 130B
   tokens is still at a high learning rate at, say, 30B tokens, so the loss there is *higher* than that of a run whose
   cosine ends at 30B (Figure A1). Those overestimated intermediate losses make training on fewer tokens look worse
   than it is. Equivalently, they make more data look less useful than it is, which pushed the conclusion toward
   "grow the model faster than the data" ($a = 0.73$).
2. **Model sizes.** Most of the paper's models have over 500M parameters, up to 16B, while many of Kaplan's runs were
   under 100M. The authors observe slight curvature in the FLOP–loss frontier (Appendix E), so extrapolating from small
   models misleads.

**What a strong answer adds:** the learner's own F2.3 exercise 2 shows the first effect. Constant-rate checkpoints were
up to 0.13 nats per character worse than runs whose cosine ended at that token count, and the gap grew with $D$.

## 3. Approach 1 (Section 3.1, Figure 2, footnote 4)

They trained models from 70M to over 10B parameters. Each size was trained four times, with the learning rate
decaying 10× over horizons spanning a factor of 16 in tokens. Each training-loss curve was smoothed and interpolated,
giving loss as a function of FLOPs for every run. At 1,500 log-spaced FLOP values they took the run with the lowest
loss (the envelope in Figure 2, left), which gives an $(N, D)$ pair per budget. Power laws $N_{\text{opt}} \propto
C^a$ and $D_{\text{opt}} \propto C^b$ fitted to those pairs give $a = b = 0.50$.

Footnote 4: all selected points lie within the **last 15% of training** of their run. The best loss for $D$ tokens
comes from a run that ends at about $D$, so the cosine cycle should be set to the planned number of tokens before
training starts.

## 4. Approach 2 (Section 3.2, Figure 3)

For **9 fixed budgets** from $6\times10^{18}$ to $3\times10^{21}$ FLOPs, they trained a range of model sizes, each with
the token count that uses up the budget and a cosine cycle matched to it. Final loss against $N$ gives a valley for
each budget. They fit a **parabola** to each isoFLOP curve (in log $N$) and take its minimum as $N_{\text{opt}}(C)$,
then fit power laws across budgets: $a = 0.49$, $b = 0.51$. At Gopher's budget this gives **about 63B parameters and
1.4T tokens** (Figure 3, center and right, in green), which is the Chinchilla configuration.

**What a strong answer adds:** a valley must be visible inside the range of sizes tried (the authors say they made
sure of it). The learner's lab found an interior minimum for only one of its three budgets, and refused to fit the
others.

## 5. Approach 3 (Section 3.3, Appendix D.2)

$\hat L(N, D) = E + A/N^\alpha + B/D^\beta$:

- $E$ is the loss of an ideal generative process, the entropy of natural text, which no model can beat.
- $A/N^\alpha$ is how much a *perfectly trained* model of size $N$ falls short of the ideal (limited capacity).
- $B/D^\beta$ is the shortfall from finite training: a finite number of optimization steps on a finite sample.

Fitting:

- They minimize a **Huber loss** ($\delta = 10^{-3}$) between $\log \hat L$ and $\log L$ with **L-BFGS**, from a grid
  of starting points to avoid local minima.
- The Huber loss is robust to outliers: large residuals count linearly instead of quadratically. The authors found
  this important for predicting held-out points.
- Working in log loss fits *relative* errors, so runs with high and low loss count comparably.

Why smaller models (Section 3.4):

- Low-compute runs ($C \le 10^{21}$) have larger residuals, and the Huber loss treats them as outliers, so the fit
  leans on the high-compute points.
- Combined with the concave (negatively curved) frontier, this predicts a lower $N_{\text{opt}}$ at large budgets:
  $a = 0.46$, and about **40B** parameters for Gopher's budget (Figure 4).
- Equation 10 gives $E = 1.69$, $A = 406.4$, $B = 410.7$, $\alpha = 0.34$, $\beta = 0.28$.

## 6. Exponents and token requirements (Section 3.4, Tables 2 and 3)

| Approach | $a$ (10th–90th percentile) | $b$ |
|---|---|---|
| 1. Minimum over training curves | 0.50 (0.488, 0.502) | 0.50 (0.501, 0.512) |
| 2. IsoFLOP profiles | 0.49 (0.462, 0.534) | 0.51 (0.483, 0.529) |
| 3. Parametric fit | 0.46 (0.454, 0.455) | 0.54 (0.542, 0.543) |
| Kaplan et al. (2020) | 0.73 | 0.27 |

The intervals come from bootstrapping: 80% of the data resampled 100 times. All three exclude Kaplan's 0.73 by a wide
margin. Approach 3's interval is suspiciously narrow, and a later replication questioned it (see the guide's "What
changed since").

Table 3 (Approach 1): a compute-optimal 175B model needs about **3.7T tokens** ($3.85\times10^{24}$ FLOPs), and a 280B
model about **5.9T**. Both were trained on about 300B, so 12–20× too few tokens for their size. (The text of Section 3.4
quotes 4.2T for 175B and 6.8T for 280B. Those figures appear to come from a different estimate than Table 3 (VERIFY
which), but either way the gap is an order of magnitude.)

## 7. What else changed, and how to read the results (Sections 4.1–4.2)

Besides size and tokens, Chinchilla was trained with:

- **AdamW** instead of Adam (better language-modelling loss and fine-tuning results).
- A **SentencePiece tokenizer without NFKC normalisation** (94.15% of tokens shared with Gopher's; better for maths
  and chemistry).
- **bfloat16** forward and backward passes with a **float32 copy** of the weights in the optimizer state.
- A slightly different **mixture of MassiveText**, to supply 1.4T tokens.

So the comparison is not purely about $N$ and $D$. Appendix G measures the optimizer-related changes.

**Caution:** Chinchilla saw 4× more data than Gopher, so train–test leakage may inflate its language-modelling
results (The Pile in bits per byte, Wikitext103 perplexity 7.16 against 7.75). The authors therefore put more weight
on MMLU, BIG-bench, closed-book question answering and common-sense tasks, where leakage is less of a concern.

**MMLU (5-shot, Table 6):** Chinchilla **67.6%** (the abstract says 67.5%), Gopher 60.0%, GPT-3 43.9%. That is +7.6
points over Gopher, and above the experts' forecast for June 2023 (63.4%).

## 8. Limitations (Section 5)

1. **Only two large comparable runs** (Chinchilla and Gopher), with no tests at intermediate scales. *Later:* many open
   model families with published sizes and token counts have filled this in, and mostly confirmed that earlier models
   were under-trained (VERIFY).
2. **The power-law assumption:** they observe concavity in $\log N_{\text{opt}}$ at high budgets, so they may still
   *overestimate* the optimal model size. *Later:* this points the same way as the trend to smaller models trained on
   more tokens.
3. **Less than one epoch** of data in every run. The multi-epoch regime was left for future work. *Later:* it matters
   more, as high-quality text runs short. Muennighoff et al. (2023) found a few repeated epochs nearly as useful as
   new data.
4. **Data quality and leakage:** larger datasets help only if they are high quality, and need careful train–test
   overlap checks. *Later:* central. Pipelines such as the F2.2 lab's (dedup, quality filtering, decontamination) are
   now a main lever.
5. **Ethics and privacy:** trillions of web tokens contain toxic, biased and private text. *Later:* still a
   requirement for data documentation and filtering.

**What a strong answer adds:** the biggest change is one the paper does not list as a limitation. It optimizes
training compute only. Once inference cost counts, the optimal model is smaller and trained longer (F2.3,
exercise 3).
