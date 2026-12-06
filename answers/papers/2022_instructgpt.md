# Answer notes: Training language models to follow instructions with human feedback (Ouyang et al., 2022)

Guide: [`papers/2022_instructgpt.md`](../../papers/2022_instructgpt.md). The answers follow the section and figure
numbers of arXiv 2203.02155 (v1). Numbers quoted from the paper should be checked against the PDF (VERIFY): they
orient a review, they are not to be memorized. When reviewing a learner's answers, check the reasoning, not the
wording. Notation as in F3.2: $\pi$ a policy (the language model as a distribution over responses), $r_\theta$ the
reward model, $\beta$ the KL coefficient.

## 1. The headline result (Section 1, Figure 1)

Labelers preferred the outputs of the **1.3B InstructGPT** model to those of the **175B GPT-3**, a model with over 100
times more parameters, on prompts from the API. Figure 1 compares GPT-3, GPT-3 with a few-shot prompt, SFT, PPO and
PPO-ptx at 1.3B, 6B and 175B. Each point is the **win rate against the 175B SFT model**: how often labelers preferred
that model's output over the 175B SFT output for the same prompt.

**What a strong answer adds:** "preferred" is a human judgment on this prompt distribution, not a benchmark score.
The 1.3B model is not more knowledgeable than GPT-3; it uses what it knows in the format users want. Post-training
changes behaviour far more cheaply than pretraining changes capability (Section 5.1).

## 2. The three steps and their data (Figure 2, Sections 3.1–3.2)

| Step | Input | Output | Size (VERIFY, appendix table) |
|---|---|---|---|
| 1. SFT | Prompts with demonstrations written by labelers | The SFT model $\pi^{\text{SFT}}$ | about 13k training prompts |
| 2. Reward model | Prompts with $K$ = 4–9 model outputs ranked by labelers | $r_\theta(x, y)$, a scalar | about 33k prompts |
| 3. RL (PPO) | Prompts only; the policy samples responses, $r_\theta$ scores them | $\pi^{\text{RL}}_\phi$ (InstructGPT) | about 31k prompts |

The prompts came from the OpenAI API's Playground (users of earlier InstructGPT versions, with personal information
filtered out and limits per user) and from labelers, who wrote prompts to bootstrap the first models. The RL prompts
come only from the API because step 3 is meant to optimize for the real distribution of user requests. Steps 1–2
needed labeler-written prompts to start, before an instruction-following model existed for users to try.

**What a strong answer adds:** step 3 needs no new human labels; the reward model stands in for the labelers. That is
what makes RL scale, and it is also why the reward model's blind spots matter (question 4, H2.4).

## 3. The reward model (Section 3.5)

**Size:** 6B. The authors report that 175B reward models were unstable to train and less suitable as the value
function during RL, and that 6B saved compute.

**Loss for one prompt** $x$ with $K$ ranked responses: for every pair $(y_w, y_l)$ where $y_w$ was ranked above
$y_l$,

$$\mathcal{L}(\theta) = -\frac{1}{\binom{K}{2}}\, \mathbb{E}_{(x, y_w, y_l)}\Big[\log\sigma\big(r_\theta(x, y_w) - r_\theta(x, y_l)\big)\Big].$$

This is the Bradley–Terry model of F3.2: the probability that $y_w$ beats $y_l$ is $\sigma$ of the reward difference.

**One batch element per prompt.** The $\binom{K}{2}$ comparisons from one prompt are highly correlated: each response
appears in $K - 1$ of them. Shuffled into the dataset as independent examples, each response would be seen $K - 1$
times in one epoch, and the authors report the model overfit. Grouping them uses one forward pass per response ($K$
passes rather than $2\binom{K}{2}$) and sees each comparison once.

**What a strong answer adds:**

- The loss depends only on reward *differences*, so $r_\theta$ is defined only up to a constant. The authors add a
  bias so that labeler demonstrations score 0 on average before RL.
- Rankings are cheaper and more consistent to collect than absolute scores. That is why preference data is pairwise.

## 4. The RL objective (Section 3.5)

$$\text{objective}(\phi) = \mathbb{E}_{(x, y) \sim \pi^{\text{RL}}_\phi}\Big[r_\theta(x, y) - \beta\log\frac{\pi^{\text{RL}}_\phi(y\mid x)}{\pi^{\text{SFT}}(y\mid x)}\Big] + \gamma\,\mathbb{E}_{x \sim \mathcal{D}_{\text{pretrain}}}\big[\log\pi^{\text{RL}}_\phi(x)\big]$$

- **Reward term:** make responses the reward model scores highly.
- **KL term:** its expectation under the policy is $\beta\, D_{\mathrm{KL}}(\pi^{\text{RL}}_\phi \| \pi^{\text{SFT}})$. It
  keeps the policy close to the SFT model, where the reward model's training data lives. Without it, the policy finds
  text the reward model scores wrongly (reward over-optimization).
- **Per token:** $\log\pi(y \mid x) = \sum_t \log\pi(y_t \mid x, y_{<t})$, so the penalty splits into one term per
  generated token. PPO can then assign credit per step (it treats each token as an action, H2.3).
- **Pretraining term (PPO-ptx):** keeps the log-likelihood of pretraining text high.

The **alignment tax** is the performance regression on public NLP datasets (the paper lists SQuAD, DROP, HellaSwag and
WMT 2015 French→English, VERIFY) caused by RL fine-tuning. $\gamma > 0$ mixes in pretraining gradients and removes most
of the regression without hurting the labelers' preference.

**What a strong answer adds:** the KL term can be read as the reward the policy pays for leaving the SFT model, so
$\beta$ is a dial between "do what the reward model likes" and "stay as you were". DPO (F3.2) keeps exactly this
objective without the $\gamma$ term.

## 5. SFT for 16 epochs (Section 3.5)

The SFT models overfit on *validation loss* after 1 epoch. Training longer still improved the reward model's score of
their outputs and the labelers' preference ratings. The authors choose the checkpoint by **reward-model score on a
validation set**, not by loss.

**What a strong answer adds:** validation loss measures how well the model predicts the labelers' exact
demonstration tokens. What matters is whether its own sampled answers are good, and those are different things: a
model can become more confident (higher loss on held-out demonstrations) and give better answers. In the F3.1 lab,
always look at generated answers, not only the loss curve.

## 6. Generalizing beyond the training labelers; hallucination (Section 4.1, Figures 3–4)

They recruited **held-out labelers** who produced no training data and found they preferred InstructGPT at about the
same rates as the training labelers. They also checked that a reward model trained on one group of labelers predicts
another group's preferences (cross-validation by labeler group), with only a small drop in accuracy.

On closed-domain tasks (summarization, closed QA, where the answer should come only from the input),
**InstructGPT made up information about half as often as GPT-3: about 21% against 41%** (VERIFY).

**What a strong answer adds:** held-out labelers rule out "it learned the taste of 40 specific people", not "it learned
the taste of people like them". The labelers were hired and trained the same way.

## 7. Truthfulness, toxicity, bias (Section 4.2)

- **TruthfulQA:** PPO models give truthful and informative answers about twice as often as GPT-3 (VERIFY the exact
  numbers in Figure 6). Improved.
- **Toxicity** (RealToxicityPrompts): with an instruction to be respectful, InstructGPT produced about 25% fewer toxic
  outputs than GPT-3. Without that instruction there was little advantage, and when asked to be toxic, it complied
  more effectively than GPT-3. Improved only conditionally.
- **Bias** (Winogender, CrowS-Pairs): no significant improvement. Not improved.

**What a strong answer adds:** "follows instructions better" includes following harmful ones. Alignment to the
user's request is not the same as safety, which is why F3.3 tests refusals and I4.1 adds guardrails outside the model.

## 8. Cost and limitations (Sections 5.1–5.3)

**Cost:** training the 175B SFT model took about 4.9 petaflop/s-days and the 175B PPO-ptx model about 60, against
about 3,640 for pretraining GPT-3 (VERIFY): under 2% of pretraining compute.

**Limitations and open questions** (any three):

1. **Who are we aligning to:** about 40 contractors (mostly English-speaking, in the US or Southeast Asia, VERIFY),
   the researchers who wrote the labeling instructions, and the API customers whose prompts were sampled. Not
   "human values" in general.
2. The models still make up facts, follow false premises, hedge too much on simple questions, and struggle with
   instructions that carry several constraints.
3. They follow harmful instructions; the training made the model more helpful to whoever is asking.
4. Data mostly in English; behaviour in other languages is less reliable.
5. Open: how to design an alignment process that is transparent and accountable to the people affected, and how to
   handle disagreement between labelers.

**What a strong answer adds:** limitation 1 maps directly to the data section of a model card (B4.6): who produced
the labels is part of what the model *is*.
