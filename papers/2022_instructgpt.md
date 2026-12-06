# Training language models to follow instructions with human feedback (Long Ouyang, Jeff Wu, Xu Jiang, et al., 2022)

Read in week 23 with F3.2. Link: arXiv 2203.02155, https://arxiv.org/abs/2203.02155 (VERIFY link); published at
NeurIPS 2022. Time: ~1 h, plus ~20 min for the one-page DPO note at the end. Known as the "InstructGPT paper".

## Why read it

GPT-3 (2020) could do many tasks if you wrote the prompt as the start of a document, but it did not follow
instructions: asked a question, it might continue with more questions. This paper describes how OpenAI turned GPT-3
into a model that follows instructions, using the three-stage recipe that every chat assistant has used since in some
form: supervised fine-tuning on demonstrations (SFT), a reward model trained on human rankings, and reinforcement
learning (PPO) against that reward with a penalty for drifting from the SFT model. Its most quoted result is that
people preferred the outputs of a 1.3B tuned model over those of the 175B GPT-3. It also states plainly what the
method did not fix (bias, following harmful instructions, making things up) and whose preferences the model ends up
"aligned" to. Interviewers ask about all three stages, the KL penalty, and the alignment tax.

## Before you start

- [F3.1](../lessons/F/f3_1_instruction_tuning.md): SFT, prompt masking, chat formats. Step 1 of the paper.
- [F3.2](../lessons/F/f3_2_preference_tuning_dpo.md): the Bradley–Terry model, the reward-model loss, the KL penalty,
  and DPO. Do the lesson first; its "math" section is the paper's Section 3.5 in this course's notation.
- [A6.4](../lessons/A/a6_4_entropy_cross_entropy_kl.md): KL divergence.
- [A6.2](../lessons/A/a6_2_confidence_intervals_bootstrap.md): the paper reports win rates with error bars; read them
  as intervals, not points.
- PPO itself is taught in H2.2–H2.3. You do not need it here: treat step 3 as "an RL algorithm that increases the
  reward while the KL term holds the model close to the SFT model".

## How to read it

1. **Read closely, Section 1 with Figures 1 and 2.** The claim, the headline result, and the three-step method in
   one picture. Write down what each of the three boxes produces.
2. **Read, Section 3.1–3.3 and Table 1.** Where the prompts came from (the API and labelers), how many prompts each
   stage used, and the mix of use cases.
3. **Skim, Section 3.4.** Who the labelers were and how they were selected. Come back to it when you reach Section 5.2.
4. **Read closely, Section 3.5.** SFT, the reward model (its size, its loss, why all $\binom{K}{2}$ comparisons from
   one prompt go in one batch), and the RL objective with the KL term and the pretraining mix (PPO-ptx). This is the
   section the F3.2 lesson maps to code.
5. **Read, Section 3.6.** How "aligned" is measured: helpful, honest, harmless, made operational by labeler ratings
   and public datasets.
6. **Read closely, Section 4.1 with Figures 1, 3 and 4.** Preference results, the held-out-labeler check, and the
   hallucination rate on closed-domain tasks.
7. **Read, Section 4.2 with Figures 6–7.** TruthfulQA, toxicity, bias, and the alignment tax on public NLP datasets.
8. **Skim, Section 4.3.** Qualitative generalization and the listed failures.
9. **Read closely, Sections 5.1–5.3.** The cost of alignment compared with pretraining, "who are we aligning to?",
   and the limitations.
10. **Appendix, as needed:** the labeling instructions and the dataset sizes per stage (VERIFY the appendix letters
    in your copy).

## Key ideas

- **Three stages.**
  - (1) SFT: fine-tune GPT-3 on labeler-written demonstrations for prompts.
  - (2) Reward model: labelers rank $K$ outputs for a prompt (4 to 9). A model $r_\theta(x, y)$, shape: one scalar
    per (prompt, response), is trained so that preferred responses score higher:
    $\mathcal{L} = -\mathbb{E}\big[\log\sigma\big(r_\theta(x, y_w) - r_\theta(x, y_l)\big)\big]$ over all pairs from a
    ranking (the Bradley–Terry model of F3.2).
  - (3) RL: optimize the SFT model with PPO to maximize $r_\theta$ minus a per-token KL penalty to the SFT model.
- **The KL penalty** stops the policy from drifting into text the reward model never saw and scores wrongly
  (reward hacking, H2.4). Its coefficient $\beta$ trades reward against staying close to the SFT model.
- **PPO-ptx** adds the pretraining log-likelihood to the objective, to reduce the **alignment tax**: the drop in
  performance on public NLP benchmarks that RL alone caused.
- **Small aligned beats big unaligned on preference.** Labelers preferred 1.3B InstructGPT outputs to 175B GPT-3
  outputs. Post-training changes *how* a model uses what it knows; it is cheap compared with pretraining.
- **Partial gains, stated honestly.** Better truthfulness and fewer made-up facts on closed-domain tasks, fewer toxic
  outputs only when asked to be respectful, no improvement on bias benchmarks, and the model still follows harmful
  instructions when asked.
- **Aligned to whom.** The model reflects a few dozen labelers, the authors' instructions to them, and the API
  customers whose prompts were sampled. That is a design choice, not a neutral fact.

## The one equation or figure to understand

Figure 2 (the three steps), together with the RL objective of Section 3.5. In this course's notation, with $x$ a
prompt from the RL dataset and $y$ a sampled response:

$$\text{objective}(\phi) = \mathbb{E}_{x,\; y \sim \pi^{\text{RL}}_\phi(\cdot \mid x)}\Big[\, r_\theta(x, y) - \beta \log\frac{\pi^{\text{RL}}_\phi(y \mid x)}{\pi^{\text{SFT}}(y \mid x)} \Big] + \gamma\, \mathbb{E}_{x \sim \mathcal{D}_{\text{pretrain}}}\big[\log \pi^{\text{RL}}_\phi(x)\big].$$

Make sure you can:

1. Say what each of $\pi^{\text{RL}}_\phi$, $\pi^{\text{SFT}}$, $r_\theta$, $\beta$ and $\gamma$ is, and which stage
   produced it.
2. Explain why the expectation of the middle term over $y \sim \pi^{\text{RL}}_\phi$ is
   $\beta\, D_{\mathrm{KL}}(\pi^{\text{RL}}_\phi \,\|\, \pi^{\text{SFT}})$ (A6.4), and what happens as $\beta \to 0$
   and as $\beta \to \infty$.
3. Say what $\gamma = 0$ gives (the paper's "PPO" models) and what $\gamma > 0$ gives ("PPO-ptx", the models called
   InstructGPT).
4. Point to where DPO starts: F3.2 shows that, without the $\gamma$ term, the policy that maximizes this objective
   has a closed form, which is what lets DPO skip the reward model and the RL loop.

## Questions while reading

Answer these in `my-work/papers/2022_instructgpt.md`; the reference answers are in
`answers/papers/2022_instructgpt.md`.

1. (Section 1, Figure 1) What is the headline result? Which model sizes are compared, and against which baseline
   are the win rates in Figure 1 measured?
2. (Figure 2, Sections 3.1–3.2) For each of the three steps, what data goes in (who wrote it, roughly how many prompts)
   and what comes out? Why are the prompts of the RL step taken only from the API?
3. (Section 3.5, reward model) Why a 6B reward model rather than 175B? Write its loss for one prompt with $K$ ranked
   responses. Why do the authors put all $\binom{K}{2}$ comparisons from one prompt into a single batch element, and
   what went wrong when they shuffled them as separate examples?
4. (Section 3.5, RL) Write the PPO-ptx objective and explain each term. Why is the KL penalty per token? What is the
   alignment tax, and how does $\gamma$ address it?
5. (Section 3.5, SFT) The authors train SFT for 16 epochs even though validation loss starts rising after 1. Why do
   they say this is fine, and what metric do they use to choose the checkpoint? What does that tell you about
   validation loss as a target for SFT?
6. (Section 4.1, Figures 3–4) How do the authors check that the model is not just fitting the taste of its own
   labelers? What is the hallucination rate on closed-domain tasks for GPT-3 and for InstructGPT?
7. (Section 4.2) Summarize the results on TruthfulQA, on toxicity (with and without a "respectful" instruction), and on
   bias. Which of these improved, and which did not?
8. (Sections 5.1–5.3) How does the compute for alignment compare with pretraining? List three limitations or open
   questions the authors raise, including "who are we aligning to".

## What changed since

VERIFY (as of 2026-12): post-training recipes of current models are only partly published and change quickly; check
technical reports before quoting specifics.

- **Kept:** SFT on demonstrations followed by preference tuning; the Bradley–Terry reward model; a KL anchor to a
  reference model; measuring with human preference win rates; treating the alignment tax as something to measure.
- **DPO replaced PPO for many teams.** Rafailov et al. (2023) showed the same KL-constrained objective can be
  optimized with a classification-style loss on preference pairs, with no reward model and no sampling during
  training. It is simpler and stable, and is widely used for open models (VERIFY which). The note below summarizes it.
- **AI feedback.** Constitutional AI (Bai et al., 2022, arXiv 2212.08073, VERIFY) and "RLAIF" use a model, guided by
  written principles, to produce preference labels, cutting the human labelling cost.
- **RL came back for reasoning.** RL against *verifiable* rewards (unit tests, exact math answers) rather than a
  learned reward model became central for reasoning models from 2024 (for example GRPO, Shao et al., 2024, arXiv
  2402.03300, VERIFY). The KL-to-reference idea is often kept.
- **Evaluation moved on.** Human-preference leaderboards and LLM-as-judge evaluation (Part I) largely replaced the
  paper's labeler setup for quick comparisons, with known biases of their own.

## A one-page note on DPO

*Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (Rafael Rafailov, Archit Sharma,
Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn, 2023). arXiv 2305.18290 (VERIFY link); NeurIPS
2023. Read Sections 1, 4 and 5, and skim the experiments in Section 6.

- **Start from InstructGPT's objective without the pretraining term:** maximize
  $\mathbb{E}[r(x, y)] - \beta\, D_{\mathrm{KL}}(\pi \,\|\, \pi_{\text{ref}})$.
- **Its optimum has a closed form** (Section 4): $\pi^*(y \mid x) = \frac{1}{Z(x)}\pi_{\text{ref}}(y \mid x)\, e^{r(x, y)/\beta}$,
  where $Z(x)$ sums over all responses and cannot be computed.
- **Turn it around:** $r(x, y) = \beta \log\frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$.
  Every policy defines an *implicit reward*.
- **Plug it into Bradley–Terry.** The preference probability depends only on the *difference* of rewards for the same
  prompt, so $\beta \log Z(x)$ cancels. What is left is a loss on the policy alone:
  $\mathcal{L}_{\text{DPO}} = -\log\sigma\big(\beta[\log\tfrac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log\tfrac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}]\big)$.
- **The gradient** (Section 4, "What does the DPO update do?") raises $\log\pi_\theta(y_w|x)$, lowers
  $\log\pi_\theta(y_l|x)$, and weights each pair by $\sigma(\hat r_l - \hat r_w)$: pairs the implicit reward already
  orders correctly get little weight. Without that weight, the authors report, the model degenerates.
- **Experiments** (Section 6): controlled sentiment on IMDb (DPO reaches a better reward-versus-KL trade-off than
  PPO), Reddit TL;DR summarization and Anthropic HH dialogue, judged by GPT-4 with a check against human judgments.
- **What it does not give you:** an explicit reward model to reuse or inspect; exploration (it learns only from the
  fixed pairs it is given); and protection against over-optimizing the preference data, which later work studies
  (IPO, Azar et al., 2023, VERIFY).

## Connection to the course

- [F3.1](../lessons/F/f3_1_instruction_tuning.md): step 1, SFT, on your own tiny GPT and on SmolLM2.
- [F3.2](../lessons/F/f3_2_preference_tuning_dpo.md): the Bradley–Terry loss of step 2 by hand, and DPO implemented
  and checked against `trl`.
- [F3.3](../lessons/F/f3_3_safety_alignment.md): the paper's truthfulness, toxicity and hallucination evaluations,
  done small on your own models.
- [H2.3](../lessons/H/h2_3_rlhf.md): steps 2 and 3 in full, with a reward model and PPO; [H2.4](../lessons/H/h2_4_reward_hacking.md):
  why the KL term is there.
- [I4.1](../lessons/I/i4_1_guardrails.md) and [B4.6](../lessons/B/b4_6_fairness_model_cards.md): "aligned to whom" is
  the same question as "who is in the data" in a model card.
