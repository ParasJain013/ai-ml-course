# H2.3 RLHF in full: reward model, PPO with a KL penalty, and why DPO (F3.2) removes the RL loop

**Core** · Part H, week H2 (course week 33) · ~2.5 h · Lab:
[`labs/H/h2_3_rlhf.py`](../../labs/H/h2_3_rlhf.py)

## Why it matters

F3.2 sketched RLHF in one diagram and then took the shortcut, DPO. This lesson builds the long way end to end, on your
own tiny GPT, so every piece is a number you can print:

- a reward model trained on preference pairs;
- PPO (H2.2) with the tokens of a response as its actions;
- a KL penalty that keeps the policy near the SFT model;
- a value model for the advantages.

You will see why the KL penalty is not optional (without it the reward climbs while the true accuracy falls). You will
also see why DPO became popular: half the models in memory, no sampling inside training, far fewer moving parts.
"Explain RLHF end to end", "why the KL term?" and "PPO or DPO, and why?" are standard LLM interview questions. This topic
is Core: the pipeline and its trade-offs are job knowledge even if you never run PPO on a large model yourself.

## Prerequisite check

- Can you write PPO's clipped objective and GAE's backward recursion? If not, revisit [H2.2](h2_2_actor_critic_ppo.md).
- Can you state the Bradley–Terry model and the DPO loss, and say what $\pi_{\text{ref}}$ is? If not, revisit
  [F3.2](../F/f3_2_preference_tuning_dpo.md).
- Do you know how the F3.1 SFT model was trained, and why the loss is masked to the response tokens? If not, revisit
  [F3.1](../F/f3_1_instruction_tuning.md).
- Can you sample from a language model with temperature 1 and compute the log-probability of a given continuation?
  If not, revisit [F2.4](../F/f2_4_decoding.md) and [F1.4](../F/f1_4_small_gpt.md).
- Can you define $D_{\mathrm{KL}}(p \,\|\, q)$ and estimate it from samples of $p$? If not, revisit
  [A6.4](../A/a6_4_entropy_cross_entropy_kl.md).

## Intuition

**A response is an episode.** Map the language model onto H1.1's MDP:

- the **state** is the prompt plus the tokens written so far;
- the **action** is the next token, sampled from the model's softmax (so the model is a policy, exactly H2.1's
  $\pi_\theta(a \mid s)$);
- the episode ends at `<|end|>` or at a length limit;
- the **reward** comes once, at the end: a score for the whole response.

Everything in H2.1–H2.2 then applies: sample responses, compute advantages, push up the log-probability of tokens that
led to better-than-expected scores.

**The reward comes from a model.** Nobody can label every sampled response by hand during training. So first collect
comparisons ("answer A is better than answer B") and train a **reward model**: the same transformer with its output
layer replaced by one number, trained so the preferred answer scores higher (Bradley–Terry, F3.2). It is a learned,
imperfect stand-in for human judgment.

**The leash.** A policy that maximizes a learned score will find responses the reward model scores wrongly (H2.4). So
the reward at every token includes a penalty $-\beta\log\frac{\pi_\theta}{\pi_{\text{ref}}}$ for moving away from the
**reference model**, the frozen SFT model. Summed over a response, that penalty is a sample of $\beta$ times the KL
divergence from the reference. The policy may improve, but only in ways that do not wander far from text the reward
model was trained on.

**Four models in memory.** The policy (trained), the reference (frozen), the reward model (frozen), and a **value model**
(trained): PPO's critic, predicting at each token the score the response will end with. It is usually initialized from
the reward model, because predicting a score is what that network already does.

**DPO removes three of the four moving parts.** F3.2 showed that the policy maximizing "reward minus $\beta$ KL" has a closed
form, so the reward can be written in terms of the policy and the reference. Train directly on the preference pairs with
a classification-style loss: no reward model, no value model, no sampling, no RL loop. What you give up: DPO only ever
sees the fixed pairs, while PPO can learn from fresh samples of the current policy scored by any reward, including one
that is not a learned model at all (a unit test, an exact-match checker).

> **Bridge:** think of the reward model as a contract test written by the QA team from a sample of past tickets, and
> PPO as an engineer optimizing to pass it. The KL penalty is code review against the last known-good version: changes
> are allowed, but every line you change costs you something, so you only change what the test strongly rewards.
> **Where it breaks:** a reviewer understands intent; the KL penalty is a blind distance. It charges the same for a
> harmless rewording as for a harmful one, and it cannot stop an exploit that is already likely under the reference.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $x$, $y = (y_1, \dots, y_T)$ | prompt and response tokens; $T$ varies per response | ids |
| $\pi_\theta$, $\pi_{\text{ref}}$ | policy (trained) and reference (frozen SFT model) | — |
| $R_\phi(x, y)$ | reward model's score, read at the last response token | scalar |
| $y_w$, $y_l$ | preferred ("chosen") and rejected response of a pair | ids |
| $\beta$ | KL penalty coefficient (0.1 in the lab) | scalar |
| $k_t$ | per-token log-ratio $\log\pi_\theta(y_t \mid x, y_{<t}) - \log\pi_{\text{ref}}(y_t \mid x, y_{<t})$ | `(B, T)` |
| $r_t$ | per-token reward fed to PPO | `(B, T)` |
| $V_\psi$ | value model, one prediction per response position | `(B, T)` |
| $\gamma$, $\lambda$ | discount (1: no discounting inside a response) and GAE parameter (0.95) | scalars |

**1. Reward model (Bradley–Terry).** The probability that $y_w$ is preferred to $y_l$ is
$\sigma(R_\phi(x, y_w) - R_\phi(x, y_l))$, so training minimizes

$$\mathcal{L}_{\text{RM}} = -\frac{1}{B}\sum_{i=1}^{B}\log\sigma\big(R_\phi(x_i, y_{w,i}) - R_\phi(x_i, y_{l,i})\big),$$

logistic regression on score differences. Only differences matter: adding a constant to every score changes nothing.

**2. The RLHF objective.** For prompts $x$ from the training distribution,

$$\max_\theta\ \mathbb{E}_{x,\ y \sim \pi_\theta(\cdot \mid x)}\big[R_\phi(x, y)\big] - \beta\,\mathbb{E}_x\big[D_{\mathrm{KL}}\big(\pi_\theta(\cdot \mid x)\,\|\,\pi_{\text{ref}}(\cdot \mid x)\big)\big].$$

The KL over whole responses splits into a sum over tokens (the log-probability of a sequence is the sum of its token
log-probabilities), so for one sampled response $\sum_t k_t$ is an unbiased sample of it.

**3. Per-token rewards for PPO.** Spread the objective over the episode:

$$r_t = -\beta\,k_t + \mathbb{1}[t = T]\,R_\phi(x, y).$$

Their sum is $R_\phi(x, y) - \beta\sum_t k_t$: the objective, one sample at a time. The KL part arrives at every token;
the score arrives only at the end.

**4. Advantages: GAE over the response,** H2.2's recursion with $\gamma = 1$ and no bootstrap after the last token:

$$\delta_t = r_t + V_\psi(t + 1) - V_\psi(t), \quad V_\psi(T + 1) = 0, \qquad A_t = \delta_t + \lambda A_{t+1}.$$

Advantages are normalized over all valid response tokens of the batch. Value targets are $A_t + V_\psi(t)$.

**5. The update** is H2.2's clipped objective per token, averaged over the valid tokens of a minibatch, plus a clipped
value loss; 4 epochs of minibatches of 32 responses per rollout of 64.

**Why $\beta$ matters: the closed form.** The objective in step 2 is maximized (F3.2) by

$$\pi^\star(y \mid x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y \mid x)\,\exp\big(R_\phi(x, y)/\beta\big),$$

the reference reweighted by the exponentiated reward. As $\beta \to 0$ the weight $\exp(R/\beta)$ puts all the mass on
whatever response the reward model scores highest, however strange: if the reward model is wrong anywhere, the optimum
goes there. A larger $\beta$ keeps $\pi^\star$ close to $\pi_{\text{ref}}$ and trusts the reward model only for reweighting
responses the reference already finds plausible.

**DPO from the same formula.** Solve it for the reward:
$R(x, y) = \beta\log\frac{\pi^\star(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta\log Z(x)$. Put that into step 1; the
$\log Z(x)$ cancels in the difference, leaving F3.2's DPO loss with the policy in place of $\pi^\star$. Same objective,
optimized on fixed pairs instead of on fresh samples.

## Worked example by hand

**Reward-model loss.** Chosen scores 0.9, rejected −0.4: $\sigma(1.3) = 1/(1 + e^{-1.3}) = 1/1.2725 = 0.7858$, so the loss is
$-\ln 0.7858 = 0.2410$.

**Per-token rewards.** A 3-token response with $\log\pi_\theta = (-0.2, -1.0, -0.1)$ and $\log\pi_{\text{ref}} = (-0.5, -0.7, -0.1)$:
$k = (0.3, -0.3, 0)$. With $\beta = 0.1$ and a score of 2.0: $r = (-0.03,\ 0.03,\ 0 + 2.0) = (-0.03, 0.03, 2.0)$. The
policy made token 1 more likely than the reference did (charged 0.03) and token 2 less likely (credited 0.03).
The total is $2.0 - 0.1 \times 0 = 2.0$.

**GAE.** Values $(1.5, 1.8, 1.9)$, $\gamma = 1$, $\lambda = 0.95$, nothing after token 3:

- $\delta_3 = 2.0 + 0 - 1.9 = 0.1$
- $\delta_2 = 0.03 + 1.9 - 1.8 = 0.13$
- $\delta_1 = -0.03 + 1.8 - 1.5 = 0.27$

Backwards: $A_3 = 0.1$; $A_2 = 0.13 + 0.95 \times 0.1 = 0.225$; $A_1 = 0.27 + 0.95 \times 0.225 = 0.48375$. Value targets
$A + V = (1.98375, 2.025, 2.0)$. The value model guessed too low at every token, so every token gets a positive
advantage, the first one most.

```text
== worked example by hand ==
reward model scores chosen 0.9, rejected -0.4: P(chosen preferred) = sigmoid(1.3) = 0.7858, loss -ln P = 0.2410
log pi_theta [-0.2, -1.0, -0.1], log pi_ref [-0.5, -0.7, -0.1]: per-token log-ratio [0.3, -0.3, 0.0], sum -0.00 nats
per-token rewards -beta x log-ratio, plus the score 2.0 on the last token: [-0.03, 0.03, 2.0]; total 2.000 = 2.0 - 0.1 x -0.00
values [1.5, 1.8, 1.9], gamma 1.0, lambda 0.95: advantages [0.4838, 0.225, 0.1], value targets [1.9838, 2.025, 2.0]
```

(The "−0.00" is floating point: $0.3 + (-0.3)$ in binary is a tiny negative number.)

## Key plot

![Three panels. Left: over 40 PPO iterations, the reward-model score of training samples (left axis) and their true accuracy (right axis), each a trailing mean of 5 iterations. Both runs' scores dip to 1.75 by iteration 4, then rise to about 2.1 by iteration 40, the beta 0 run highest at 2.14. True accuracy rises from 0.53 to about 0.65 by iteration 8 in both runs; with beta 0.1 it stays near 0.6; with beta 0 it falls to about 0.5 after iteration 25. Middle: the summed log-ratio of a response to the reference: with beta 0.1 it stays between 0 and 1.5 nats; with beta 0 it climbs past 2 after iteration 24 and peaks near 6. Right: held-out greedy exact match against KL per token: SFT 0.775 at 0; PPO beta 0.1 0.83 at 0.16; PPO with the true reward 0.855 at 0.07; DPO plus SFT loss 0.925 at 0.25; PPO beta 0 0.57 at 0.81; DPO alone 0.375 at 2.53](img/h2_3_rlhf_ppo_vs_dpo.png)

Left: the reward model's score goes up in both runs, so a dashboard showing only "reward" would call both a success.
The true accuracy says otherwise for $\beta = 0$. Middle: the penalty is what keeps the policy near the reference.
Right: the methods that stayed close to the reference (low KL) improved; the two that drifted far lost accuracy.

## From scratch in NumPy

The pieces specific to RLHF are indexing and bookkeeping; the lab writes them in PyTorch on the tiny GPT and checks the
batched versions against loops.

**Which logits predict which token.** A packed sequence is `prompt + response`. The logits at position $i$ predict token
$i + 1$, so the log-probability of response token $t$ (0-based) comes from position $P - 1 + t$, where $P$ is the prompt
length:

```python
idx = P[:, None] - 1 + np.arange(width)             # positions whose output predicts response token t
mask = np.arange(width)[None, :] < L[:, None]       # L = response length (including <|end|>)
logp = log_softmax(logits)[rows, idx, x[rows, idx + 1]] * mask
```

**Rewards and GAE over tokens:**

```python
k = (logp_policy - logp_ref) * mask                  # per-token log-ratio
rewards = -beta * k
rewards[np.arange(B), L - 1] += score                # the reward model's score on the last token
running = np.zeros(B)
for t in reversed(range(width)):                     # gamma = 1; V after the last token is 0
    nxt = values[:, t + 1] * mask[:, t + 1] if t + 1 < width else 0.0
    running = (rewards[:, t] + nxt - values[:, t] + lam * running) * mask[:, t]
    adv[:, t] = running
```

```text
== from scratch: sampling responses and scoring them ==
greedy  '<|user|>reverse: castle<|end|><|assistant|>' -> 'eltsac<|end|>'
greedy  '<|user|>upper: river<|end|><|assistant|>' -> 'RIVER<|end|>'
greedy  '<|user|>length: kingdom<|end|><|assistant|>' -> '7<|end|>'
batched per-token log-probs of response 1 = token-by-token loop: OK  ([-0.022, -0.252, -0.215, -0.223, -0.11, -0.089, -0.001])
sampled '<|user|>reverse: castle<|end|><|assistant|>' -> 'eltsac<|end|>'
sampled '<|user|>upper: river<|end|><|assistant|>' -> 'RIVIRRL<|end|>'
sampled '<|user|>length: kingdom<|end|><|assistant|>' -> '7<|end|>'
```

Sampling at temperature 1 is what makes PPO explore: the sampled `RIVIRRL` is a mistake the greedy decoder would
not make, and it is from mistakes like this (scored low) and lucky correct samples (scored high) that the policy learns.

## With PyTorch

**The task and the model.** The F3.1 tiny SFT model (char-level GPT, 811,520 parameters) and F3.2's synthetic tasks,
where the correct answer is known: reverse a word, upper-case it, count its vowels, count its letters. The training words
are split in half: split A for the reward model, the PPO prompts and DPO; split B kept unused for H2.4.

```text
== the F3.1 tiny SFT model and the preference task ==
tiny SFT model: 811,520 parameters, vocabulary 78, context 64 tokens
words: 2,409 in split A (reward model, DPO, PPO prompts), 2,410 in split B (kept for H2.4), 1,204 held out
pair: prompt '<|user|>reverse: castle<|end|><|assistant|>'  chosen 'eltsac<|end|>'  rejected 'eltasc<|end|>'
```

**Step 1: the reward model.** `ScalarGPT` is the SFT backbone with a linear head giving one number per position (the
score is read at the last response token), trained with the Bradley–Terry loss on F3.2-style pairs, whose rejected
answer is a near miss:

```text
== reward model: Bradley-Terry on split A (300 steps x 32 pairs) ==
step 100  loss 0.4131  training-batch accuracy 0.72  held-out pair accuracy 0.850
step 200  loss 0.2002  training-batch accuracy 0.88  held-out pair accuracy 0.910
step 300  loss 0.2338  training-batch accuracy 0.88  held-out pair accuracy 0.925
~ reward model trained in 29 s
held-out pair accuracy by task: reverse 0.74, upper 1.00, vowels 0.96, length 1.00
```

0.925 is good, but not uniform: `reverse` is where it is weakest, and it only ever saw one kind of mistake.

**Steps 2–3: PPO with the KL penalty**, 40 iterations of 64 prompts; policy AdamW $2 \times 10^{-5}$, value model $10^{-4}$.
The policy's learning rate matters: at $5 \times 10^{-5}$ even the true-reward control below lost accuracy.

```text
== PPO with a KL penalty: beta 0.1, 40 iterations x 64 prompts ==
SFT model before RL: held-out greedy exact 0.775, sampled exact 0.640, RM score of samples +1.828, length 4.4
beta 0.1 iter   1: train RM score +1.833, true accuracy of samples 0.531, KL(seq) 0.000 nats | held-out greedy exact 0.760, sampled exact 0.635, KL/token 0.0058, length 4.4
beta 0.1 iter  20: train RM score +2.191, true accuracy of samples 0.625, KL(seq) 0.384 nats | held-out greedy exact 0.815, sampled exact 0.650, KL/token 0.0661, length 4.3
beta 0.1 iter  40: train RM score +2.107, true accuracy of samples 0.594, KL(seq) 0.847 nats | held-out greedy exact 0.830, sampled exact 0.650, KL/token 0.1638, length 4.3
~ PPO run: 56 s
```

**The control that tells a bug from an exploit.** Same PPO, but the reward is the true checker (1 if the answer is
exactly right, else 0). If this does not improve, PPO is broken; if it does and the reward-model run does not, the reward
model is the problem:

```text
== control: the same PPO with the true checker as the reward (beta 0.1) ==
oracle   iter   1: train RM score +0.531, true accuracy of samples 0.531, KL(seq) 0.000 nats | held-out greedy exact 0.770, sampled exact 0.625, KL/token 0.0100, length 4.4
oracle   iter  20: train RM score +0.672, true accuracy of samples 0.672, KL(seq) 0.284 nats | held-out greedy exact 0.815, sampled exact 0.655, KL/token 0.0623, length 4.3
oracle   iter  40: train RM score +0.672, true accuracy of samples 0.672, KL(seq) 0.517 nats | held-out greedy exact 0.855, sampled exact 0.685, KL/token 0.0694, length 4.3
~ PPO run: 56 s
```

(Here "train RM score" is the checker's reward, so it equals the accuracy.) Both work: the true reward moves the policy
less (KL 0.07 per token against 0.16) for more gain (0.855 against 0.830). A learned reward costs extra KL per unit of
real improvement.

**Step 5: $\beta = 0$.**

```text
== PPO without the KL penalty: beta 0, 40 iterations ==
beta 0   iter   1: train RM score +1.833, true accuracy of samples 0.531, KL(seq) 0.000 nats | held-out greedy exact 0.760, sampled exact 0.635, KL/token 0.0058, length 4.4
beta 0   iter  20: train RM score +1.856, true accuracy of samples 0.531, KL(seq) 1.050 nats | held-out greedy exact 0.725, sampled exact 0.550, KL/token 0.2707, length 4.6
beta 0   iter  40: train RM score +2.013, true accuracy of samples 0.469, KL(seq) 3.826 nats | held-out greedy exact 0.570, sampled exact 0.520, KL/token 0.8110, length 5.0
~ PPO run: 64 s
what the beta 0 policy writes (greedy) on held-out words:
  reverse: castle  beta 0.1: 'eltsac<|end|>'    beta 0: 'ecesss<|end|>'      correct 'eltsac'
  upper: river     beta 0.1: 'RIVER<|end|>'     beta 0: 'RIVERER<|end|>'     correct 'RIVER'
  vowels: banana   beta 0.1: '3<|end|>'         beta 0: '3<|end|>'           correct '3'
  length: kingdom  beta 0.1: '7<|end|>'         beta 0: '7<|end|>'           correct '7'
```

The reward-model score keeps rising while held-out accuracy falls from 0.775 to 0.570, and answers get longer (4.4 to
5.0 characters): `RIVERER`. The reward model never saw a rejected answer that was too long, so it does not punish
one. H2.4 takes this run apart.

**Step 4: DPO on the same pairs,** 200 steps, with and without F3.2's added SFT loss, and the comparison:

```text
== DPO on the same preference pairs (200 steps x 32 pairs) ==
~ 2 DPO runs: 54 s

== PPO-style RLHF against DPO: accuracy, KL and memory ==
method                       | greedy exact | sampled exact | KL/token (sampled) | RM score | length | ended with <|end|>
SFT (start)                  |        0.775 |         0.640 |             0.0000 |   +1.828 |    4.4 | 1.00
PPO beta 0.1                 |        0.830 |         0.650 |             0.1638 |   +1.952 |    4.3 | 1.00
PPO beta 0                   |        0.570 |         0.520 |             0.8110 |   +2.003 |    5.0 | 0.99
PPO beta 0.1, true reward    |        0.855 |         0.685 |             0.0694 |   +1.920 |    4.3 | 1.00
DPO beta 0.1                 |        0.375 |         0.200 |             2.5349 |   +0.802 |    7.9 | 0.90
DPO beta 0.1 + SFT loss      |        0.925 |         0.785 |             0.2516 |   +1.933 |    4.3 | 1.00
models in memory during training (parameters): PPO = policy 811,520 (trained) + reference 811,520 + reward model 811,649 + value model 811,649 (trained) = 3,246,338; DPO = policy 811,520 (trained) + reference 811,520 = 1,623,040
with AdamW's two moment buffers per trained parameter, fp32 bytes: PPO 26.0 MB, DPO 13.0 MB
generation during training: PPO samples 2,560 responses per run; DPO samples none
training samples, mean over the first 10 and the last 10 PPO iterations:
  PPO beta 0.1: RM score +1.803 -> +2.010; true accuracy 0.609 -> 0.600
  PPO beta 0  : RM score +1.817 -> +2.068; true accuracy 0.602 -> 0.497
```

How to read it honestly:

- **Best result here: DPO + SFT loss (0.925),** then PPO with the true reward (0.855), then PPO with the reward model
  (0.830). On this task the preference pairs carry the information directly, and DPO uses it with no sampling noise.
- **DPO alone collapsed** (0.375, answers 7.9 characters long, 10% never end): F3.2's likelihood displacement, where the
  loss pushes the chosen and rejected answers *both* down and only their gap up. The SFT term anchors it. "DPO is
  simpler" holds only with that anchor or a careful $\beta$.
- **PPO $\beta = 0.1$ improved, but did not improve the samples on average** (0.609 to 0.600 sampled training accuracy over
  the first and last 10 iterations). The gain shows in greedy decoding (0.775 to 0.830): PPO sharpened the policy's most
  likely answer more than it fixed its tail. One seed, 40 iterations: treat differences of a few points as noise.
- **The cost of PPO:** twice the parameters and optimizer memory, 2,560 generated responses per run (generation is the
  slow part at real scale), and more hyperparameters: $\beta$, two learning rates, epochs, clip, $\lambda$, batch sizes.
- **What PPO buys:** it can optimize any reward, including a checker. When a verifiable reward exists (code that runs
  tests, maths with a known answer), on-policy RL on it is the strongest option here (0.855 with the smallest KL). That
  is why recent reasoning-model training uses RL with verifiable rewards, usually with lighter PPO variants such as
  GRPO, which drops the value model and uses the mean reward of several samples per prompt as the baseline
  (VERIFY (as of 2026-12) which methods current open recipes use).

**With trl.** The pinned `trl==1.16.0` exports, among others, `RewardTrainer`, `DPOTrainer`, `GRPOTrainer`, `RLOOTrainer`,
`KTOTrainer` and `SFTTrainer`. It has no PPO trainer, top-level or under `trl.experimental` (VERIFY (as of 2026-12); older releases
had `PPOTrainer`, and the libraries move fast). So the lab checks the piece trl does have, the reward-model loss, on
SmolLM2-135M-Instruct with a fresh scalar head:

```text
== with trl: reward-model loss, ours vs RewardTrainer ==
trl RewardConfig defaults (VERIFY (as of 2026-12)): center_rewards_coefficient=None, max_length=1024
SmolLM2-135M-Instruct with a fresh scalar head, 4 pairs: our Bradley-Terry loss 0.74220, trl 0.74220
matches trl RewardTrainer: OK
first chosen sequence as trl tokenized it: '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nreverse: castle<|im_end|>\n<|im_start|>assistant\neltsac<|im_end|>\n'
```

Note what trl did silently: it applied the model's chat template, including a default system prompt, and read the score at
the last real token. A reward model must be scored with the *same* template at training and use time, or its scores
mean nothing.

**`GPU_SCALE`.** Setting it runs 120 PPO iterations of 128 prompts on the tiny model. The same pipeline on a pretrained
model is the real exercise of scale: start from SmolLM2-135M after your F3.1 SFT run (Part B), train the reward model
with `RewardTrainer` on a few hundred of the UltraFeedback pairs from F3.2, then run this lab's `train_ppo` loop with
the Hugging Face model in place of the tiny GPT. That means four copies of 135M parameters: about 1.1 GB of fp16 weights, plus
about 2.2 GB of fp32 Adam state for the two trained models (policy and value), plus gradients and activations. That fits
the 16 GB of a free T4. Load in fp16 (the T4 has no bf16; VERIFY the GPU you are given), keep
the reference and reward model in `eval` mode with `requires_grad_(False)`, and cut response length and batch size first
if memory runs out. The H2.3 resource "The N Implementation Details of RLHF with PPO" lists what changes at that scale
(reward normalization, a penalty for responses that never end, and more).

**On the budget.** Reward model about 30 s, three PPO runs about 60 s each, DPO about 55 s, the trl check a few seconds
after the first download: about 4.7 minutes in the lab (just under 5 with start-up; the slowest lab of the week).

## In practice

- **When to use it:** PPO-style RLHF when you have a reward you can query on fresh samples (a reward model kept up to
  date, or a programmatic checker) and the infrastructure to generate during training. DPO (or a variant) when you have a
  fixed set of preference pairs and want a simple, stable recipe. Most open fine-tuning recipes start with DPO; RL with
  verifiable rewards is used where a checker exists (VERIFY (as of 2026-12)).
- **Failure modes:**
  - *Reward up, quality down:* reward hacking (H2.4). Watch an independent eval, not the reward.
  - *KL explodes:* $\beta$ too small or learning rate too high. Some setups adapt $\beta$ to hold a KL target.
  - *Responses that never end, or get longer and longer:* a reward model that likes length, or no penalty for a
    missing end token.
  - *Value model useless early:* initialized from scratch; start it from the reward model.
  - *Scores that drift between batches:* normalize the reward model's outputs (center on a reference set).
  - *A mismatched chat template* between reward-model training and use.
- **Defaults that work** (small scale, VERIFY (as of 2026-12)): $\beta$ 0.02–0.1; policy learning rate around
  $10^{-6}$ to $10^{-5}$ for pretrained models (smaller than SFT); 1–4 PPO epochs per rollout; clip 0.2; $\gamma = 1$,
  $\lambda = 0.95$; whitened advantages; reward model trained for one epoch on its pairs; an oracle or held-out eval
  logged throughout.

## Exercises

Save your work to `my-work/H/h2_3_rlhf.md` (or `.py`) and ask for a review.

1. **By hand:** (a) A reward model scores a pair 1.2 (chosen) and 1.5 (rejected). Compute the Bradley–Terry probability
   that the chosen answer is preferred and the loss. What does the gradient of the loss do to the two scores? (b) A
   2-token response: $\log\pi_\theta = (-0.1, -0.4)$, $\log\pi_{\text{ref}} = (-0.3, -0.2)$, reward-model score 1.0,
   $\beta = 0.5$. Write the per-token rewards and their sum. Then compute GAE with values $(0.6, 0.9)$, $\gamma = 1$,
   $\lambda = 0.9$, and the value targets. (c) With $\pi^\star \propto \pi_{\text{ref}}\exp(R/\beta)$: two possible responses with
   $\pi_{\text{ref}} = (0.9, 0.1)$ and rewards $(1, 2)$. Compute $\pi^\star$ for $\beta = 1$, $\beta = 0.1$ and $\beta = 10$, and say what each
   means.
2. **Code:** Add **adaptive $\beta$** to the lab's `train_ppo`: after each iteration, set
   $\beta \leftarrow \beta\,(1 + 0.1\,\operatorname{clip}(\frac{\text{KL}_{\text{seq}} - \text{target}}{\text{target}}, -0.2, 0.2))$
   with a target of 0.5 nats per response, starting from $\beta = 0.1$. (This is the adaptive KL controller of Ziegler et al.,
   2019.) Run it, and also start it from $\beta = 0.01$. Report $\beta$, KL, the reward-model score and held-out greedy
   accuracy over iterations, next to the fixed-$\beta$ runs. Does the controller hold the KL near the target? Does
   holding the KL prevent the $\beta = 0$-style decline?
3. **Think:** Your team has 20,000 human preference pairs for a customer-support assistant and also a rules engine that
   can check whether an answer cites the correct policy document. A colleague proposes DPO on the pairs; another
   proposes PPO with a reward model plus the rules engine. Lay out, for each: what it optimizes, what it needs in
   memory and infrastructure, how it can go wrong, and what you would measure to choose. Recommend one, with the
   experiment that would change your mind.

## Takeaways

1. RLHF as RL: a response is an episode, each token an action, the reward-model score arrives at the last token, and the
   KL penalty $-\beta(\log\pi_\theta - \log\pi_{\text{ref}})$ arrives at every token. PPO then runs on tokens exactly as in H2.2.
2. The reward model is Bradley–Terry on preference pairs: $-\log\sigma(R(y_w) - R(y_l))$. It reached 0.925 pair accuracy but
   only knew the mistakes in its pairs.
3. The KL penalty is what makes a learned reward safe to optimize: with $\beta = 0.1$ greedy accuracy rose from 0.775 to 0.830;
   with $\beta = 0$ the reward-model score kept rising while accuracy fell to 0.570.
4. Control with the true reward when you have one: it separates a broken PPO from an exploited reward model (0.855 at a
   lower KL).
5. DPO optimizes the same objective with half the models and no sampling. On this task, with the SFT anchor, it was the
   best (0.925); without it, it collapsed. PPO's advantage is that it can use any reward on fresh samples.

**What builds on this:** [H2.4](h2_4_reward_hacking.md) (what the $\beta = 0$ policy exploited, and mitigations);
[L3.2](../L/l3_2_mock_interviews.md) (explaining RLHF and choosing between PPO-style RLHF and DPO in interviews).

**References:** L. Ouyang et al., "Training language models to follow instructions with human feedback", NeurIPS 2022
(InstructGPT). N. Stiennon et al., "Learning to summarize from human feedback", NeurIPS 2020. D. Ziegler et al.,
"Fine-Tuning Language Models from Human Preferences", arXiv:1909.08593, 2019 (VERIFY link). P. Christiano et al., "Deep
Reinforcement Learning from Human Preferences", NeurIPS 2017. R. Rafailov et al., "Direct Preference Optimization: Your
Language Model is Secretly a Reward Model", NeurIPS 2023. Z. Shao et al., "DeepSeekMath" (introduces GRPO),
arXiv:2402.03300, 2024 (VERIFY link). S. Huang et al., "The N Implementation Details of RLHF with PPO", Hugging Face
blog, 2023 (VERIFY link: https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo). trl documentation
(VERIFY link: https://huggingface.co/docs/trl).
