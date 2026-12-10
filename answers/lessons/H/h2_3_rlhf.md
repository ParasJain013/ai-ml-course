# Answer key: H2.3 RLHF in full: reward model, PPO with a KL penalty, and why DPO (F3.2) removes the RL loop

Lesson: [`lessons/H/h2_3_rlhf.md`](../../../lessons/H/h2_3_rlhf.md)

## Exercise 1 (by hand)

**(a)** $d = 1.2 - 1.5 = -0.3$. $P = \sigma(-0.3) = 1/(1 + e^{0.3}) = 1/2.3499 = $ **0.4256**; loss $= -\ln 0.4256 = $ **0.8544**.
The reward model currently prefers the rejected answer, so the loss is large. Its derivative with respect to the chosen
score is $-(1 - P) = -0.574$ and with respect to the rejected score $+0.574$. Gradient descent therefore *raises* the
chosen score and *lowers* the rejected score by equal amounts. The size $1 - P$ is large exactly when the model is
wrong, and goes to 0 as the pair becomes confidently right.

**(b)** $k = (-0.1 - (-0.3),\ -0.4 - (-0.2)) = (0.2, -0.2)$. With $\beta = 0.5$: $r_1 = -0.5 \times 0.2 = -0.1$; $r_2 = -0.5 \times (-0.2) + 1.0 = 1.1$.
Sum **1.0** ($= 1.0 - 0.5 \times 0$: the two log-ratios cancel).
GAE, $\gamma = 1$, $\lambda = 0.9$: $\delta_2 = 1.1 + 0 - 0.9 = 0.2$; $\delta_1 = -0.1 + 0.9 - 0.6 = 0.2$. $A_2 = 0.2$;
$A_1 = 0.2 + 0.9 \times 0.2 = $ **0.38**. Value targets $(0.38 + 0.6,\ 0.2 + 0.9) = $ **$(0.98,\ 1.1)$**.

**(c)** Weights $\pi_{\text{ref}}\,e^{R/\beta}$, then normalize:

| $\beta$ | weights | $\pi^\star$ | meaning |
|---|---|---|---|
| 1 | $0.9e^{1} = 2.447$, $0.1e^{2} = 0.739$ | **(0.768, 0.232)** | the better response gains (0.1 to 0.23) but the reference still dominates |
| 0.1 | $0.9e^{10} = 19{,}824$, $0.1e^{20} = 4.85 \times 10^{7}$ | **(0.0004, 0.9996)** | almost all mass on the higher reward: trusts the reward model completely |
| 10 | $0.9e^{0.1} = 0.995$, $0.1e^{0.2} = 0.122$ | **(0.891, 0.109)** | barely moves from the reference |

Small $\beta$ means "do whatever the reward model says": right if it is right, reward hacking if it is wrong anywhere.
Large $\beta$ means "stay as you were". The lab's $\beta = 0$ is the limit of the middle row.

**Rubric (9 pts):**

| Criterion | Points |
|---|---|
| (a) probability and loss; gradient directions and size $1 - P$ | 3 |
| (b) per-token rewards with the score on the last token; sum; GAE and value targets | 3 |
| (c) three distributions and a correct reading of $\beta$'s role | 3 |

**Likely mistakes:**

- Taking $\sigma(1.5 - 1.2)$: the sign of the difference must be chosen minus rejected.
- Putting the score on the first token or spreading it over all tokens.
- Using $+\beta k_t$ (rewarding distance from the reference).
- In (c), forgetting to multiply by $\pi_{\text{ref}}$, which gives the softmax of rewards alone.

## Exercise 2 (code)

**Solution:** [`h2_3_rlhf_ex2.py`](h2_3_rlhf_ex2.py). The lab's PPO with one addition after each iteration:
`beta *= 1 + 0.1 * clip((KL_seq - target) / target, -0.2, 0.2)`, target 0.5 nats per response. The fixed-$\beta$ rows come
from the H2.3 run history. Real output (run 2026-12, 113 s):

```text
adaptive from 0.1 iter 20: beta 0.0745, reward +2.097, true accuracy 0.625, KL(seq) 0.248
adaptive from 0.1 iter 40: beta 0.1022, reward +1.860, true accuracy 0.562, KL(seq) 0.622
adaptive from 0.01 iter 20: beta 0.0094, reward +2.045, true accuracy 0.531, KL(seq) 1.243
adaptive from 0.01 iter 40: beta 0.0139, reward +2.094, true accuracy 0.500, KL(seq) 3.221

target KL per response 0.5 nats; beta adapts by at most 2% per iteration
run                      | beta at iter 1, 10, 20, 30, 40      | KL(seq) last 10 | RM score last 10 | true acc last 10 | held-out greedy
fixed beta 0.1 (H2.3)    |                                     |           0.692 |           +2.010 |            0.600 | 0.830
fixed beta 0 (H2.3)      |                                     |           4.011 |           +2.068 |            0.497 | 0.570
adaptive, start 0.1      | 0.1000 0.0834 0.0745 0.0838 0.1022  |           1.035 |           +2.142 |            0.597 | 0.740
adaptive, start 0.01     | 0.0100 0.0086 0.0094 0.0114 0.0139  |           2.715 |           +2.120 |            0.552 | 0.705
```

**Reading it.**

- **The controller did not hold the KL at 0.5 in 40 iterations.** It changes $\beta$ by at most 2% per iteration, so
  it needs on the order of 50 iterations to change $\beta$ by a factor of $e$. Started at 0.01, $\beta$ only reached 0.014
  while the KL went to 2.7–3.2 nats. Started at 0.1, it first *lowered* $\beta$ (the KL was below the target early on),
  then had to climb back as the KL overshot. This is a feedback loop with a slow actuator; Ziegler et al. used it over
  much longer runs.
- **Holding the KL lower helps, roughly in proportion:** the run with more KL (start 0.01) ended worse (0.705 greedy,
  0.552 sampled) than the one with less, and both are between fixed $\beta = 0.1$ and $\beta = 0$. The KL is the lever on
  reward hacking here, but a target KL is not a guarantee: 0.5 nats per response of the *wrong* kind of drift can
  still hurt.
- **Engineering reading:** an adaptive $\beta$ replaces "pick $\beta$" with "pick a KL budget and a gain", which transfers
  better across tasks and response lengths. Its gain must suit the run length. A strong answer suggests a larger gain
  or clip for short runs, or a fixed $\beta$ tuned on a short sweep.
- One seed each; differences of a few points are within noise.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Controller implemented as specified, updating $\beta$ after each iteration from that iteration's KL | 3 |
| Both starting points run for the full budget, with the same RM, prompts and seeds as H2.3 | 2 |
| Reports $\beta$, KL, RM score, true accuracy and held-out accuracy over iterations, next to the fixed runs | 2 |
| Interpretation: whether the KL was held (and why not, if not), and whether that protected accuracy | 3 |

**Likely mistakes:**

- Updating $\beta$ inside the PPO epochs (per minibatch) instead of once per rollout.
- Using the per-token KL against a per-response target (a factor of the response length, about 4–5 here).
- Taking a negative $\beta$ when the KL is far below target with a large gain (the clip prevents it; without the clip
  it can happen).
- Claiming the controller "works" from the final $\beta$ alone without checking the KL it produced.

## Exercise 3 (think)

**Strong answer:**

- **DPO on 20,000 pairs.**
  - *What it optimizes:* the RLHF objective implicitly, on fixed pairs.
  - *Needs:* policy plus reference in memory, standard fine-tuning infrastructure, no generation inside training.
  - *How it goes wrong:* likelihood displacement (add the SFT term or tune $\beta$); it learns nothing about the
    model's own new mistakes, because it never samples; it inherits any bias in the labels (for example, labellers
    preferring longer answers).
- **PPO with a reward model plus the rules engine.**
  - *What it optimizes:* any combination of rewards on fresh samples, for example the reward model's score plus a
    bonus when the rules engine confirms the correct policy document is cited.
  - *Needs:* four models, generation during training, reward normalization, more hyperparameters, and rollout
    infrastructure.
  - *How it goes wrong:* reward hacking of the reward model, and gaming of the rules engine (cite the right document
    without answering the question, or cite every document). The KL penalty and a held-out human eval are mandatory.
- **What to measure to choose:** a held-out set graded by humans or by the rules engine plus human spot checks; KL from the
  SFT model; length and citation-rate distributions; cost of each training run. The rules engine is a verifiable
  signal DPO cannot use directly.
- **Recommendation:** start with DPO (+ SFT term) on the pairs as the baseline, because it is cheap and stable. Then
  run PPO (or a lighter variant such as GRPO or RLOO) with the rules-engine reward added, if the citation correctness of
  the DPO model is the main gap. The experiment that would change my mind: if DPO already meets the citation target
  on the held-out set, PPO's cost is not justified; if PPO improves citation correctness but human ratings fall, it
  is gaming the rules engine, and the reward needs a fix before anything ships.

**Weak answer:** "DPO, because it is simpler and works as well as PPO." This may be the right first step, but it
gives no measurement plan and ignores the rules engine, the one signal that only an RL method can exploit. It also
does not mention how either could fail.

**Rubric (7 pts):**

| Criterion | Points |
|---|---|
| Correct comparison of what each optimizes and what each needs (models, generation, hyperparameters) | 2 |
| At least two failure modes for each, including gaming of the rules engine | 2 |
| A measurement plan independent of the training rewards | 2 |
| A recommendation with a falsifiable condition | 1 |

## Scoring

Total 26 pts. Pass ≥ 70% (19 pts). Topic ids to revisit for each lost criterion: Exercise 1 (a) → F3.2 (Bradley–Terry)
and B2.1 (logistic loss); (b) → H2.3 (the math, steps 3–4) and H2.2 (GAE); (c) → H2.3 (why $\beta$ matters) and F3.2 (the
DPO derivation); Exercise 2 → H2.3 (with PyTorch) and H2.2 (monitoring KL); Exercise 3 → H2.3 (in practice), H2.4
(reward hacking), F3.2 (DPO failure modes).
