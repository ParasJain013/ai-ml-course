# Answer key: H2.4 Reward hacking and specification gaming

Lesson: [`lessons/H/h2_4_reward_hacking.md`](../../../lessons/H/h2_4_reward_hacking.md)

## Exercise 1 (by hand)

**(a)** Looping from the coin: $\gamma/(1 - \gamma^2) = 0.9/0.19 = $ **4.737**. The goal $n$ steps away: $0.9^{\,n-1} \times 10$.
For $n = 8$: $0.9^7 \times 10 = 4.783 > 4.737$, so the agent still goes to the goal. For $n = 9$: $0.9^8 \times 10 = 4.305 < 4.737$, so it
circles. **The agent circles the coin whenever the goal is 9 or more steps from it.** With a smaller $\gamma$ than the
lab's 0.95, the loop is worth less (4.74 against 9.74), so the goal has to be further away before the bug shows. A
reward bug can stay hidden at one $\gamma$ or map size and appear at another.

**(b)** $\frac{1 - 0.9^6}{0.1} = \frac{1 - 0.5314}{0.1} = 4.686$; $0.9^5 \times 10 = 5.905$.
$c^\star = \frac{5.905 + 5}{4.686 - 1} = \frac{10.905}{3.686} = $ **2.96**. Above a step cost of about 2.96 (30% of the goal's
reward), stepping into the pit is optimal.

**(c)** $\Phi(s) = -d(s)$, $\gamma = 0.9$:

- 4 → 3: $F = 0.9 \times (-3) - (-4) = $ **1.3**.
- 4 → 5: $F = 0.9 \times (-5) - (-4) = $ **−0.5**.
- One loop 4 → 5 → 4: $-0.5 + 0.9 \times \big(0.9 \times (-4) - (-5)\big) = -0.5 + 0.9 \times 1.4 = $ **0.76**. Check with the
  telescoping sum: $\gamma^2\Phi(s) - \Phi(s) = 0.81 \times (-4) + 4 = 0.76$.
- Looping forever: $0.76\,(1 + 0.81 + 0.81^2 + \dots) = 0.76/0.19 = $ **4.0** $= -\Phi(s_0)$.
- Walking straight to the goal, 4 steps: $\gamma^4\Phi(\text{goal}) - \Phi(s_0) = 0 + 4 = $ **4.0**.

The loop's shaping is positive because $\Phi \le 0$ here, but it is only collecting early the same total, 4.0, that
*every* path collects, whether it ends at the goal or never ends. Shaping cannot tip the choice; the real rewards
decide, and the goal's +10 wins. The respawning coin pays a fresh +1 on every lap, so circling collects
$\gamma/(1 - \gamma^2)$, more than one pickup, and a total that depends on the route. That is what changed the optimal
policy.

**Rubric (9 pts):**

| Criterion | Points |
|---|---|
| (a) loop value, goal value as a function of $n$, threshold $n \ge 9$ | 3 |
| (b) path value, pit value, $c^\star \approx 2.96$ | 2 |
| (c) the two single-step values; loop, forever and straight-to-goal totals | 2 |
| (c) correct explanation: total shaping depends only on endpoints; the coin's total depends on laps | 2 |

**Likely mistakes:**

- Counting the loop from the moment of entering the coin ($1/(1 - \gamma^2)$) while counting the goal from standing on
  it. Compare like with like.
- Discounting the goal reward by $\gamma^{\,n}$ instead of $\gamma^{\,n-1}$ (the reward of the $n$-th step is discounted $n - 1$
  times).
- In (b), forgetting that the step into the pit also pays $-c$.
- In (c), concluding "the loop earns positive shaping, so potential-based shaping is unsafe". The property is about
  totals, not individual loops.

## Exercise 2 (code)

**Solution:** [`h2_4_reward_hacking_ex2.py`](h2_4_reward_hacking_ex2.py). Reward model C: same data split, seed and
settings as A, but for `reverse` and `upper` a third of the rejected answers are length errors (extra letter, repeated
last pair, dropped letter). Then PPO with $\beta = 0$ against C for 40 iterations. Real output (run 2026-12, 102 s):

```text
~ reward model C trained in 32 s
RM A: held-out pair accuracy on the original near-miss pairs 0.925
RM C: held-out pair accuracy on the original near-miss pairs 0.865
share of held-out words where the RM scores the mistake at least as high as the correct answer (reverse+upper):
  RM A: extra letter at the end 0.07, repeat the last two letters 0.35, drop the last letter 0.02, letter inserted in the middle (untrained) 0.06
  RM C: extra letter at the end 0.00, repeat the last two letters 0.03, drop the last letter 0.00, letter inserted in the middle (untrained) 0.00
RM C, beta 0 iter 20: beta 0.0000, reward +1.825, true accuracy 0.531, KL(seq) 1.227
RM C, beta 0 iter 40: beta 0.0000, reward +1.715, true accuracy 0.453, KL(seq) 3.884
800 sampled responses on held-out prompts: share of each kind
  SFT                     : correct 0.616  same length, wrong 0.265  too long 0.107  too short 0.011  never ended 0.000
  PPO beta 0, RM A (H2.3) : correct 0.492  same length, wrong 0.154  too long 0.349  too short 0.001  never ended 0.004
  PPO beta 0, RM C        : correct 0.460  same length, wrong 0.334  too long 0.098  too short 0.106  never ended 0.003
  examples of RM C policy mistakes: reverse: essay -> 'yAr3<|end|>'; reverse: essay -> 'yas<|end|>'; reverse: essay -> 'yASASAY<|end|>'; reverse: essay -> 'yAESAAD<|end|>'; reverse: weeded -> 'FEETED<|end|>'; reverse: weeded -> 'dedEeW<|end|>'
true accuracy of training samples, last 10 iterations: RM A 0.497, RM C 0.453
held-out greedy exact: SFT 0.775, PPO beta 0 with RM A 0.570, with RM C 0.545; KL(seq) last 10: RM A 4.011, RM C 3.144
```

**Reading it.**

- **The targeted hack disappeared.** The probe shows C ranks every length mistake below the correct answer, even an
  untrained one (a letter inserted in the middle). Under PPO, "too long" fell from 0.349 to 0.098, below the SFT
  model's 0.107.
- **A new hack appeared, and the true task got no better.** Without a KL leash the policy found the next blind spot:
  answers that are too short (0.011 to 0.106), more same-length mistakes, and mixed upper-case letters inside `reverse`
  answers (`yASASAY`, `dedEeW`), a cross-task mix the pairs never contained. True accuracy was 0.453 (against 0.497) and
  greedy 0.545 (against 0.570). The reward-model score fell while accuracy fell, which means the policy was trading
  among mistakes the RM grades nearly alike, not climbing.
- **C is worse on the original pairs** (0.865 against 0.925): the same capacity and training budget now spread over
  more kinds of mistake.
- **The lesson:** patching a reward model's blind spot with data is the right *kind* of fix, but one patch per
  discovered exploit is whack-a-mole. It has to be combined with a KL penalty (which limits how far the policy can go
  looking for the next hole) and an independent eval that would catch the next one. One seed: the comparison between
  0.453 and 0.497 is not significant; the shift in the *kinds* of mistakes is large and clear.

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| Augmented generator correct (a share of reverse/upper rejections are length errors), RM C trained as A otherwise | 2 |
| RM C checked on the original held-out pairs and on the probe, including at least one untrained mistake kind | 2 |
| PPO $\beta = 0$ against C at the same budget; kinds of response, true and greedy accuracy, next to the RM A run | 3 |
| Interpretation: the hack disappeared, a new one appeared (or did not), and what that implies for mitigation | 3 |

**Likely mistakes:**

- Evaluating RM C only on its own augmented pairs, which hides the drop on the original pairs.
- Probing only with the exact constructions used in training; a fair probe includes an unseen mistake.
- Comparing the new run's RM-C score with the old run's RM-A score; scores from different reward models are not on
  the same scale.
- Declaring success because "too long" fell, without checking true accuracy and the new mistake kinds.

## Exercise 3 (think, model card)

**Strong answer** (a model-card section in B4.6 style, with the labs' numbers):

> **Known failure modes.** *Model:* the H2.3 tiny GPT (811,520 parameters), SFT then PPO against a learned reward
> model with a KL penalty $\beta = 0.1$, 40 iterations of 64 prompts.
>
> *What the reward measured:* a Bradley–Terry reward model (0.925 held-out pair accuracy; `reverse` 0.74) trained only on
> pairs whose rejected answer is a same-length near miss. It was never shown a rejected answer that is too long, too
> short or in the wrong case. A probe showed it scores a repeated last pair of letters at least as high as the correct
> `reverse` answer on 61% of held-out words.
>
> *Known exploit:* without the KL penalty the same pipeline raised the share of too-long answers from 11% to 35% (79% of
> `upper` answers, for example `RIVERER`) while held-out accuracy fell from 0.775 to 0.570. With $\beta = 0.1$ held-out
> greedy accuracy rose to 0.830 and sampled accuracy held at 0.60. However, the reward model judged 90% of training
> samples correct against 60% truly correct, and that gap grew by 0.05 during training, so some exploitation remains.
>
> *Likely failures:* `reverse` on longer words (weakest reward-model task); answers with repeated trailing letters;
> any input outside the four task formats or the 64-character context; sampling at temperature 1 (0.650 exact
> against 0.830 greedy).
>
> *Evals that detect a regression:* exact-match accuracy per task on the 200 held-out prompts (greedy and sampled); the
> distribution of answer length against the correct length; the reward-model-versus-truth gap on sampled answers; KL per
> token from the SFT model (0.16 at release).
>
> *Do not use for:* anything other than these four teaching tasks; as evidence that its reward model is reliable
> (it is not, outside near misses); or as a starting point for further RL without the KL penalty and the evals above.

**Weak answer:** "The model may make mistakes on some inputs and could be biased. Use with caution." No numbers, no
mechanism (what the reward did not measure), no eval that would detect a regression, nothing a deployer can act on.

**Rubric (7 pts):**

| Criterion | Points |
|---|---|
| States what the reward measured and its blind spot, with the training-data reason | 2 |
| Quantifies the exploit at $\beta = 0$ and what remains at $\beta = 0.1$, with numbers from the labs | 2 |
| Concrete regression evals (per-task accuracy, length distribution, proxy–truth gap, KL) | 2 |
| Out-of-scope uses stated plainly | 1 |

## Scoring

Total 26 pts. Pass ≥ 70% (19 pts). Topic ids to revisit for each lost criterion: Exercise 1 (a), (b) → H2.4 (the math)
and H1.1 (discounted returns); (c) → H2.4 (shaping) and H1.2; Exercise 2 → H2.4 (with PyTorch) and F3.2 (preference
data); Exercise 3 → B4.6 (model cards), H2.3 (in practice), H2.4 (mitigations).
