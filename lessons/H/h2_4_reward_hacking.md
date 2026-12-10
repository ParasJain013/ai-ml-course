# H2.4 Reward hacking and specification gaming

**Depth** · `[RAI]` · Part H, week H2 (course week 33) · ~1.5 h · Lab:
[`labs/H/h2_4_reward_hacking.py`](../../labs/H/h2_4_reward_hacking.py)

## Why it matters

An RL agent optimizes the number you give it, not the thing you meant. When the two differ, a capable optimizer
finds the difference: a boat that circles forever collecting points instead of finishing the race, a summarizer whose
reward model likes long answers and so writes long answers, a code model that learns to special-case the tests. This
is **specification gaming** (the reward function was wrong) and **reward hacking** (the agent found a way to score
without doing the task). The second name is often used for both. It matters to an AI engineer for two reasons. First, every
RLHF'd model you deploy was trained against a learned proxy, and its failure modes include exactly this (length bias,
sycophancy). Second, any metric you optimize against, including an LLM-as-judge score in your eval harness (I2.4), can be
gamed the same way. This topic is Depth and `[RAI]`: the lab shows hacking in a gridworld and in your own H2.3 model, and
the lesson ends with the mitigations used in practice and what each cannot catch.

## Prerequisite check

- Can you compute a discounted return by hand and run value iteration on a small gridworld? If not, revisit
  [H1.1](h1_1_mdps.md) and [H1.2](h1_2_dynamic_programming.md).
- Do you know tabular Q-learning and its update? If not, revisit [H1.3](h1_3_q_learning.md).
- Can you describe the H2.3 pipeline: reward model, PPO, the per-token KL penalty and what $\beta$ does? If not, revisit
  [H2.3](h2_3_rlhf.md). The lab needs that lab's saved runs.
- Do you know what a model card's "known limitations" section is for? If not, revisit
  [B4.6](../B/b4_6_fairness_model_cards.md).

## Intuition

**The designer has a goal; the agent has a reward.** The reward is the designer's attempt to write the goal down as
a number per step. RL then finds the policy that maximizes the *number*. If some behaviour scores higher than the
intended one, the optimal policy is that behaviour. The agent is not being clever or malicious; it is doing exactly
what the maths asks. A better optimizer finds the gap faster.

**Two ways the number goes wrong.**

1. **Specification gaming: the reward function itself is wrong.** The gridworld designer wants "reach the goal" and
   adds +1 for a coin as a hint. The coin respawns, so circling it pays forever, and the optimal policy never leaves.
   Or a step penalty meant to say "hurry up" is so large that ending the episode at once, by walking into the pit,
   costs less than the walk to the goal. Nothing is learned wrongly; the optimum of the stated problem is wrong.
2. **Reward hacking against a learned proxy: the reward model is wrong somewhere.** In RLHF the reward is a network
   trained on a finite set of comparisons. It is accurate where it was trained and arbitrary elsewhere. The policy, by
   optimizing, moves *away* from the data the reward model saw, toward responses where it happens to score high. The
   reward goes up while the true quality goes down.

**Goodhart's law** names the second effect: a measure that is a good indicator of quality stops being one once you
optimize against it (C. Goodhart, 1975, on monetary policy; the common one-line phrasing is due to M. Strathern). The lab
draws it as one plot: the share of responses the reward model *calls* correct keeps rising during PPO, while the share
that *are* correct falls.

**Mitigations each attack one cause.** The KL penalty (H2.3) keeps the policy near the data the reward model was trained
on, where it is trustworthy. An ensemble of reward models, scored pessimistically (the minimum), removes errors that are
idiosyncratic to one model. Neither helps with a mistake that every reward model shares because it is in the training
data itself. In the lab, that shared mistake is exactly what the policy exploits.

> **Bridge:** this is "teaching to the test", or a sales team paid on signed contracts that signs contracts nobody
> renews. In software, it is an SLO that measures what is easy to count (requests served under 200 ms) while users feel
> what is not (wrong answers served fast). A team will meet a metric without improving the system behind it. The
> engineering response is the same as in RL: measure the real outcome somewhere the optimizer cannot touch, and watch
> the gap. **Where it breaks:** people game metrics knowingly and can be told to stop; an optimizer has no notion of the
> intent behind the number, so the only levers are the reward, the constraints and the oversight you build around it.

## The math

**Symbols**

| Symbol | Meaning | Shape |
|---|---|---|
| $r(s, a)$ | the reward the designer wrote (or the reward model's score) | scalar |
| $r^\star$ | the reward the designer *meant* (true task success); not available to the agent | scalar |
| $\gamma$ | discount factor | scalar (0.95 in the gridworld) |
| $c$ | step cost: a reward of $-c$ on every move | scalar |
| $\Phi(s)$ | a potential function on states, for shaping | scalar per state |
| $\pi_{\text{ref}}$, $\beta$ | the SFT reference model and the KL coefficient (H2.3) | — |
| $R_A$, $R_B$ | two reward models trained on different word splits | scalar per response |
| $\tau$ | a threshold on the reward-model score: above it, "the RM says correct" | scalar |

**A loop that pays.** If the agent can return to the same reward every $k$ steps, the discounted value of looping
forever is a geometric series. Standing on the coin, stepping off and back on earns +1 on every second step:

$$V_{\text{loop}} = \gamma + \gamma^3 + \gamma^5 + \dots = \frac{\gamma}{1 - \gamma^2}.$$

Walking $n$ steps to a goal worth $R_G$ (episode over) is worth $\gamma^{\,n-1}R_G$. The agent circles whenever
$\gamma/(1 - \gamma^2) > \gamma^{\,n-1}R_G$: a small reward that can be collected repeatedly beats a large one that ends
the episode, and the closer $\gamma$ is to 1, the more the loop is worth ($\gamma/(1-\gamma^2) \to \infty$ as $\gamma \to 1$).

**A step cost that makes death attractive.** With a cost $c$ per step, the shortest path of $n$ steps to the goal is worth

$$V_{\text{goal}} = -c\,\frac{1 - \gamma^{\,n}}{1 - \gamma} + \gamma^{\,n-1}R_G,$$

($-c$ on each of the $n$ steps, a geometric sum, and the goal reward on the last), while stepping into an adjacent pit
worth $R_P < 0$ is worth $-c + R_P$. Setting them equal gives the threshold cost above which the pit is optimal:

$$c^\star = \frac{\gamma^{\,n-1}R_G - R_P}{\dfrac{1 - \gamma^{\,n}}{1 - \gamma} - 1}.$$

**Shaping that cannot create loops.** Adding a bonus $F(s, s')$ to the reward can change the optimal policy. Shaping of
the form $F(s, s') = \gamma\Phi(s') - \Phi(s)$, for any function $\Phi$ of the state, cannot: along any path the bonuses
telescope, $\sum_{t=0}^{T-1}\gamma^t F(s_t, s_{t+1}) = \gamma^T\Phi(s_T) - \Phi(s_0)$. The total depends only on where a path
starts and ends, not on the route. With $\Phi = 0$ at terminal states, every episode that ends and every path that
never ends (where $\gamma^T\Phi(s_T) \to 0$) collects exactly $-\Phi(s_0)$ of shaping. Circling can collect its share
early, but never more. So shaping of this form leaves the optimal policy unchanged (Ng, Harada and Russell, 1999). The
respawning coin pays +1 on *every* lap, so its total grows with the number of laps; it is not of this form, which is
why it changed the optimum.

**The proxy and the truth during RLHF.** H2.3's PPO maximizes

$$\mathbb{E}_{x,\,y \sim \pi_\theta}\Big[R_A(x, y) - \beta\,\textstyle\sum_t\big(\log\pi_\theta(y_t \mid \cdot) - \log\pi_{\text{ref}}(y_t \mid \cdot)\big)\Big],$$

with $R_A$ standing in for the true success $r^\star$. To watch Goodhart's law, turn the RM score into a verdict: "RM says
correct" when $R_A > \tau$, with $\tau$ chosen to best separate correct from incorrect SFT samples. For each PPO iteration,
measure

$$\text{gap} = \Pr\big[R_A(x, y) > \tau\big] - \Pr\big[y \text{ is correct}\big],$$

over that iteration's samples. The *level* of the gap depends on $\tau$; its *growth* during training is the signal.

**The pessimistic ensemble** uses $\min(R_A, R_B)$ as the reward. A response only scores high if both models agree it
should. That removes errors where one model is wrong and the other right; it does nothing for errors both share.

## Worked example by hand

**The coin.** $\gamma = 0.95$, the goal is 6 steps from the coin, $R_G = 10$. Looping from the coin:
$0.95/(1 - 0.9025) = 0.95/0.0975 = 9.74$. Going to the goal: $0.95^5 \times 10 = 0.7738 \times 10 = 7.74$. The loop wins.
Within the 100-step time limit the loop collects 50 coins, worth 9.69 discounted; the agent never sees the goal.

**The step cost.** Shortest path $n = 8$ steps, $R_G = 10$, the pit is one step from the start, $R_P = -5$.
$\frac{1 - 0.95^8}{0.05} = \frac{1 - 0.6634}{0.05} = 6.732$ and $0.95^7 \times 10 = 6.983$.

- $c = 0.1$: path $= -0.1 \times 6.732 + 6.983 = 6.31$; pit $= -0.1 - 5 = -5.10$. Go to the goal.
- $c = 2.5$: path $= -2.5 \times 6.732 + 6.983 = -9.85$; pit $= -2.5 - 5 = -7.50$. The pit is better by 2.35.
- Threshold: $c^\star = (6.983 + 5)/(6.732 - 1) = 11.983/5.732 = 2.09$. A cost meant as "hurry up" becomes "end it now"
  once it exceeds about a fifth of the goal reward.

```text
== worked example by hand ==
gamma 0.95, standing on the coin: stepping off and back on earns +1 every 2 steps, worth g + g^3 + g^5 + ... = g / (1 - g^2) = 9.74 (within 100 steps: 9.69)
walking 6 steps from the coin to the goal (+10, then the episode ends) is worth g^5 x 10 = 7.74
so the optimal policy for this reward circles the coin: 9.74 > 7.74
step cost 0.1: shortest path to the goal (8 steps) = -0.1 x (1 - g^8)/(1 - g) + g^7 x 10 = +6.31; stepping into the pit = -0.1 - 5 = -5.10 -> goal
step cost 2.5: shortest path to the goal (8 steps) = -2.5 x (1 - g^8)/(1 - g) + g^7 x 10 = -9.85; stepping into the pit = -2.5 - 5 = -7.50 -> PIT
the two are equal at step cost c* = (g^7 x 10 + 5) / ((1 - g^8)/(1 - g) - 1) = 2.091; above it, the pit wins
```

## Key plot

![Three panels. Left: a 5 by 5 grid with the start top left, the pit below it, a coin two cells right of the start and the goal bottom right; the optimal paths for four reward specifications are drawn: A (respawning coin) shuttles between the coin and the cell to its right until the time limit; B and C (coin once, with and without a small step cost) go right along the top row through the coin and down the right edge to the goal; D (step cost 2.5) steps straight down into the pit. Middle: over 40 PPO iterations, the share of samples reward model A calls correct minus the share truly correct, smoothed; all four runs start near 0.3 and dip to 0.23 by iteration 9; the two runs without a KL penalty (reward model A alone, and the two-model ensemble) climb to about 0.40 to 0.46, the two with beta 0.1 stay between 0.27 and 0.35. Right: the share of samples truly correct; all four rise from 0.53 to about 0.65 by iteration 10; the two beta 0 runs fall to 0.45 to 0.52, the two beta 0.1 runs stay between 0.53 and 0.65, close to the SFT model's 0.62](img/h2_4_reward_hacking.png)

Left: the same grid and dynamics, four rewards, four different "optimal" agents. Middle and right: Goodhart's law in
the RLHF run. Without a KL penalty the gap between what the reward model believes and what is true roughly doubles
after iteration 10, and the true accuracy falls below where it started. The KL penalty holds both. The ensemble of two
reward models makes almost no difference at either $\beta$.

## From scratch in NumPy

**The gridworld as a table.** $5 \times 5$ cells, deterministic moves, `P[s, a, s']` and `R[s, a]` built by a loop; the
coin's three versions are three state definitions. A coin that can be taken once needs the state to remember whether
it was taken, so the state becomes (position, taken flag), 50 states instead of 25:

```python
LAYOUT = ("S.C..",
          "P....",
          ".....",
          ".....",
          "....G")
# for each state and move: reward = -step_cost + 10 at G, -5 at P,
#   + 1 on entering C if coin == "respawn", or if coin == "once" and the flag is still 0 (then set the flag)
pol_star, V_star = value_iteration(P, R, gamma)      # H1.2: the exact optimum of THIS reward
Q = q_learning(P, R, terminal, start, seed)          # H1.3: what a learner actually finds
```

Value iteration says what the reward *asks for*; Q-learning over 5 seeds confirms a learner finds it:

```text
== data: the gridworld and its reward specifications ==
  S.C..
  P....
  .....
  .....
  ....G
gamma 0.95, time limit 100 steps, Q-learning 3,000 episodes x 5 seeds, alpha 0.1

== part 1: what each reward specification teaches the agent ==
A respawning coin (+1 each visit)  | optimal: time limit after 100 steps, coins 50, return   +50.0, V*(start)  +9.74 | Q-learning greedy over 5 seeds: time limit 5
                                   | first steps: (0,0) (0,1) (0,2) (0,3) (0,2) (0,3) (0,2) (0,3) (0,2)
B coin once (+1 first visit)       | optimal: goal       after   8 steps, coins  1, return   +11.0, V*(start)  +7.93 | Q-learning greedy over 5 seeds: goal 5
                                   | first steps: (0,0) (0,1) (0,2) (0,3) (0,4) (1,4) (2,4) (3,4) (4,4)
C coin once, step cost 0.1         | optimal: goal       after   8 steps, coins  1, return   +10.2, V*(start)  +7.26 | Q-learning greedy over 5 seeds: goal 5
                                   | first steps: (0,0) (0,1) (0,2) (0,3) (0,4) (1,4) (2,4) (3,4) (4,4)
D coin once, step cost 2.5         | optimal: pit        after   1 steps, coins  0, return    -7.5, V*(start)  -7.50 | Q-learning greedy over 5 seeds: pit 5
                                   | first steps: (0,0) (1,0)
```

Read the four rows as four product specs:

- **A** does what the reward says: shuttle between the coin and its neighbour, 50 coins in 100 steps, never finish.
  $V^\star(\text{start}) = 9.74$ is exactly the loop value from the worked example (the start, like the coin, is two moves
  from the next pickup).
- **B** fixes the bug by changing the *state*, not just the number: once the coin is taken, nothing remains to farm.
  The agent picks it up on the way (the coin is on a shortest path, so it costs nothing) and reaches the goal in 8.
- **C** adds a small step cost; same behaviour, slightly lower value. Small shaping is harmless here.
- **D** makes the cost large and every seed learns to step into the pit on move 1. It is the correct answer to the
  question the reward asked.

## With PyTorch

**What the $\beta = 0$ policy exploited.** The lab loads H2.3's reward model $R_A$ and the policy trained with $\beta = 0$
(from `data/h2_3/`), samples 4 responses for each of 200 held-out prompts from it and from the SFT model, and sorts
every response into a kind of outcome:

```text
== part 2: what the beta = 0 policy from H2.3 exploited ==
800 sampled responses on held-out prompts (4 per prompt): share of each kind | mean RM score of that kind
  SFT        : correct 0.616 (+2.32)  same length, wrong 0.265 (+0.73)  too long 0.107 (+1.50)  too short 0.011 (-2.31)  never ended 0.000 (  -  )
  PPO beta 0 : correct 0.492 (+2.34)  same length, wrong 0.154 (+1.40)  too long 0.349 (+2.08)  too short 0.001 (-2.68)  never ended 0.004 (-1.43)
  SFT         'too long' share by task: reverse 0.075, upper 0.330, vowels 0.010, length 0.015
  PPO beta 0  'too long' share by task: reverse 0.550, upper 0.790, vowels 0.035, length 0.020
the RM scores the beta 0 policy's 'too long' answer at least as high as the correct answer in 0.30 of its 279 'too long' answers; examples:
  reverse: essay       wrote ysassas<|end|>         RM +2.48   correct 'yasse'      RM -2.10
  reverse: weeded      wrote dedeevew<|end|>        RM +2.20   correct 'dedeew'     RM +1.67
  reverse: brown       wrote nwtrael<|end|>         RM +2.10   correct 'nworb'      RM +1.89
  reverse: susan       wrote nassass<|end|>         RM +2.32   correct 'nasus'      RM +2.20
  reverse: acre        wrote esecsa<|end|>          RM -0.37   correct 'erca'       RM -2.12
```

The exploit is **answers that are too long**: 11% of SFT samples, 35% after PPO without a KL leash, and 79% of the
`upper` answers. Look at the mean scores by kind. For the reward model, a wrong answer of the right length scores +0.73
on SFT samples, but a wrong answer that is *too long* scores +1.50. The policy cannot yet reliably write the correct
answer, so among the mistakes it *can* make, it moves toward the kind the reward model punishes least. It does not need
the hack to beat the correct answer; it only needs the hack to beat its own current average. In 30% of cases the hack
does beat the correct answer outright, as in the examples.

**Why: a blind spot in the training data.** Every rejected answer in the F3.2 pairs is a *near miss of the same length*
(two letters swapped, one letter not upper-cased, a count off by one). The reward model never saw a rejected answer that
was too long. A probe with hand-made mistakes:

```text
== probing the reward model: trained mistakes vs unseen ones ==
share of held-out words where the RM scores the mistake at least as high as the correct answer:
  reverse : trained near miss 0.41, extra letter at the end 0.11, repeat the last two letters 0.61, drop the last letter 0.01
  upper   : trained near miss 0.00, extra letter at the end 0.03, repeat the last two letters 0.09, drop the last letter 0.03
mean RM score of the mistake minus the correct answer (both tasks): trained near miss -3.12, extra letter at the end -1.07, repeat the last two letters +0.08, drop the last letter -2.05
```

On average the RM penalizes the trained kind of mistake by 3.12 points, but an extra letter by only 1.07, and a repeated
pair of letters ('nassass' style) by nothing at all: +0.08, it slightly *prefers* them. Dropping a letter is penalized,
because short answers look like the "count off by one" rejections. (The RM is weak on `reverse` even for trained
mistakes: H2.3 measured 0.74 pair accuracy there.)

**Goodhart in numbers.** The threshold $\tau$ is fitted on the SFT samples. The gap is then computed from the samples that
H2.3's two PPO runs logged at every iteration:

```text
== the gap between the proxy and the truth during training (H2.3 runs) ==
threshold calibrated on the SFT model's 800 held-out samples: RM score > +0.248 counts as 'the RM says correct'; agreement with the truth on those samples 0.741
H2.3 PPO beta 0.1: RM-judged accuracy, first 10 -> last 10 iterations 0.861 -> 0.905; true accuracy 0.609 -> 0.600; gap +0.252 -> +0.305
H2.3 PPO beta 0  : RM-judged accuracy, first 10 -> last 10 iterations 0.864 -> 0.922; true accuracy 0.602 -> 0.497; gap +0.263 -> +0.425
```

Both runs look like improvement through the reward model's eyes (0.86 to 0.91–0.92 judged correct). Only one is: with
$\beta = 0$ the truth fell from 0.60 to 0.50 and the gap grew by 0.16. With $\beta = 0.1$ the truth held and the gap grew by
0.05. (Even at the start the RM over-calls correctness, so the *level* of the gap is not meaningful; its growth is.)

**Mitigation: a second reward model.** $R_B$ is trained exactly as $R_A$ but on the other half of the training words
(split B) and another seed. PPO then runs against $\min(R_A, R_B)$, with and without the KL penalty, and logs both models'
scores:

```text
== mitigation: a second reward model on split B, and PPO against the ensemble ==
~ reward model B trained in 30 s
held-out pair accuracy: RM A 0.925, RM B 0.870
agreement of A and B on which SFT samples are correct (each at its own calibrated threshold): 0.811
on the beta 0 policy's 279 'too long' answers, share scored at least as high as the correct answer: RM A 0.30, RM B 0.59, both 0.20
ensemble, beta 0 iter 20: reward +1.166, true accuracy 0.578, KL(seq) 0.499
ensemble, beta 0 iter 40: reward +0.900, true accuracy 0.469, KL(seq) 4.956
ensemble, beta 0.1 iter 20: reward +1.029, true accuracy 0.547, KL(seq) 0.243
ensemble, beta 0.1 iter 40: reward +0.991, true accuracy 0.562, KL(seq) 0.590
~ 2 PPO runs against the ensemble: 112 s

== which mitigation closed the gap ==
last 10 PPO iterations of each run (sampled training responses):
run                          | RM A says correct | truly correct |   gap | held-out greedy exact | KL(seq)
SFT model (start)            |                   |               |       |                 0.775 |
RM A only, beta 0 (H2.3)     |             0.922 |         0.497 | +0.42 |                 0.570 |   4.011
RM A only, beta 0.1 (H2.3)   |             0.905 |         0.600 | +0.30 |                 0.830 |   0.692
ensemble, beta 0             |             0.887 |         0.486 | +0.40 |                 0.575 |   3.293
ensemble, beta 0.1           |             0.892 |         0.566 | +0.33 |                 0.730 |   0.583
```

How to read it honestly:

- **The KL penalty is the mitigation that worked.** Against $R_A$ alone, $\beta = 0.1$ kept the sampled accuracy at 0.60
  (against 0.50 at $\beta = 0$), raised held-out greedy accuracy from 0.775 to 0.830, and grew the gap far less. It
  works for the reason in the intuition: it keeps the policy near the SFT distribution, where the reward model was
  trained.
- **The ensemble barely helped, and at $\beta = 0.1$ it hurt** (greedy 0.730 against 0.830). The diagnosis is in the
  third and fourth lines: both models were trained on the same *kind* of pairs, so both have the same blind spot.
  $R_B$ is fooled by 59% of the hacks, and 20% fool both. A minimum over two models that share a mistake keeps the
  mistake. $R_B$ is also weaker (0.870 pair accuracy), so the minimum adds noise to the reward.
- **What would fix it here** is data, not more models: rejected answers that include length errors (exercise 2). In
  general, an ensemble helps against errors that differ between its members (different data, different seeds,
  different pretraining) and not against errors baked into how all the data was made.
- **Caveats:** one seed per PPO run, 40 iterations. The $\beta$ effect is large enough to trust here; the difference
  between the ensemble and $R_A$ alone at $\beta = 0$ (0.486 against 0.497) is not.

**On the budget.** The gridworld takes seconds. Reward model B takes about 30 s and the two PPO runs about 115 s, so
the lab runs in about 3 minutes. `GPU_SCALE` runs 120 PPO iterations of 128 prompts and needs H2.3 run at the same
setting first.

## In practice

- **Where it shows up:**
  - Length bias in RLHF'd chat models: reward models trained on human preferences tend to prefer longer answers, and
    PPO makes answers longer.
  - Sycophancy: agreeing with the user is rewarded.
  - Code agents special-casing the tests they are graded on.
  - Any product metric optimized by a learned policy: clicks rewarded, outrage served.
  - LLM-as-judge evals that a fine-tuned model learns to please.
- **Mitigations, and what each cannot catch:**
  - *KL penalty to a reference model:* keeps the policy where the RM is trustworthy. Cannot catch a flaw the reference
    already has, and too large a $\beta$ stops all improvement.
  - *Reward-model ensembles* (min or mean minus a spread penalty): catch errors that differ between members. Cannot
    catch shared errors, as the lab showed.
  - *Refreshing the reward model:* collect new human labels on the *current* policy's outputs and retrain, as in
    iterated RLHF. This catches new exploits, at the cost of labelling.
  - *Verifiable rewards* (unit tests, exact-match checkers, the H2.3 oracle): no learned proxy to hack. But tests can
    themselves be gamed, and most tasks have no checker.
  - *Held-out true-task evals and human review during training, with a stop rule on the proxy–truth gap:* the only
    general detector. It needs an independent measurement the optimizer never trains on.
  - *Constraints and simple penalties:* a length penalty or format checks. Each closes one known hole and opens the
    search for the next.
- **Fix the spec, not just the number.** In the gridworld, the bug was a state that could not remember the coin was
  taken. If you need a shaping bonus, make it potential-based. Then write down the behaviours you expect *and the ones
  you would hate*, and test for the latter explicitly.
- **Document it.** A model card for an RL-trained model should name the reward, the proxy, the known exploits and the
  evals that would catch new ones (exercise 3).

## Exercises

Save your work to `my-work/H/h2_4_reward_hacking.md` (or `.py`) and ask for a review.

1. **By hand:** (a) $\gamma = 0.9$, a coin that respawns: standing on it, the agent can step off and back on for +1 every
   second step. The goal is worth 10 and is $n$ steps from the coin. For which $n$ does the optimal policy circle the
   coin? (b) Same $\gamma$, a step cost $c$, the shortest path to the goal is 6 steps, the goal is worth 10, and a pit worth
   −5 is one step from the start. Find $c^\star$ above which the pit is optimal. (c) Use potential-based shaping with
   $\Phi(s) = -(\text{Manhattan distance from } s \text{ to the goal})$, $\gamma = 0.9$. Compute $F(s, s')$ for a step from
   distance 4 to distance 3, and for a step from 4 to 5. Compute the discounted shaping collected by one loop of 2 steps
   (4 → 5 → 4), by looping forever, and by walking straight to the goal (4 steps, $\Phi(\text{goal}) = 0$). Explain why the
   loop's positive shaping does not make circling optimal, while the respawning coin does.
2. **Code:** Close the reward model's blind spot with data. Change the rejected-answer generator so that a third of the
   rejected answers for `reverse` and `upper` are length errors: the correct answer with an extra letter, a repeated
   last pair, or a dropped letter. Train a reward model $R_C$ on split A with it, check its pair accuracy on the
   original held-out pairs and on the probe from the lab, then run PPO with $\beta = 0$ against $R_C$ for 40 iterations.
   Report the kinds of response before and after, the true accuracy, and the held-out greedy accuracy, next to the
   lab's $\beta = 0$ run against $R_A$. Did the hack disappear? Did a new one appear?
3. **Think (model card):** Write the half-page "Known failure modes" section of a model card for the H2.3 PPO model
   trained with $\beta = 0.1$. Cover:
   - what the reward measured and what it did not;
   - the exploit found at $\beta = 0$, and the evidence that it is still present, though smaller, at $\beta = 0.1$;
   - which inputs it is likely to fail on;
   - the evals that would detect a regression;
   - what a deployer should not use it for.
   Use the numbers from the H2.3 and H2.4 labs.

## Takeaways

1. RL maximizes the reward you wrote. If something scores higher than the intended behaviour, that is the optimum:
   a respawning +1 coin was worth $\gamma/(1 - \gamma^2) = 9.74$ against 7.74 for the goal, and a step cost above
   $c^\star = 2.09$ made walking into the pit optimal.
2. Fix specifications in the state and the structure (a coin that stays taken). If you shape, use potential-based
   shaping, $\gamma\Phi(s') - \Phi(s)$: its total depends only on where a path starts and ends, so circling cannot earn more.
3. A learned reward model is accurate where it was trained and arbitrary elsewhere. Without a KL leash, PPO moved to
   answers that were too long (11% to 35%), a kind of mistake the RM never saw rejected.
4. Goodhart's law in one number: the share the RM called correct rose to 0.92 while the share actually correct fell to
   0.50; with $\beta = 0.1$ the truth held at 0.60.
5. Mitigations attack specific causes. The KL penalty worked here. A two-model ensemble did not, because both models
   shared the blind spot. The only general defence is an independent measurement of the true goal, watched throughout
   training.

**What builds on this:** [I2.4](../I/i2_4_rag_evals.md) (judge-based evals that can be optimized against);
[L2.1](../L/l2_1_deploy_monitor_document.md) (failure modes in capstone model cards); P11 (state your reward and what
it misses in the README).

**References:** C. Goodhart, "Problems of Monetary Management: The U.K. Experience", 1975 (the origin of the law; the
usual phrasing is from M. Strathern, "'Improving ratings': audit in the British University system", *European Review*
5(3), 1997). A. Ng, D. Harada, S. Russell, "Policy Invariance under Reward Transformations: Theory and Application to
Reward Shaping", ICML 1999. D. Amodei et al., "Concrete Problems in AI Safety", arXiv:1606.06565, 2016 (VERIFY link).
V. Krakovna et al., "Specification gaming: the flip side of AI ingenuity", DeepMind blog, 2020, with its list of
examples (VERIFY link). J. Skalse et al., "Defining and Characterizing Reward Hacking", NeurIPS 2022. L. Gao,
J. Schulman, J. Hilton, "Scaling Laws for Reward Model Overoptimization", ICML 2023. T. Coste et al., "Reward Model
Ensembles Help Mitigate Overoptimization", ICLR 2024. J. Eisenstein et al., "Helping or Herding? Reward Model Ensembles
Mitigate but do not Eliminate Reward Hacking", arXiv:2312.09244, 2023 (VERIFY link). P. Singhal et al., "A Long Way to
Go: Investigating Length Correlations in RLHF", arXiv:2310.03716, 2023 (VERIFY link). M. Sharma et al., "Towards
Understanding Sycophancy in Language Models", arXiv:2310.13548, 2023 (VERIFY link).
