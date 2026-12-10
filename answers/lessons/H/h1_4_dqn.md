# Answer key: H1.4 DQN: function approximation, replay buffer, target network

Lesson: [`lessons/H/h1_4_dqn.md`](../../../lessons/H/h1_4_dqn.md)

## Exercise 1 (by hand)

**(a) Targets**, $\gamma = 0.9$:

| Transition | DQN target | Double DQN target |
|---|---|---|
| (1) not terminated, target net $(2, 5)$, online $(4, 3)$ | $1 + 0.9 \times \max(2, 5) = $ **5.5** | online picks $a^* = 0$ ($4 > 3$); $1 + 0.9 \times 2 = $ **2.8** |
| (2) terminated | **1** (no bootstrap) | **1** |
| (3) truncated only, target net $(3, 3.5)$, online $(3, 3.5)$ | $1 + 0.9 \times 3.5 = $ **4.15** (truncation still bootstraps) | online picks $a^* = 1$; $1 + 0.9 \times 3.5 = $ **4.15** |

In (1) the two networks disagree about the best next action, so the targets differ a lot; in (3) they agree, so the
targets are equal.

**(b) Huber loss with the DQN targets.** TD errors $\delta = y - \hat Q = (5.5 - 4.0,\ 1 - 0.2,\ 4.15 - 2.0) = (1.5,\ 0.8,\ 2.15)$.
Huber per element: $1.5 - 0.5 = 1.0$; $\tfrac12 \times 0.64 = 0.32$; $2.15 - 0.5 = 1.65$. Mean loss
$= (1.0 + 0.32 + 1.65)/3 = $ **0.99**. Gradient of the *mean* with respect to each prediction: $-\operatorname{clip}(\delta, -1, 1)/3 =$
**$(-0.333,\ -0.267,\ -0.333)$**: all three predictions will be pushed up, and elements 1 and 3, despite different
errors, get the same capped push.

With the Double DQN targets instead (also full marks if this is what was computed and labelled): $\delta_1 = 2.8 - 4.0 = -1.2$,
Huber 0.7, so the mean is $(0.7 + 0.32 + 1.65)/3 = 0.89$ and the gradients are $(+0.333, -0.267, -0.333)$. The sign flips on
element 1: DQN says "raise this prediction", Double DQN says "lower it". This is the overestimation question in miniature.

**(c) Three actions, true values 0, noise $\pm 1$.** 8 equally likely sign patterns; the max is $-1$ only when all three are
$-1$ (1 case) and $+1$ in the other 7: $\mathbb{E}[\max] = (7 - 1)/8 = $ **0.75** (against 0.5 for two actions, so the bias grows
with the number of actions).

**Rubric (10 pts):**

| Criterion | Points |
|---|---|
| (a) Transition 1: 5.5 and 2.8, with the online network choosing and the target network scoring | 2 |
| (a) Transition 2: 1 for both; transition 3: bootstraps (4.15), not 1 | 2 |
| (b) TD errors and Huber values, mean 0.99 (or 0.89 with Double targets) | 2 |
| (b) Gradients $-\operatorname{clip}(\delta, -1, 1)/B$ with the $1/3$ and the right sign | 2 |
| (c) The 8 cases and 0.75 | 2 |

**Likely mistakes:**

- Treating the truncated transition (3) as terminal (target 1, TD error +1.0, Huber 0.5): the H1.1 mistake again.
- In Double DQN, choosing with the target network and scoring with the online one (gives $1 + 0.9 \times 3 = 3.7$ for (1)):
  backwards.
- Forgetting the $1/B$ in the gradient, or giving the squared-error gradient $\delta$ for $|\delta| > 1$.
- Sign: the lesson's TD error is $\delta = y - \hat Q$ (as in H1.3), so the gradient with respect to the prediction is
  $-\operatorname{clip}(\delta, -1, 1)/B$. Using $\hat Q - y$ is fine if the gradient's sign is consistent with it.

## Exercise 2 (code)

**Solution:** [`h1_4_dqn_ex2.py`](h1_4_dqn_ex2.py). The lab's batched ensemble with 9 members (3 target-update rules × 3
seeds), each with replay, a target network, Huber loss and gradient clipping, no Double DQN. Each member has a per-member
$\tau$; after every gradient step `p_t += tau * (p - p_t)` (with $\tau = 0$ for the hard-copy members, which are copied every
500 steps instead). Real output (run 2026-12, 113 s):

```text
variant              | training return (mean of 3 seeds) at 5k..25k | greedy eval at end, per seed | probe Q at 5k, 10k, 25k (mean of seeds) | peak probe Q
hard copy every 500  |   90.5  216.3  206.6  169.6  183.0           |  150.8   98.8  218.3         |    7.6   16.7   39.2                   |   39.6
soft tau 0.001       |   66.7  210.6  297.0  178.3  126.0           |  130.1  123.3  156.1         |    4.0    8.3   21.1                   |   21.2
soft tau 0.01        |   62.9  229.4  186.2  115.0  141.2           |  160.7   69.9  107.0         |   33.8   63.3  101.1                   |  108.5
~ elapsed 113 s
```

**Reading it.** The clear effect is on the values, not the return. The speed at which value propagates is set by how far
the target network lags: with $\tau = 0.01$ the predicted Q on the probe states reaches 101 by 25k steps (slightly above the
99.3 bound, so it has started to overestimate), with hard copies every 500 it reaches 39, with $\tau = 0.001$ only 21. The
training returns and greedy evaluations overlap across the three rules at 3 seeds (every variant has a seed near 100
and one near 150–220), so no ranking by return is supported. Hard copies give the same initial weights as the lab's
"+ target net (DQN)" variant, but the numbers differ from the lab's because the random streams for sampling differ
(9 members instead of 12); this is itself a reminder that 3 seeds give wide bands.

**Equivalent hard-copy period.** A soft update makes the target an exponential moving average of past online weights:
the weights from $k$ steps ago have weight $\tau(1 - \tau)^k$, so their mean age is $(1 - \tau)/\tau \approx 1/\tau = 100$ steps for
$\tau = 0.01$. A hard copy every $C$ steps gives a target whose age runs from 0 to $C$, mean $C/2$. Equal mean lag means
$C \approx 2/\tau = $ **about 200 steps** for $\tau = 0.01$ (and about 2,000 for $\tau = 0.001$). That ordering matches the
output: $\tau = 0.01$ (lag about 100) propagates faster than hard copies every 500 (mean lag 250), and $\tau = 0.001$ (lag about
1,000) slower. "$C = 100$" with the $1/\tau$ argument (mean age without the factor ½) gets full marks if the reasoning
is about lag.

**Rubric (12 pts):**

| Criterion | Points |
|---|---|
| Soft update implemented correctly (after each gradient step, target only, no gradient) | 3 |
| Everything else held fixed; same seeds across rules; 3 seeds each; 25k steps | 2 |
| Curves, greedy evaluation and probe-Q reported per rule | 2 |
| Explanation in terms of lag: smaller $\tau$ = slower propagation; Q against the 99.3 bound | 3 |
| Equivalent $C \approx 1/\tau$ to $2/\tau$ with the lag argument; no ranking claimed from overlapping seeds | 2 |

**Likely mistakes:**

- `target.load_state_dict(...)` each step with $\tau$ applied the wrong way round ($\boldsymbol\theta^- \leftarrow \tau\boldsymbol\theta^- + (1 -
  \tau)\boldsymbol\theta$), which is almost a copy every step: a moving target again.
- Updating the target with autograd on (the in-place update must be under `torch.no_grad()`), or adding the target's
  parameters to the optimizer.
- Applying both soft updates and hard copies to the same member.
- Declaring a winner from one seed, or from a difference the seed spread covers.

## Exercise 3 (think)

**Strong answer:** This is **offline RL**: all three parts of the deadly triad are present (a network, bootstrapped
targets, data from a different policy) and, unlike DQN, the agent can never act to correct its mistakes. For actions the
rule-based system rarely or never took in a given kind of state, there is (almost) no data, so the network's Q for them
is whatever it extrapolates to, never corrected by an observed reward. The target $\max_{a'} Q(s', a')$ then picks exactly
these unsupported actions whenever their extrapolated value happens to be high, and bootstrapping spreads the inflated
values to other states: the lab's replay-only agent overshooting the largest possible return is the same feedback loop,
here with nothing to pull it back. The learned greedy policy will prefer the notifications the logs say least about. A
deterministic rule-based policy is the worst case: for each state only one action was ever taken.

*Detecting it before deployment:* (1) for each state, compare the policy's chosen action with the logged action
distribution; a high share of chosen actions with little or no support in the logs is a red flag; (2) plot predicted Q
against observed returns for logged (state, action) pairs, and the predicted Q of the policy's actions against any known
bound (e.g., the largest plausible engagement value); values far above anything observed are extrapolation; (3)
off-policy evaluation (importance sampling, doubly robust) needs the logging policy's action probabilities, and is
undefined for actions with probability 0, which is itself the answer: you cannot evaluate this policy offline on these
logs.

*One fix (any one, well explained, for full marks):* collect better data first: run the existing system with a small
amount of logged randomization (e.g., 5% of sends chosen at random among allowed notifications, with the probabilities
logged), which gives support for every action and makes off-policy evaluation possible; or use an offline-RL method that
keeps the learned policy close to the logged behaviour or penalizes Q for unsupported actions (constrain the max to
actions with enough support; conservative Q-learning-style penalties); or reduce the problem to a contextual bandit
(predict engagement for each notification, one step, no bootstrapping) if sends do not strongly affect future states.
Then validate with a small A/B test with guardrails (unsubscribes, complaints) before any wide rollout.

**Weak answer:** "DQN needs lots of data, and two years is a lot, so it should work; use a replay buffer of all the logs
and a target network for stability, then deploy if the training loss goes down." Weak because the size of the data is not
the problem, its coverage is; a target network does not fix extrapolation on unseen actions; and training loss says
nothing about how the policy will do.

**Rubric (8 pts):**

| Criterion | Points |
|---|---|
| Identifies unsupported (rare) actions + max + bootstrapping → overestimation, with no correction from interaction | 3 |
| A concrete pre-deployment check (action support, Q against observed returns or a bound, OPE needing propensities) | 2 |
| One fix explained (logged randomization, conservative/constrained offline RL, or a bandit reformulation) | 2 |
| A safe rollout step (A/B test, guardrails) | 1 |

**Likely mistakes:** saying the target network or replay buffer solves it; proposing off-policy evaluation without
noticing it needs logged action probabilities; ignoring that the logging policy is deterministic.

## Scoring

Total 30 pts. Pass ≥ 70% (21 pts). Topic ids to revisit for each lost criterion: Exercise 1 →
[H1.4](../../../lessons/H/h1_4_dqn.md), [H1.1](../../../lessons/H/h1_1_mdps.md) (truncation). Exercise 2 →
[H1.4](../../../lessons/H/h1_4_dqn.md), [A6.2](../../../lessons/A/a6_2_confidence_intervals_bootstrap.md). Exercise 3 →
[H1.4](../../../lessons/H/h1_4_dqn.md), [H1.3](../../../lessons/H/h1_3_q_learning.md),
[A6.3b](../../../lessons/A/a6_3b_multiple_comparisons_ab_tests.md).
