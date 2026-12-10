# H1.3 Q-learning: tabular, epsilon-greedy exploration

**Core** · Part H, week H1 (course week 32) · ~2.5 h · Lab: [`labs/H/h1_3_q_learning.py`](../../labs/H/h1_3_q_learning.py)

## Why it matters

Value iteration (H1.2) needs the model: every transition probability. Real problems almost never come with one. A
recommender does not know the probability that a user clicks; a robot does not have its own physics as a table. What
you can do is *act* and observe what happens. **Q-learning** turns value iteration into an algorithm that learns from
those observations alone, one transition at a time, and it is the ancestor of DQN (H1.4) and of the value heads in every
actor–critic method (H2.2). It also forces the central trade-off of RL into the open: an agent that only does what
currently looks best never finds out whether something else is better (**exploration** versus exploitation). "Write the
Q-learning update and explain each term", "why is Q-learning off-policy?" and "what does SARSA do differently on
CliffWalking?" are standard interview questions.

## Prerequisite check

- Can you write the Bellman optimality equation for $Q^*$ and say why acting greedily on $Q^*$ needs no model? If not,
  revisit [H1.1](h1_1_mdps.md).
- Can you run value iteration and say what number it gives for slippery FrozenLake within 100 steps? If not, revisit
  [H1.2](h1_2_dynamic_programming.md).
- Can you explain what a learning rate does in an update like $w \leftarrow w - \eta\, g$, and what happens when it is
  too small or too large? If not, revisit [A4.4](../A/a4_4_gradient_descent.md).
- Can you say why a model must be evaluated on data it was not trained on, with exploration (the training-time
  randomness) switched off? If not, revisit [B1.1](../B/b1_1_ml_workflow.md).
- Can you put a confidence interval on a success rate measured over 100 trials? If not, revisit
  [A6.2](../A/a6_2_confidence_intervals_bootstrap.md).

## Intuition

**Learn $Q$ from one transition at a time.** The agent keeps a table `Q[s, a]`, starting at 0. It takes an action, sees
the reward $r$ and the next state $s'$, and asks: *given what I now believe about $s'$, what should $Q(s, a)$ have been?*
The answer, $r + \gamma \max_{a'} Q(s', a')$, is the right-hand side of the Bellman optimality equation, computed from one
sample instead of from the full model. The agent does not jump to that answer (one sample is noisy: the ice might have
slipped this time); it moves its estimate a small step $\alpha$ toward it. Average many such small steps and the noise
cancels, the way a running average converges to the mean.

The target uses the agent's own current guess, $Q(s', \cdot)$. Using an estimate to update an estimate is called
**bootstrapping**, and it is what lets value flow backwards one transition at a time, as in value iteration's sweeps,
without waiting for an episode to finish (Monte Carlo, H1.1, had to wait for the whole return).

**Exploration.** If the agent always takes the action with the highest current $Q$, it repeats whatever first gave it a
reward and never tries the alternatives, so it never learns they might be better. The simplest fix is **epsilon-greedy**:
with probability $\epsilon$ take a uniformly random action, otherwise the greedy one. Start with $\epsilon$ near 1 (the
table is all zeros, nothing is known) and lower it as the estimates improve.

**Off-policy.** The target uses $\max_{a'} Q(s', a')$, the value of the *best* next action, whatever the agent will
actually do next. So Q-learning learns the value of the greedy policy while behaving epsilon-greedily. The policy that
generates the data (behaviour) and the policy being learned (target) differ: that is what **off-policy** means. Its
cousin **SARSA** uses the action the agent actually takes next, $Q(s', a')$ with $a'$ drawn from the epsilon-greedy policy,
so it learns the value of the policy it is actually following, exploration included (**on-policy**). On a cliff, that
difference decides whether the agent walks along the edge.

> **Bridge:** a Q-table is a cache of "expected outcome for (state, action)" that is updated after every request with an
> exponential moving average toward the observed result plus the cached value of the state the request led to. Epsilon
> is the fraction of traffic you send to a random variant to keep learning, as in an A/B test with a holdout. **Where it
> breaks:** a cache stores observed values; here the target itself is built from other cache entries that are still
> wrong, so errors can propagate (and, with function approximation in H1.4, amplify). And in an A/B test the traffic
> split does not change what the users do next; here a random action changes the next state and so every later
> observation.

## The math

**Symbols**

| Symbol | Meaning | Shape / type |
|---|---|---|
| $Q(s, a)$ | the agent's current estimate of $Q^*(s, a)$ | array $(\lvert\mathcal{S}\rvert, \lvert\mathcal{A}\rvert)$, in code `Q` |
| $\alpha$ | step size (learning rate) of the tabular update, $0 < \alpha \le 1$ | scalar |
| $\epsilon$ | exploration probability of the epsilon-greedy policy | scalar in $[0, 1]$ |
| $(s, a, r, s')$ | one observed transition: state, action, reward, next state | — |
| $y$ | the target the estimate is moved toward | scalar |
| $\delta$ | the temporal-difference (TD) error, $y - Q(s, a)$ | scalar |
| $a'$ | in SARSA, the next action the agent actually takes in $s'$ | action |

**Epsilon-greedy.** With $|\mathcal{A}|$ actions, the greedy action (ties broken at random) gets probability
$1 - \epsilon + \epsilon/|\mathcal{A}|$ (it can also be picked by the random branch) and every other action
$\epsilon/|\mathcal{A}|$. Every action keeps a non-zero probability as long as $\epsilon > 0$, which is what guarantees every
$(s, a)$ keeps being tried.

**The Q-learning update.** After observing $(s, a, r, s')$:

$$y = \begin{cases} r & \text{if } s' \text{ is terminal (terminated)}, \\ r + \gamma \max_{a'} Q(s', a') & \text{otherwise (including truncated)}, \end{cases} \qquad Q(s, a) \leftarrow Q(s, a) + \alpha\,\big(y - Q(s, a)\big).$$

Read it as: new estimate $= (1 - \alpha)\cdot$ old estimate $+ \alpha \cdot$ target. With $\alpha = 1$ the estimate is replaced
by the latest target; with $\alpha = 0.1$ it is an exponential moving average whose memory is about $1/\alpha = 10$ recent
targets. (Unroll the update: the latest target gets weight $\alpha$, the one before $\alpha(1 - \alpha)$, the one $k$
updates back $\alpha(1 - \alpha)^k$. With $\alpha = 0.1$ the weight has fallen to about a third of its starting value after
10 updates, since $0.9^{10} = 0.35$.) The quantity $\delta = y - Q(s, a)$ is the **TD error**: how surprised the agent is. It is zero exactly when
the estimate already equals the target, and the Bellman optimality equation says that, *on average over $s'$*, it is
zero when $Q = Q^*$.

Why does averaging work? Take the expectation of the target over what can happen next: $\mathbb{E}[y \mid s, a] = R(s, a) +
\gamma\sum_{s'} p(s' \mid s, a)\max_{a'}Q(s', a')$. That is exactly the value-iteration update of H1.2 for this one
entry. Q-learning is value iteration where the expectation over $s'$ is replaced by a running average of samples and
the sweep over all states is replaced by whatever states the agent happens to visit.

**When does it converge?** Watkins and Dayan (1992) proved that tabular Q-learning converges to $Q^*$ with probability 1
if (a) every $(s, a)$ pair is updated infinitely often (exploration never stops entirely) and (b) the step sizes for each
pair satisfy $\sum_k \alpha_k = \infty$ and $\sum_k \alpha_k^2 < \infty$ (for example $\alpha_k = 1/k$ for the $k$-th visit:
$1 + \tfrac12 + \tfrac13 + \dots$ grows without limit, so the steps are big enough to get anywhere, while
$1 + \tfrac14 + \tfrac19 + \dots$ stays finite, so they shrink fast enough to average the noise away; with $\alpha_k = 1/k$
the estimate is exactly the plain average of the targets seen so far). In practice people use a small constant
$\alpha$, which converges to a neighbourhood of $Q^*$ and keeps wobbling in stochastic environments; the lab shows the
wobble.

**SARSA** (state, action, reward, state, action) changes only the target: choose the next action $a'$ with the
epsilon-greedy policy *first*, then

$$y = r + \gamma\, Q(s', a') \quad(\text{or } r \text{ if terminated}),$$

and actually take $a'$ on the next step. Its fixed point is $Q^{\pi_\epsilon}$, the value of the epsilon-greedy policy
itself (written $\pi_\epsilon$), so it accounts for the agent's own future random actions. If $\epsilon$ decays to 0, SARSA's policy becomes greedy
and both methods converge to $Q^*$; with a fixed $\epsilon$ they learn different things.

**Evaluation is separate from training.** The success rate *during training* includes exploratory actions and keeps
changing as $Q$ changes. To know how good the learned policy is, freeze $Q$, switch exploration off (act greedily) and run
fresh episodes. In this lab the environments' models are available, so we also compute the greedy policy's success
probability *exactly* (the lab's `policy_value`, the same $h$-step backward computation as H1.2's
`success_probability`), which has no sampling noise. With 100 evaluation episodes and a true success
rate around 0.7, the 95% confidence interval is about $\pm 1.96\sqrt{0.7 \times 0.3/100} = \pm 0.09$: wide enough to make a
mediocre policy look optimal, as the lab shows.

## Worked example by hand

States 0, 1 and a terminal state 2; actions 0 ("left") and 1 ("right"); $\alpha = 0.5$, $\gamma = 0.9$; `Q` starts at 0.

1. Observe $(s=0, a=1, r=0, s'=1)$. Target $y = 0 + 0.9 \max(Q(1, 0), Q(1, 1)) = 0.9 \times 0 = 0$. TD error 0.
   $Q(0, 1)$ stays 0. The agent has learned nothing yet: the reward is further on.
2. Observe $(s=1, a=1, r=+1, s'=2)$, and state 2 is terminal. Target $y = r = 1$ (no bootstrap). TD error $1 - 0 = 1$.
   $Q(1, 1) \leftarrow 0 + 0.5 \times 1 = 0.5$.
3. Observe $(s=0, a=1, r=0, s'=1)$ again. Target $y = 0 + 0.9 \times \max(0, 0.5) = 0.45$. TD error 0.45.
   $Q(0, 1) \leftarrow 0 + 0.5 \times 0.45 = 0.225$.

The reward reached state 0 only on the second visit: one step back per update along the path, as in value iteration's
sweeps. **SARSA on transition 3**: suppose the epsilon-greedy policy picks the exploratory action $a' = 0$ in state 1, with
$Q(1, 0) = 0$. SARSA's target is $0 + 0.9 \times Q(1, 0) = 0$, so $Q(0, 1)$ stays 0: SARSA charges the move for the random
action that follows it; Q-learning credits it with the best one.

**Epsilon-greedy odds** with $\epsilon = 0.1$ and 4 actions: greedy action $1 - 0.1 + 0.1/4 = 0.925$, each other action
$0.1/4 = 0.025$.

```text
== worked example by hand ==
update 1: (s=0, a=1, r=+0, s'=1, terminated=False): target 0.0000, TD error +0.0000, Q(0,1) -> 0.0000
update 2: (s=1, a=1, r=+1, s'=2, terminated=True): target 1.0000, TD error +1.0000, Q(1,1) -> 0.5000
update 3: (s=0, a=1, r=+0, s'=1, terminated=False): target 0.4500, TD error +0.4500, Q(0,1) -> 0.2250
SARSA instead of update 3, next action a'=0 (Q(1,0) = 0.0): target 0.0000, Q(0,1) -> 0.0000
epsilon-greedy, epsilon 0.1, 4 actions: P(greedy action) = 1 - eps + eps/|A| = 0.925, P(each other action) = eps/|A| = 0.025
```

## Key plot

![Two panels. Left: greedy-policy success rate on slippery FrozenLake against training episodes for four exploration settings, mean over 5 seeds with bands. Epsilon 0 stays flat near 0.09 for all 5,000 episodes. Epsilon 0.5 fixed rises fastest, epsilon 0.1 fixed and the decaying schedule rise by about 1,500 to 2,000 episodes, and all three then sit near the black optimum line at 0.74 with occasional dips. Right: return per episode on CliffWalking during training, 10-episode moving mean over 5 seeds. Both start near minus 140; SARSA settles around minus 25 to minus 30, Q-learning lower and noisier, around minus 40 to minus 60, with one SARSA dip to about minus 100 near episode 210](img/h1_3_exploration_cliff.png)

Left: without exploration ($\epsilon = 0$) the agent locks onto whatever it first found and stays at 9% success; with any
exploration the *greedy* policy reaches the 74% optimum, and fixed $\epsilon = 0.5$ gets there fastest, because Q-learning is
off-policy: random behaviour still teaches it about the greedy policy. The dips are the constant step size $\alpha = 0.1$
reacting to unlucky slips. Right: with $\epsilon = 0.1$ fixed, SARSA collects more reward *while learning* than Q-learning,
even though Q-learning's greedy path is shorter; the next sections explain both.

## From scratch in NumPy

**The agent.** Epsilon-greedy with random tie-breaking (with an all-zero table, `argmax` would always say "left";
ties must be broken at random or the agent explores nothing), and the update with no bootstrap past a real end:

```python
def epsilon_greedy(q_row, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(len(q_row)))
    best = np.flatnonzero(q_row == q_row.max())
    return int(best[rng.integers(len(best))])

target = r + (0.0 if terminated else gamma * Q[s2].max())   # truncated still bootstraps (H1.1)
Q[s, a] += alpha * (target - Q[s, a])
```

**On the H1.1 gridworld** (slip 0.2, $\gamma = 0.99$), the agent only sees sampled transitions; the lab compares what it
learned with value iteration's $Q^*$ from the model:

```text
== Q-learning from scratch on the H1.1 gridworld ==
10,000 episodes, alpha 0.1, gamma 0.99, epsilon 1.0 -> 0.05 over 5,000 episodes (~ 3.3 s)
Q-learning greedy policy: v<<v | v#^v | v#P> | >>vG
value iteration policy:   v>>v | v#^v | v#P> | >>vG
same action in 10 of 12 live states; max |Q - Q*| over live states 0.4938
  state  1: learned <, optimal >; Q*(s, learned) = 0.8430, Q*(s, optimal) = 0.8535
  state  2: learned <, optimal >; Q*(s, learned) = 0.8464, Q*(s, optimal) = 0.8643
gap between the best and second-best Q* action: median over live states 0.0086, smallest 0.0055
exact value of the learned greedy policy at the start: 0.8494; optimal V*(start) = 0.8510
```

How to read it:

- **The learned policy is near-optimal by value, not identical by action.** It found the wall-walking near the pit
  (cells 11 and 14) and loses 0.0016 of value at the start. The two cells it gets "wrong" are on the top row, where going
  left and around costs only about 0.01–0.02 compared with going right: with $\gamma = 0.99$ and slip, many actions are
  almost equally good (median gap 0.009), and a noisy estimate cannot always rank them.
- **The largest $Q$ error is 0.49** and that is fine: it is an action the agent rarely takes (stepping toward the pit),
  so its entry has seen few updates. Q-learning only needs accurate values for actions that matter for the greedy
  choice; exploration decides which entries get data.

## With Gymnasium

**FrozenLake** with the agent talking to `gym.make("FrozenLake-v1", is_slippery=...)`, training and evaluation separate.
Each seed seeds the environment once at the first `reset`, so its whole random stream is reproducible:

```text
== FrozenLake: Q-learning against the value-iteration ceiling ==
slippery=False: 500 episodes x 5 seeds (~ 0.7 s); greedy success, exact: 1.000 1.000 1.000 1.000 1.000 (mean 1.000); 100-episode eval: 1.00 1.00 1.00 1.00 1.00; ceiling 1.000
slippery=True : 5000 episodes x 5 seeds (~ 17.0 s); greedy success, exact: 0.740 0.601 0.740 0.740 0.740 (mean 0.712); 100-episode eval: 0.66 0.57 0.78 0.65 0.75; ceiling 0.740
```

- On the non-slippery lake, every seed learns a perfect policy in 500 episodes.
- On the slippery lake, four of five seeds reach the H1.2 optimum *exactly* (0.740): Q-learning recovered the
  value-iteration policy from experience alone. Seed 1 stopped at a 0.601 policy: a near-tie its noisy estimates ranked
  wrongly. Reporting the mean over seeds (0.712) and the spread, not the best seed, is the honest summary.
- **The 100-episode evaluation is noisy.** Seed 2's exact rate is 0.740; its 100-episode estimate is 0.78, *above the
  optimum*. Seed 3's is 0.65 for the same exact policy. With 100 episodes, a difference of 0.1 between two agents means
  nothing (the confidence interval computed above is ±0.09). P11 asks for 100 episodes per seed *and* several seeds for
  this reason.

**Taxi** (`Taxi-v4`; 500 states, 6 actions: four moves, pick up, drop off; −1 per step, +20 for a correct drop-off, −10
for an illegal pick-up or drop-off, 200-step limit). The optimum is computed exactly by value iteration with $\gamma = 1$,
averaged over Taxi's distribution of start states:

```text
== Taxi: Q-learning against the value-iteration optimum ==
Taxi-v4: 2000 episodes x 5 seeds (~ 13.3 s), 500 states, 6 actions, limit 200 steps
greedy mean return, exact: 7.88 7.87 7.20 7.86 7.20; 100-episode eval: 7.97 8.24 7.53 7.55 7.94; optimum 7.93
```

Three seeds are within 0.07 of the optimum; two lose 0.7 per episode on average, because a few start states are still
handled badly after 2,000 episodes. Again the 100-episode evaluation hides it: seed 4's exact 7.20 shows up as 7.94,
which looks optimal. When you have the model, use it to evaluate; when you do not, use more episodes and more seeds.

**CliffWalking** (`CliffWalking-v1`, a 4×12 grid, −1 per step; stepping into the cliff costs −100 and sends you back to the
start without ending the episode; reaching G ends it). Sutton and Barto's Example 6.6 setting: $\alpha = 0.5$, $\gamma = 1$,
$\epsilon = 0.1$ fixed, 500 episodes. The raw environment has no time limit, so the lab adds `max_episode_steps=1_000`
(VERIFY (as of 2026-12) the version suffix and its defaults):

```text
== CliffWalking: SARSA versus Q-learning ==
alpha 0.5, gamma 1, epsilon 0.1 fixed, 500 episodes x 5 seeds (~ 2.9 s)
Q-learning: mean training return over the last 100 episodes, per seed: -30.1 -38.4 -66.8 -49.3 -52.5 (mean -47.4)
            greedy path (seed 0): 13 steps, return -13
    ............
    ............
    oooooooooooo
    SCCCCCCCCCCG
SARSA     : mean training return over the last 100 episodes, per seed: -26.2 -24.6 -33.5 -23.2 -33.4 (mean -28.2)
            greedy path (seed 0): 17 steps, return -17
    ooooooooooo.
    o.........oo
    o..........o
    SCCCCCCCCCCG
```

This is the classic result. **Q-learning's greedy path runs along the cliff edge** (13 steps, the true optimum, −13).
That is the best path for an agent that never makes a random move, which is what Q-learning's max-target assumes. But
the agent *does* make random moves 10% of the time while training, and next to the cliff one of them in four is a step
off it, so its actual training return is −47. **SARSA learns the path two rows up** (17 steps, −17 when followed
greedily), because its targets include its own exploratory actions: next to the cliff, "what I will actually do next"
sometimes means falling. It is the better policy *for an agent that keeps exploring*, and it earns −28 per episode while
learning. Which one is "right" depends on whether exploration continues when the policy is deployed. (The dip to about
−100 in SARSA's curve near episode 210 is one seed having a run of cliff falls; the band shows it is a single bad stretch.)

**Exploration and step size**, 5 seeds each, 5,000 episodes on slippery FrozenLake, the greedy policy scored exactly every
250 episodes, and the training success rate over the last 1,000 episodes (what the agent actually achieved while learning):

```text
== exploration and step size on slippery FrozenLake ==
eps 0 (no exploration)  : greedy success at the end 0.088 (seeds 0.05 0.04 0.07 0.23 0.05); success while training, last 1,000 episodes 0.086
eps 0.1 fixed           : greedy success at the end 0.732 (seeds 0.73 0.73 0.74 0.73 0.73); success while training, last 1,000 episodes 0.398
eps 0.5 fixed           : greedy success at the end 0.720 (seeds 0.74 0.73 0.74 0.65 0.74); success while training, last 1,000 episodes 0.072
eps 1 -> 0.05 (decay)   : greedy success at the end 0.712 (seeds 0.74 0.60 0.74 0.74 0.74); success while training, last 1,000 episodes 0.531
alpha 0.01, decay       : greedy success at the end 0.088 (seeds 0.05 0.03 0.11 0.18 0.06); success while training, last 1,000 episodes 0.082
alpha 0.5, decay        : greedy success at the end 0.441 (seeds 0.74 0.19 0.35 0.59 0.34); success while training, last 1,000 episodes 0.417
ceiling (value iteration) 0.740; 30 runs of 5000 episodes (~ 54.3 s)
```

- **Too little exploration:** $\epsilon = 0$ ends at 9%. The random tie-breaking gives it a little accidental exploration
  at the start; as soon as some action in a state has a positive value, the agent takes only that one and never learns
  the alternatives are better.
- **Too much exploration is cheap for the greedy policy and expensive for the agent.** $\epsilon = 0.5$ learns a
  near-optimal greedy policy (0.72), but while training it succeeds only 7% of the time: half its actions are random.
  This gap between what the agent *knows* and what it *does* is the price of off-policy learning with heavy exploration.
- **Decaying epsilon gets both:** explore early when nothing is known, exploit later. It has the best training success
  (0.53), with greedy quality as good as the others apart from seed 1's near-tie.
- **Step size:** $\alpha = 0.01$ is too slow (9% after 5,000 episodes: each update moves 1% of the way, and rewards are
  rare). $\alpha = 0.5$ is too jumpy: it forgets the average over slips and chases the last few outcomes, so the greedy
  policy keeps changing (0.19–0.74 across seeds). On this lake $\alpha = 0.1$ works; a constant $\alpha$ never fully
  settles in a random environment.

## In practice

- **When to use it:** small, discrete state and action spaces where you can act (or simulate) cheaply but do not have
  the model: toy-text environments, small inventory or queueing simulators, grid games, and as the reference you test a
  deep agent's code against. Use SARSA (or Expected SARSA) when exploration continues in deployment and its risks
  matter; Q-learning when you will deploy the greedy policy.
- **Failure modes:**
  - *No exploration or argmax without random tie-breaking.* The agent stops improving early; you notice it as a flat
    greedy success rate and a Q-table where most entries are still exactly 0. Use epsilon-greedy with random ties.
  - *Bootstrapping on truncation as if terminated (or the reverse).* Values near the time limit are biased (H1.1). The
    target must use `terminated` only.
  - *Judging the agent by training returns, or by one seed and 100 episodes.* Training returns include exploration;
    a 100-episode estimate has a ±0.09 interval around 0.7. Evaluate greedily, separately, over several seeds, and use the
    exact value when a model exists.
  - *Constant large $\alpha$ in a random environment.* The greedy policy keeps flipping; you see dips in the evaluation
    curve. Lower $\alpha$ or decay it.
  - *Too many states.* The table grows as $|\mathcal{S}| \times |\mathcal{A}|$ and every entry needs its own visits: nothing
    learned in one state transfers to a similar one. That is the reason for H1.4.
- **Defaults that work:** $Q$ initialized to 0 (or optimistically above the largest return, which explores by itself);
  $\epsilon$ decaying linearly from 1.0 to 0.05 over the first half of training; $\alpha = 0.1$ for stochastic environments,
  up to 0.5 for deterministic ones; $\gamma = 0.99$; greedy evaluation over at least 100 episodes per seed and at least 5
  seeds (P11).

## Exercises

Save your work to `my-work/H/h1_3_q_learning.md` (or `.py`) and ask for a review.

1. **By hand:** Continue the worked example. (a) The agent now observes $(s=1, a=0, r=0, s'=0)$ and then
   $(s=0, a=1, r=0, s'=1)$. Apply both Q-learning updates with $\alpha = 0.5$, $\gamma = 0.9$ (start from the table after
   update 3), showing the target and TD error each time. (b) What is $Q^*(0, 1)$ in this MDP if "right" from state 1
   always reaches the terminal state with reward 1, and every other move gives 0? Roughly how many repetitions of the
   two-transition path would a constant $\alpha = 0.5$ need to get within 0.01 of it? (c) With $\epsilon = 0.2$ and 6 actions
   (Taxi), what is the probability of taking the greedy action? Of a specific other action?
2. **Code:** Write the P11 M1 evaluation harness for your Q-learning agent: `train(seed) -> Q`, `evaluate(Q, n_episodes,
   seed) -> success rate` with exploration off and seeds disjoint from training, and a plot of mean ± standard deviation
   over at least 5 seeds of the greedy success rate every 250 episodes on slippery FrozenLake, with the H1.2 ceiling as a
   horizontal line. Then add **optimistic initialization** (start `Q` at 1.0 everywhere) with $\epsilon = 0$ and compare it
   with zero initialization and $\epsilon = 0$, and with the decaying-$\epsilon$ agent. Explain why optimism explores.
3. **Think:** A team uses tabular Q-learning to choose which of 5 discount levels to show each visitor, with the state
   being (customer segment, page). In production they keep $\epsilon = 0.1$ forever "to keep learning". Using the
   CliffWalking result and the training-versus-greedy gap from the lab, explain what this costs, what it buys, whether
   they should learn with Q-learning or SARSA, and how you would evaluate a new Q-table before switching traffic to it
   without exposing all users to it.

## Takeaways

1. Q-learning moves $Q(s, a)$ a step $\alpha$ toward $r + \gamma\max_{a'}Q(s', a')$ (just $r$ if terminated): value iteration
   with the expectation replaced by an average over sampled transitions, so no model is needed.
2. It is off-policy: it learns the greedy policy's values while behaving epsilon-greedily; SARSA's target uses the action
   actually taken next, so it learns the value of the exploring policy (the safe CliffWalking path, −17, against
   Q-learning's edge path, −13, which earns only −47 per episode while exploring).
3. Exploration is necessary ($\epsilon = 0$: 9% success, optimum 74%), and costs reward while learning ($\epsilon = 0.5$
   learns a near-optimal greedy policy but succeeds 7% of the time in training); decaying $\epsilon$ gets both.
4. On slippery FrozenLake 4 of 5 seeds recover the value-iteration optimum exactly from experience; constant $\alpha$ too
   small learns nothing in 5,000 episodes, too large keeps the policy flipping.
5. Evaluate greedily and separately from training, over several seeds; 100 episodes give a ±0.09 interval around 0.7,
   enough to make a suboptimal policy look optimal, so use exact evaluation when a model exists.

**What builds on this:** [H1.4](h1_4_dqn.md) (Q-learning with a neural network, and the instabilities that come with it);
[H2.2](h2_2_actor_critic_ppo.md) (TD errors as advantage estimates in actor–critic); [H2.4](h2_4_reward_hacking.md)
(Q-learning on a gridworld with a misspecified reward); P11 (this agent and its evaluation harness are milestone M1).

**References:** C. J. C. H. Watkins, *Learning from Delayed Rewards*, PhD thesis, University of Cambridge, 1989.
C. J. C. H. Watkins and P. Dayan, "Q-learning", *Machine Learning* 8, 279–292, 1992. G. A. Rummery and M. Niranjan,
"On-line Q-learning using connectionist systems", Technical Report CUED/F-INFENG/TR 166, Cambridge University, 1994 (SARSA).
R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd edition, 2018, chapter 6 (TD learning,
SARSA, Q-learning, Example 6.6 Cliff Walking), http://incompleteideas.net/book/the-book-2nd.html (VERIFY link). Gymnasium
toy-text documentation (FrozenLake, Taxi, CliffWalking), https://gymnasium.farama.org/ (VERIFY link).
