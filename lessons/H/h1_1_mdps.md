# H1.1 MDPs: states, actions, rewards, returns, value functions, the Bellman equations

**Core** · Part H, week H1 (course week 32) · ~2.5 h · Lab: [`labs/H/h1_1_mdps.py`](../../labs/H/h1_1_mdps.py)

## Why it matters

Reinforcement learning is how you train a system whose outputs change the data it sees next: a robot whose move
decides where it stands, a recommender whose suggestion decides what the user clicks, a language model whose next token
decides the rest of the response (H2.3). Every RL method in this part, and every RLHF paper you will read, is written in
the vocabulary of this lesson: states, actions, rewards, the discounted return, the value of a state, and the Bellman
equation that ties a state's value to the values of the states after it. Interviewers ask for these definitions
directly ("what is $\gamma$ for?", "what is the difference between $V$ and $Q$?"), and the bugs that ruin real RL code
(a wrong discount, a time limit treated as the end of the world) are bugs in exactly these ideas.

## Prerequisite check

- Can you compute an expectation $\mathbb{E}[X] = \sum_x x\,p(x)$ of a discrete random variable, and say what "the
  expectation of a sum is the sum of the expectations" means? If not, revisit
  [A5.1](../A/a5_1_random_variables_expectation.md).
- Can you sample from a categorical distribution given its probabilities? If not, revisit
  [A5.2](../A/a5_2_common_distributions.md).
- Can you estimate an expectation by averaging samples, and say how the error shrinks with the number of samples? If
  not, revisit [A5.4](../A/a5_4_lln_clt_monte_carlo.md).
- Can you write a system of linear equations as $\mathbf{A}\mathbf{x} = \mathbf{b}$ and solve it with
  `np.linalg.solve`, and say why you should not call `inv`? If not, revisit [A2.3](../A/a2_3_linear_systems_rank.md)
  and [A3.4](../A/a3_4_numerical_stability.md).
- Can you read a transition matrix of a Markov chain (rows are "from", columns are "to", rows sum to 1)? If not,
  revisit [A3.1](../A/a3_1_eigenvalues_eigenvectors.md).

## Intuition

**The loop.** An **agent** and an **environment** take turns. The environment shows the agent a **state** $s$ (where
the robot is, what the board looks like). The agent picks an **action** $a$. The environment answers with a **reward**
$r$ (a number: +1 for reaching the goal, −1 for falling in a pit, 0 otherwise) and a new state $s'$. Repeat until the
episode ends. The agent's rule for picking actions is its **policy** $\pi$; the agent's job is to find a policy that
collects as much reward as possible over the whole episode, not just on the next step.

That last phrase is what makes RL different from supervised learning. Two facts make it hard:

1. **Nobody gives the right action.** There is no label "the correct move here was *left*". There is only a reward,
   and it may arrive many steps after the action that earned it (the goal is reached on step 6, but the good decision
   was on step 1).
2. **The agent's actions decide its data.** A supervised model sees a fixed dataset. An agent that always goes right
   never learns what is to the left. What it observes depends on what it does.

This lesson is about the vocabulary and the equations; no learning yet. H1.2 computes the best policy when the rules of
the world are known, H1.3 learns it from experience when they are not.

**The world in this week's labs** is a 4×4 grid:

```text
S . . .      S start         rewards: +1 on entering G, -1 on entering P, 0 otherwise
. # . .      # wall          G and P end the episode
. # P .      P pit
. . . G      G goal          "slip" 0.2: the move goes sideways (left or right of the intended
                              direction) with probability 0.1 each; bumping a wall or the edge = stay
```

Because of the slip, the same action in the same cell does not always lead to the same next cell. That randomness is
the reason we will talk about *expected* returns throughout.

**The value of a state** is the answer to "if I start here and follow this policy, how much reward will I collect, on
average?" A state next to the goal is worth a lot under a good policy; a state next to the pit is worth little under a
careless one. Values are what let an agent compare choices whose consequences only show up later: instead of looking
ten steps ahead every time, it looks one step ahead and asks how good the place it lands in is. The **Bellman
equation** is that sentence written as math: *value here = reward for this step + (discounted) value of where you end
up, averaged over what can happen.*

> **Bridge:** an MDP is a state machine whose transitions are probabilistic and whose edges carry a reward: a table
> `transitions[state][action] -> [(probability, next_state, reward)]`, which is exactly what Gymnasium's FrozenLake
> stores in `env.unwrapped.P`. **Where it breaks:** in a state machine you write, you know the table. In RL the agent
> usually does not; it only sees the edges it happens to take, one sample at a time, and has to learn the table's
> consequences by acting. And unlike a workflow engine, nothing guarantees the machine terminates: the discount factor
> (below) is what keeps the total reward of an endless episode finite.

## The math

**Symbols**

| Symbol | Meaning | Shape / type |
|---|---|---|
| $\mathcal{S}$, $\lvert\mathcal{S}\rvert$ | the set of states, and how many there are | set; int (16 in the grid) |
| $\mathcal{A}$, $\lvert\mathcal{A}\rvert$ | the set of actions, and how many | set; int (4: left, down, right, up) |
| $s_t$, $a_t$, $r_{t+1}$ | state at step $t$, action taken at step $t$, reward that comes back after it | state, action, scalar |
| $p(s' \mid s, a)$ | transition probability: chance of landing in $s'$ after taking $a$ in $s$ | in code `P[s, a, s2]`, array $(\lvert\mathcal{S}\rvert, \lvert\mathcal{A}\rvert, \lvert\mathcal{S}\rvert)$ |
| $R(s, a)$ | expected immediate reward for taking $a$ in $s$ | in code `R[s, a]`, array $(\lvert\mathcal{S}\rvert, \lvert\mathcal{A}\rvert)$ |
| $\gamma$ | discount factor, $0 \le \gamma \le 1$ | scalar |
| $\pi(a \mid s)$ | policy: probability of choosing $a$ in $s$ | in code `pi[s, a]`, array $(\lvert\mathcal{S}\rvert, \lvert\mathcal{A}\rvert)$ |
| $G_t$ | return: discounted sum of rewards from step $t$ on | scalar (random) |
| $V^\pi(s)$ | state value: expected return starting in $s$, following $\pi$ | scalar per state; vector $(\lvert\mathcal{S}\rvert,)$ |
| $Q^\pi(s, a)$ | action value: expected return taking $a$ in $s$, then following $\pi$ | array $(\lvert\mathcal{S}\rvert, \lvert\mathcal{A}\rvert)$ |
| $V^*(s)$, $Q^*(s, a)$ | optimal values: the best achievable by any policy | $(\lvert\mathcal{S}\rvert,)$, $(\lvert\mathcal{S}\rvert, \lvert\mathcal{A}\rvert)$ |
| $\mathbf{P}^\pi$, $\mathbf{r}^\pi$, $\mathbf{v}^\pi$ | the policy's transition matrix, expected-reward vector, value vector | $(\lvert\mathcal{S}\rvert, \lvert\mathcal{S}\rvert)$, $(\lvert\mathcal{S}\rvert,)$, $(\lvert\mathcal{S}\rvert,)$ |

Time steps start at $t = 0$ in both the math and the code in this part (the reward that follows action $a_0$ is
$r_1$), because that is how every RL text writes it.

**The MDP.** A **Markov decision process** is the tuple $(\mathcal{S}, \mathcal{A}, p, R, \gamma)$. "Markov" means the next
state and reward depend only on the current state and action, not on how you got there:
$P(s_{t+1} = s' \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots) = p(s' \mid s_t, a_t)$. For a grid that is true if the state is the
cell. If it were not true (a robot whose state is only its position, while its velocity also matters), you would fix it
by putting more into the state, not by changing the algorithms.

Some states are **terminal**: entering one ends the episode, and nothing happens after it, so its value is 0. In the
code, terminal and wall states have all-zero rows in `P`: no transitions leave them.

**The return.** The episode produces rewards $r_1, r_2, r_3, \dots$. The return from step $t$ adds them up, each
multiplied by one more factor of $\gamma$ than the one before:

$$G_t = r_{t+1} + \gamma\, r_{t+2} + \gamma^2 r_{t+3} + \dots = \sum_{k=0}^{\infty} \gamma^k\, r_{t+k+1}.$$

What $\gamma$ trades off:

- $\gamma = 0$: only the next reward counts (a greedy, short-sighted agent).
- $\gamma$ close to 1: rewards far in the future count almost as much as immediate ones (a patient agent). A reward $k$
  steps away is worth $\gamma^k$ of the same reward now; with $\gamma = 0.9$ a reward 10 steps away is worth
  $0.9^{10} = 0.35$ of it, with $\gamma = 0.99$ it is worth $0.90$.
- $\gamma < 1$ keeps the sum finite even if the episode never ends: if every reward is at most $r_{\max}$ in size, then
  $|G_t| \le r_{\max}(1 + \gamma + \gamma^2 + \dots) = r_{\max}/(1 - \gamma)$ (the geometric series). With $\gamma = 1$
  you need the episode to end for the sum to be finite.

Factor out one $\gamma$ from every term after the first and you get the recursion every algorithm uses:

$$G_t = r_{t+1} + \gamma\,(r_{t+2} + \gamma\, r_{t+3} + \dots) = r_{t+1} + \gamma\, G_{t+1}.$$

In code that is a backwards loop: start with `g = 0` after the last reward, then `g = r + gamma * g` for each reward from
last to first.

**Value functions.** The return is random (slips, a random policy), so we take its expectation:

$$V^\pi(s) = \mathbb{E}_\pi\big[G_t \mid s_t = s\big], \qquad Q^\pi(s, a) = \mathbb{E}_\pi\big[G_t \mid s_t = s,\ a_t = a\big].$$

$\mathbb{E}_\pi$ means "averaging over everything random when actions come from $\pi$ and next states from $p$". $V$ asks
how good a state is; $Q$ asks how good an action is in that state, *if you take it once and then go back to following
$\pi$*. They are linked both ways. If you know $Q$, average it over the policy's choice of action:

$$V^\pi(s) = \sum_{a} \pi(a \mid s)\, Q^\pi(s, a).$$

If you know $V$, take the action, collect its expected reward, and land somewhere:

$$Q^\pi(s, a) = R(s, a) + \gamma \sum_{s'} p(s' \mid s, a)\, V^\pi(s').$$

Why the second one holds: $G_t = r_{t+1} + \gamma G_{t+1}$. Take the expectation given $s_t = s, a_t = a$. The first term's
expectation is $R(s, a)$ by definition. For the second, condition on where you land: with probability $p(s' \mid s, a)$
you are in $s'$, and from there the expected return is $V^\pi(s')$ (Markov: the past does not matter). So
$\mathbb{E}[G_{t+1} \mid s, a] = \sum_{s'} p(s' \mid s, a) V^\pi(s')$.

The difference $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$ is the **advantage**: how much better action $a$ is than what the
policy does on average in $s$. You will need it in every H2 lesson.

**The Bellman expectation equation.** Substitute the second link into the first:

$$V^\pi(s) = \sum_a \pi(a \mid s)\Big[R(s, a) + \gamma \sum_{s'} p(s' \mid s, a)\, V^\pi(s')\Big].$$

This holds for every state $s$ at once: $|\mathcal{S}|$ equations in $|\mathcal{S}|$ unknowns, and they are *linear* in the
unknowns $V^\pi(\cdot)$. To see the matrix form, average the reward and the transition over the policy's actions first:

$$r^\pi(s) = \sum_a \pi(a \mid s) R(s, a), \qquad P^\pi(s, s') = \sum_a \pi(a \mid s)\, p(s' \mid s, a).$$

$\mathbf{P}^\pi$, shape `(|S|, |S|)`, is the transition matrix of the Markov chain you get when the policy is fixed (A3.1);
$\mathbf{r}^\pi$, shape `(|S|,)`, is the expected reward per state. The Bellman expectation equation becomes

$$\mathbf{v}^\pi = \mathbf{r}^\pi + \gamma\, \mathbf{P}^\pi \mathbf{v}^\pi \quad\Longleftrightarrow\quad (\mathbf{I} - \gamma \mathbf{P}^\pi)\, \mathbf{v}^\pi = \mathbf{r}^\pi,$$

with $\mathbf{I}$ the `(|S|, |S|)` identity. Shapes: $\mathbf{P}^\pi \mathbf{v}^\pi$ is `(|S|, |S|) @ (|S|,) -> (|S|,)`. So
evaluating a policy, when you know the model, is one call: `np.linalg.solve(np.eye(n) - gamma * P_pi, r_pi)`. The
system has a unique solution when $\gamma < 1$. The reason in one line: each row of $\mathbf{P}^\pi$ is a probability
distribution (it sums to 1, or less when some probability leaks to a terminal state that was left out), so multiplying a
vector by $\mathbf{P}^\pi$ averages its entries and can never make the largest one bigger. Every eigenvalue of
$\mathbf{P}^\pi$ therefore has size at most 1, those of $\gamma\mathbf{P}^\pi$ at most $\gamma < 1$, so no nonzero
$\mathbf{v}$ satisfies $\gamma\mathbf{P}^\pi\mathbf{v} = \mathbf{v}$ and $\mathbf{I} - \gamma\mathbf{P}^\pi$ is invertible
(A2.3: a square matrix is invertible when only $\mathbf{v} = \mathbf{0}$ maps to $\mathbf{0}$). It is also unique when
$\gamma = 1$ as long as every episode ends with probability 1. You write $(\mathbf{I} - \gamma\mathbf{P}^\pi)^{-1}$ on paper; you never compute
the inverse (A3.4).

**The Bellman optimality equation.** Among all policies, some do best in every state at once. Their value is $V^*$ and
their action value $Q^*$. An optimal agent in $s$ takes the best action, not an average one, so the sum over $\pi$
becomes a max. The same two links as before hold for the optimal values, with $V^*(s') = \max_{a'} Q^*(s', a')$ in
place of the average over $\pi$; substituting one into the other in each direction gives

$$V^*(s) = \max_a \Big[R(s, a) + \gamma \sum_{s'} p(s' \mid s, a)\, V^*(s')\Big], \qquad Q^*(s, a) = R(s, a) + \gamma \sum_{s'} p(s' \mid s, a) \max_{a'} Q^*(s', a').$$

The max makes these equations nonlinear, so there is no single linear solve; H1.2 solves them by iteration. Once you
have $Q^*$, acting optimally needs no model at all: in each state take $\arg\max_a Q^*(s, a)$, the **greedy** action.
That is why Q-learning (H1.3) learns $Q$ rather than $V$: with $V^*$ alone you would still need $p$ to look one step
ahead.

**Monte Carlo evaluation** estimates $V^\pi(s)$ without the model: start many episodes in $s$, follow $\pi$, and average
the returns. It is the A5.4 idea applied to $G_t$: unbiased, with an error that shrinks like $1/\sqrt{N}$ in the number of
episodes $N$.

**Terminated versus truncated.** Gymnasium's `step` returns two booleans. `terminated` means the MDP itself ended (goal,
pit): the value after it is truly 0. `truncated` means *your code* stopped the episode, usually a time limit: the world
would have continued, and the state you stopped in still has a value. When an algorithm estimates the return from where
it stopped, it must add $\gamma^k V(s_k)$ for a truncated episode, where $k$ is the number of steps taken before the cut
and $s_k$ the state the episode was cut in (**bootstrap**: use a current estimate of the value in place of the rest of
the return), and add nothing for a terminated one. Treating truncation as termination teaches the
agent that the clock running out is a real event, which biases every value it learns. The lab measures that bias.

## Worked example by hand

**A return.** An episode visits A → B → A → B → T with rewards $r_1, r_2, r_3, r_4 = -1, -1, -1, +10$. With
$\gamma = 0.9$:

$$G_0 = -1 + 0.9(-1) + 0.81(-1) + 0.729(10) = -1 - 0.9 - 0.81 + 7.29 = 4.58.$$

Backwards, with $G_t = r_{t+1} + \gamma G_{t+1}$: $G_3 = 10$, $G_2 = -1 + 0.9 \times 10 = 8$, $G_1 = -1 + 0.9 \times 8 = 6.2$,
$G_0 = -1 + 0.9 \times 6.2 = 4.58$. Same answer, one multiply-add per step. With $\gamma = 0.5$ the same episode is worth
$-1 - 0.5 - 0.25 + 0.125 \times 10 = -0.5$ (the +10 is too far away to make up for three costs); with $\gamma = 1$ it is $7$.

**A 3-state MDP.** States A and B, and a terminal state T with $V(T) = 0$.

- In A there are two actions. *walk*: stay in A with probability 0.2 or move to B with probability 0.8, reward −1
  either way. *jump*: go straight to T with reward +5.
- In B there is one action: reach T with probability 0.9 and reward +10, or fall back to A with probability 0.1 and
  reward −1.

*Evaluate the policy "always walk", $\gamma = 0.9$.* The expected rewards are $r^\pi(A) = -1$ and
$r^\pi(B) = 0.9 \times 10 + 0.1 \times (-1) = 8.9$. Over the non-terminal states (T is left out because its value is 0, so
its column would multiply 0):

$$\mathbf{P}^\pi = \begin{pmatrix} 0.2 & 0.8 \\ 0.1 & 0 \end{pmatrix}, \quad \mathbf{I} - 0.9\,\mathbf{P}^\pi = \begin{pmatrix} 0.82 & -0.72 \\ -0.09 & 1 \end{pmatrix}, \quad \mathbf{r}^\pi = \begin{pmatrix} -1 \\ 8.9 \end{pmatrix}.$$

(Row B of $\mathbf{P}^\pi$ sums to 0.1, not 1: the other 0.9 goes to T.) Solve: the second row says
$V(B) = 8.9 + 0.09\,V(A)$. Put that into the first row: $0.82\,V(A) - 0.72(8.9 + 0.09\,V(A)) = -1$, so
$0.82\,V(A) - 6.408 - 0.0648\,V(A) = -1$, so $0.7552\,V(A) = 5.408$ and

$$V(A) = 7.1610, \qquad V(B) = 8.9 + 0.09 \times 7.1610 = 9.5445.$$

*Check the Bellman expectation equation in A:* $-1 + 0.9(0.2 \times 7.1610 + 0.8 \times 9.5445) = -1 + 0.9 \times 9.0678 =
7.1610$. ✓

*Check the Bellman optimality equation in A.* $Q(A, \textit{walk}) = 7.1610$ (just computed) and $Q(A, \textit{jump}) = 5$.
The max is 7.1610, which equals $V(A)$: walking is optimal, and these $V$ satisfy the optimality equation (B has one action,
so its equation is the same as before).

*Change only $\gamma$ to 0.5.* The same solve gives $V^{\textit{walk}}(A) = 2.9091$ (the lab prints it; Exercise 1 asks you to
derive it), which is now *less* than the 5 from jumping. The impatient agent takes the sure +5 now; the patient one walks
for the +10. The discount factor is part of the problem definition, not a tuning knob you can change without changing
what "best" means.

```text
== worked example by hand ==
rewards [-1.0, -1.0, -1.0, 10.0], gamma 0.5: G_0 = -0.5000
rewards [-1.0, -1.0, -1.0, 10.0], gamma 0.9: G_0 = 4.5800
rewards [-1.0, -1.0, -1.0, 10.0], gamma 1.0: G_0 = 7.0000
gamma 0.9, backwards G_3, G_2, G_1, G_0 = 10.0000, 8.0000, 6.2000, 4.5800
gamma 0.9: I - gamma P^pi = [[0.82, -0.72], [-0.09, 1.0]], R^pi = [-1.0, 8.9]
  V^walk = solve(...) = (V(A), V(B)) = (7.1610, 9.5445); Bellman check R + gamma P V = (7.1610, 9.5445)
  Q(A, walk) = 7.1610, Q(A, jump) = 5.0000 -> best action in A: walk
gamma 0.5: I - gamma P^pi = [[0.9, -0.4], [-0.05, 1.0]], R^pi = [-1.0, 8.9]
  V^walk = solve(...) = (V(A), V(B)) = (2.9091, 9.0455); Bellman check R + gamma P V = (2.9091, 9.0455)
  Q(A, walk) = 2.9091, Q(A, jump) = 5.0000 -> best action in A: jump
```

## Key plot

![Two panels. Left: a 4 by 4 grid coloured by the value of the uniform random policy with slip 0.2 and gamma 0.9; every value is slightly negative, from -0.001 next to the goal to -0.437 in the cell directly above the pit; walls are blank and the goal and pit read 0. Right: a log-log plot of the largest Monte Carlo error over the 12 live states against episodes per state, falling from 0.18 at 10 episodes to 0.013 at 3,000 and roughly following a dashed 1 over square root of N line](img/h1_1_value_mc_convergence.png)

Left: under a random policy almost every state has a negative value, because the pit sits closer to most cells than the
goal does; the cell directly above the pit is the worst place to stand. The bottom row is nearly 0, not positive: from
there a random walker is about as likely to wander into the pit as into the goal. Right: Monte Carlo, which needs no
model, converges to the exact linear solve, at the $1/\sqrt{N}$ rate from A5.4 (with noise: the 100-episode point is
worse than the 30-episode one by chance).

## From scratch in NumPy

**The MDP as two arrays.** `build_gridworld` turns the layout into `P`, shape `(16, 4, 16)`, and `R`, shape `(16, 4)`.
For each live cell and each action it adds probability $0.8$ to the intended move and $0.1$ to each sideways move; a move
into a wall or off the grid stays put. `R[s, a]` is the *expected* reward, $\sum_{s'} p(s' \mid s, a)\, r$, so it already
averages over slips. The lab checks every live row of `P` sums to 1:

```python
for direction, prob in ((a, 1 - slip), ((a - 1) % 4, slip / 2), ((a + 1) % 4, slip / 2)):
    nr, nc = r + MOVES[direction][0], c + MOVES[direction][1]
    if not (0 <= nr < n_rows and 0 <= nc < n_cols) or layout[nr][nc] == "#":
        nr, nc = r, c                       # bump: stay put
    P[s, a, nr * n_cols + nc] += prob
    R[s, a] += prob * reward
```

State 14 is the cell left of the goal and below the pit. Its four rows show what the slip does: "right" reaches the goal
80% of the time but slips up into the pit 10% of the time; "down" bumps the bottom wall 80% of the time and slips into the
goal 10% of the time, with no chance of the pit. Keep that in mind for H1.2.

```text
== the gridworld as an MDP ==
|S| = 16 (live 12, walls 2, terminal 2), |A| = 4, P (16, 4, 16), R (16, 4), slip 0.2, gamma 0.9
  from state 14, action 0 ( left): next-state probs {10: 0.1, 13: 0.8, 14: 0.1}, expected reward R = -0.10
  from state 14, action 1 ( down): next-state probs {13: 0.1, 14: 0.8, 15: 0.1}, expected reward R = +0.10
  from state 14, action 2 (right): next-state probs {10: 0.1, 14: 0.1, 15: 0.8}, expected reward R = +0.70
  from state 14, action 3 (   up): next-state probs {10: 0.8, 13: 0.1, 15: 0.1}, expected reward R = -0.70
one random-policy episode: 28 steps, states [0, 0, 1, 1, 0, 4, 8, 8, 8, 8, 8, 8] ..., final reward -1, G_0 = -0.0581
```

**The environment interface.** `GridWorld` is the minimal contract every agent in this part talks to: `reset()` returns
a state, `step(action)` returns `(next_state, reward, done)`. It samples the next state with one uniform number and the
cumulative sum of the row `P[s, a]` (inverse-CDF sampling, A5.2). The agent never sees `P`; it only sees the samples.

**Exact evaluation.** `policy_matrices` averages over the policy with one `einsum`, and `evaluate_policy_exact` is the
one-line solve. For the uniform random policy, $\pi(a \mid s) = 1/4$:

```python
P_pi = np.einsum("sa,sat->st", pi, P)   # (S, A) x (S, A, S) -> (S, S)
R_pi = np.sum(pi * R, axis=1)            # (S,)
V = np.linalg.solve(np.eye(len(R_pi)) - gamma * P_pi, R_pi)
```

```text
== V of the random policy, exactly: solve (I - gamma P^pi) V = R^pi ==
P^pi (16, 16), R^pi (16,); Bellman residual max |V - (R + gamma P V)| = 5.6e-17
V^random on the grid (walls and terminal states shown as 0):
  -0.0552 -0.1062 -0.2046 -0.1613
  -0.0286 +0.0000 -0.4370 -0.1897
  -0.0147 +0.0000 +0.0000 -0.0551
  -0.0074 -0.0035 -0.0010 +0.0000
V^random(start) = -0.0552
```

The residual of $5.6 \times 10^{-17}$ says the solution satisfies the Bellman expectation equation to machine precision.

**Monte Carlo.** `mc_returns` runs random-policy episodes from a start state with the environment (no `P`), computes each
return with a running discount, and the lab averages them. With 3,000 episodes from each of the 12 live states:

```text
== V of the random policy by Monte Carlo ==
    10 episodes per state: max |V_MC - V_exact| over 12 states = 0.1822
    30 episodes per state: max |V_MC - V_exact| over 12 states = 0.1123
   100 episodes per state: max |V_MC - V_exact| over 12 states = 0.1226
   300 episodes per state: max |V_MC - V_exact| over 12 states = 0.0649
  1000 episodes per state: max |V_MC - V_exact| over 12 states = 0.0343
  3000 episodes per state: max |V_MC - V_exact| over 12 states = 0.0129
start state: V_MC = -0.0564 +/- 0.0063 (95% CI), exact -0.0552
```

The exact value $-0.0552$ is inside the Monte Carlo confidence interval (A6.2). Note what each method needed: the linear
solve needed the whole model and a single call; Monte Carlo needed only the ability to *act* in the environment, and
36,000 episodes for two-decimal accuracy. That trade, model versus samples, is the theme of this week.

## With Gymnasium

**The same gridworld behind Gymnasium's API.** `GridWorldEnv` subclasses `gym.Env`, declares
`observation_space = Discrete(16)` and `action_space = Discrete(4)`, and implements the two methods with Gymnasium's
signatures (VERIFY (as of 2026-12) against the pinned `gymnasium==1.4.0`):

```python
def reset(self, *, seed=None, options=None) -> tuple[int, dict]:      # (obs, info)
def step(self, action) -> tuple[int, float, bool, bool, dict]:        # (obs, reward, terminated, truncated, info)
```

`super().reset(seed=seed)` seeds `self.np_random`, the generator the environment must use for its randomness so that a
seeded run is reproducible. Gymnasium's `check_env` tests the class against the API. The environment never sets
`truncated` itself; the `TimeLimit` wrapper does that after 100 steps. Running the random policy through it reproduces
the exact value within the confidence interval:

```text
== the gridworld behind the Gymnasium API ==
gymnasium.utils.env_checker.check_env: OK
2,000 random episodes through gym.Env + TimeLimit(100): terminated 1879, cut off by the limit 121; mean G_0 = -0.0578 +/- 0.0076, exact V(start) = -0.0552
FrozenLake-v1 exposes the same kind of table: env.unwrapped.P[0][1] (state 0, action down) = [(0.3333, 0, 0, False), (0.3333, 4, 0, False), (0.3333, 1, 0, False)]
FrozenLake-v1 spec: max_episode_steps 100, reward_threshold 0.7
```

FrozenLake, which H1.2 and H1.3 use, stores its model as `env.unwrapped.P[state][action]`, a list of
`(probability, next_state, reward, terminated)` tuples: the same information as our arrays, in a dictionary. Its slippery
version moves in the intended direction only one time in three (the three entries above). It ships with a 100-step limit
and a "solved" threshold of 0.7 success rate. Environment ids and their version suffixes change between Gymnasium
releases (in 1.4.0: `FrozenLake-v1`, `CliffWalking-v1`, `Taxi-v4`, `CartPole-v1`): VERIFY (as of 2026-12).

**What the time limit does to a value estimate.** The lab cuts episodes from the start state after 5 steps and estimates
$V(\text{start})$ two ways: treating the cut as if the world ended (add nothing), and bootstrapping (add
$\gamma^k V(s_k)$, using the exact $V$ here; in H1.3 and H1.4 it will be the agent's current estimate):

```text
== terminated versus truncated ==
time limit 5 steps: 3967 of 4000 episodes truncated
  cut-off returns (truncated treated as terminal): mean -0.0056 +/- 0.0019
  bootstrapped at truncation, + gamma^k V(s_k):     mean -0.0536 +/- 0.0023
  exact V(start) = -0.0552
```

Treating truncation as termination says the start state is worth $-0.006$, ten times too optimistic, because it throws
away every pit the agent would have fallen into after step 5. Bootstrapping recovers the right value. In code the rule
is one line, and getting it wrong is one of the most common bugs in RL implementations:

```python
target = r + gamma * V[s_next] * (not terminated)   # NOT (not (terminated or truncated))
```

## In practice

- **When to use it:** write the MDP down before writing any RL code: what is the state (is it Markov?), what are the
  actions, what is the reward, when does an episode end, and what $\gamma$ means for your problem. If the whole model is
  known and small, you do not need learning at all: evaluate with a linear solve and optimize with H1.2.
- **Failure modes:**
  - *A non-Markov state.* The agent sees only part of what matters (position but not velocity; the last frame of a
    video game but not the motion). You notice it as values that will not settle and a policy that dithers. Fix the
    state (stack recent observations, add the missing variable) before blaming the algorithm.
  - *Truncation treated as termination.* Values near the time limit are too optimistic or too pessimistic; you notice it
    as a dip or bump in predicted value for states that tend to occur late in episodes. Check every place that computes
    a target for `terminated` versus `truncated`.
  - *A $\gamma$ that does not match the task.* Too small and the agent ignores the goal ten steps away (the lesson's
    3-state example jumps for +5 instead of walking for +10); too close to 1 and value estimates have high variance and
    learning is slow. It is a problem-definition choice; report it with every result.
  - *Reward scale.* Values scale with rewards times $1/(1 - \gamma)$; with $\gamma = 0.99$ and rewards of 100 per step,
    values reach 10,000, which matters once a neural network has to predict them (H1.4).
- **Defaults that work:** $\gamma = 0.99$ for episodic control tasks of a few hundred steps (CartPole, LunarLander);
  $0.9$–$0.95$ for small grids where you want fast convergence and readable values; rewards scaled so a typical return is
  within a few tens. Always handle `terminated` and `truncated` separately (Gymnasium has split them since 0.26; VERIFY
  (as of 2026-12)).

## Exercises

Save your work to `my-work/H/h1_1_mdps.md` (or `.py`) and ask for a review.

1. **By hand:** (a) For the 3-state MDP of the worked example with $\gamma = 0.5$, write $\mathbf{I} - \gamma\mathbf{P}^\pi$
   for the "always walk" policy, solve for $V(A)$ and $V(B)$ by substitution, and decide whether walking or jumping is
   optimal in A. Then give $V^*(A)$, $V^*(B)$ and check the Bellman optimality equation in both states. (b) At what value
   of $\gamma$ are walking and jumping equally good in A? (Set $V^{\textit{walk}}(A) = 5$ and solve for $\gamma$; you will get
   a quadratic.) (c) An agent gets reward +1 on every step forever. What is $G_0$ for $\gamma = 0.9$ and $0.99$? What
   goes wrong with $\gamma = 1$?
2. **Code:** Using the lab's gridworld (copy `build_gridworld`, `policy_matrices` and `evaluate_policy_exact` into your
   file), (a) write `q_from_v(P, R, V, gamma)` returning $Q^\pi$ of shape `(|S|, |A|)` from $V^\pi$, and check
   $\sum_a \pi(a \mid s) Q^\pi(s, a) = V^\pi(s)$ for the random policy; (b) write the policy "always go right if
   possible, otherwise down" as a `(16, 4)` array, evaluate it exactly for slip 0, 0.2 and 0.5, and print $V(\text{start})$;
   (c) estimate the same three values by Monte Carlo with 2,000 episodes and a 95% confidence interval each, and
   confirm the exact value is inside it. Then explain in two sentences why the slip-0 value has a confidence interval of
   (almost) zero width.
3. **Think:** You are asked to use RL to decide when a ride-sharing app shows a driver a bonus offer. Write down the
   MDP you would start from: what the state is (and one thing you would be tempted to leave out that would break the
   Markov property), the actions, the reward, when an episode ends, and what $\gamma$ would mean here. Then name one way
   the agent's own actions change the data it will later learn from, and why that makes evaluating a new policy on
   logged data harder than evaluating a classifier on a test set.

## Takeaways

1. An MDP is $(\mathcal{S}, \mathcal{A}, p, R, \gamma)$; the state must be Markov (the next step depends only on it and the
   action), and terminal states have value 0.
2. The return $G_t = \sum_k \gamma^k r_{t+k+1} = r_{t+1} + \gamma G_{t+1}$; $\gamma$ decides how much the future counts, is
   part of the problem definition, and with $\gamma < 1$ keeps returns bounded by $r_{\max}/(1 - \gamma)$.
3. $V^\pi(s) = \mathbb{E}_\pi[G_t \mid s_t = s]$ and $Q^\pi(s, a) = R(s, a) + \gamma\sum_{s'} p(s' \mid s, a) V^\pi(s')$; the advantage
   is $Q^\pi - V^\pi$.
4. The Bellman expectation equation is linear, $(\mathbf{I} - \gamma\mathbf{P}^\pi)\mathbf{v}^\pi = \mathbf{r}^\pi$, so a known model
   is evaluated with one `solve`; the optimality equation has a max and needs iteration (H1.2), and the greedy action
   of $Q^*$ is optimal without a model.
5. Monte Carlo evaluation needs only experience and converges at $1/\sqrt{N}$; a time limit is `truncated`, not
   `terminated`, and must be bootstrapped, or every value estimate is biased (ten times too optimistic in the lab).

**What builds on this:** [H1.2](h1_2_dynamic_programming.md) (solving the Bellman equations by iteration when the model is
known); [H1.3](h1_3_q_learning.md) (learning $Q^*$ from experience, bootstrapping on `terminated` only);
[H1.4](h1_4_dqn.md) (the same with a neural network); [H2.1](h2_1_policy_gradients.md) and
[H2.2](h2_2_actor_critic_ppo.md) (returns, values and the advantage drive policy gradients); [H2.3](h2_3_rlhf.md) (one
generated response as one episode).

**References:** R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd edition, MIT Press, 2018,
chapters 3 (finite MDPs) and 5 (Monte Carlo methods), free at http://incompleteideas.net/book/the-book-2nd.html (VERIFY
link). R. Bellman, *Dynamic Programming*, Princeton University Press, 1957. F. Pardo, A. Tavakoli, V. Levdik, P. Kormushev,
"Time Limits in Reinforcement Learning", ICML 2018, arXiv:1712.00378 (VERIFY link). Gymnasium documentation, "Handling Time
Limits" and the `Env` API, https://gymnasium.farama.org/ (VERIFY link).
